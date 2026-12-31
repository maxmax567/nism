#include "nism/cuda_experts.hpp"
#include "nism/cuda_hierarchical_model.hpp"
#include "nism/hierarchical_model.hpp"
#include "nism/language_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

int main() {
    if (!nism::cuda_runtime::available()) {
        std::cout << "cuda-expert-test: CUDA unavailable, skipped\n";
        return 0;
    }

    std::vector<std::shared_ptr<nism::Module>> experts;
    experts.push_back(std::make_shared<nism::SwiGLU>(4, 8));
    experts.push_back(std::make_shared<nism::SwiGLU>(4, 8));
    nism::ExpertCellBank cpu_bank(4, std::move(experts));
    cpu_bank.set_routing_mode(nism::RoutingMode::Top1);
    const std::vector<float> input_values = {
        0.1f, 0.2f, 0.3f, 0.4f,
        0.4f, 0.3f, 0.2f, 0.1f,
        -0.2f, 0.1f, -0.3f, 0.5f};
    const nism::Tensor cpu_input({3, 4}, input_values);
    const auto cpu_output = cpu_bank.forward(cpu_input);
    nism::cuda_runtime::CudaExpertCellBank cuda_bank(cpu_bank);
    nism::cuda_runtime::CudaTensor gpu_input({1, 3, 4}, input_values);
    const auto gpu_output = cuda_bank.forward(gpu_input).to_cpu();
    assert(cpu_output.numel() == gpu_output.numel());
    assert(cpu_bank.last_routes() == cuda_bank.last_routes());
    float max_error = 0.0f;
    for (std::size_t index = 0; index < cpu_output.numel(); ++index)
        max_error = std::max(max_error, std::abs(cpu_output.data()[index] - gpu_output.data()[index]));
    std::cout << "cuda-expert-test: max_abs_error=" << max_error << "\n";
    assert(max_error < 5e-2f);

    nism::cuda_runtime::CudaTensor grad_output(
        {1, 3, 4}, std::vector<float>(input_values.size(), 1.0f));
    nism::cuda_runtime::CudaTensor grad_input;
    nism::cuda_runtime::CudaExpertCellBankGradients gradients;
    cuda_bank.backward(gpu_input, grad_output, grad_input, gradients);
    const auto grad_input_values = grad_input.download();
    assert(std::all_of(grad_input_values.begin(), grad_input_values.end(),
                       [](float value) { return std::isfinite(value); }));
    const auto router_gradients = gradients.router.weight.download();
    assert(std::all_of(router_gradients.begin(), router_gradients.end(),
                       [](float value) { return value == 0.0f; }));
    bool has_expert_gradient = false;
    for (const auto& expert_gradients : gradients.experts) {
        const auto values = expert_gradients.output.weight.download();
        has_expert_gradient = has_expert_gradient || std::any_of(
            values.begin(), values.end(), [](float value) {
                return std::isfinite(value) && std::abs(value) > 1e-7f;
            });
    }
    assert(has_expert_gradient);
    std::cout << "cuda-expert-test: Top1 expert backward passed\n";

    cpu_bank.set_routing_mode(nism::RoutingMode::Soft);
    const auto cpu_soft = cpu_bank.forward(cpu_input);
    nism::cuda_runtime::CudaExpertCellBank cuda_soft(cpu_bank);
    const auto gpu_soft = cuda_soft.forward(gpu_input).to_cpu();
    float soft_error = 0.0f;
    for (std::size_t index = 0; index < cpu_soft.numel(); ++index)
        soft_error = std::max(soft_error, std::abs(cpu_soft.data()[index] - gpu_soft.data()[index]));
    std::cout << "cuda-expert-test: soft_max_abs_error=" << soft_error << "\n";
    assert(soft_error < 5e-2f);
    auto cpu_soft_loss = nism::mean_squared_error(cpu_soft, nism::Tensor::zeros(cpu_soft.shape()));
    cpu_soft_loss.backward();
    const std::vector<float>* cpu_router_gradient = nullptr;
    for (const auto& parameter : cpu_bank.named_parameters()) {
        if (parameter.name == "router.projection.weight") cpu_router_gradient = &parameter.tensor.grad();
    }
    assert(cpu_router_gradient != nullptr);
    const float soft_scale = 2.0f / static_cast<float>(cpu_soft.numel());
    std::vector<float> soft_grad_values(cpu_soft.numel());
    for (std::size_t index = 0; index < soft_grad_values.size(); ++index)
        soft_grad_values[index] = soft_scale * cpu_soft.data()[index];
    nism::cuda_runtime::CudaTensor soft_grad_output({1, 3, 4}, soft_grad_values);
    nism::cuda_runtime::CudaTensor soft_grad_input;
    nism::cuda_runtime::CudaExpertCellBankGradients soft_gradients;
    cuda_soft.backward(gpu_input, soft_grad_output, soft_grad_input, soft_gradients);
    const auto gpu_router_gradient = soft_gradients.router.weight.download();
    assert(gpu_router_gradient.size() == cpu_router_gradient->size());
    float soft_router_error = 0.0f;
    for (std::size_t index = 0; index < gpu_router_gradient.size(); ++index)
        soft_router_error = std::max(soft_router_error,
            std::abs(gpu_router_gradient[index] - (*cpu_router_gradient)[index]));
    std::cout << "cuda-expert-test: soft_router_grad_error=" << soft_router_error << "\n";
    assert(soft_router_error < 1e-3f);

    nism::HierarchicalLanguageModel hierarchical(4, 4, 8, 1, 8);
    hierarchical.main_bank().set_routing_mode(nism::RoutingMode::Top1);
    hierarchical.language_bank().set_routing_mode(nism::RoutingMode::Top1);
    const auto cpu_nested_output = hierarchical.main_bank().forward(cpu_input);
    nism::cuda_runtime::CudaNestedExpertBank cuda_nested(hierarchical.main_bank());
    const auto gpu_nested_output = cuda_nested.forward(
        nism::cuda_runtime::CudaTensor({1, 3, 4}, input_values)).to_cpu();
    assert(cpu_nested_output.numel() == gpu_nested_output.numel());
    assert(hierarchical.main_bank().last_routes() == cuda_nested.last_routes());
    float nested_error = 0.0f;
    for (std::size_t index = 0; index < cpu_nested_output.numel(); ++index)
        nested_error = std::max(nested_error,
            std::abs(cpu_nested_output.data()[index] - gpu_nested_output.data()[index]));
    std::cout << "cuda-expert-test: nested_max_abs_error=" << nested_error << "\n";
    assert(nested_error < 5e-2f);
    nism::cuda_runtime::CudaTensor nested_grad_output(
        {1, 3, 4}, std::vector<float>(input_values.size(), 1.0f));
    nism::cuda_runtime::CudaTensor nested_grad_input;
    nism::cuda_runtime::CudaNestedExpertBankGradients nested_gradients;
    cuda_nested.backward(nism::cuda_runtime::CudaTensor({1, 3, 4}, input_values),
                         nested_grad_output, nested_grad_input, nested_gradients);
    const auto nested_router = nested_gradients.router.weight.download();
    assert(std::all_of(nested_router.begin(), nested_router.end(),
                       [](float value) { return value == 0.0f; }));
    const auto nested_math = nested_gradients.math.output.weight.download();
    const auto nested_language = nested_gradients.language.experts[0].output.weight.download();
    assert(std::any_of(nested_math.begin(), nested_math.end(), [](float value) {
        return std::isfinite(value) && std::abs(value) > 1e-8f;
    }) || std::any_of(nested_language.begin(), nested_language.end(), [](float value) {
        return std::isfinite(value) && std::abs(value) > 1e-8f;
    }));
    std::cout << "cuda-expert-test: nested Top1 backward passed\n";

    hierarchical.main_bank().set_routing_mode(nism::RoutingMode::Soft);
    hierarchical.language_bank().set_routing_mode(nism::RoutingMode::Soft);
    const nism::Tensor nested_cpu_input({3, 4}, input_values, true);
    const auto cpu_nested_soft = hierarchical.main_bank().forward(nested_cpu_input);
    nism::cuda_runtime::CudaNestedExpertBank cuda_nested_soft(
        hierarchical.main_bank(), nullptr, hierarchical.language_bank().routing_mode());
    const auto gpu_nested_soft = cuda_nested_soft.forward(
        nism::cuda_runtime::CudaTensor({1, 3, 4}, input_values)).to_cpu();
    float nested_soft_error = 0.0f;
    for (std::size_t index = 0; index < cpu_nested_soft.numel(); ++index)
        nested_soft_error = std::max(nested_soft_error,
            std::abs(cpu_nested_soft.data()[index] - gpu_nested_soft.data()[index]));
    std::cout << "cuda-expert-test: nested_soft_max_abs_error=" << nested_soft_error << "\n";
    assert(nested_soft_error < 5e-2f);
    auto nested_soft_loss = nism::mean_squared_error(
        cpu_nested_soft, nism::Tensor::zeros(cpu_nested_soft.shape()));
    nested_soft_loss.backward();
    const std::vector<float>* cpu_nested_router = nullptr;
    for (const auto& parameter : hierarchical.main_bank().named_parameters()) {
        if (parameter.name == "router.projection.weight") cpu_nested_router = &parameter.tensor.grad();
    }
    assert(cpu_nested_router != nullptr);
    const float nested_scale = 2.0f / static_cast<float>(cpu_nested_soft.numel());
    std::vector<float> nested_soft_grad_values(cpu_nested_soft.numel());
    for (std::size_t index = 0; index < nested_soft_grad_values.size(); ++index)
        nested_soft_grad_values[index] = nested_scale * cpu_nested_soft.data()[index];
    nism::cuda_runtime::CudaTensor nested_soft_grad_input;
    nism::cuda_runtime::CudaNestedExpertBankGradients nested_soft_gradients;
    cuda_nested_soft.backward(
        nism::cuda_runtime::CudaTensor({1, 3, 4}, input_values),
        nism::cuda_runtime::CudaTensor({1, 3, 4}, nested_soft_grad_values),
        nested_soft_grad_input, nested_soft_gradients);
    const auto gpu_nested_router = nested_soft_gradients.router.weight.download();
    float nested_router_error = 0.0f;
    for (std::size_t index = 0; index < gpu_nested_router.size(); ++index)
        nested_router_error = std::max(nested_router_error,
            std::abs(gpu_nested_router[index] - (*cpu_nested_router)[index]));
    std::cout << "cuda-expert-test: nested_soft_router_grad_error=" << nested_router_error << "\n";
    assert(nested_router_error < 1e-3f);

    const nism::Tensor hierarchical_tokens({1, 3}, {0.0f, 1.0f, 2.0f});
    const auto cpu_hierarchical_logits = hierarchical.forward_batched(hierarchical_tokens);
    nism::cuda_runtime::CudaHierarchicalLanguageModel cuda_hierarchical(hierarchical);
    const auto gpu_hierarchical_logits = cuda_hierarchical.forward(hierarchical_tokens);
    assert(cpu_hierarchical_logits.numel() == gpu_hierarchical_logits.numel());
    float hierarchical_error = 0.0f;
    for (std::size_t index = 0; index < cpu_hierarchical_logits.numel(); ++index)
        hierarchical_error = std::max(hierarchical_error,
            std::abs(cpu_hierarchical_logits.data()[index] - gpu_hierarchical_logits.data()[index]));
    std::cout << "cuda-expert-test: hierarchical_max_abs_error=" << hierarchical_error << "\n";
    assert(hierarchical_error < 5e-2f);

    nism::HierarchicalLanguageModel trainable(16, 8, 16, 1, 16);
    trainable.main_bank().set_routing_mode(nism::RoutingMode::Soft);
    trainable.language_bank().set_routing_mode(nism::RoutingMode::Soft);
    nism::cuda_runtime::CudaHierarchicalLanguageModel cuda_trainable(trainable);
    const nism::Tensor train_tokens({2, 4}, {
        0.0f, 1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f, 7.0f,
    });
    const float first_loss = cuda_trainable.train_step(train_tokens, train_tokens);
    float last_loss = first_loss;
    for (int step = 0; step < 7; ++step) last_loss = cuda_trainable.train_step(train_tokens, train_tokens);
    std::cout << "cuda-expert-test: hierarchical_train_loss_first=" << first_loss
              << " hierarchical_train_loss_last=" << last_loss << "\n";
    assert(std::isfinite(first_loss) && std::isfinite(last_loss));
    assert(last_loss < first_loss);
    assert(cuda_trainable.last_main_routes().size() == train_tokens.numel());
    assert(cuda_trainable.last_language_routes().size() == train_tokens.numel());

    const float micro_first = cuda_trainable.train_step_microbatched(train_tokens, train_tokens, 1);
    const float micro_last = cuda_trainable.train_step_microbatched(train_tokens, train_tokens, 1);
    std::cout << "cuda-expert-test: microbatch_loss_first=" << micro_first
              << " microbatch_loss_last=" << micro_last << "\n";
    assert(std::isfinite(micro_first) && std::isfinite(micro_last));
    assert(micro_last <= micro_first);

    const nism::Tensor uneven_tokens({3, 4}, {
        0.0f, 1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f, 7.0f,
        8.0f, 9.0f, 10.0f, 11.0f,
    });
    const nism::Tensor first_two_tokens({2, 4}, {
        0.0f, 1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f, 7.0f,
    });
    const nism::Tensor last_token_row({1, 4}, {8.0f, 9.0f, 10.0f, 11.0f});
    const auto mean_loss = [&](const nism::Tensor& tokens) {
        const auto logits = cuda_trainable.forward(tokens);
        nism::cuda_runtime::CudaTensor targets(
            {tokens.shape()[0], tokens.shape()[1]}, tokens.data());
        nism::cuda_runtime::CudaTensor logits_gradient;
        return nism::cuda_runtime::cross_entropy_backward(
            logits, targets, logits_gradient);
    };
    const float expected_uneven_loss =
        (2.0f * mean_loss(first_two_tokens) + mean_loss(last_token_row)) / 3.0f;
    const float actual_uneven_loss =
        cuda_trainable.train_step_microbatched(uneven_tokens, uneven_tokens, 2);
    assert(std::abs(actual_uneven_loss - expected_uneven_loss) < 1e-5f);

    cuda_trainable.sync_to_host(trainable);
    const auto synced_cpu_logits = trainable.forward_batched(train_tokens);
    const auto synced_gpu_logits = cuda_trainable.forward(train_tokens);
    assert(synced_cpu_logits.numel() == synced_gpu_logits.numel());
    float sync_error = 0.0f;
    for (std::size_t index = 0; index < synced_cpu_logits.numel(); ++index)
        sync_error = std::max(sync_error,
            std::abs(synced_cpu_logits.data()[index] - synced_gpu_logits.data()[index]));
    std::cout << "cuda-expert-test: hierarchical_sync_max_abs_error=" << sync_error << "\n";
    assert(sync_error < 1e-4f);
    return 0;
}
