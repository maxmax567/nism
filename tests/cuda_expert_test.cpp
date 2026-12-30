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
    return 0;
}
