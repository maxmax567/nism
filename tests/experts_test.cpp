#include "nism/experts.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>

int main() {
    std::vector<std::shared_ptr<nism::Module>> experts;
    experts.push_back(std::make_shared<nism::Linear>(4, 4));
    experts.push_back(std::make_shared<nism::Linear>(4, 4));
    experts.push_back(std::make_shared<nism::Linear>(4, 4));
    nism::ExpertCellBank bank(4, std::move(experts));
    bank.set_routing_mode(nism::RoutingMode::Soft);
    const auto initial_parameters = bank.named_parameters();
    const nism::Tensor* first_expert_weight = nullptr;
    const nism::Tensor* second_expert_weight = nullptr;
    for (const auto& parameter : initial_parameters) {
        if (parameter.name == "experts.0.weight") first_expert_weight = &parameter.tensor;
        if (parameter.name == "experts.1.weight") second_expert_weight = &parameter.tensor;
    }
    assert(first_expert_weight != nullptr && second_expert_weight != nullptr);
    bool experts_are_distinct = false;
    for (std::size_t index = 0; index < first_expert_weight->numel(); ++index)
        experts_are_distinct = experts_are_distinct ||
            first_expert_weight->data()[index] != second_expert_weight->data()[index];
    assert(experts_are_distinct);

    nism::Tensor input({6, 4}, {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
        1.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 1.0f,
    }, true);
    auto output = bank.forward(input);
    assert(output.shape() == input.shape());
    const auto counts = bank.token_counts();
    std::size_t routed = 0;
    for (const auto count : counts) routed += count;
    assert(routed == 6);
    assert(std::isfinite(bank.load_balance_loss().item()));
    auto loss = nism::mean_squared_error(output, nism::Tensor::zeros({6, 4}));
    loss.backward();
    assert(std::isfinite(loss.item()));
    float router_gradient = 0.0f;
    for (const auto& parameter : bank.named_parameters()) {
        if (parameter.name.rfind("router.", 0) == 0) for (const auto value : parameter.tensor.grad()) router_gradient += std::abs(value);
    }
    assert(router_gradient > 0.0f);
    for (auto& parameter : bank.named_parameters()) parameter.tensor.zero_grad();
    bank.set_routing_mode(nism::RoutingMode::Top1);
    input.zero_grad();
    output = bank.forward(input);
    assert(output.shape() == input.shape());
    bank.set_placement_mode(nism::PlacementMode::Manual);
    bank.set_expert_device(0, nism::ExpertDevice::CPU);
    bank.set_cpu_batch_threshold(2);
    output = bank.forward(input);
    assert(output.shape() == input.shape());
    assert(bank.placement_policy().usage()[0].cpu_dispatches > 0);
    auto top1_loss = nism::mean_squared_error(output, nism::Tensor::zeros({6, 4}));
    top1_loss.backward();
    float top1_output_router_gradient = 0.0f;
    for (const auto& parameter : bank.named_parameters()) if (parameter.name.rfind("router.", 0) == 0)
        for (const auto value : parameter.tensor.grad()) top1_output_router_gradient += std::abs(value);
    assert(top1_output_router_gradient == 0.0f);
    float input_gradient = 0.0f;
    for (const auto value : input.grad()) input_gradient += std::abs(value);
    assert(input_gradient > 0.0f);

    auto parameters = bank.named_parameters();
    for (auto& parameter : parameters) {
        if (parameter.name == "router.projection.weight")
            std::fill(parameter.tensor.data().begin(), parameter.tensor.data().end(), 0.0f);
        if (parameter.name == "router.projection.bias") {
            parameter.tensor.data()[0] = 3.0f;
            parameter.tensor.data()[1] = 0.0f;
            parameter.tensor.data()[2] = -1.0f;
        }
    }
    bank.set_capacity_factor(1.25f);
    const auto fallback_output = bank.forward(input);
    assert(fallback_output.shape() == input.shape());
    assert(bank.last_capacity() == 3);
    assert(bank.last_fallback_tokens() == 3);
    const auto fallback_counts = bank.token_counts();
    assert(fallback_counts[0] == 3 && fallback_counts[1] == 3 && fallback_counts[2] == 0);
    nism::sum_all(bank.load_balance_loss()).backward();
    float top1_aux_router_gradient = 0.0f;
    for (const auto& parameter : bank.named_parameters()) if (parameter.name.rfind("router.", 0) == 0)
        for (const auto value : parameter.tensor.grad()) top1_aux_router_gradient += std::abs(value);
    assert(top1_aux_router_gradient > 0.0f);
    return 0;
}
