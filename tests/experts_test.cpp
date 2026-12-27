#include "nism/experts.hpp"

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
    float input_gradient = 0.0f;
    for (const auto value : input.grad()) input_gradient += std::abs(value);
    assert(input_gradient > 0.0f);
    return 0;
}
