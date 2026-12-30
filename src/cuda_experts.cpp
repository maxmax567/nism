#include "nism/cuda_experts.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace nism::cuda_runtime {
namespace {
const Tensor& parameter(const std::vector<NamedParameter>& parameters, const std::string& name) {
    for (const auto& item : parameters) {
        if (item.name == name) return item.tensor;
    }
    throw std::invalid_argument("nism cuda: missing expert parameter " + name);
}

CudaTensor zeros_like(const std::vector<std::size_t>& shape, const Stream* stream) {
    return CudaTensor(shape, std::vector<float>(
        [&]() { std::size_t count = 1; for (const auto dimension : shape) count *= dimension; return count; }(), 0.0f), stream);
}

void initialize_linear_gradients(const CudaLinear& linear, CudaLinearGradients& gradients,
                                 const Stream* stream) {
    gradients.weight = zeros_like(linear.weight().shape(), stream);
    gradients.bias = zeros_like(linear.bias().shape(), stream);
}

std::vector<std::size_t> top1_routes(const CudaTensor& probabilities,
                                     std::size_t expert_count,
                                     const Stream* stream) {
    const auto shape = probabilities.shape();
    const auto host = probabilities.download(stream);
    const std::size_t tokens = shape[0] * shape[1];
    std::vector<std::size_t> routes(tokens, 0);
    for (std::size_t token = 0; token < tokens; ++token) {
        const auto begin = host.begin() + static_cast<std::ptrdiff_t>(token * expert_count);
        const auto end = begin + static_cast<std::ptrdiff_t>(expert_count);
        routes[token] = static_cast<std::size_t>(std::distance(begin, std::max_element(begin, end)));
    }
    return routes;
}

CudaTensor route_tensor(const std::vector<std::size_t>& routes,
                        const std::vector<std::size_t>& shape,
                        const Stream* stream) {
    std::vector<float> values(routes.begin(), routes.end());
    return CudaTensor({shape[0], shape[1]}, values, stream);
}
}

CudaSwiGLUExpert::CudaSwiGLUExpert(const Tensor& gate_weight, const Tensor& gate_bias,
                                   const Tensor& value_weight, const Tensor& value_bias,
                                   const Tensor& output_weight, const Tensor& output_bias,
                                   const Stream* stream)
    : gate_(gate_weight, gate_bias, stream),
      value_(value_weight, value_bias, stream),
      output_(output_weight, output_bias, stream) {}

CudaTensor CudaSwiGLUExpert::forward(const CudaTensor& input, const Stream* stream) const {
    auto gate = gate_.forward(input, stream);
    auto value = value_.forward(input, stream);
    auto activated = swiglu(gate, value, stream);
    return output_.forward(activated, stream);
}

void CudaSwiGLUExpert::backward(const CudaTensor& input, const CudaTensor& grad_output,
                                CudaTensor& grad_input, CudaSwiGLUExpertGradients& gradients,
                                const Stream* stream) const {
    initialize_linear_gradients(gate_, gradients.gate, stream);
    initialize_linear_gradients(value_, gradients.value, stream);
    initialize_linear_gradients(output_, gradients.output, stream);
    auto gate = gate_.forward(input, stream);
    auto value = value_.forward(input, stream);
    auto activated = swiglu(gate, value, stream);
    auto grad_activated = zeros_like(activated.shape(), stream);
    output_.backward(activated, grad_output, grad_activated,
                     gradients.output.weight, gradients.output.bias, stream);

    auto grad_gate = zeros_like(gate.shape(), stream);
    auto grad_value = zeros_like(value.shape(), stream);
    swiglu_backward(gate, value, grad_activated, grad_gate, grad_value, stream);

    auto grad_gate_input = zeros_like(input.shape(), stream);
    auto grad_value_input = zeros_like(input.shape(), stream);
    gate_.backward(input, grad_gate, grad_gate_input,
                   gradients.gate.weight, gradients.gate.bias, stream);
    value_.backward(input, grad_value, grad_value_input,
                    gradients.value.weight, gradients.value.bias, stream);
    grad_input = add(grad_gate_input, grad_value_input, stream);
}

CudaExpertCellBank::CudaExpertCellBank(const ExpertCellBank& bank, const Stream* stream)
    : CudaExpertCellBank(bank.named_parameters(), "", bank.size(), stream) {
    if (bank.routing_mode() != RoutingMode::Top1)
        throw std::invalid_argument("nism cuda: CudaExpertCellBank initially supports Top1 routing only");
}

CudaExpertCellBank::CudaExpertCellBank(const std::vector<NamedParameter>& parameters,
                                       const std::string& prefix,
                                       std::size_t expert_count,
                                       const Stream* stream) {
    router_ = std::make_unique<CudaLinear>(
        parameter(parameters, prefix + "router.projection.weight"),
        parameter(parameters, prefix + "router.projection.bias"), stream);
    experts_.reserve(expert_count);
    for (std::size_t index = 0; index < expert_count; ++index) {
        const auto expert_prefix = prefix + "experts." + std::to_string(index) + ".";
        experts_.push_back(std::make_unique<CudaSwiGLUExpert>(
            parameter(parameters, expert_prefix + "gate.weight"),
            parameter(parameters, expert_prefix + "gate.bias"),
            parameter(parameters, expert_prefix + "value.weight"),
            parameter(parameters, expert_prefix + "value.bias"),
            parameter(parameters, expert_prefix + "output.weight"),
            parameter(parameters, expert_prefix + "output.bias"), stream));
    }
}

CudaTensor CudaExpertCellBank::forward(const CudaTensor& input, const Stream* stream) {
    if (input.shape().size() != 3) throw std::invalid_argument("nism cuda: expert bank expects [B,T,D]");
    const auto& shape = input.shape();
    const auto probabilities = batched_softmax_rows(router_->forward(input, stream), stream);
    last_routes_ = top1_routes(probabilities, experts_.size(), stream);
    const auto routes = route_tensor(last_routes_, shape, stream);
    CudaTensor mixed = zeros_like(shape, stream);
    for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
        auto expert_output = experts_[expert]->forward(input, stream);
        mixed = add(mixed, select_expert_rows(expert_output, routes, expert, stream), stream);
    }
    return mixed;
}

void CudaExpertCellBank::backward(const CudaTensor& input, const CudaTensor& grad_output,
                                  CudaTensor& grad_input, CudaExpertCellBankGradients& gradients,
                                  const Stream* stream) const {
    if (input.shape().size() != 3 || grad_output.shape() != input.shape())
        throw std::invalid_argument("nism cuda: expert bank backward shape mismatch");
    const auto tokens = input.shape()[0] * input.shape()[1];
    if (last_routes_.size() != tokens)
        throw std::logic_error("nism cuda: expert bank backward requires a preceding forward");

    initialize_linear_gradients(*router_, gradients.router, stream);
    gradients.experts.clear();
    gradients.experts.resize(experts_.size());
    grad_input = zeros_like(input.shape(), stream);
    const auto routes = route_tensor(last_routes_, input.shape(), stream);
    for (std::size_t expert = 0; expert < experts_.size(); ++expert) {
        auto selected_grad = select_expert_rows(grad_output, routes, expert, stream);
        CudaTensor expert_grad_input;
        experts_[expert]->backward(input, selected_grad, expert_grad_input,
                                   gradients.experts[expert], stream);
        grad_input = add(grad_input, expert_grad_input, stream);
    }
    // Top1 argmax is discrete. Its router derivative is intentionally zero until
    // the differentiable Soft routing path is added.
}

CudaNestedExpertBank::CudaNestedExpertBank(const ExpertCellBank& main_bank,
                                           const Stream* stream)
    : language_bank_(main_bank.named_parameters(), "experts.0.", 2, stream) {
    if (main_bank.routing_mode() != RoutingMode::Top1 || main_bank.size() != 2)
        throw std::invalid_argument("nism cuda: nested bank expects a two-expert Top1 main bank");
    const auto parameters = main_bank.named_parameters();
    router_ = std::make_unique<CudaLinear>(
        parameter(parameters, "router.projection.weight"),
        parameter(parameters, "router.projection.bias"), stream);
    math_expert_ = std::make_unique<CudaSwiGLUExpert>(
        parameter(parameters, "experts.1.gate.weight"),
        parameter(parameters, "experts.1.gate.bias"),
        parameter(parameters, "experts.1.value.weight"),
        parameter(parameters, "experts.1.value.bias"),
        parameter(parameters, "experts.1.output.weight"),
        parameter(parameters, "experts.1.output.bias"), stream);
}

CudaTensor CudaNestedExpertBank::forward(const CudaTensor& input, const Stream* stream) {
    if (input.shape().size() != 3) throw std::invalid_argument("nism cuda: nested bank expects [B,T,D]");
    const auto& shape = input.shape();
    const auto probabilities = batched_softmax_rows(router_->forward(input, stream), stream);
    last_routes_ = top1_routes(probabilities, 2, stream);
    const auto routes = route_tensor(last_routes_, shape, stream);
    auto language_output = language_bank_.forward(input, stream);
    auto math_output = math_expert_->forward(input, stream);
    auto mixed = select_expert_rows(language_output, routes, 0, stream);
    mixed = add(mixed, select_expert_rows(math_output, routes, 1, stream), stream);
    return mixed;
}

} // namespace nism::cuda_runtime
