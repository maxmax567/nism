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

CudaExpertCellBank::CudaExpertCellBank(const ExpertCellBank& bank, const Stream* stream) {
    if (bank.routing_mode() != RoutingMode::Top1)
        throw std::invalid_argument("nism cuda: CudaExpertCellBank initially supports Top1 routing only");
    const auto parameters = bank.named_parameters();
    router_ = std::make_unique<CudaLinear>(
        parameter(parameters, "router.projection.weight"),
        parameter(parameters, "router.projection.bias"), stream);
    experts_.reserve(bank.size());
    for (std::size_t index = 0; index < bank.size(); ++index) {
        const auto prefix = "experts." + std::to_string(index) + ".";
        experts_.push_back(std::make_unique<CudaSwiGLUExpert>(
            parameter(parameters, prefix + "gate.weight"),
            parameter(parameters, prefix + "gate.bias"),
            parameter(parameters, prefix + "value.weight"),
            parameter(parameters, prefix + "value.bias"),
            parameter(parameters, prefix + "output.weight"),
            parameter(parameters, prefix + "output.bias"), stream));
    }
}

CudaTensor CudaExpertCellBank::forward(const CudaTensor& input, const Stream* stream) {
    if (input.shape().size() != 3) throw std::invalid_argument("nism cuda: expert bank expects [B,T,D]");
    const auto& shape = input.shape();
    auto logits = router_->forward(input, stream);
    auto probabilities = batched_softmax_rows(logits, stream);
    const auto host_probabilities = probabilities.download(stream);
    const std::size_t tokens = shape[0] * shape[1];
    const std::size_t experts = experts_.size();
    last_routes_.assign(tokens, 0);
    for (std::size_t token = 0; token < tokens; ++token) {
        const auto begin = host_probabilities.begin() + static_cast<std::ptrdiff_t>(token * experts);
        const auto end = begin + static_cast<std::ptrdiff_t>(experts);
        last_routes_[token] = static_cast<std::size_t>(std::distance(begin, std::max_element(begin, end)));
    }
    std::vector<float> route_values(last_routes_.begin(), last_routes_.end());
    CudaTensor routes({shape[0], shape[1]}, route_values, stream);
    CudaTensor mixed({shape}, std::vector<float>(input.numel(), 0.0f), stream);
    for (std::size_t expert = 0; expert < experts; ++expert) {
        auto expert_output = experts_[expert]->forward(input, stream);
        auto selected = select_expert_rows(expert_output, routes, expert, stream);
        mixed = add(mixed, selected, stream);
    }
    return mixed;
}

} // namespace nism::cuda_runtime
