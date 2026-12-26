#include "nism/training.hpp"

#include <stdexcept>
#include <utility>

namespace nism {

Linear::Linear(std::size_t input_features, std::size_t output_features)
    : weight_(Tensor::randn({input_features, output_features}, 0.1f, true)),
      bias_(Tensor::zeros({output_features}, true)) {}

Tensor Linear::forward(const Tensor& input) const {
    return add_row_bias(matmul(input, weight_), bias_);
}

std::vector<Tensor> Linear::parameters() const { return {weight_, bias_}; }

SGD::SGD(std::vector<Tensor> parameters, float learning_rate)
    : parameters_(std::move(parameters)), learning_rate_(learning_rate) {
    if (learning_rate <= 0.0f) throw std::invalid_argument("SGD: learning rate must be positive");
}

void SGD::step() {
    for (auto& parameter : parameters_) {
        if (!parameter.requires_grad()) continue;
        auto& values = parameter.data();
        const auto& gradients = parameter.grad();
        for (std::size_t i = 0; i < values.size(); ++i) values[i] -= learning_rate_ * gradients[i];
    }
}

void SGD::zero_grad() {
    for (auto& parameter : parameters_) parameter.zero_grad();
}

} // namespace nism
