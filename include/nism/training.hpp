#pragma once

#include "nism/tensor.hpp"
#include <cstddef>
#include <vector>

namespace nism {

class Linear {
public:
    Linear(std::size_t input_features, std::size_t output_features);

    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] std::vector<Tensor> parameters() const;

    Tensor& weight() noexcept { return weight_; }
    Tensor& bias() noexcept { return bias_; }

private:
    Tensor weight_;
    Tensor bias_;
};

class SGD {
public:
    SGD(std::vector<Tensor> parameters, float learning_rate);
    void step();
    void zero_grad();

private:
    std::vector<Tensor> parameters_;
    float learning_rate_;
};

} // namespace nism
