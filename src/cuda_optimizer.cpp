#include "nism/cuda_optimizer.hpp"
#include "nism/cuda_backend.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace nism::cuda_runtime {

CudaAdamW::CudaAdamW(std::vector<CudaTensor*> parameters, float learning_rate,
                     float beta1, float beta2, float epsilon, float weight_decay)
    : parameters_(std::move(parameters)), learning_rate_(learning_rate), beta1_(beta1),
      beta2_(beta2), epsilon_(epsilon), weight_decay_(weight_decay) {
    if (learning_rate <= 0.0f || beta1 < 0.0f || beta1 >= 1.0f || beta2 < 0.0f || beta2 >= 1.0f ||
        epsilon <= 0.0f || weight_decay < 0.0f) throw std::invalid_argument("CudaAdamW: invalid hyperparameter");
    for (const auto* parameter : parameters_) {
        if (!parameter || parameter->numel() == 0) throw std::invalid_argument("CudaAdamW: invalid parameter");
        State state;
        state.elements = parameter->numel();
        state.first_moment.resize(state.elements * sizeof(float));
        state.second_moment.resize(state.elements * sizeof(float));
        const std::vector<float> zeros(state.elements, 0.0f);
        state.first_moment.upload(zeros.data(), zeros.size() * sizeof(float));
        state.second_moment.upload(zeros.data(), zeros.size() * sizeof(float));
        states_.push_back(std::move(state));
    }
}

void CudaAdamW::step(const std::vector<const CudaTensor*>& gradients, const Stream* stream) {
    if (gradients.size() != parameters_.size()) throw std::invalid_argument("CudaAdamW: gradient count mismatch");
    ++step_count_;
    const float correction1 = 1.0f - std::pow(beta1_, static_cast<float>(step_count_));
    const float correction2 = 1.0f - std::pow(beta2_, static_cast<float>(step_count_));
    for (std::size_t index = 0; index < parameters_.size(); ++index) {
        if (!gradients[index] || gradients[index]->numel() != parameters_[index]->numel())
            throw std::invalid_argument("CudaAdamW: gradient shape mismatch");
        cuda_backend::adamw_update(
            static_cast<float*>(parameters_[index]->data()),
            static_cast<const float*>(gradients[index]->data()),
            static_cast<float*>(states_[index].first_moment.data()),
            static_cast<float*>(states_[index].second_moment.data()),
            static_cast<int>(states_[index].elements), learning_rate_, beta1_, beta2_, epsilon_,
            weight_decay_, correction1, correction2, stream ? stream->native_handle() : nullptr);
    }
    if (stream) stream->synchronize();
}

void CudaAdamW::zero_grad(std::vector<CudaTensor*>& gradients, const Stream* stream) const {
    for (auto* gradient : gradients) {
        if (!gradient) throw std::invalid_argument("CudaAdamW: null gradient");
        std::vector<float> zeros(gradient->numel(), 0.0f);
        gradient->upload(zeros, stream);
    }
}

} // namespace nism::cuda_runtime
