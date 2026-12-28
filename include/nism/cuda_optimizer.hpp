#pragma once

#include "nism/cuda_tensor.hpp"

#include <cstddef>
#include <vector>

namespace nism::cuda_runtime {

class CudaAdamW {
public:
    CudaAdamW(std::vector<CudaTensor*> parameters,
              float learning_rate = 1e-3f,
              float beta1 = 0.9f,
              float beta2 = 0.999f,
              float epsilon = 1e-8f,
              float weight_decay = 1e-2f);

    CudaAdamW(const CudaAdamW&) = delete;
    CudaAdamW& operator=(const CudaAdamW&) = delete;

    void step(const std::vector<const CudaTensor*>& gradients, const Stream* stream = nullptr);
    void zero_grad(std::vector<CudaTensor*>& gradients, const Stream* stream = nullptr) const;
    [[nodiscard]] std::size_t step_count() const noexcept { return step_count_; }

private:
    struct State {
        DeviceBuffer first_moment;
        DeviceBuffer second_moment;
        std::size_t elements = 0;
    };

    std::vector<CudaTensor*> parameters_;
    std::vector<State> states_;
    float learning_rate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weight_decay_;
    std::size_t step_count_ = 0;
};

} // namespace nism::cuda_runtime
