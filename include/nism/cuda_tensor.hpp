#pragma once

#include "nism/cuda_runtime.hpp"
#include "nism/tensor.hpp"

#include <cstddef>
#include <vector>

namespace nism::cuda_runtime {

class CudaTensor {
public:
    CudaTensor() = default;
    explicit CudaTensor(std::vector<std::size_t> shape);
    CudaTensor(std::vector<std::size_t> shape, const std::vector<float>& host_data, const Stream* stream = nullptr);

    CudaTensor(const CudaTensor&) = delete;
    CudaTensor& operator=(const CudaTensor&) = delete;
    CudaTensor(CudaTensor&&) noexcept = default;
    CudaTensor& operator=(CudaTensor&&) noexcept = default;
    ~CudaTensor() = default;

    void resize(std::vector<std::size_t> shape);
    void upload(const std::vector<float>& host_data, const Stream* stream = nullptr);
    [[nodiscard]] std::vector<float> download(const Stream* stream = nullptr) const;
    [[nodiscard]] Tensor to_cpu(const Stream* stream = nullptr) const;

    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t numel() const noexcept { return numel_; }
    [[nodiscard]] void* data() noexcept { return buffer_.data(); }
    [[nodiscard]] const void* data() const noexcept { return buffer_.data(); }
    [[nodiscard]] const DeviceBuffer& buffer() const noexcept { return buffer_; }

private:
    std::vector<std::size_t> shape_;
    std::size_t numel_ = 0;
    DeviceBuffer buffer_;
};

CudaTensor batched_matmul(const CudaTensor& input, const CudaTensor& weights,
                          std::size_t batch, std::size_t rows, std::size_t inner,
                          std::size_t cols, const Stream* stream = nullptr);

CudaTensor batched_rms_norm(const CudaTensor& input, float epsilon = 1e-5f,
                            const Stream* stream = nullptr);

} // namespace nism::cuda_runtime
