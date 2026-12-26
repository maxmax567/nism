#include "nism/cuda_tensor.hpp"
#include "nism/cuda_backend.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace nism::cuda_runtime {
namespace {
std::size_t checked_numel(const std::vector<std::size_t>& shape) {
    if (shape.empty()) throw std::invalid_argument("nism cuda: tensor shape cannot be empty");
    std::size_t result = 1;
    for (const auto dimension : shape) {
        if (dimension == 0 || result > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::invalid_argument("nism cuda: invalid tensor shape");
        }
        result *= dimension;
    }
    return result;
}
}

CudaTensor::CudaTensor(std::vector<std::size_t> shape) { resize(std::move(shape)); }

CudaTensor::CudaTensor(std::vector<std::size_t> shape, const std::vector<float>& host_data, const Stream* stream)
    : CudaTensor(std::move(shape)) {
    upload(host_data, stream);
}

void CudaTensor::resize(std::vector<std::size_t> shape) {
    const auto elements = checked_numel(shape);
    shape_ = std::move(shape);
    numel_ = elements;
    buffer_.resize(numel_ * sizeof(float));
}

void CudaTensor::upload(const std::vector<float>& host_data, const Stream* stream) {
    if (host_data.size() != numel_) throw std::invalid_argument("nism cuda: host tensor size mismatch");
    buffer_.upload(host_data.data(), host_data.size() * sizeof(float), stream);
    if (stream) stream->synchronize();
}

std::vector<float> CudaTensor::download(const Stream* stream) const {
    std::vector<float> result(numel_);
    buffer_.download(result.data(), result.size() * sizeof(float), stream);
    if (stream) stream->synchronize();
    return result;
}

Tensor CudaTensor::to_cpu(const Stream* stream) const {
    return Tensor(shape_, download(stream));
}

CudaTensor batched_matmul(const CudaTensor& input, const CudaTensor& weights,
                          std::size_t batch, std::size_t rows, std::size_t inner,
                          std::size_t cols, const Stream* stream) {
    if (input.shape() != std::vector<std::size_t>{batch, rows, inner} ||
        weights.shape() != std::vector<std::size_t>{inner, cols}) {
        throw std::invalid_argument("nism cuda: batched_matmul shape mismatch");
    }
    CudaTensor output({batch, rows, cols});
    cuda_backend::batched_matmul(static_cast<const float*>(input.data()),
                                 static_cast<const float*>(weights.data()),
                                 static_cast<float*>(output.data()),
                                 static_cast<int>(batch), static_cast<int>(rows),
                                 static_cast<int>(inner), static_cast<int>(cols),
                                 stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
    return output;
}

CudaTensor batched_rms_norm(const CudaTensor& input, float epsilon, const Stream* stream) {
    if (input.shape().size() != 3) throw std::invalid_argument("nism cuda: RMSNorm expects [B,T,D]");
    const auto& shape = input.shape();
    CudaTensor output(shape);
    cuda_backend::batched_rms_norm(static_cast<const float*>(input.data()),
                                   static_cast<float*>(output.data()),
                                   static_cast<int>(shape[0]), static_cast<int>(shape[1]),
                                   static_cast<int>(shape[2]), epsilon,
                                   stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
    return output;
}

} // namespace nism::cuda_runtime
