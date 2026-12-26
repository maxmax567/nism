#include "nism/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace nism::cuda_backend {
namespace {

__device__ __forceinline__ float decode_ternary(const std::uint8_t packed, const int index) {
    const auto code = (packed >> ((index & 3) * 2)) & 0x3;
    if (code == 1) return 1.0f;
    if (code == 2) return -1.0f;
    return 0.0f;
}

__global__ void ternary_matvec_kernel(
    const std::uint8_t* weights,
    const float* input,
    float* output,
    int rows,
    int cols,
    float scale) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const auto packed = weights[row * ((cols + 3) / 4) + col / 4];
        sum += decode_ternary(packed, col) * input[col];
    }
    output[row] = sum * scale;
}

} // namespace

void ternary_matvec(
    const std::uint8_t* weights,
    const float* input,
    float* output,
    int rows,
    int cols,
    float scale,
    void* stream) {
    if (!weights || !input || !output || rows <= 0 || cols <= 0) {
        throw std::invalid_argument("nism cuda: invalid ternary_matvec arguments");
    }
    const int threads = 128;
    const int blocks = (rows + threads - 1) / threads;
    ternary_matvec_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(weights, input, output, rows, cols, scale);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

} // namespace nism::cuda_backend
