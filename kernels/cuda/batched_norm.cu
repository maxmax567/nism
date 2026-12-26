#include "nism/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace nism::cuda_backend {
namespace {
__global__ void softmax_kernel(const float* input, float* output, int batch, int rows, int cols) {
    const int row_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_index >= batch * rows) return;
    const int base = row_index * cols;
    float maximum = input[base];
    for (int j = 1; j < cols; ++j) maximum = fmaxf(maximum, input[base + j]);
    float total = 0.0f;
    for (int j = 0; j < cols; ++j) { output[base + j] = expf(input[base + j] - maximum); total += output[base + j]; }
    for (int j = 0; j < cols; ++j) output[base + j] /= total;
}
__global__ void rms_kernel(const float* input, float* output, int batch, int rows, int cols, float epsilon) {
    const int row_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_index >= batch * rows) return;
    const int base = row_index * cols;
    float square = 0.0f;
    for (int j = 0; j < cols; ++j) square += input[base + j] * input[base + j];
    const float inverse = rsqrtf(square / static_cast<float>(cols) + epsilon);
    for (int j = 0; j < cols; ++j) output[base + j] = input[base + j] * inverse;
}
void check(cudaError_t error) { if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error)); }
}
void batched_softmax_rows(const float* input, float* output, int batch, int rows, int cols, void* stream) {
    if (!input || !output || batch <= 0 || rows <= 0 || cols <= 0) throw std::invalid_argument("nism cuda: invalid batched_softmax_rows arguments");
    softmax_kernel<<<(batch * rows + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(input, output, batch, rows, cols); check(cudaGetLastError());
}
void batched_rms_norm(const float* input, float* output, int batch, int rows, int cols, float epsilon, void* stream) {
    if (!input || !output || batch <= 0 || rows <= 0 || cols <= 0 || epsilon <= 0.0f) throw std::invalid_argument("nism cuda: invalid batched_rms_norm arguments");
    rms_kernel<<<(batch * rows + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(input, output, batch, rows, cols, epsilon); check(cudaGetLastError());
}
} // namespace nism::cuda_backend
