#include "nism/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace nism::cuda_backend {
namespace {
__global__ void batched_matmul_kernel(const float* a, const float* b, float* c, int batch, int rows, int inner, int cols) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * rows * cols;
    if (index >= total) return;
    const int col = index % cols;
    const int row = (index / cols) % rows;
    const int batch_index = index / (rows * cols);
    float sum = 0.0f;
    for (int k = 0; k < inner; ++k) sum += a[(batch_index * rows + row) * inner + k] * b[k * cols + col];
    c[index] = sum;
}
}

void batched_matmul(const float* a, const float* b, float* c, int batch, int rows, int inner, int cols) {
    if (!a || !b || !c || batch <= 0 || rows <= 0 || inner <= 0 || cols <= 0) throw std::invalid_argument("nism cuda: invalid batched_matmul arguments");
    const int total = batch * rows * cols;
    batched_matmul_kernel<<<(total + 255) / 256, 256>>>(a, b, c, batch, rows, inner, cols);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace nism::cuda_backend
