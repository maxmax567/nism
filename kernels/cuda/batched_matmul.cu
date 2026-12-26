#include "nism/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace nism::cuda_backend {
namespace {
constexpr int kTile = 16;

__global__ void batched_matmul_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int batch,
    int rows,
    int inner,
    int cols) {
    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    const int batch_index = blockIdx.z;

    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];
    float sum = 0.0f;
    const int a_batch_offset = batch_index * rows * inner;
    const int b_batch_offset = 0;

    for (int tile = 0; tile < (inner + kTile - 1) / kTile; ++tile) {
        const int a_col = tile * kTile + threadIdx.x;
        const int b_row = tile * kTile + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < rows && a_col < inner) ? a[a_batch_offset + row * inner + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < inner && col < cols) ? b[b_batch_offset + b_row * cols + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < kTile; ++k) sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        __syncthreads();
    }

    if (row < rows && col < cols) c[(batch_index * rows + row) * cols + col] = sum;
}
} // namespace

void batched_matmul(const float* a, const float* b, float* c, int batch, int rows, int inner, int cols, void* stream) {
    if (!a || !b || !c || batch <= 0 || rows <= 0 || inner <= 0 || cols <= 0) {
        throw std::invalid_argument("nism cuda: invalid batched_matmul arguments");
    }
    const dim3 block(kTile, kTile, 1);
    const dim3 grid((cols + kTile - 1) / kTile, (rows + kTile - 1) / kTile, batch);
    batched_matmul_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(a, b, c, batch, rows, inner, cols);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace nism::cuda_backend
