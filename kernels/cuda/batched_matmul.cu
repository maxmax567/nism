#include "nism/cuda_backend.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace nism::cuda_backend {
namespace {
constexpr int kTile = 16;

__global__ void batched_matmul_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                      float* __restrict__ c, int batch, int rows, int inner,
                                      int cols, int rhs_batch_stride) {
    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    const int batch_index = blockIdx.z;
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];
    float sum = 0.0f;
    for (int tile = 0; tile < (inner + kTile - 1) / kTile; ++tile) {
        const int a_col = tile * kTile + threadIdx.x;
        const int b_row = tile * kTile + threadIdx.y;
        const int rhs_batch_offset = batch_index * rhs_batch_stride;
        tile_a[threadIdx.y][threadIdx.x] = (row < rows && a_col < inner)
            ? a[(batch_index * rows + row) * inner + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < inner && col < cols)
            ? b[rhs_batch_offset + b_row * cols + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < kTile; ++k) sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        __syncthreads();
    }
    if (row < rows && col < cols) c[(batch_index * rows + row) * cols + col] = sum;
}

__global__ void grad_a_kernel(const float* a, const float* b, const float* grad_c,
                              float* grad_a, int batch, int rows, int inner, int cols) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * rows * inner;
    if (index >= total) return;
    const int k = index % inner;
    const int row = (index / inner) % rows;
    const int batch_index = index / (rows * inner);
    float value = 0.0f;
    for (int col = 0; col < cols; ++col)
        value += grad_c[(batch_index * rows + row) * cols + col] * b[k * cols + col];
    grad_a[index] = value;
}

__global__ void grad_b_kernel(const float* a, const float* grad_c, float* grad_b,
                              int batch, int rows, int inner, int cols) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = inner * cols;
    if (index >= total) return;
    const int k = index / cols;
    const int col = index % cols;
    float value = 0.0f;
    for (int batch_index = 0; batch_index < batch; ++batch_index)
        for (int row = 0; row < rows; ++row)
            value += a[(batch_index * rows + row) * inner + k]
                   * grad_c[(batch_index * rows + row) * cols + col];
    grad_b[index] = value;
}

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void check_cublas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("nism cuda: cuBLAS operation failed with status " +
                                 std::to_string(static_cast<int>(status)));
}

class ThreadCublasHandle {
public:
    ThreadCublasHandle() { check_cublas(cublasCreate(&handle_)); }
    ~ThreadCublasHandle() {
        if (handle_) cublasDestroy(handle_);
    }
    ThreadCublasHandle(const ThreadCublasHandle&) = delete;
    ThreadCublasHandle& operator=(const ThreadCublasHandle&) = delete;

    cublasHandle_t on_stream(cudaStream_t stream) {
        check_cublas(cublasSetStream(handle_, stream));
        return handle_;
    }

private:
    cublasHandle_t handle_ = nullptr;
};

cublasHandle_t handle_for_stream(void* stream) {
    thread_local ThreadCublasHandle handle;
    return handle.on_stream(static_cast<cudaStream_t>(stream));
}

void validate_matmul_arguments(const float* a, const float* b, const float* c,
                               int batch, int rows, int inner, int cols) {
    if (!a || !b || !c || batch <= 0 || rows <= 0 || inner <= 0 || cols <= 0)
        throw std::invalid_argument("nism cuda: invalid batched_matmul arguments");
}
} // namespace

void batched_matmul(const float* a, const float* b, float* c,
                    int batch, int rows, int inner, int cols, void* stream) {
    validate_matmul_arguments(a, b, c, batch, rows, inner, cols);
    const auto handle = handle_for_stream(stream);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    check_cublas(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, inner, &alpha,
        b, cols, 0, a, inner, static_cast<long long>(rows) * inner,
        &beta, c, cols, static_cast<long long>(rows) * cols, batch));
}

void batched_matmul_reference(const float* a, const float* b, float* c,
                              int batch, int rows, int inner, int cols, void* stream) {
    validate_matmul_arguments(a, b, c, batch, rows, inner, cols);
    const dim3 block(kTile, kTile, 1);
    const dim3 grid((cols + kTile - 1) / kTile, (rows + kTile - 1) / kTile, batch);
    batched_matmul_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        a, b, c, batch, rows, inner, cols, 0);
    check_cuda(cudaGetLastError());
}

void batched_matmul_batched(const float* a, const float* b, float* c,
                            int batch, int rows, int inner, int cols, void* stream) {
    validate_matmul_arguments(a, b, c, batch, rows, inner, cols);
    const auto handle = handle_for_stream(stream);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    check_cublas(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, inner, &alpha,
        b, cols, static_cast<long long>(inner) * cols,
        a, inner, static_cast<long long>(rows) * inner,
        &beta, c, cols, static_cast<long long>(rows) * cols, batch));
}

void batched_matmul_batched_reference(const float* a, const float* b, float* c,
                                      int batch, int rows, int inner, int cols, void* stream) {
    validate_matmul_arguments(a, b, c, batch, rows, inner, cols);
    const dim3 block(kTile, kTile, 1);
    const dim3 grid((cols + kTile - 1) / kTile, (rows + kTile - 1) / kTile, batch);
    batched_matmul_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        a, b, c, batch, rows, inner, cols, inner * cols);
    check_cuda(cudaGetLastError());
}

void batched_attention_scores(const float* query, const float* key, float* scores,
                              int batch, int sequence, int dimension, void* stream) {
    validate_matmul_arguments(key, query, scores, batch, sequence, dimension, sequence);
    const auto handle = handle_for_stream(stream);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    check_cublas(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, sequence, sequence, dimension, &alpha,
        key, dimension, static_cast<long long>(sequence) * dimension,
        query, dimension, static_cast<long long>(sequence) * dimension,
        &beta, scores, sequence, static_cast<long long>(sequence) * sequence, batch));
}

void batched_matmul_backward(const float* a, const float* b, const float* grad_c,
                             float* grad_a, float* grad_b, int batch, int rows,
                             int inner, int cols, void* stream) {
    if (!a || !b || !grad_c || !grad_a || !grad_b ||
        batch <= 0 || rows <= 0 || inner <= 0 || cols <= 0)
        throw std::invalid_argument("nism cuda: invalid batched_matmul_backward arguments");
    const auto handle = handle_for_stream(stream);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    check_cublas(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, inner, rows, cols, &alpha,
        b, cols, 0, grad_c, cols, static_cast<long long>(rows) * cols,
        &beta, grad_a, inner, static_cast<long long>(rows) * inner, batch));
    check_cublas(cublasSgemm(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, cols, inner, batch * rows, &alpha,
        grad_c, cols, a, inner, &beta, grad_b, cols));
}

void batched_matmul_backward_reference(const float* a, const float* b, const float* grad_c,
                                       float* grad_a, float* grad_b, int batch, int rows,
                                       int inner, int cols, void* stream) {
    if (!a || !b || !grad_c || !grad_a || !grad_b ||
        batch <= 0 || rows <= 0 || inner <= 0 || cols <= 0)
        throw std::invalid_argument("nism cuda: invalid batched_matmul_backward arguments");
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    grad_a_kernel<<<(batch * rows * inner + 255) / 256, 256, 0, cuda_stream>>>(
        a, b, grad_c, grad_a, batch, rows, inner, cols);
    grad_b_kernel<<<(inner * cols + 255) / 256, 256, 0, cuda_stream>>>(
        a, grad_c, grad_b, batch, rows, inner, cols);
    check_cuda(cudaGetLastError());
}
} // namespace nism::cuda_backend
