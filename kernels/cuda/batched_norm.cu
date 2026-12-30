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

__global__ void rms_backward_kernel(const float* input, const float* grad_output,
                                    float* grad_input, int batch, int rows,
                                    int cols, float epsilon) {
    const int row_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_index >= batch * rows) return;
    const int base = row_index * cols;
    float square = 0.0f;
    float dot = 0.0f;
    for (int j = 0; j < cols; ++j) {
        square += input[base + j] * input[base + j];
        dot += grad_output[base + j] * input[base + j];
    }
    const float inverse = rsqrtf(square / static_cast<float>(cols) + epsilon);
    const float correction = dot * inverse * inverse * inverse / static_cast<float>(cols);
    for (int j = 0; j < cols; ++j)
        grad_input[base + j] = inverse * grad_output[base + j] - input[base + j] * correction;
}

__global__ void embedding_backward_kernel(const float* token_ids, const float* grad_output,
                                          float* grad_weights, int batch, int sequence,
                                          int vocabulary, int dimension) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * sequence * dimension;
    if (index >= total) return;
    const int dimension_index = index % dimension;
    const int token_position = index / dimension;
    const int token = static_cast<int>(token_ids[token_position]);
    if (token >= 0 && token < vocabulary)
        atomicAdd(&grad_weights[token * dimension + dimension_index], grad_output[index]);
}

__global__ void bias_backward_kernel(const float* grad_output, float* grad_bias,
                                     int rows, int dimension) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= dimension) return;
    float total = 0.0f;
    for (int row = 0; row < rows; ++row) total += grad_output[row * dimension + column];
    grad_bias[column] = total;
}

void check(cudaError_t error) { if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error)); }
} // namespace

void batched_softmax_rows(const float* input, float* output, int batch, int rows, int cols, void* stream) {
    if (!input || !output || batch <= 0 || rows <= 0 || cols <= 0) throw std::invalid_argument("nism cuda: invalid batched_softmax_rows arguments");
    softmax_kernel<<<(batch * rows + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(input, output, batch, rows, cols); check(cudaGetLastError());
}

void batched_rms_norm(const float* input, float* output, int batch, int rows, int cols, float epsilon, void* stream) {
    if (!input || !output || batch <= 0 || rows <= 0 || cols <= 0 || epsilon <= 0.0f) throw std::invalid_argument("nism cuda: invalid batched_rms_norm arguments");
    rms_kernel<<<(batch * rows + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(input, output, batch, rows, cols, epsilon); check(cudaGetLastError());
}

void batched_rms_norm_backward(const float* input, const float* grad_output, float* grad_input,
                               int batch, int rows, int cols, float epsilon, void* stream) {
    if (!input || !grad_output || !grad_input || batch <= 0 || rows <= 0 || cols <= 0 || epsilon <= 0.0f)
        throw std::invalid_argument("nism cuda: invalid batched_rms_norm_backward arguments");
    rms_backward_kernel<<<(batch * rows + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        input, grad_output, grad_input, batch, rows, cols, epsilon);
    check(cudaGetLastError());
}

void embedding_backward(const float* token_ids, const float* grad_output, float* grad_weights,
                        int batch, int sequence, int vocabulary, int dimension, void* stream) {
    if (!token_ids || !grad_output || !grad_weights || batch <= 0 || sequence <= 0 || vocabulary <= 0 || dimension <= 0)
        throw std::invalid_argument("nism cuda: invalid embedding_backward arguments");
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    check(cudaMemsetAsync(grad_weights, 0, static_cast<std::size_t>(vocabulary) * dimension * sizeof(float), cuda_stream));
    embedding_backward_kernel<<<(batch * sequence * dimension + 255) / 256, 256, 0, cuda_stream>>>(
        token_ids, grad_output, grad_weights, batch, sequence, vocabulary, dimension);
    check(cudaGetLastError());
}

void batched_bias_backward(const float* grad_output, float* grad_bias,
                           int batch, int rows, int dimension, void* stream) {
    if (!grad_output || !grad_bias || batch <= 0 || rows <= 0 || dimension <= 0)
        throw std::invalid_argument("nism cuda: invalid batched_bias_backward arguments");
    bias_backward_kernel<<<(dimension + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        grad_output, grad_bias, batch * rows, dimension);
    check(cudaGetLastError());
}
} // namespace nism::cuda_backend
