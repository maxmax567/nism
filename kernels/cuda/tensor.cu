#include "nism/cuda_tensor.hpp"
#include "nism/cuda_backend.hpp"

#include <math_constants.h>
#include <cuda_runtime.h>
#include <cmath>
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
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
cudaStream_t native_stream(const Stream* stream) {
    return stream ? static_cast<cudaStream_t>(stream->native_handle()) : nullptr;
}
__global__ void embedding_kernel(const float* token_ids, const float* weights, float* output,
                                 int batch, int sequence, int vocabulary, int dimension) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * sequence * dimension;
    if (index >= total) return;
    const int d = index % dimension;
    const int token_position = index / dimension;
    const int token = static_cast<int>(token_ids[token_position]);
    output[index] = (token >= 0 && token < vocabulary) ? weights[token * dimension + d] : 0.0f;
}
__global__ void bias_kernel(const float* input, const float* bias, float* output,
                            int total_rows, int dimension) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_rows * dimension) return;
    output[index] = input[index] + bias[index % dimension];
}
__global__ void add_kernel(const float* lhs, const float* rhs, float* output, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < total) output[index] = lhs[index] + rhs[index];
}
__global__ void scale_kernel(const float* input, float* output, float factor, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < total) output[index] = input[index] * factor;
}
__global__ void select_expert_rows_kernel(const float* expert_output, const float* routes,
                                          float* output, int tokens, int dimension,
                                          int expert_index) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * dimension) return;
    const int token = index / dimension;
    output[index] = static_cast<int>(routes[token]) == expert_index ? expert_output[index] : 0.0f;
}
__global__ void scale_expert_probability_kernel(const float* values, const float* probabilities,
                                                float* output, int tokens, int dimension,
                                                int experts, int expert_index) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * dimension) return;
    const int token = index / dimension;
    output[index] = values[index] * probabilities[token * experts + expert_index];
}
__global__ void expert_probability_gradient_kernel(const float* lhs, const float* rhs,
                                                   float* destination, int tokens, int dimension,
                                                   int experts, int expert_index) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    float dot = 0.0f;
    for (int dimension_index = 0; dimension_index < dimension; ++dimension_index) {
        const int index = token * dimension + dimension_index;
        dot += lhs[index] * rhs[index];
    }
    destination[token * experts + expert_index] = dot;
}
__global__ void softmax_backward_kernel(const float* probabilities, const float* grad_probabilities,
                                        float* grad_logits, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float dot = 0.0f;
    for (int column = 0; column < cols; ++column)
        dot += grad_probabilities[row * cols + column] * probabilities[row * cols + column];
    for (int column = 0; column < cols; ++column) {
        const int index = row * cols + column;
        grad_logits[index] = probabilities[index] * (grad_probabilities[index] - dot);
    }
}
__global__ void swiglu_kernel(const float* gate, const float* value, float* output, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < total) {
        const float sigmoid = 1.0f / (1.0f + expf(-value[index]));
        output[index] = gate[index] * sigmoid;
    }
}
__global__ void swiglu_backward_kernel(const float* gate, const float* value, const float* grad_output,
                                       float* grad_gate, float* grad_value, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const float sigmoid = 1.0f / (1.0f + expf(-value[index]));
    grad_gate[index] = grad_output[index] * sigmoid;
    grad_value[index] = grad_output[index] * gate[index] * sigmoid * (1.0f - sigmoid);
}
__global__ void attention_kernel(const float* query, const float* key, const float* value,
                                 float* output, int batch, int sequence, int dimension, float scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch * sequence * dimension;
    if (index >= total) return;
    const int d = index % dimension;
    const int row = (index / dimension) % sequence;
    const int b = index / (sequence * dimension);
    float maximum = -CUDART_INF_F;
    for (int j = 0; j <= row; ++j) {
        float score = 0.0f;
        for (int k = 0; k < dimension; ++k) {
            score += query[(b * sequence + row) * dimension + k] * key[(b * sequence + j) * dimension + k];
        }
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (int j = 0; j <= row; ++j) {
        float score = 0.0f;
        for (int k = 0; k < dimension; ++k) {
            score += query[(b * sequence + row) * dimension + k] * key[(b * sequence + j) * dimension + k];
        }
        denominator += expf(score * scale - maximum);
    }
    float result = 0.0f;
    for (int j = 0; j <= row; ++j) {
        float score = 0.0f;
        for (int k = 0; k < dimension; ++k) {
            score += query[(b * sequence + row) * dimension + k] * key[(b * sequence + j) * dimension + k];
        }
        result += (expf(score * scale - maximum) / denominator) * value[(b * sequence + j) * dimension + d];
    }
    output[index] = result;
}
__device__ float attention_probability(const float* query, const float* key, int batch_index,
                                       int row, int column, int sequence, int dimension, float scale) {
    float maximum = -CUDART_INF_F;
    for (int j = 0; j <= row; ++j) {
        float score = 0.0f;
        for (int k = 0; k < dimension; ++k)
            score += query[(batch_index * sequence + row) * dimension + k]
                   * key[(batch_index * sequence + j) * dimension + k];
        maximum = fmaxf(maximum, score * scale);
    }
    float denominator = 0.0f;
    for (int j = 0; j <= row; ++j) {
        float score = 0.0f;
        for (int k = 0; k < dimension; ++k)
            score += query[(batch_index * sequence + row) * dimension + k]
                   * key[(batch_index * sequence + j) * dimension + k];
        denominator += expf(score * scale - maximum);
    }
    float score = 0.0f;
    for (int k = 0; k < dimension; ++k)
        score += query[(batch_index * sequence + row) * dimension + k]
               * key[(batch_index * sequence + column) * dimension + k];
    return expf(score * scale - maximum) / denominator;
}
__device__ float attention_score_gradient(const float* query, const float* key, const float* value,
                                          const float* grad_output, int batch_index, int row,
                                          int column, int sequence, int dimension, float scale) {
    float probability_gradient = 0.0f;
    for (int d = 0; d < dimension; ++d)
        probability_gradient += grad_output[(batch_index * sequence + row) * dimension + d]
                              * value[(batch_index * sequence + column) * dimension + d];
    float mean = 0.0f;
    for (int j = 0; j <= row; ++j) {
        float current = 0.0f;
        for (int d = 0; d < dimension; ++d)
            current += grad_output[(batch_index * sequence + row) * dimension + d]
                     * value[(batch_index * sequence + j) * dimension + d];
        mean += attention_probability(query, key, batch_index, row, j, sequence, dimension, scale) * current;
    }
    return attention_probability(query, key, batch_index, row, column, sequence, dimension, scale)
         * (probability_gradient - mean);
}
__global__ void attention_grad_query_kernel(const float* query, const float* key, const float* value,
                                            const float* grad_output, float* grad_query,
                                            int batch, int sequence, int dimension, float scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * sequence * dimension) return;
    const int d = index % dimension;
    const int row = (index / dimension) % sequence;
    const int batch_index = index / (sequence * dimension);
    float result = 0.0f;
    for (int j = 0; j <= row; ++j)
        result += attention_score_gradient(query, key, value, grad_output, batch_index, row, j, sequence, dimension, scale)
                * key[(batch_index * sequence + j) * dimension + d] * scale;
    grad_query[index] = result;
}
__global__ void attention_grad_key_kernel(const float* query, const float* key, const float* value,
                                          const float* grad_output, float* grad_key,
                                          int batch, int sequence, int dimension, float scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * sequence * dimension) return;
    const int d = index % dimension;
    const int column = (index / dimension) % sequence;
    const int batch_index = index / (sequence * dimension);
    float result = 0.0f;
    for (int row = column; row < sequence; ++row)
        result += attention_score_gradient(query, key, value, grad_output, batch_index, row, column, sequence, dimension, scale)
                * query[(batch_index * sequence + row) * dimension + d] * scale;
    grad_key[index] = result;
}
__global__ void attention_grad_value_kernel(const float* query, const float* key, const float* value,
                                            const float* grad_output, float* grad_value,
                                            int batch, int sequence, int dimension, float scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * sequence * dimension) return;
    const int d = index % dimension;
    const int column = (index / dimension) % sequence;
    const int batch_index = index / (sequence * dimension);
    float result = 0.0f;
    for (int row = column; row < sequence; ++row)
        result += attention_probability(query, key, batch_index, row, column, sequence, dimension, scale)
                * grad_output[(batch_index * sequence + row) * dimension + d];
    grad_value[index] = result;
}
__global__ void cross_entropy_backward_kernel(const float* logits, const float* targets,
                                              float* grad_logits, float* loss,
                                              int rows, int vocabulary) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* row_logits = logits + row * vocabulary;
    float maximum = -CUDART_INF_F;
    for (int column = 0; column < vocabulary; ++column) maximum = fmaxf(maximum, row_logits[column]);
    float denominator = 0.0f;
    for (int column = 0; column < vocabulary; ++column) denominator += expf(row_logits[column] - maximum);
    const int target = static_cast<int>(targets[row]);
    if (target < 0 || target >= vocabulary) return;
    atomicAdd(loss, -(row_logits[target] - maximum - logf(denominator)) / static_cast<float>(rows));
    const float inverse_rows = 1.0f / static_cast<float>(rows);
    for (int column = 0; column < vocabulary; ++column) {
        const float probability = expf(row_logits[column] - maximum) / denominator;
        grad_logits[row * vocabulary + column] =
            (probability - (column == target ? 1.0f : 0.0f)) * inverse_rows;
    }
}
}

CudaTensor::CudaTensor(std::vector<std::size_t> shape) { resize(std::move(shape)); }
CudaTensor::CudaTensor(std::vector<std::size_t> shape, const std::vector<float>& host_data, const Stream* stream)
    : CudaTensor(std::move(shape)) { upload(host_data, stream); }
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
Tensor CudaTensor::to_cpu(const Stream* stream) const { return Tensor(shape_, download(stream)); }

CudaLinear::CudaLinear(const Tensor& weight, const Tensor& bias, const Stream* stream)
    : weight_(weight.shape(), weight.data(), stream), bias_(bias.shape(), bias.data(), stream) {
    if (weight.shape().size() != 2 || bias.shape().size() != 1 || weight.shape()[1] != bias.shape()[0]) {
        throw std::invalid_argument("nism cuda: invalid linear parameter shapes");
    }
}

CudaTensor CudaLinear::forward(const CudaTensor& input, const Stream* stream) const {
    if (input.shape().size() != 3 || input.shape()[2] != weight_.shape()[0]) {
        throw std::invalid_argument("nism cuda: linear input shape mismatch");
    }
    const auto& shape = input.shape();
    auto projected = batched_matmul(input, weight_, shape[0], shape[1], shape[2], weight_.shape()[1], stream);
    return batched_add_bias(projected, bias_, stream);
}

void CudaLinear::backward(const CudaTensor& input, const CudaTensor& grad_output,
                          CudaTensor& grad_input, CudaTensor& grad_weight,
                          CudaTensor& grad_bias, const Stream* stream) const {
    if (input.shape().size() != 3 || grad_output.shape().size() != 3 ||
        input.shape()[0] != grad_output.shape()[0] || input.shape()[1] != grad_output.shape()[1] ||
        input.shape()[2] != weight_.shape()[0] || grad_output.shape()[2] != weight_.shape()[1])
        throw std::invalid_argument("nism cuda: linear backward shape mismatch");
    batched_matmul_backward(input, weight_, grad_output, grad_input, grad_weight, stream);
    grad_bias.resize(bias_.shape());
    const auto batch = grad_output.shape()[0];
    const auto sequence = grad_output.shape()[1];
    const auto dimension = grad_output.shape()[2];
    cuda_backend::batched_bias_backward(
        static_cast<const float*>(grad_output.data()), static_cast<float*>(grad_bias.data()),
        static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(dimension),
        stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
}

CudaTensor batched_matmul(const CudaTensor& input, const CudaTensor& weights, std::size_t batch, std::size_t rows, std::size_t inner, std::size_t cols, const Stream* stream) {
    if (input.shape() != std::vector<std::size_t>{batch, rows, inner} || weights.shape() != std::vector<std::size_t>{inner, cols}) throw std::invalid_argument("nism cuda: batched_matmul shape mismatch");
    CudaTensor output({batch, rows, cols});
    cuda_backend::batched_matmul(static_cast<const float*>(input.data()), static_cast<const float*>(weights.data()), static_cast<float*>(output.data()), static_cast<int>(batch), static_cast<int>(rows), static_cast<int>(inner), static_cast<int>(cols), stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
    return output;
}
void batched_matmul_backward(const CudaTensor& input, const CudaTensor& weights,
                             const CudaTensor& grad_output, CudaTensor& grad_input,
                             CudaTensor& grad_weights, const Stream* stream) {
    if (input.shape().size() != 3 || weights.shape().size() != 2 || grad_output.shape().size() != 3)
        throw std::invalid_argument("nism cuda: backward matmul expects [B,M,K], [K,N], [B,M,N]");
    const auto& input_shape = input.shape();
    const auto& weight_shape = weights.shape();
    if (weight_shape[0] != input_shape[2] || grad_output.shape() != std::vector<std::size_t>{input_shape[0], input_shape[1], weight_shape[1]})
        throw std::invalid_argument("nism cuda: backward matmul shape mismatch");
    grad_input.resize(input_shape);
    grad_weights.resize(weight_shape);
    cuda_backend::batched_matmul_backward(
        static_cast<const float*>(input.data()), static_cast<const float*>(weights.data()),
        static_cast<const float*>(grad_output.data()), static_cast<float*>(grad_input.data()),
        static_cast<float*>(grad_weights.data()), static_cast<int>(input_shape[0]),
        static_cast<int>(input_shape[1]), static_cast<int>(input_shape[2]),
        static_cast<int>(weight_shape[1]), stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
}
void embedding_lookup_backward(const CudaTensor& token_ids, const CudaTensor& grad_output,
                               CudaTensor& grad_weights, std::size_t vocabulary,
                               std::size_t dimension, const Stream* stream) {
    if (token_ids.shape().size() != 2 || grad_output.shape().size() != 3 ||
        grad_output.shape()[0] != token_ids.shape()[0] || grad_output.shape()[1] != token_ids.shape()[1] ||
        grad_output.shape()[2] != dimension)
        throw std::invalid_argument("nism cuda: embedding backward shape mismatch");
    grad_weights.resize({vocabulary, dimension});
    cuda_backend::embedding_backward(
        static_cast<const float*>(token_ids.data()), static_cast<const float*>(grad_output.data()),
        static_cast<float*>(grad_weights.data()), static_cast<int>(token_ids.shape()[0]),
        static_cast<int>(token_ids.shape()[1]), static_cast<int>(vocabulary), static_cast<int>(dimension),
        stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
}
CudaTensor batched_rms_norm(const CudaTensor& input, float epsilon, const Stream* stream) {
    if (input.shape().size() != 3) throw std::invalid_argument("nism cuda: RMSNorm expects [B,T,D]");
    const auto& shape = input.shape(); CudaTensor output(shape);
    cuda_backend::batched_rms_norm(static_cast<const float*>(input.data()), static_cast<float*>(output.data()), static_cast<int>(shape[0]), static_cast<int>(shape[1]), static_cast<int>(shape[2]), epsilon, stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
    return output;
}
void batched_rms_norm_backward(const CudaTensor& input, const CudaTensor& grad_output,
                               CudaTensor& grad_input, float epsilon, const Stream* stream) {
    if (input.shape().size() != 3 || grad_output.shape() != input.shape())
        throw std::invalid_argument("nism cuda: RMSNorm backward shape mismatch");
    grad_input.resize(input.shape());
    const auto& shape = input.shape();
    cuda_backend::batched_rms_norm_backward(
        static_cast<const float*>(input.data()), static_cast<const float*>(grad_output.data()),
        static_cast<float*>(grad_input.data()), static_cast<int>(shape[0]), static_cast<int>(shape[1]),
        static_cast<int>(shape[2]), epsilon, stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
}
CudaTensor embedding_lookup(const CudaTensor& token_ids, const CudaTensor& weights, std::size_t batch, std::size_t sequence, std::size_t vocabulary, std::size_t dimension, const Stream* stream) {
    if (token_ids.shape() != std::vector<std::size_t>{batch, sequence} || weights.shape() != std::vector<std::size_t>{vocabulary, dimension}) throw std::invalid_argument("nism cuda: embedding shape mismatch");
    CudaTensor output({batch, sequence, dimension});
    embedding_kernel<<<(static_cast<int>(output.numel()) + 255) / 256, 256, 0, native_stream(stream)>>>(static_cast<const float*>(token_ids.data()), static_cast<const float*>(weights.data()), static_cast<float*>(output.data()), static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(vocabulary), static_cast<int>(dimension));
    check(cudaGetLastError()); if (stream) stream->synchronize(); return output;
}
CudaTensor batched_add_bias(const CudaTensor& input, const CudaTensor& bias, const Stream* stream) {
    if (input.shape().size() != 3 || bias.shape().size() != 1 || input.shape()[2] != bias.shape()[0]) throw std::invalid_argument("nism cuda: bias shape mismatch");
    CudaTensor output(input.shape()); const int rows = static_cast<int>(input.shape()[0] * input.shape()[1]); const int dim = static_cast<int>(input.shape()[2]);
    bias_kernel<<<(rows * dim + 255) / 256, 256, 0, native_stream(stream)>>>(static_cast<const float*>(input.data()), static_cast<const float*>(bias.data()), static_cast<float*>(output.data()), rows, dim);
    check(cudaGetLastError()); if (stream) stream->synchronize(); return output;
}
CudaTensor batched_softmax_rows(const CudaTensor& input, const Stream* stream) {
    if (input.shape().size() != 3) throw std::invalid_argument("nism cuda: softmax expects [B,T,D]");
    const auto& shape = input.shape();
    CudaTensor output(shape);
    cuda_backend::batched_softmax_rows(
        static_cast<const float*>(input.data()), static_cast<float*>(output.data()),
        static_cast<int>(shape[0]), static_cast<int>(shape[1]), static_cast<int>(shape[2]),
        stream ? stream->native_handle() : nullptr);
    if (stream) stream->synchronize();
    return output;
}
CudaTensor select_expert_rows(const CudaTensor& expert_output, const CudaTensor& routes,
                              std::size_t expert_index, const Stream* stream) {
    if (expert_output.shape().size() != 3 || routes.shape().size() != 2 ||
        expert_output.shape()[0] != routes.shape()[0] ||
        expert_output.shape()[1] != routes.shape()[1])
        throw std::invalid_argument("nism cuda: expert route shape mismatch");
    const auto& shape = expert_output.shape();
    CudaTensor output(shape);
    const int tokens = static_cast<int>(shape[0] * shape[1]);
    const int dimension = static_cast<int>(shape[2]);
    select_expert_rows_kernel<<<(tokens * dimension + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(expert_output.data()), static_cast<const float*>(routes.data()),
        static_cast<float*>(output.data()), tokens, dimension, static_cast<int>(expert_index));
    check(cudaGetLastError());
    if (stream) stream->synchronize();
    return output;
}
CudaTensor scale_expert_probability(const CudaTensor& values, const CudaTensor& probabilities,
                                    std::size_t expert_index, const Stream* stream) {
    if (values.shape().size() != 3 || probabilities.shape().size() != 3 ||
        values.shape()[0] != probabilities.shape()[0] || values.shape()[1] != probabilities.shape()[1] ||
        expert_index >= probabilities.shape()[2])
        throw std::invalid_argument("nism cuda: expert probability shape mismatch");
    const auto& shape = values.shape();
    CudaTensor output(shape);
    const int tokens = static_cast<int>(shape[0] * shape[1]);
    const int dimension = static_cast<int>(shape[2]);
    const int experts = static_cast<int>(probabilities.shape()[2]);
    scale_expert_probability_kernel<<<(tokens * dimension + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(values.data()), static_cast<const float*>(probabilities.data()),
        static_cast<float*>(output.data()), tokens, dimension, experts, static_cast<int>(expert_index));
    check(cudaGetLastError());
    if (stream) stream->synchronize();
    return output;
}
void write_expert_probability_gradient(const CudaTensor& lhs, const CudaTensor& rhs,
                                       CudaTensor& destination, std::size_t expert_index,
                                       const Stream* stream) {
    if (lhs.shape().size() != 3 || lhs.shape() != rhs.shape() || destination.shape().size() != 3 ||
        destination.shape()[0] != lhs.shape()[0] || destination.shape()[1] != lhs.shape()[1] ||
        expert_index >= destination.shape()[2])
        throw std::invalid_argument("nism cuda: expert probability gradient shape mismatch");
    const int tokens = static_cast<int>(lhs.shape()[0] * lhs.shape()[1]);
    const int dimension = static_cast<int>(lhs.shape()[2]);
    const int experts = static_cast<int>(destination.shape()[2]);
    expert_probability_gradient_kernel<<<(tokens + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(lhs.data()), static_cast<const float*>(rhs.data()),
        static_cast<float*>(destination.data()), tokens, dimension, experts,
        static_cast<int>(expert_index));
    check(cudaGetLastError());
    if (stream) stream->synchronize();
}
void batched_softmax_backward(const CudaTensor& probabilities, const CudaTensor& grad_probabilities,
                              CudaTensor& grad_logits, const Stream* stream) {
    if (probabilities.shape().size() != 3 || probabilities.shape() != grad_probabilities.shape())
        throw std::invalid_argument("nism cuda: softmax backward shape mismatch");
    grad_logits.resize(probabilities.shape());
    const int rows = static_cast<int>(probabilities.shape()[0] * probabilities.shape()[1]);
    const int cols = static_cast<int>(probabilities.shape()[2]);
    softmax_backward_kernel<<<(rows + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(probabilities.data()),
        static_cast<const float*>(grad_probabilities.data()),
        static_cast<float*>(grad_logits.data()), rows, cols);
    check(cudaGetLastError());
    if (stream) stream->synchronize();
}
CudaTensor clone(const CudaTensor& input, const Stream* stream) {
    CudaTensor output(input.shape());
    check(cudaMemcpyAsync(output.data(), input.data(), input.numel() * sizeof(float),
                          cudaMemcpyDeviceToDevice, native_stream(stream)));
    if (stream) stream->synchronize();
    return output;
}
CudaTensor scale(const CudaTensor& input, float factor, const Stream* stream) {
    CudaTensor output(input.shape());
    scale_kernel<<<(static_cast<int>(input.numel()) + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(input.data()), static_cast<float*>(output.data()), factor,
        static_cast<int>(input.numel()));
    check(cudaGetLastError()); if (stream) stream->synchronize(); return output;
}
CudaTensor add(const CudaTensor& lhs, const CudaTensor& rhs, const Stream* stream) {
    if (lhs.shape() != rhs.shape()) throw std::invalid_argument("nism cuda: add shape mismatch"); CudaTensor output(lhs.shape());
    add_kernel<<<(static_cast<int>(lhs.numel()) + 255) / 256, 256, 0, native_stream(stream)>>>(static_cast<const float*>(lhs.data()), static_cast<const float*>(rhs.data()), static_cast<float*>(output.data()), static_cast<int>(lhs.numel()));
    check(cudaGetLastError()); if (stream) stream->synchronize(); return output;
}
CudaTensor swiglu(const CudaTensor& gate, const CudaTensor& value, const Stream* stream) {
    if (gate.shape() != value.shape()) throw std::invalid_argument("nism cuda: SwiGLU shape mismatch"); CudaTensor output(gate.shape());
    swiglu_kernel<<<(static_cast<int>(gate.numel()) + 255) / 256, 256, 0, native_stream(stream)>>>(static_cast<const float*>(gate.data()), static_cast<const float*>(value.data()), static_cast<float*>(output.data()), static_cast<int>(gate.numel()));
    check(cudaGetLastError()); if (stream) stream->synchronize(); return output;
}
void swiglu_backward(const CudaTensor& gate, const CudaTensor& value,
                     const CudaTensor& grad_output, CudaTensor& grad_gate,
                     CudaTensor& grad_value, const Stream* stream) {
    if (gate.shape() != value.shape() || gate.shape() != grad_output.shape())
        throw std::invalid_argument("nism cuda: SwiGLU backward shape mismatch");
    grad_gate.resize(gate.shape());
    grad_value.resize(value.shape());
    swiglu_backward_kernel<<<(static_cast<int>(gate.numel()) + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(gate.data()), static_cast<const float*>(value.data()),
        static_cast<const float*>(grad_output.data()), static_cast<float*>(grad_gate.data()),
        static_cast<float*>(grad_value.data()), static_cast<int>(gate.numel()));
    check(cudaGetLastError()); if (stream) stream->synchronize();
}
CudaTensor causal_attention(const CudaTensor& query, const CudaTensor& key, const CudaTensor& value, float scale, const Stream* stream) {
    if (query.shape().size() != 3 || key.shape() != query.shape() || value.shape() != query.shape() || scale <= 0.0f) throw std::invalid_argument("nism cuda: attention shape mismatch");
    CudaTensor output(query.shape()); const auto& shape = query.shape();
    attention_kernel<<<(static_cast<int>(output.numel()) + 255) / 256, 256, 0, native_stream(stream)>>>(static_cast<const float*>(query.data()), static_cast<const float*>(key.data()), static_cast<const float*>(value.data()), static_cast<float*>(output.data()), static_cast<int>(shape[0]), static_cast<int>(shape[1]), static_cast<int>(shape[2]), scale);
    check(cudaGetLastError()); if (stream) stream->synchronize(); return output;
}
void causal_attention_backward(const CudaTensor& query, const CudaTensor& key,
                               const CudaTensor& value, const CudaTensor& grad_output,
                               CudaTensor& grad_query, CudaTensor& grad_key,
                               CudaTensor& grad_value, float scale, const Stream* stream) {
    if (query.shape().size() != 3 || key.shape() != query.shape() || value.shape() != query.shape() ||
        grad_output.shape() != query.shape() || scale <= 0.0f)
        throw std::invalid_argument("nism cuda: attention backward shape mismatch");
    grad_query.resize(query.shape());
    grad_key.resize(key.shape());
    grad_value.resize(value.shape());
    const auto& shape = query.shape();
    const int total = static_cast<int>(query.numel());
    attention_grad_query_kernel<<<(total + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(query.data()), static_cast<const float*>(key.data()),
        static_cast<const float*>(value.data()), static_cast<const float*>(grad_output.data()),
        static_cast<float*>(grad_query.data()), static_cast<int>(shape[0]), static_cast<int>(shape[1]),
        static_cast<int>(shape[2]), scale);
    attention_grad_key_kernel<<<(total + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(query.data()), static_cast<const float*>(key.data()),
        static_cast<const float*>(value.data()), static_cast<const float*>(grad_output.data()),
        static_cast<float*>(grad_key.data()), static_cast<int>(shape[0]), static_cast<int>(shape[1]),
        static_cast<int>(shape[2]), scale);
    attention_grad_value_kernel<<<(total + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(query.data()), static_cast<const float*>(key.data()),
        static_cast<const float*>(value.data()), static_cast<const float*>(grad_output.data()),
        static_cast<float*>(grad_value.data()), static_cast<int>(shape[0]), static_cast<int>(shape[1]),
        static_cast<int>(shape[2]), scale);
    check(cudaGetLastError()); if (stream) stream->synchronize();
}
float cross_entropy_backward(const CudaTensor& logits, const CudaTensor& targets,
                             CudaTensor& grad_logits, const Stream* stream) {
    if (logits.shape().size() != 3 || targets.shape().size() != 2 ||
        logits.shape()[0] != targets.shape()[0] || logits.shape()[1] != targets.shape()[1])
        throw std::invalid_argument("nism cuda: cross-entropy shape mismatch");
    const auto& shape = logits.shape();
    const int rows = static_cast<int>(shape[0] * shape[1]);
    const int vocabulary = static_cast<int>(shape[2]);
    grad_logits.resize(shape);
    CudaTensor loss({1});
    loss.upload(std::vector<float>{0.0f}, stream);
    cross_entropy_backward_kernel<<<(rows + 255) / 256, 256, 0, native_stream(stream)>>>(
        static_cast<const float*>(logits.data()), static_cast<const float*>(targets.data()),
        static_cast<float*>(grad_logits.data()), static_cast<float*>(loss.data()), rows, vocabulary);
    check(cudaGetLastError());
    if (stream) stream->synchronize();
    return loss.download(stream)[0];
}
} // namespace nism::cuda_runtime
