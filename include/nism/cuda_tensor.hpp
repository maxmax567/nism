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

class CudaLinear {
public:
    CudaLinear(const Tensor& weight, const Tensor& bias, const Stream* stream = nullptr);
    [[nodiscard]] CudaTensor forward(const CudaTensor& input, const Stream* stream = nullptr) const;
    void backward(const CudaTensor& input, const CudaTensor& grad_output,
                  CudaTensor& grad_input, CudaTensor& grad_weight,
                  CudaTensor& grad_bias, const Stream* stream = nullptr) const;
    [[nodiscard]] const CudaTensor& weight() const noexcept { return weight_; }
    [[nodiscard]] const CudaTensor& bias() const noexcept { return bias_; }
    [[nodiscard]] CudaTensor& mutable_weight() noexcept { return weight_; }
    [[nodiscard]] CudaTensor& mutable_bias() noexcept { return bias_; }

private:
    CudaTensor weight_;
    CudaTensor bias_;
};

CudaTensor batched_matmul(const CudaTensor& input, const CudaTensor& weights,
                          std::size_t batch, std::size_t rows, std::size_t inner,
                          std::size_t cols, const Stream* stream = nullptr);

void batched_matmul_backward(const CudaTensor& input, const CudaTensor& weights,
                             const CudaTensor& grad_output, CudaTensor& grad_input,
                             CudaTensor& grad_weights, const Stream* stream = nullptr);

void embedding_lookup_backward(const CudaTensor& token_ids, const CudaTensor& grad_output,
                               CudaTensor& grad_weights, std::size_t vocabulary,
                               std::size_t dimension, const Stream* stream = nullptr);

CudaTensor batched_rms_norm(const CudaTensor& input, float epsilon = 1e-5f,
                            const Stream* stream = nullptr);
void batched_rms_norm_backward(const CudaTensor& input, const CudaTensor& grad_output,
                               CudaTensor& grad_input, float epsilon = 1e-5f,
                               const Stream* stream = nullptr);

CudaTensor embedding_lookup(const CudaTensor& token_ids, const CudaTensor& weights,
                            std::size_t batch, std::size_t sequence,
                            std::size_t vocabulary, std::size_t dimension,
                            const Stream* stream = nullptr);

CudaTensor batched_add_bias(const CudaTensor& input, const CudaTensor& bias,
                            const Stream* stream = nullptr);

CudaTensor batched_softmax_rows(const CudaTensor& input,
                                const Stream* stream = nullptr);

CudaTensor select_expert_rows(const CudaTensor& expert_output,
                              const CudaTensor& routes,
                              std::size_t expert_index,
                              const Stream* stream = nullptr);

// values[b,t,d] * probabilities[b,t,expert_index]
CudaTensor scale_expert_probability(const CudaTensor& values,
                                    const CudaTensor& probabilities,
                                    std::size_t expert_index,
                                    const Stream* stream = nullptr);

// destination[b,t,expert_index] = dot(lhs[b,t], rhs[b,t])
void write_expert_probability_gradient(const CudaTensor& lhs, const CudaTensor& rhs,
                                       CudaTensor& destination, std::size_t expert_index,
                                       const Stream* stream = nullptr);

void batched_softmax_backward(const CudaTensor& probabilities,
                              const CudaTensor& grad_probabilities,
                              CudaTensor& grad_logits,
                              const Stream* stream = nullptr);

CudaTensor add(const CudaTensor& lhs, const CudaTensor& rhs,
               const Stream* stream = nullptr);
CudaTensor clone(const CudaTensor& input, const Stream* stream = nullptr);
CudaTensor scale(const CudaTensor& input, float factor, const Stream* stream = nullptr);

CudaTensor swiglu(const CudaTensor& gate, const CudaTensor& value,
                  const Stream* stream = nullptr);
void swiglu_backward(const CudaTensor& gate, const CudaTensor& value,
                     const CudaTensor& grad_output, CudaTensor& grad_gate,
                     CudaTensor& grad_value, const Stream* stream = nullptr);

CudaTensor causal_attention(const CudaTensor& query, const CudaTensor& key,
                            const CudaTensor& value, float scale,
                            const Stream* stream = nullptr);
void causal_attention_backward(const CudaTensor& query, const CudaTensor& key,
                               const CudaTensor& value, const CudaTensor& grad_output,
                               CudaTensor& grad_query, CudaTensor& grad_key,
                               CudaTensor& grad_value, float scale,
                               const Stream* stream = nullptr);

float cross_entropy_backward(const CudaTensor& logits, const CudaTensor& targets,
                             CudaTensor& grad_logits, const Stream* stream = nullptr);

} // namespace nism::cuda_runtime
