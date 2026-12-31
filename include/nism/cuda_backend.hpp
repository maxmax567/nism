#pragma once

#include <cstdint>

namespace nism::cuda_backend {

// Launches a simple ternary matrix-vector product.
// weights use two-bit encoding: 00=0, 01=+1, 10=-1.
void ternary_matvec(
    const std::uint8_t* weights,
    const float* input,
    float* output,
    int rows,
    int cols,
    float scale,
    void* stream = nullptr);

// Batched row-major matrix multiplication: C[b,m,n] = A[b,m,k] * B[k,n].
void batched_matmul(
    const float* a, const float* b, float* c,
    int batch, int rows, int inner, int cols,
    void* stream = nullptr);
void batched_matmul_reference(
    const float* a, const float* b, float* c,
    int batch, int rows, int inner, int cols,
    void* stream = nullptr);
// Batched row-major matrix multiplication: C[b,m,n] = A[b,m,k] * B[b,k,n].
void batched_matmul_batched(
    const float* a, const float* b, float* c,
    int batch, int rows, int inner, int cols,
    void* stream = nullptr);
void batched_matmul_batched_reference(
    const float* a, const float* b, float* c,
    int batch, int rows, int inner, int cols,
    void* stream = nullptr);
void batched_attention_scores(
    const float* query, const float* key, float* scores,
    int batch, int sequence, int dimension,
    void* stream = nullptr);

// Backward for C[b,m,n] = A[b,m,k] * B[k,n]. B is shared across batches.
void batched_matmul_backward(
    const float* a, const float* b, const float* grad_c,
    float* grad_a, float* grad_b,
    int batch, int rows, int inner, int cols,
    void* stream = nullptr);
void batched_matmul_backward_reference(
    const float* a, const float* b, const float* grad_c,
    float* grad_a, float* grad_b,
    int batch, int rows, int inner, int cols,
    void* stream = nullptr);

void embedding_backward(
    const float* token_ids, const float* grad_output, float* grad_weights,
    int batch, int sequence, int vocabulary, int dimension,
    void* stream = nullptr);

void batched_softmax_rows(const float* input, float* output, int batch, int rows, int cols, void* stream = nullptr);
void batched_rms_norm(const float* input, float* output, int batch, int rows, int cols, float epsilon, void* stream = nullptr);
void batched_rms_norm_backward(
    const float* input, const float* grad_output, float* grad_input,
    int batch, int rows, int cols, float epsilon, void* stream = nullptr);

void batched_bias_backward(
    const float* grad_output, float* grad_bias,
    int batch, int rows, int dimension, void* stream = nullptr);

void swiglu_backward(
    const float* gate, const float* value, const float* grad_output,
    float* grad_gate, float* grad_value, int elements, void* stream = nullptr);

void causal_attention_backward(
    const float* query, const float* key, const float* value, const float* grad_output,
    float* grad_query, float* grad_key, float* grad_value,
    int batch, int sequence, int dimension, float scale, void* stream = nullptr);

// Cross-entropy over [batch, sequence, vocabulary] logits and [batch, sequence] targets.
// grad_logits is the mean gradient over all target positions.
void cross_entropy_backward(
    const float* logits, const float* targets, float* grad_logits, float* loss,
    int batch, int sequence, int vocabulary, void* stream = nullptr);

// AdamW update with bias correction. m and v are persistent device buffers.
void adamw_update(
    float* parameters, const float* gradients, float* first_moment, float* second_moment,
    int elements, float learning_rate, float beta1, float beta2, float epsilon,
    float weight_decay, float correction1, float correction2, void* stream = nullptr);

} // namespace nism::cuda_backend
