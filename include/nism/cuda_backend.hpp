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
    const float* a,
    const float* b,
    float* c,
    int batch,
    int rows,
    int inner,
    int cols,
    void* stream = nullptr);

void batched_softmax_rows(const float* input, float* output, int batch, int rows, int cols, void* stream = nullptr);
void batched_rms_norm(const float* input, float* output, int batch, int rows, int cols, float epsilon, void* stream = nullptr);

} // namespace nism::cuda_backend
