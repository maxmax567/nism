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
    float scale);

} // namespace nism::cuda_backend
