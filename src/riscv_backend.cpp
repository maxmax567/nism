#include "nism/riscv_backend.hpp"

#include <stdexcept>

namespace nism::riscv_backend {
namespace {
float decode_ternary(std::uint8_t packed, std::size_t index) noexcept {
    const auto code = (packed >> ((index & 3U) * 2U)) & 0x3U;
    if (code == 1U) return 1.0f;
    if (code == 2U) return -1.0f;
    return 0.0f;
}
}

Capabilities capabilities() noexcept {
#if defined(__riscv)
    Capabilities result{true, false, 0};
#if defined(__riscv_vector)
    result.vector_extension_available = true;
#endif
    return result;
#else
    return {};
#endif
}

void ternary_matvec(const std::uint8_t* weights, const float* input,
                    float* output, std::size_t rows, std::size_t cols,
                    float scale) {
    if (!weights || !input || !output || rows == 0 || cols == 0) {
        throw std::invalid_argument("nism riscv: invalid ternary_matvec arguments");
    }
    const auto packed_cols = (cols + 3U) / 4U;
    for (std::size_t row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (std::size_t col = 0; col < cols; ++col) {
            sum += decode_ternary(weights[row * packed_cols + col / 4U], col) * input[col];
        }
        output[row] = sum * scale;
    }
}

} // namespace nism::riscv_backend
