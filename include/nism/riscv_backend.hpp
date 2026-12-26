#pragma once

#include <cstddef>
#include <cstdint>

namespace nism::riscv_backend {

struct Capabilities {
    bool compiled_for_riscv = false;
    bool vector_extension_available = false;
    std::size_t vector_bits = 0;
};

[[nodiscard]] Capabilities capabilities() noexcept;

// Pesos empaquetados a 2 bits: 00=0, 01=+1, 10=-1.
void ternary_matvec(const std::uint8_t* weights, const float* input,
                    float* output, std::size_t rows, std::size_t cols,
                    float scale = 1.0f);

} // namespace nism::riscv_backend
