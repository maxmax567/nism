#include "nism/riscv_backend.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>

int main() {
    const std::uint8_t weights[] = {0x49, 0x00, 0x00, 0x06}; // dos bytes por fila
    const float input[] = {2.0f, 3.0f, 5.0f, 7.0f, 11.0f, 13.0f};
    float output[2] = {};
    nism::riscv_backend::ternary_matvec(weights, input, output, 2, 6);
    assert(std::abs(output[0] - 6.0f) < 1e-6f);
    assert(std::abs(output[1] - 2.0f) < 1e-6f);
    const auto caps = nism::riscv_backend::capabilities();
    assert(!caps.compiled_for_riscv);
    return 0;
}
