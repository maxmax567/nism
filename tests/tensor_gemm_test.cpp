#include "nism/tensor.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
void check_large_projection(std::size_t cols) {
    constexpr std::size_t batch = 2;
    constexpr std::size_t rows = 70;
    constexpr std::size_t inner = 512;
    std::vector<float> input(batch * rows * inner);
    std::vector<float> weights(inner * cols);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 16.0f;
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 18.0f;

    const nism::Tensor x({batch, rows, inner}, std::move(input));
    const nism::Tensor w({inner, cols}, std::move(weights));
    const auto output = nism::batched_matmul(x, w);
    assert(output.shape() == std::vector<std::size_t>({batch, rows, cols}));

    std::vector<std::size_t> checked_cols{0, 63, 64, cols / 2, cols - 1};
    const auto tail_start = cols - (cols % 64);
    if (tail_start < cols) checked_cols.push_back(tail_start);
    for (const auto b : {std::size_t{0}, std::size_t{1}}) {
        for (const auto row : {std::size_t{0}, std::size_t{31}, std::size_t{32}, std::size_t{63}, std::size_t{69}}) {
            for (const auto col : checked_cols) {
                float expected = 0.0f;
                for (std::size_t k = 0; k < inner; ++k)
                    expected += x.data()[(b * rows + row) * inner + k] * w.data()[k * cols + col];
                const auto actual = output.data()[(b * rows + row) * cols + col];
                assert(std::abs(actual - expected) <= 1e-5f * std::max(1.0f, std::abs(expected)));
            }
        }
    }
}

void check_shared_rhs_gradient_accumulation() {
    constexpr std::size_t batch = 2;
    constexpr std::size_t rows = 33;
    constexpr std::size_t inner = 70;
    constexpr std::size_t cols = 70;
    std::vector<float> first(batch * rows * inner);
    std::vector<float> second(batch * rows * inner);
    std::vector<float> weights(inner * cols);
    for (std::size_t i = 0; i < first.size(); ++i) {
        first[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 32.0f;
        second[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 24.0f;
    }
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 18.0f;

    nism::Tensor x1({batch, rows, inner}, std::move(first), true);
    nism::Tensor x2({batch, rows, inner}, std::move(second), true);
    nism::Tensor w({inner, cols}, std::move(weights), true);
    auto loss = nism::sum_all(nism::batched_matmul(x1, w) + nism::batched_matmul(x2, w));
    loss.backward();

    for (const auto k : {std::size_t{0}, std::size_t{17}, std::size_t{69}}) {
        float expected_input_gradient = 0.0f;
        for (std::size_t col = 0; col < cols; ++col)
            expected_input_gradient += w.data()[k * cols + col];
        const auto actual_input_gradient = x1.grad()[k];
        assert(std::abs(actual_input_gradient - expected_input_gradient) < 1e-4f);

        for (const auto col : {std::size_t{0}, std::size_t{63}, std::size_t{69}}) {
            float expected_weight_gradient = 0.0f;
            for (std::size_t b = 0; b < batch; ++b) {
                for (std::size_t row = 0; row < rows; ++row) {
                    const auto index = (b * rows + row) * inner + k;
                    expected_weight_gradient += x1.data()[index] + x2.data()[index];
                }
            }
            const auto actual_weight_gradient = w.grad()[k * cols + col];
            assert(std::abs(actual_weight_gradient - expected_weight_gradient) < 1e-4f);
        }
    }
}
} // namespace

int main() {
    check_large_projection(6400);
    check_large_projection(30000);
    check_shared_rhs_gradient_accumulation();
    return 0;
}
