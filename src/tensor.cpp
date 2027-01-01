#include "nism/tensor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <mutex>
#include <unordered_set>
#include <utility>

namespace nism {

struct AutogradNode {
    std::vector<std::shared_ptr<Tensor::Impl>> parents;
    std::function<void(const std::vector<float>&)> backward;
};

struct Tensor::Impl {
    std::vector<std::size_t> shape;
    std::vector<float> data;
    std::vector<float> grad;
    bool requires_grad = false;
    std::shared_ptr<AutogradNode> node;
};

namespace {

std::size_t shape_numel(const std::vector<std::size_t>& shape) {
    if (shape.empty()) return 1;
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
}

void check_same_shape(const Tensor& lhs, const Tensor& rhs, const char* operation) {
    if (lhs.shape() != rhs.shape()) throw std::invalid_argument(std::string(operation) + ": shape mismatch");
}

void accumulate(const std::shared_ptr<Tensor::Impl>& target, std::size_t index, float value) {
    if (target && target->requires_grad) target->grad[index] += value;
}

Tensor make_result(std::vector<std::size_t> shape, std::vector<float> data, bool requires_grad) {
    const auto count = shape_numel(shape);
    return Tensor(std::make_shared<Tensor::Impl>(Tensor::Impl{
        .shape = std::move(shape),
        .data = std::move(data),
        .grad = requires_grad ? std::vector<float>(count, 0.0f) : std::vector<float>{},
        .requires_grad = requires_grad,
        .node = nullptr,
    }));
}

void build_topology(
    const std::shared_ptr<Tensor::Impl>& value,
    std::vector<std::shared_ptr<Tensor::Impl>>& order,
    std::unordered_set<std::shared_ptr<Tensor::Impl>>& visited) {
    if (!value || !visited.insert(value).second) return;
    if (value->node) {
        for (const auto& parent : value->node->parents) build_topology(parent, order, visited);
    }
    order.push_back(value);
}

template <std::size_t RowTile, std::size_t OutputTile, std::size_t FixedInner = 0, std::size_t FixedCols = 0>
void batched_matmul_full_tiles(
    std::size_t batch, std::size_t rows, std::size_t inner, std::size_t cols,
    std::size_t rhs_batch, const float* left_data, const float* right_data,
    float* output_data) {
    const auto row_blocks = rows / RowTile;
    const std::size_t output_cols = FixedCols == 0 ? cols : FixedCols;
    const auto full_cols = output_cols / OutputTile * OutputTile;
    const auto column_blocks = full_cols / OutputTile;
    const std::size_t reduction = FixedInner == 0 ? inner : FixedInner;
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) if(batch * row_blocks * column_blocks >= 8 && inner >= 64)
#endif
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t row_block = 0; row_block < row_blocks; ++row_block)
        for (std::size_t column_block = 0; column_block < column_blocks; ++column_block) {
            const auto row_start = row_block * RowTile;
            const auto column_begin = column_block * OutputTile;
            const float* right_batch_data = right_data + (rhs_batch == 1 ? 0 : b * inner * cols);
            std::array<float, RowTile * OutputTile> accumulators{};
            for (std::size_t k = 0; k < reduction; ++k) {
                const float* right_row = right_batch_data + k * cols + column_begin;
                for (std::size_t r = 0; r < RowTile; ++r) {
                    const float left_value = left_data[(b * rows + row_start + r) * inner + k];
                    float* accumulator_row = accumulators.data() + r * OutputTile;
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (std::size_t j = 0; j < OutputTile; ++j)
                        accumulator_row[j] += left_value * right_row[j];
                }
            }
            for (std::size_t r = 0; r < RowTile; ++r) {
                float* output_row = output_data + (b * rows + row_start + r) * cols + column_begin;
                const float* accumulator_row = accumulators.data() + r * OutputTile;
                for (std::size_t j = 0; j < OutputTile; ++j)
                    output_row[j] = accumulator_row[j];
            }
        }
    const auto tail_cols = output_cols - full_cols;
    if (tail_cols != 0) {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batch * row_blocks >= 2 && inner >= 64)
#endif
        for (std::size_t b = 0; b < batch; ++b) for (std::size_t row_block = 0; row_block < row_blocks; ++row_block) {
            const auto row_start = row_block * RowTile;
            const float* right_batch_data = right_data + (rhs_batch == 1 ? 0 : b * inner * cols);
            std::array<float, RowTile * OutputTile> accumulators{};
            for (std::size_t k = 0; k < reduction; ++k) {
                const float* right_row = right_batch_data + k * cols + full_cols;
                for (std::size_t r = 0; r < RowTile; ++r) {
                    const float left_value = left_data[(b * rows + row_start + r) * inner + k];
                    float* accumulator_row = accumulators.data() + r * OutputTile;
                    for (std::size_t j = 0; j < tail_cols; ++j)
                        accumulator_row[j] += left_value * right_row[j];
                }
            }
            for (std::size_t r = 0; r < RowTile; ++r) {
                float* output_row = output_data + (b * rows + row_start + r) * cols + full_cols;
                const float* accumulator_row = accumulators.data() + r * OutputTile;
                for (std::size_t j = 0; j < tail_cols; ++j)
                    output_row[j] = accumulator_row[j];
            }
        }
    }
    const auto row_tail_start = row_blocks * RowTile;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batch * (rows - row_tail_start) >= 8 && inner >= 64)
#endif
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = row_tail_start; i < rows; ++i) {
        float* output_row = output_data + (b * rows + i) * cols;
        const float* left_row = left_data + (b * rows + i) * inner;
        const float* right_batch_data = right_data + (rhs_batch == 1 ? 0 : b * inner * cols);
        for (std::size_t k = 0; k < reduction; ++k) {
            const float left_value = left_row[k];
            const float* right_row = right_batch_data + k * cols;
            for (std::size_t j = 0; j < output_cols; ++j)
                output_row[j] += left_value * right_row[j];
        }
    }
}

template <std::size_t KTile, std::size_t ColumnTile>
void accumulate_batched_shared_rhs_gradient(
    std::size_t batch, std::size_t rows, std::size_t inner, std::size_t cols,
    const float* left_data, const float* output_gradient, float* rhs_gradient) {
    const auto k_blocks = (inner + KTile - 1) / KTile;
    const auto column_blocks = (cols + ColumnTile - 1) / ColumnTile;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batch * rows >= 8 && inner >= 64 && cols >= 64)
#endif
    for (std::size_t k_block = 0; k_block < k_blocks; ++k_block)
        for (std::size_t column_block = 0; column_block < column_blocks; ++column_block) {
            std::array<float, KTile * ColumnTile> accumulators{};
            const auto k_start = k_block * KTile;
            const auto column_start = column_block * ColumnTile;
            const auto k_count = std::min(KTile, inner - k_start);
            const auto column_count = std::min(ColumnTile, cols - column_start);
            for (std::size_t b = 0; b < batch; ++b) {
                for (std::size_t row = 0; row < rows; ++row) {
                    const float* left_row = left_data + (b * rows + row) * inner + k_start;
                    const float* gradient_row = output_gradient + (b * rows + row) * cols + column_start;
                    for (std::size_t k = 0; k < k_count; ++k) {
                        const float left_value = left_row[k];
                        float* accumulator_row = accumulators.data() + k * ColumnTile;
#ifdef _OPENMP
#pragma omp simd
#endif
                        for (std::size_t col = 0; col < column_count; ++col)
                            accumulator_row[col] += left_value * gradient_row[col];
                    }
                }
            }
            for (std::size_t k = 0; k < k_count; ++k)
                for (std::size_t col = 0; col < column_count; ++col)
                    rhs_gradient[(k_start + k) * cols + column_start + col] +=
                        accumulators[k * ColumnTile + col];
        }
}

template <std::size_t RowTile, std::size_t KTile>
void accumulate_batched_shared_rhs_input_gradient(
    std::size_t batch, std::size_t rows, std::size_t inner, std::size_t cols,
    const float* rhs_data, const float* output_gradient, float* lhs_gradient) {
    const auto k_blocks = (inner + KTile - 1) / KTile;
    std::vector<float> packed_weights(cols * KTile);
#ifdef _OPENMP
#pragma omp parallel if(batch * rows >= 8 && inner >= 64 && cols >= 64)
#endif
    {
        for (std::size_t k_block = 0; k_block < k_blocks; ++k_block) {
            const auto k_start = k_block * KTile;
            const auto k_count = std::min(KTile, inner - k_start);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t col = 0; col < cols; ++col)
                for (std::size_t k = 0; k < k_count; ++k)
                    packed_weights[col * KTile + k] = rhs_data[(k_start + k) * cols + col];
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
            for (std::size_t b = 0; b < batch; ++b)
                for (std::size_t row_block = 0; row_block < (rows + RowTile - 1) / RowTile; ++row_block) {
                    const auto row_start = row_block * RowTile;
                    const auto row_count = std::min(RowTile, rows - row_start);
                    std::array<float, RowTile * KTile> accumulators{};
                    for (std::size_t col = 0; col < cols; ++col) {
                        const float* weights = packed_weights.data() + col * KTile;
                        for (std::size_t r = 0; r < row_count; ++r) {
                            const float gradient_value = output_gradient[(b * rows + row_start + r) * cols + col];
                            float* accumulator_row = accumulators.data() + r * KTile;
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (std::size_t k = 0; k < k_count; ++k)
                                accumulator_row[k] += gradient_value * weights[k];
                        }
                    }
                    for (std::size_t r = 0; r < row_count; ++r)
                        for (std::size_t k = 0; k < k_count; ++k)
                            lhs_gradient[(b * rows + row_start + r) * inner + k_start + k] +=
                                accumulators[r * KTile + k];
                }
        }
    }
}

#if defined(__aarch64__)
void batched_matmul_neon_4x16(
    std::size_t batch, std::size_t rows, std::size_t inner, std::size_t cols,
    std::size_t rhs_batch, const float* left_data, const float* right_data,
    float* output_data) {
    const auto row_blocks = rows / 4;
    const auto column_blocks = cols / 16;
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) if(batch * row_blocks * column_blocks >= 8)
#endif
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t row_block = 0; row_block < row_blocks; ++row_block)
        for (std::size_t column_block = 0; column_block < column_blocks; ++column_block) {
            const auto row_start = row_block * 4;
            const auto column_begin = column_block * 16;
            const float* right_batch_data = right_data + (rhs_batch == 1 ? 0 : b * inner * cols);
            float32x4_t accumulators[4][4];
            for (std::size_t r = 0; r < 4; ++r)
                for (std::size_t j = 0; j < 4; ++j) accumulators[r][j] = vdupq_n_f32(0.0f);
            for (std::size_t k = 0; k < inner; ++k) {
                const float* right_row = right_batch_data + k * cols + column_begin;
                const auto rhs0 = vld1q_f32(right_row);
                const auto rhs1 = vld1q_f32(right_row + 4);
                const auto rhs2 = vld1q_f32(right_row + 8);
                const auto rhs3 = vld1q_f32(right_row + 12);
                for (std::size_t r = 0; r < 4; ++r) {
                    const float left_value = left_data[(b * rows + row_start + r) * inner + k];
                    accumulators[r][0] = vfmaq_n_f32(accumulators[r][0], rhs0, left_value);
                    accumulators[r][1] = vfmaq_n_f32(accumulators[r][1], rhs1, left_value);
                    accumulators[r][2] = vfmaq_n_f32(accumulators[r][2], rhs2, left_value);
                    accumulators[r][3] = vfmaq_n_f32(accumulators[r][3], rhs3, left_value);
                }
            }
            for (std::size_t r = 0; r < 4; ++r) {
                float* output_row = output_data + (b * rows + row_start + r) * cols + column_begin;
                vst1q_f32(output_row, accumulators[r][0]);
                vst1q_f32(output_row + 4, accumulators[r][1]);
                vst1q_f32(output_row + 8, accumulators[r][2]);
                vst1q_f32(output_row + 12, accumulators[r][3]);
            }
        }
}
#endif

} // namespace

Tensor::Tensor(std::vector<std::size_t> shape, bool requires_grad)
    : impl_(std::make_shared<Impl>(Impl{
          .shape = std::move(shape),
          .data = {},
          .grad = {},
          .requires_grad = requires_grad,
          .node = nullptr,
      })) {
    const auto count = shape_numel(impl_->shape);
    impl_->data.resize(count, 0.0f);
    if (requires_grad) impl_->grad.resize(count, 0.0f);
}

Tensor::Tensor(std::vector<std::size_t> shape, std::vector<float> data, bool requires_grad)
    : impl_(std::make_shared<Impl>(Impl{
          .shape = std::move(shape),
          .data = std::move(data),
          .grad = {},
          .requires_grad = requires_grad,
          .node = nullptr,
      })) {
    if (impl_->data.size() != shape_numel(impl_->shape)) throw std::invalid_argument("Tensor: data size does not match shape");
    if (requires_grad) impl_->grad.resize(impl_->data.size(), 0.0f);
}

Tensor::Tensor(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

void Tensor::require_defined() const {
    if (!impl_) throw std::runtime_error("Tensor: undefined tensor");
}

const std::vector<std::size_t>& Tensor::shape() const { require_defined(); return impl_->shape; }
std::size_t Tensor::numel() const { require_defined(); return impl_->data.size(); }
bool Tensor::requires_grad() const { return impl_ && impl_->requires_grad; }
bool Tensor::defined() const noexcept { return static_cast<bool>(impl_); }
void Tensor::set_requires_grad(bool value) {
    require_defined();
    impl_->requires_grad = value;
    if (value) {
        if (impl_->grad.size() != impl_->data.size())
            impl_->grad.assign(impl_->data.size(), 0.0f);
    } else {
        impl_->grad.clear();
        impl_->node.reset();
    }
}
const std::vector<float>& Tensor::data() const { require_defined(); return impl_->data; }
std::vector<float>& Tensor::data() { require_defined(); return impl_->data; }
const std::vector<float>& Tensor::grad() const {
    require_defined();
    if (impl_->grad.size() != impl_->data.size()) impl_->grad.assign(impl_->data.size(), 0.0f);
    return impl_->grad;
}
std::vector<float>& Tensor::grad() {
    require_defined();
    if (impl_->grad.size() != impl_->data.size()) impl_->grad.assign(impl_->data.size(), 0.0f);
    return impl_->grad;
}

void Tensor::zero_grad() {
    require_defined();
    std::fill(impl_->grad.begin(), impl_->grad.end(), 0.0f);
}

void Tensor::backward(bool accumulate) {
    require_defined();
    if (numel() != 1) throw std::invalid_argument("Tensor::backward requires a scalar tensor");
    if (impl_->grad.size() != impl_->data.size()) impl_->grad.assign(impl_->data.size(), 0.0f);
    std::vector<std::shared_ptr<Impl>> order;
    std::unordered_set<std::shared_ptr<Impl>> visited;
    build_topology(impl_, order, visited);
    if (!accumulate)
        for (const auto& node : order) std::fill(node->grad.begin(), node->grad.end(), 0.0f);
    impl_->grad[0] += 1.0f;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        if ((*it)->node) (*it)->node->backward((*it)->grad);
    }
}

float Tensor::item() const {
    require_defined();
    if (numel() != 1) throw std::invalid_argument("Tensor::item requires one element");
    return impl_->data[0];
}

std::string Tensor::repr() const {
    require_defined();
    std::ostringstream out;
    out << "Tensor(shape=[";
    for (std::size_t i = 0; i < shape().size(); ++i) out << (i ? ", " : "") << shape()[i];
    out << "], data=[";
    const auto count = std::min<std::size_t>(numel(), 8);
    for (std::size_t i = 0; i < count; ++i) out << (i ? ", " : "") << data()[i];
    if (numel() > count) out << ", ...";
    out << "])";
    return out.str();
}

Tensor Tensor::scalar(float value, bool requires_grad) { return Tensor({}, {value}, requires_grad); }
Tensor Tensor::zeros(std::vector<std::size_t> shape, bool requires_grad) { return Tensor(std::move(shape), requires_grad); }
Tensor Tensor::ones(std::vector<std::size_t> shape, bool requires_grad) { return full(std::move(shape), 1.0f, requires_grad); }
Tensor Tensor::full(std::vector<std::size_t> shape, float value, bool requires_grad) {
    return Tensor(shape, std::vector<float>(shape_numel(shape), value), requires_grad);
}
Tensor Tensor::randn(std::vector<std::size_t> shape, float scale, bool requires_grad) {
    static std::mt19937 generator(42);
    static std::mutex generator_mutex;
    std::lock_guard lock(generator_mutex);
    std::normal_distribution<float> distribution(0.0f, scale);
    std::vector<float> data(shape_numel(shape));
    for (auto& value : data) value = distribution(generator);
    return Tensor(std::move(shape), std::move(data), requires_grad);
}

Tensor operator+(const Tensor& lhs, const Tensor& rhs) {
    check_same_shape(lhs, rhs, "add");
    std::vector<float> data(lhs.numel());
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = lhs.data()[i] + rhs.data()[i];
    auto result = make_result(lhs.shape(), std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {lhs.impl_, rhs.impl_},
            [left = lhs.impl_, right = rhs.impl_](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < grad.size(); ++i) {
                    accumulate(left, i, grad[i]);
                    accumulate(right, i, grad[i]);
                }
            },
        });
    }
    return result;
}

Tensor operator-(const Tensor& lhs, const Tensor& rhs) {
    check_same_shape(lhs, rhs, "sub");
    std::vector<float> data(lhs.numel());
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = lhs.data()[i] - rhs.data()[i];
    auto result = make_result(lhs.shape(), std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {lhs.impl_, rhs.impl_},
            [left = lhs.impl_, right = rhs.impl_](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < grad.size(); ++i) {
                    accumulate(left, i, grad[i]);
                    accumulate(right, i, -grad[i]);
                }
            },
        });
    }
    return result;
}

Tensor operator*(const Tensor& lhs, const Tensor& rhs) {
    check_same_shape(lhs, rhs, "mul");
    std::vector<float> data(lhs.numel());
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = lhs.data()[i] * rhs.data()[i];
    auto result = make_result(lhs.shape(), std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {lhs.impl_, rhs.impl_},
            [left = lhs.impl_, right = rhs.impl_](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < grad.size(); ++i) {
                    accumulate(left, i, grad[i] * right->data[i]);
                    accumulate(right, i, grad[i] * left->data[i]);
                }
            },
        });
    }
    return result;
}

Tensor operator*(const Tensor& lhs, float rhs) {
    auto result = make_result(lhs.shape(), lhs.data(), lhs.requires_grad());
    if (result.requires_grad()) {
        for (auto& value : result.impl_->data) value *= rhs;
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {lhs.impl_}, [left = lhs.impl_, rhs](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < grad.size(); ++i) accumulate(left, i, grad[i] * rhs);
            }});
    } else {
        for (auto& value : result.impl_->data) value *= rhs;
    }
    return result;
}
Tensor operator*(float lhs, const Tensor& rhs) { return rhs * lhs; }

Tensor matmul(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.shape().size() != 2 || rhs.shape().size() != 2 || lhs.shape()[1] != rhs.shape()[0]) throw std::invalid_argument("matmul: expected compatible 2D tensors");
    const auto rows = lhs.shape()[0];
    const auto inner = lhs.shape()[1];
    const auto cols = rhs.shape()[1];
    std::vector<float> data(rows * cols, 0.0f);
    const float* left_data = lhs.data().data();
    const float* right_data = rhs.data().data();
    float* output_data = data.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(rows >= 8 && inner >= 64 && cols >= 64)
#endif
    for (std::size_t i = 0; i < rows; ++i) {
        float* output_row = output_data + i * cols;
        const float* left_row = left_data + i * inner;
        for (std::size_t k = 0; k < inner; ++k) {
            const float left_value = left_row[k];
            const float* right_row = right_data + k * cols;
            for (std::size_t j = 0; j < cols; ++j) output_row[j] += left_value * right_row[j];
        }
    }
    auto result = make_result({rows, cols}, std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {lhs.impl_, rhs.impl_}, [left = lhs.impl_, right = rhs.impl_, rows, inner, cols](const std::vector<float>& grad) {
                if (left->requires_grad) {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(rows >= 8 && inner >= 64 && cols >= 64)
#endif
                    for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < inner; ++k) {
                        float value = 0.0f;
                        for (std::size_t j = 0; j < cols; ++j) value += grad[i * cols + j] * right->data[k * cols + j];
                        accumulate(left, i * inner + k, value);
                    }
                }
                if (right->requires_grad) {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(rows >= 8 && inner >= 64 && cols >= 64)
#endif
                    for (std::size_t k = 0; k < inner; ++k) for (std::size_t j = 0; j < cols; ++j) {
                        float value = 0.0f;
                        for (std::size_t i = 0; i < rows; ++i) value += left->data[i * inner + k] * grad[i * cols + j];
                        accumulate(right, k * cols + j, value);
                    }
                }
            }});
    }
    return result;
}

Tensor embedding_lookup(const Tensor& token_ids, const Tensor& weights) {
    if ((token_ids.shape().size() != 1 && token_ids.shape().size() != 2) || weights.shape().size() != 2)
        throw std::invalid_argument("embedding_lookup: expected token ids [N] or [B,S] and weights [vocabulary, hidden]");
    const auto vocabulary = weights.shape()[0];
    const auto hidden = weights.shape()[1];
    std::vector<std::size_t> indices(token_ids.numel());
    std::vector<float> data(token_ids.numel() * hidden);
    for (std::size_t row = 0; row < token_ids.numel(); ++row) {
        const float token_value = token_ids.data()[row];
        if (!std::isfinite(token_value) || token_value < 0.0f || std::floor(token_value) != token_value || token_value >= static_cast<float>(vocabulary))
            throw std::invalid_argument("embedding_lookup: token id is not an integer in vocabulary range");
        const auto token = static_cast<std::size_t>(token_value);
        indices[row] = token;
        std::copy_n(weights.data().begin() + static_cast<std::ptrdiff_t>(token * hidden), hidden,
                    data.begin() + static_cast<std::ptrdiff_t>(row * hidden));
    }
    auto output_shape = token_ids.shape();
    output_shape.push_back(hidden);
    auto result = make_result(std::move(output_shape), std::move(data), weights.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {weights.impl_}, [weight = weights.impl_, indices = std::move(indices), hidden](const std::vector<float>& grad) {
                for (std::size_t row = 0; row < indices.size(); ++row)
                    for (std::size_t col = 0; col < hidden; ++col)
                        accumulate(weight, indices[row] * hidden + col, grad[row * hidden + col]);
            }});
    }
    return result;
}

Tensor sum_all(const Tensor& value) {
    const float total = std::accumulate(value.data().begin(), value.data().end(), 0.0f);
    auto result = make_result({}, {total}, value.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {value.impl_}, [input = value.impl_](const std::vector<float>& grad) {
                for (std::size_t index = 0; index < input->data.size(); ++index)
                    accumulate(input, index, grad[0]);
            }});
    }
    return result;
}

Tensor reshape(const Tensor& value, std::vector<std::size_t> shape) {
    if (shape_numel(shape) != value.numel()) throw std::invalid_argument("reshape: element count must remain unchanged");
    auto result = make_result(std::move(shape), value.data(), value.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {value.impl_}, [input = value.impl_](const std::vector<float>& grad) {
                for (std::size_t index = 0; index < grad.size(); ++index)
                    accumulate(input, index, grad[index]);
            }});
    }
    return result;
}

Tensor gather_rows(const Tensor& matrix, const std::vector<std::size_t>& indices) {
    if (matrix.shape().size() != 2) throw std::invalid_argument("gather_rows: expected a matrix");
    const auto cols = matrix.shape()[1];
    for (const auto index : indices) if (index >= matrix.shape()[0]) throw std::out_of_range("gather_rows: row index out of range");
    std::vector<float> data(indices.size() * cols);
    for (std::size_t row = 0; row < indices.size(); ++row)
        for (std::size_t col = 0; col < cols; ++col) data[row * cols + col] = matrix.data()[indices[row] * cols + col];
    auto result = make_result({indices.size(), cols}, std::move(data), matrix.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
        {matrix.impl_}, [input = matrix.impl_, indices, cols](const std::vector<float>& grad) {
            for (std::size_t row = 0; row < indices.size(); ++row)
                for (std::size_t col = 0; col < cols; ++col) accumulate(input, indices[row] * cols + col, grad[row * cols + col]);
        }});
    return result;
}

Tensor scatter_rows(const Tensor& compact, const std::vector<std::size_t>& indices, std::size_t row_count) {
    if (compact.shape().size() != 2 || compact.shape()[0] != indices.size() || row_count == 0) throw std::invalid_argument("scatter_rows: incompatible shapes");
    const auto cols = compact.shape()[1];
    for (const auto index : indices) if (index >= row_count) throw std::out_of_range("scatter_rows: row index out of range");
    std::vector<float> data(row_count * cols, 0.0f);
    for (std::size_t row = 0; row < indices.size(); ++row)
        for (std::size_t col = 0; col < cols; ++col) data[indices[row] * cols + col] = compact.data()[row * cols + col];
    auto result = make_result({row_count, cols}, std::move(data), compact.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
        {compact.impl_}, [output = compact.impl_, indices, cols](const std::vector<float>& grad) {
            for (std::size_t row = 0; row < indices.size(); ++row)
                for (std::size_t col = 0; col < cols; ++col) accumulate(output, row * cols + col, grad[indices[row] * cols + col]);
        }});
    return result;
}

Tensor add_row_bias(const Tensor& matrix, const Tensor& bias) {
    if (matrix.shape().size() != 2 || bias.shape().size() != 1 || matrix.shape()[1] != bias.shape()[0]) throw std::invalid_argument("add_row_bias: incompatible shapes");
    const auto rows = matrix.shape()[0];
    const auto cols = matrix.shape()[1];
    std::vector<float> data(matrix.data());
    for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) data[i * cols + j] += bias.data()[j];
    auto result = make_result(matrix.shape(), std::move(data), matrix.requires_grad() || bias.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {matrix.impl_, bias.impl_}, [left = matrix.impl_, right = bias.impl_, rows, cols](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < grad.size(); ++i) accumulate(left, i, grad[i]);
                for (std::size_t j = 0; j < cols; ++j) {
                    float value = 0.0f;
                    for (std::size_t i = 0; i < rows; ++i) value += grad[i * cols + j];
                    accumulate(right, j, value);
                }
            }});
    }
    return result;
}

Tensor relu(const Tensor& value) {
    std::vector<float> data(value.data());
    for (auto& item : data) item = std::max(0.0f, item);
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {value.impl_}, [input = value.impl_](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < grad.size(); ++i) accumulate(input, i, input->data[i] > 0.0f ? grad[i] : 0.0f);
            }});
    }
    return result;
}

Tensor sigmoid(const Tensor& value) {
    std::vector<float> data(value.numel());
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = 1.0f / (1.0f + std::exp(-value.data()[i]));
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, output = result.impl_](const std::vector<float>& grad) { for (std::size_t i = 0; i < grad.size(); ++i) accumulate(input, i, grad[i] * output->data[i] * (1.0f - output->data[i])); }});
    return result;
}

Tensor exp(const Tensor& value) {
    std::vector<float> data(value.numel()); for (std::size_t i = 0; i < data.size(); ++i) data[i] = std::exp(value.data()[i]);
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, output = result.impl_](const std::vector<float>& grad) { for (std::size_t i = 0; i < grad.size(); ++i) accumulate(input, i, grad[i] * output->data[i]); }});
    return result;
}

Tensor transpose_2d(const Tensor& value) {
    if (value.shape().size() != 2) throw std::invalid_argument("transpose_2d: expected a matrix");
    const auto rows = value.shape()[0]; const auto cols = value.shape()[1]; std::vector<float> data(value.numel());
    for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) data[j * rows + i] = value.data()[i * cols + j];
    auto result = make_result({cols, rows}, std::move(data), value.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, rows, cols](const std::vector<float>& grad) { for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) accumulate(input, i * cols + j, grad[j * rows + i]); }});
    return result;
}

Tensor softmax_rows(const Tensor& value) {
    if (value.shape().size() != 2) throw std::invalid_argument("softmax_rows: expected a matrix");
    const auto rows = value.shape()[0]; const auto cols = value.shape()[1]; std::vector<float> data(value.numel());
    for (std::size_t i = 0; i < rows; ++i) { float maximum = value.data()[i * cols]; for (std::size_t j = 1; j < cols; ++j) maximum = std::max(maximum, value.data()[i * cols + j]); float total = 0.0f; for (std::size_t j = 0; j < cols; ++j) { data[i * cols + j] = std::exp(value.data()[i * cols + j] - maximum); total += data[i * cols + j]; } for (std::size_t j = 0; j < cols; ++j) data[i * cols + j] /= total; }
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, output = result.impl_, rows, cols](const std::vector<float>& grad) { for (std::size_t i = 0; i < rows; ++i) { float dot = 0.0f; for (std::size_t j = 0; j < cols; ++j) dot += grad[i * cols + j] * output->data[i * cols + j]; for (std::size_t j = 0; j < cols; ++j) accumulate(input, i * cols + j, output->data[i * cols + j] * (grad[i * cols + j] - dot)); } }});
    return result;
}

Tensor causal_softmax_rows(const Tensor& value) {
    if (value.shape().size() != 2 || value.shape()[0] != value.shape()[1] || value.shape()[0] == 0)
        throw std::invalid_argument("causal_softmax_rows: expected a non-empty square matrix");
    const auto sequence = value.shape()[0];
    std::vector<float> data(value.numel(), 0.0f);
    for (std::size_t row = 0; row < sequence; ++row) {
        const auto base = row * sequence;
        float maximum = value.data()[base];
        for (std::size_t column = 1; column <= row; ++column)
            maximum = std::max(maximum, value.data()[base + column]);
        float denominator = 0.0f;
        for (std::size_t column = 0; column <= row; ++column) {
            data[base + column] = std::exp(value.data()[base + column] - maximum);
            denominator += data[base + column];
        }
        for (std::size_t column = 0; column <= row; ++column) data[base + column] /= denominator;
    }
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad())
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_},
            [input = value.impl_, output = result.impl_, sequence](const std::vector<float>& grad) {
                for (std::size_t row = 0; row < sequence; ++row) {
                    const auto base = row * sequence;
                    float dot = 0.0f;
                    for (std::size_t column = 0; column <= row; ++column)
                        dot += grad[base + column] * output->data[base + column];
                    for (std::size_t column = 0; column <= row; ++column)
                        accumulate(input, base + column, output->data[base + column] * (grad[base + column] - dot));
                }
            }});
    return result;
}

Tensor causal_attention(const Tensor& query, const Tensor& key, const Tensor& value, float scale) {
    if (query.shape().size() != 2 || key.shape().size() != 2 || value.shape().size() != 2 ||
        query.shape()[0] == 0 || query.shape()[0] != key.shape()[0] || query.shape()[0] != value.shape()[0] ||
        query.shape()[1] == 0 || query.shape()[1] != key.shape()[1] || value.shape()[1] == 0 ||
        !std::isfinite(scale) || scale <= 0.0f)
        throw std::invalid_argument("causal_attention: incompatible shapes or scale");
    const auto sequence = query.shape()[0];
    const auto query_dimension = query.shape()[1];
    const auto value_dimension = value.shape()[1];
    const auto triangle_size = sequence * (sequence + 1) / 2;
    std::vector<float> probabilities(triangle_size, 0.0f);
    std::vector<float> data(sequence * value_dimension, 0.0f);
    std::vector<float> scores;
    for (std::size_t row = 0; row < sequence; ++row) {
        scores.resize(row + 1);
        float maximum = 0.0f;
        for (std::size_t column = 0; column <= row; ++column) {
            float score = 0.0f;
            for (std::size_t dimension = 0; dimension < query_dimension; ++dimension)
                score += query.data()[row * query_dimension + dimension] * key.data()[column * query_dimension + dimension];
            scores[column] = score * scale;
            if (column == 0 || scores[column] > maximum) maximum = scores[column];
        }
        float denominator = 0.0f;
        for (const auto score : scores) denominator += std::exp(score - maximum);
        const auto probability_base = row * (row + 1) / 2;
        for (std::size_t column = 0; column <= row; ++column) {
            const float probability = std::exp(scores[column] - maximum) / denominator;
            probabilities[probability_base + column] = probability;
            for (std::size_t dimension = 0; dimension < value_dimension; ++dimension)
                data[row * value_dimension + dimension] += probability * value.data()[column * value_dimension + dimension];
        }
    }
    const bool requires_grad = query.requires_grad() || key.requires_grad() || value.requires_grad();
    auto result = make_result({sequence, value_dimension}, std::move(data), requires_grad);
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {query.impl_, key.impl_, value.impl_},
            [q = query.impl_, k = key.impl_, v = value.impl_, probabilities = std::move(probabilities),
             output_dimension = value_dimension, query_dimension, sequence, scale](const std::vector<float>& grad) {
                std::vector<float> probability_gradient(sequence);
                for (std::size_t row = 0; row < sequence; ++row) {
                    const auto probability_base = row * (row + 1) / 2;
                    float dot = 0.0f;
                    for (std::size_t column = 0; column <= row; ++column) {
                        float value_dot = 0.0f;
                        for (std::size_t dimension = 0; dimension < output_dimension; ++dimension)
                            value_dot += grad[row * output_dimension + dimension] * v->data[column * output_dimension + dimension];
                        probability_gradient[column] = value_dot;
                        dot += probabilities[probability_base + column] * value_dot;
                    }
                    for (std::size_t column = 0; column <= row; ++column) {
                        const float score_gradient = probabilities[probability_base + column] * (probability_gradient[column] - dot);
                        for (std::size_t dimension = 0; dimension < query_dimension; ++dimension) {
                            accumulate(q, row * query_dimension + dimension,
                                       scale * score_gradient * k->data[column * query_dimension + dimension]);
                            accumulate(k, column * query_dimension + dimension,
                                       scale * score_gradient * q->data[row * query_dimension + dimension]);
                        }
                        for (std::size_t dimension = 0; dimension < output_dimension; ++dimension)
                            accumulate(v, column * output_dimension + dimension,
                                       probabilities[probability_base + column] * grad[row * output_dimension + dimension]);
                    }
                }
            }});
    }
    return result;
}

Tensor rms_norm_rows(const Tensor& value, float epsilon) {
    if (value.shape().size() != 2 || epsilon <= 0.0f) throw std::invalid_argument("rms_norm_rows: expected a matrix and positive epsilon");
    const auto rows = value.shape()[0]; const auto cols = value.shape()[1]; std::vector<float> data(value.numel()); std::vector<float> inv_rms(rows);
    for (std::size_t i = 0; i < rows; ++i) { float mean_square = 0.0f; for (std::size_t j = 0; j < cols; ++j) mean_square += value.data()[i * cols + j] * value.data()[i * cols + j]; inv_rms[i] = 1.0f / std::sqrt(mean_square / static_cast<float>(cols) + epsilon); for (std::size_t j = 0; j < cols; ++j) data[i * cols + j] = value.data()[i * cols + j] * inv_rms[i]; }
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, inv_rms = std::move(inv_rms), rows, cols](const std::vector<float>& grad) { for (std::size_t i = 0; i < rows; ++i) { float dot = 0.0f; for (std::size_t j = 0; j < cols; ++j) dot += grad[i * cols + j] * input->data[i * cols + j]; for (std::size_t j = 0; j < cols; ++j) accumulate(input, i * cols + j, inv_rms[i] * grad[i * cols + j] - input->data[i * cols + j] * dot * inv_rms[i] * inv_rms[i] * inv_rms[i] / static_cast<float>(cols)); } }});
    return result;
}

Tensor cross_entropy(const Tensor& logits, const Tensor& targets) {
    if (logits.shape().size() != 2 || targets.shape().size() != 1 || logits.shape()[0] != targets.numel()) throw std::invalid_argument("cross_entropy: expected [N,C] logits and [N] targets");
    const auto rows = logits.shape()[0]; const auto cols = logits.shape()[1]; std::vector<float> probabilities(logits.numel()); float loss = 0.0f;
    for (std::size_t i = 0; i < rows; ++i) { float maximum = logits.data()[i * cols]; for (std::size_t j = 1; j < cols; ++j) maximum = std::max(maximum, logits.data()[i * cols + j]); float total = 0.0f; for (std::size_t j = 0; j < cols; ++j) { probabilities[i * cols + j] = std::exp(logits.data()[i * cols + j] - maximum); total += probabilities[i * cols + j]; } const auto target = static_cast<std::size_t>(targets.data()[i]); if (target >= cols) throw std::invalid_argument("cross_entropy: target out of range"); loss -= std::log(probabilities[i * cols + target] / total); for (std::size_t j = 0; j < cols; ++j) probabilities[i * cols + j] /= total; }
    loss /= static_cast<float>(rows); auto result = Tensor::scalar(loss, logits.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{logits.impl_}, [input = logits.impl_, probabilities = std::move(probabilities), targets_data = targets.data(), rows, cols](const std::vector<float>& grad) { for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) { float value = probabilities[i * cols + j] - (j == static_cast<std::size_t>(targets_data[i]) ? 1.0f : 0.0f); accumulate(input, i * cols + j, grad[0] * value / static_cast<float>(rows)); } }});
    return result;
}

Tensor masked_cross_entropy(const Tensor& logits, const Tensor& targets, const Tensor& mask) {
    if (logits.shape().size() != 2 || targets.shape().size() != 1 || mask.shape() != targets.shape() || logits.shape()[0] != targets.numel()) throw std::invalid_argument("masked_cross_entropy: incompatible shapes");
    const auto rows = logits.shape()[0]; const auto cols = logits.shape()[1]; std::vector<float> probabilities(logits.numel()); float loss = 0.0f; float weight = 0.0f;
    for (std::size_t i = 0; i < rows; ++i) { float maximum = logits.data()[i * cols]; for (std::size_t j = 1; j < cols; ++j) maximum = std::max(maximum, logits.data()[i * cols + j]); float total = 0.0f; for (std::size_t j = 0; j < cols; ++j) { probabilities[i * cols + j] = std::exp(logits.data()[i * cols + j] - maximum); total += probabilities[i * cols + j]; } const auto target = static_cast<std::size_t>(targets.data()[i]); if (target >= cols) throw std::invalid_argument("masked_cross_entropy: target out of range"); for (std::size_t j = 0; j < cols; ++j) probabilities[i * cols + j] /= total; weight += mask.data()[i]; loss -= mask.data()[i] * std::log(probabilities[i * cols + target]); }
    if (weight == 0.0f) return Tensor::scalar(0.0f, logits.requires_grad());
    loss /= weight; auto result = Tensor::scalar(loss, logits.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{logits.impl_}, [input = logits.impl_, probabilities = std::move(probabilities), targets_data = targets.data(), mask_data = mask.data(), rows, cols, weight](const std::vector<float>& grad) { for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) { const float value = probabilities[i * cols + j] - (j == static_cast<std::size_t>(targets_data[i]) ? 1.0f : 0.0f); accumulate(input, i * cols + j, grad[0] * mask_data[i] * value / weight); } }});
    return result;
}

Tensor batched_masked_cross_entropy(const Tensor& logits, const Tensor& targets, const Tensor& mask) {
    if (logits.shape().size() != 3 || targets.shape().size() != 2 || mask.shape() != targets.shape() || logits.shape()[0] != targets.shape()[0] || logits.shape()[1] != targets.shape()[1] || logits.shape()[2] == 0)
        throw std::invalid_argument("batched_masked_cross_entropy: incompatible shapes");
    const auto batch = logits.shape()[0];
    const auto rows = logits.shape()[1];
    const auto cols = logits.shape()[2];
    const auto total_rows = batch * rows;
    float loss = 0.0f;
    float weight = 0.0f;
    for (std::size_t row = 0; row < total_rows; ++row) {
        const float target_value = targets.data()[row];
        if (!std::isfinite(target_value) || target_value < 0.0f || std::floor(target_value) != target_value || target_value >= static_cast<float>(cols))
            throw std::invalid_argument("batched_masked_cross_entropy: target out of range or non-integral");
    }
    std::vector<float> log_normalizers(logits.requires_grad() ? total_rows : 0, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:loss,weight) if(total_rows >= 8 && cols >= 512)
#endif
    for (std::size_t row = 0; row < total_rows; ++row) {
        const float current_mask = mask.data()[row];
        weight += current_mask;
        if (current_mask == 0.0f) continue;
        const auto base = row * cols;
        const auto target = static_cast<std::size_t>(targets.data()[row]);
        float maximum = logits.data()[base];
        for (std::size_t j = 1; j < cols; ++j) maximum = std::max(maximum, logits.data()[base + j]);
        float denominator = 0.0f;
        for (std::size_t j = 0; j < cols; ++j) denominator += std::exp(logits.data()[base + j] - maximum);
        const float log_normalizer = maximum + std::log(denominator);
        if (logits.requires_grad()) log_normalizers[row] = log_normalizer;
        loss += current_mask * (log_normalizer - logits.data()[base + target]);
    }
    if (weight == 0.0f) return Tensor::scalar(0.0f, logits.requires_grad());
    auto result = Tensor::scalar(loss / weight, logits.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {logits.impl_}, [input = logits.impl_, targets_data = targets.data(), mask_data = mask.data(),
                             log_normalizers = std::move(log_normalizers), total_rows, cols, weight](const std::vector<float>& grad) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(total_rows >= 8 && cols >= 512)
#endif
                for (std::size_t row = 0; row < total_rows; ++row) {
                    const float current_mask = mask_data[row];
                    if (current_mask == 0.0f) continue;
                    const auto base = row * cols;
                    const auto target = static_cast<std::size_t>(targets_data[row]);
                    const float gradient_weight = grad[0] * current_mask / weight;
                    const float log_normalizer = log_normalizers[row];
                    for (std::size_t j = 0; j < cols; ++j) {
                        const float probability = std::exp(input->data[base + j] - log_normalizer) * gradient_weight;
                        accumulate(input, base + j, probability - (j == target ? gradient_weight : 0.0f));
                    }
                }
            }});
    }
    return result;
}

Tensor batched_matmul(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.shape().size() != 3 || (rhs.shape().size() != 2 && rhs.shape().size() != 3)) throw std::invalid_argument("batched_matmul: expected [B,M,K] and [K,N] or [B,K,N]");
    const auto batch = lhs.shape()[0]; const auto rows = lhs.shape()[1]; const auto inner = lhs.shape()[2]; const auto rhs_batch = rhs.shape().size() == 3 ? rhs.shape()[0] : 1; const auto cols = rhs.shape().back();
    if (rhs.shape()[rhs.shape().size() - 2] != inner || (rhs_batch != 1 && rhs_batch != batch)) throw std::invalid_argument("batched_matmul: incompatible shapes");
    std::vector<float> data(batch * rows * cols, 0.0f);
    const float* left_data = lhs.data().data();
    const float* right_data = rhs.data().data();
    float* output_data = data.data();
    if (rows >= 8 && inner == 512 && cols == 30000) {
        batched_matmul_full_tiles<64, 64, 512, 30000>(batch, rows, inner, cols, rhs_batch, left_data, right_data, output_data);
#if defined(__aarch64__)
    } else if (rows >= 4 && rows % 4 == 0 && inner == 512 && cols == 512) {
        batched_matmul_neon_4x16(batch, rows, inner, cols, rhs_batch, left_data, right_data, output_data);
#endif
    } else if (rows >= 16 && inner == 512 && cols >= 6400) {
        batched_matmul_full_tiles<64, 64, 512>(batch, rows, inner, cols, rhs_batch, left_data, right_data, output_data);
    } else if (rows >= 16 && inner == 512 && cols >= 512) {
        batched_matmul_full_tiles<16, 64, 512>(batch, rows, inner, cols, rhs_batch, left_data, right_data, output_data);
    } else if (rows >= 16 && inner >= 512 && cols >= 512) {
        batched_matmul_full_tiles<16, 64>(batch, rows, inner, cols, rhs_batch, left_data, right_data, output_data);
    } else if (rows % 8 == 0 && cols % 8 == 0) {
        batched_matmul_full_tiles<8, 8>(batch, rows, inner, cols, rhs_batch, left_data, right_data, output_data);
    } else {
        constexpr std::size_t fallback_tile = 64;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batch * rows >= 8 && inner >= 64 && cols >= 64)
#endif
        for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) {
            float* output_row = output_data + (b * rows + i) * cols;
            const float* left_row = left_data + (b * rows + i) * inner;
            const float* right_batch_data = right_data + (rhs_batch == 1 ? 0 : b * inner * cols);
            std::size_t column_begin = 0;
            for (; column_begin + fallback_tile <= cols; column_begin += fallback_tile) {
                std::array<float, fallback_tile> accumulators{};
                for (std::size_t k = 0; k < inner; ++k) {
                    const float left_value = left_row[k];
                    const float* right_row = right_batch_data + k * cols + column_begin;
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (std::size_t j = 0; j < fallback_tile; ++j)
                        accumulators[j] += left_value * right_row[j];
                }
                for (std::size_t j = 0; j < fallback_tile; ++j)
                    output_row[column_begin + j] = accumulators[j];
            }
            if (column_begin < cols) {
                for (std::size_t k = 0; k < inner; ++k) {
                    const float left_value = left_row[k];
                    const float* right_row = right_batch_data + k * cols;
                    for (std::size_t j = column_begin; j < cols; ++j)
                        output_row[j] += left_value * right_row[j];
                }
            }
        }
    }
    auto result = make_result({batch, rows, cols}, std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
        {lhs.impl_, rhs.impl_}, [left = lhs.impl_, right = rhs.impl_, batch, rows, inner, cols, rhs_batch](const std::vector<float>& grad) {
            if (left->requires_grad) {
                if (rhs_batch == 1 && batch * rows >= 8 && inner >= 64 && cols >= 64) {
                    accumulate_batched_shared_rhs_input_gradient<4, 8>(
                        batch, rows, inner, cols, right->data.data(), grad.data(), left->grad.data());
                } else {
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) if(batch * rows * inner >= 256 && cols >= 64)
#endif
                    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < inner; ++k) {
                        float value = 0.0f;
                        const auto right_base = (rhs_batch == 1 ? 0 : b * inner * cols) + k * cols;
                        const auto grad_base = (b * rows + i) * cols;
                        for (std::size_t j = 0; j < cols; ++j) value += grad[grad_base + j] * right->data[right_base + j];
                        accumulate(left, (b * rows + i) * inner + k, value);
                    }
                }
            }
            if (right->requires_grad) {
                if (rhs_batch == 1) {
                    if (batch * rows >= 8 && inner >= 64 && cols >= 64) {
                        accumulate_batched_shared_rhs_gradient<128, 64>(
                            batch, rows, inner, cols, left->data.data(), grad.data(), right->grad.data());
                    } else {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batch * rows >= 8 && inner >= 64 && cols >= 64)
#endif
                        for (std::size_t k = 0; k < inner; ++k) for (std::size_t j = 0; j < cols; ++j) {
                            float value = 0.0f;
                            for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i)
                                value += left->data[(b * rows + i) * inner + k] * grad[(b * rows + i) * cols + j];
                            accumulate(right, k * cols + j, value);
                        }
                    }
                } else {
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(static) if(batch * rows >= 8 && inner >= 64 && cols >= 64)
#endif
                    for (std::size_t b = 0; b < batch; ++b) for (std::size_t k = 0; k < inner; ++k) for (std::size_t j = 0; j < cols; ++j) {
                        float value = 0.0f;
                        for (std::size_t i = 0; i < rows; ++i)
                            value += left->data[(b * rows + i) * inner + k] * grad[(b * rows + i) * cols + j];
                        accumulate(right, (b * inner + k) * cols + j, value);
                    }
                }
            }
        }});
    return result;
}

Tensor batched_transpose_2d(const Tensor& value) {
    if (value.shape().size() != 3) throw std::invalid_argument("batched_transpose_2d: expected [B,M,N]");
    const auto batch = value.shape()[0]; const auto rows = value.shape()[1]; const auto cols = value.shape()[2]; std::vector<float> data(value.numel());
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) data[(b * cols + j) * rows + i] = value.data()[(b * rows + i) * cols + j];
    auto result = make_result({batch, cols, rows}, std::move(data), value.requires_grad()); if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, batch, rows, cols](const std::vector<float>& grad) { for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) accumulate(input, (b * rows + i) * cols + j, grad[(b * cols + j) * rows + i]); }}); return result;
}

Tensor batched_add_row_bias(const Tensor& value, const Tensor& bias) {
    if (value.shape().size() != 3 || bias.shape().size() != 1 || value.shape()[2] != bias.shape()[0]) throw std::invalid_argument("batched_add_row_bias: incompatible shapes");
    const auto batch = value.shape()[0]; const auto rows = value.shape()[1]; const auto cols = value.shape()[2]; std::vector<float> data(value.data()); for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) data[(b * rows + i) * cols + j] += bias.data()[j];
    auto result = make_result(value.shape(), std::move(data), value.requires_grad() || bias.requires_grad()); if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_, bias.impl_}, [left = value.impl_, right = bias.impl_, batch, rows, cols](const std::vector<float>& grad) { for (std::size_t i = 0; i < grad.size(); ++i) accumulate(left, i, grad[i]); for (std::size_t j = 0; j < cols; ++j) { float value = 0.0f; for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) value += grad[(b * rows + i) * cols + j]; accumulate(right, j, value); } }}); return result;
}

Tensor batched_softmax_rows(const Tensor& value) {
    if (value.shape().size() != 3) throw std::invalid_argument("batched_softmax_rows: expected [B,M,N]");
    const auto batch = value.shape()[0]; const auto rows = value.shape()[1]; const auto cols = value.shape()[2]; std::vector<float> data(value.numel());
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) { float maximum = value.data()[(b * rows + i) * cols]; for (std::size_t j = 1; j < cols; ++j) maximum = std::max(maximum, value.data()[(b * rows + i) * cols + j]); float total = 0.0f; for (std::size_t j = 0; j < cols; ++j) { data[(b * rows + i) * cols + j] = std::exp(value.data()[(b * rows + i) * cols + j] - maximum); total += data[(b * rows + i) * cols + j]; } for (std::size_t j = 0; j < cols; ++j) data[(b * rows + i) * cols + j] /= total; }
    auto result = make_result(value.shape(), std::move(data), value.requires_grad()); if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, output = result.impl_, batch, rows, cols](const std::vector<float>& grad) { for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) { float dot = 0.0f; for (std::size_t j = 0; j < cols; ++j) dot += grad[(b * rows + i) * cols + j] * output->data[(b * rows + i) * cols + j]; for (std::size_t j = 0; j < cols; ++j) accumulate(input, (b * rows + i) * cols + j, output->data[(b * rows + i) * cols + j] * (grad[(b * rows + i) * cols + j] - dot)); } }}); return result;
}

Tensor batched_causal_softmax_rows(const Tensor& value) {
    if (value.shape().size() != 3 || value.shape()[1] != value.shape()[2] || value.shape()[1] == 0)
        throw std::invalid_argument("batched_causal_softmax_rows: expected [B,T,T]");
    const auto batch = value.shape()[0];
    const auto sequence = value.shape()[1];
    std::vector<float> data(value.numel(), 0.0f);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batch * sequence >= 8 && sequence >= 64)
#endif
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t row = 0; row < sequence; ++row) {
            const auto base = (b * sequence + row) * sequence;
            float maximum = value.data()[base];
            for (std::size_t column = 1; column <= row; ++column)
                maximum = std::max(maximum, value.data()[base + column]);
            float denominator = 0.0f;
            for (std::size_t column = 0; column <= row; ++column) {
                data[base + column] = std::exp(value.data()[base + column] - maximum);
                denominator += data[base + column];
            }
            for (std::size_t column = 0; column <= row; ++column) data[base + column] /= denominator;
        }
    }
    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad())
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_},
            [input = value.impl_, output = result.impl_, batch, sequence](const std::vector<float>& grad) {
                for (std::size_t b = 0; b < batch; ++b) {
                    for (std::size_t row = 0; row < sequence; ++row) {
                        const auto base = (b * sequence + row) * sequence;
                        float dot = 0.0f;
                        for (std::size_t column = 0; column <= row; ++column)
                            dot += grad[base + column] * output->data[base + column];
                        for (std::size_t column = 0; column <= row; ++column)
                            accumulate(input, base + column, output->data[base + column] * (grad[base + column] - dot));
                    }
                }
            }});
    return result;
}

Tensor batched_causal_attention(const Tensor& query, const Tensor& key, const Tensor& value, float scale) {
    if (query.shape().size() != 3 || key.shape().size() != 3 || value.shape().size() != 3 ||
        query.shape()[0] != key.shape()[0] || query.shape()[0] != value.shape()[0] ||
        query.shape()[1] == 0 || query.shape()[1] != key.shape()[1] || query.shape()[1] != value.shape()[1] ||
        query.shape()[2] == 0 || query.shape()[2] != key.shape()[2] || value.shape()[2] == 0 ||
        !std::isfinite(scale) || scale <= 0.0f)
        throw std::invalid_argument("batched_causal_attention: incompatible shapes or scale");
    const auto batch = query.shape()[0];
    const auto sequence = query.shape()[1];
    const auto query_dimension = query.shape()[2];
    const auto value_dimension = value.shape()[2];
    const auto triangle_per_batch = sequence * (sequence + 1) / 2;
    const auto keys_transposed = batched_transpose_2d(key);
    const auto scaled_scores = batched_matmul(query, keys_transposed) * scale;
    const auto probabilities = batched_causal_softmax_rows(scaled_scores);
    auto result = batched_matmul(probabilities, value);
    if (!result.requires_grad()) return result;

    auto probability_impl = probabilities.impl_;
    result.impl_->node.reset();
    probability_impl->node.reset();
    probability_impl->grad.clear();
    probability_impl->requires_grad = false;
    std::vector<float> packed_probabilities(batch * triangle_per_batch);
    for (std::size_t b = 0; b < batch; ++b)
        for (std::size_t row = 0; row < sequence; ++row)
            std::copy_n(probability_impl->data.begin() + static_cast<std::ptrdiff_t>((b * sequence + row) * sequence),
                        row + 1, packed_probabilities.begin() + static_cast<std::ptrdiff_t>(b * triangle_per_batch + row * (row + 1) / 2));
    probability_impl->data = std::move(packed_probabilities);
    probability_impl->shape = {batch, triangle_per_batch};
    result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
        {query.impl_, key.impl_, value.impl_},
        [q = query.impl_, k = key.impl_, v = value.impl_, p = std::move(probability_impl),
         batch, sequence, query_dimension, value_dimension, triangle_per_batch, scale](const std::vector<float>& grad) {
            std::vector<float> score_grad(batch * triangle_per_batch, 0.0f);
            std::vector<float> query_grad(batch * sequence * query_dimension, 0.0f);
#ifdef _OPENMP
#pragma omp parallel if(batch * sequence >= 8 && query_dimension >= 64)
#endif
            {
                std::vector<float> probability_grad(sequence);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
                for (std::size_t b = 0; b < batch; ++b) {
                    for (std::size_t row = 0; row < sequence; ++row) {
                        const auto probability_base = b * triangle_per_batch + row * (row + 1) / 2;
                        const auto output_base = (b * sequence + row) * value_dimension;
                        float dot = 0.0f;
                        for (std::size_t column = 0; column <= row; ++column) {
                            const auto value_base = (b * sequence + column) * value_dimension;
                            float value_dot = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+:value_dot)
#endif
                            for (std::size_t dimension = 0; dimension < value_dimension; ++dimension)
                                value_dot += grad[output_base + dimension] * v->data[value_base + dimension];
                            probability_grad[column] = value_dot;
                            dot += p->data[probability_base + column] * value_dot;
                        }
                        const auto score_base = b * triangle_per_batch + row * (row + 1) / 2;
                        const auto query_base = (b * sequence + row) * query_dimension;
                        for (std::size_t column = 0; column <= row; ++column) {
                            const float probability = p->data[probability_base + column];
                            const float current_score_grad = probability * (probability_grad[column] - dot);
                            score_grad[score_base + column] = current_score_grad;
                            const auto key_base = (b * sequence + column) * query_dimension;
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (std::size_t dimension = 0; dimension < query_dimension; ++dimension)
                                query_grad[query_base + dimension] += scale * current_score_grad * k->data[key_base + dimension];
                        }
                    }
                }
            }
            std::vector<float> key_grad(batch * sequence * query_dimension, 0.0f);
            std::vector<float> value_grad(batch * sequence * value_dimension, 0.0f);
#ifdef _OPENMP
#pragma omp parallel if(batch * sequence >= 8 && query_dimension >= 64)
#endif
            {
                std::vector<float> key_accumulator(query_dimension);
                std::vector<float> value_accumulator(value_dimension);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
                for (std::size_t b = 0; b < batch; ++b)
                    for (std::size_t column = 0; column < sequence; ++column) {
                        std::fill(key_accumulator.begin(), key_accumulator.end(), 0.0f);
                        std::fill(value_accumulator.begin(), value_accumulator.end(), 0.0f);
                        for (std::size_t row = column; row < sequence; ++row) {
                            const auto score_base = b * triangle_per_batch + row * (row + 1) / 2;
                            const auto query_base = (b * sequence + row) * query_dimension;
                            const auto probability_base = b * triangle_per_batch + row * (row + 1) / 2;
                            const auto output_base = (b * sequence + row) * value_dimension;
                            const float current_score_grad = score_grad[score_base + column];
                            const float probability = p->data[probability_base + column];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (std::size_t dimension = 0; dimension < query_dimension; ++dimension)
                                key_accumulator[dimension] += current_score_grad * q->data[query_base + dimension];
#ifdef _OPENMP
#pragma omp simd
#endif
                            for (std::size_t dimension = 0; dimension < value_dimension; ++dimension)
                                value_accumulator[dimension] += probability * grad[output_base + dimension];
                        }
                        const auto output_base = (b * sequence + column) * query_dimension;
                        const auto value_base = (b * sequence + column) * value_dimension;
                        for (std::size_t dimension = 0; dimension < query_dimension; ++dimension)
                            key_grad[output_base + dimension] = scale * key_accumulator[dimension];
                        for (std::size_t dimension = 0; dimension < value_dimension; ++dimension)
                            value_grad[value_base + dimension] = value_accumulator[dimension];
                    }
            }
            for (std::size_t i = 0; i < query_grad.size(); ++i) accumulate(q, i, query_grad[i]);
            for (std::size_t i = 0; i < key_grad.size(); ++i) accumulate(k, i, key_grad[i]);
            for (std::size_t i = 0; i < value_grad.size(); ++i) accumulate(v, i, value_grad[i]);
        }});
    return result;
}

Tensor batched_rms_norm_rows(const Tensor& value, float epsilon) {
    if (value.shape().size() != 3 || epsilon <= 0.0f) throw std::invalid_argument("batched_rms_norm_rows: expected [B,M,N]");
    const auto batch = value.shape()[0]; const auto rows = value.shape()[1]; const auto cols = value.shape()[2]; std::vector<float> data(value.numel()); std::vector<float> inverse(batch * rows);
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) { float square = 0.0f; for (std::size_t j = 0; j < cols; ++j) square += value.data()[(b * rows + i) * cols + j] * value.data()[(b * rows + i) * cols + j]; inverse[b * rows + i] = 1.0f / std::sqrt(square / static_cast<float>(cols) + epsilon); for (std::size_t j = 0; j < cols; ++j) data[(b * rows + i) * cols + j] = value.data()[(b * rows + i) * cols + j] * inverse[b * rows + i]; }
    auto result = make_result(value.shape(), std::move(data), value.requires_grad()); if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{value.impl_}, [input = value.impl_, inverse = std::move(inverse), batch, rows, cols](const std::vector<float>& grad) { for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) { float dot = 0.0f; for (std::size_t j = 0; j < cols; ++j) dot += grad[(b * rows + i) * cols + j] * input->data[(b * rows + i) * cols + j]; for (std::size_t j = 0; j < cols; ++j) accumulate(input, (b * rows + i) * cols + j, inverse[b * rows + i] * grad[(b * rows + i) * cols + j] - input->data[(b * rows + i) * cols + j] * dot * inverse[b * rows + i] * inverse[b * rows + i] * inverse[b * rows + i] / static_cast<float>(cols)); } }}); return result;
}

Tensor route_mix(const std::vector<Tensor>& expert_outputs, const Tensor& probabilities) {
    if (expert_outputs.empty() || probabilities.shape().size() != 2) throw std::invalid_argument("route_mix: expected experts and [tokens, experts]");
    const auto tokens = probabilities.shape()[0];
    const auto experts = probabilities.shape()[1];
    if (experts != expert_outputs.size()) throw std::invalid_argument("route_mix: expert count mismatch");
    const auto output_shape = expert_outputs.front().shape();
    if (output_shape.size() != 2 || output_shape[0] != tokens) throw std::invalid_argument("route_mix: expert output shape mismatch");
    const auto hidden = output_shape[1];
    for (const auto& output : expert_outputs) if (output.shape() != output_shape) throw std::invalid_argument("route_mix: expert outputs must share shape");
    std::vector<float> data(tokens * hidden, 0.0f);
    for (std::size_t token = 0; token < tokens; ++token) for (std::size_t expert = 0; expert < experts; ++expert) for (std::size_t dimension = 0; dimension < hidden; ++dimension) data[token * hidden + dimension] += probabilities.data()[token * experts + expert] * expert_outputs[expert].data()[token * hidden + dimension];
    std::vector<std::shared_ptr<Tensor::Impl>> parents;
    parents.reserve(experts + 1);
    std::vector<std::shared_ptr<Tensor::Impl>> output_impls;
    output_impls.reserve(experts);
    for (const auto& output : expert_outputs) {
        parents.push_back(output.impl_);
        output_impls.push_back(output.impl_);
    }
    parents.push_back(probabilities.impl_);
    auto result = make_result(output_shape, std::move(data), probabilities.requires_grad());
    for (const auto& output : expert_outputs) result.impl_->requires_grad = result.impl_->requires_grad || output.requires_grad();
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
        std::move(parents), [outputs = std::move(output_impls), probability = probabilities.impl_, tokens, experts, hidden](const std::vector<float>& grad) {
        for (std::size_t token = 0; token < tokens; ++token) for (std::size_t expert = 0; expert < experts; ++expert) {
            float probability_gradient = 0.0f;
            for (std::size_t dimension = 0; dimension < hidden; ++dimension) {
                const auto index = token * hidden + dimension;
                accumulate(outputs[expert], index, grad[index] * probability->data[token * experts + expert]);
                probability_gradient += grad[index] * outputs[expert]->data[index];
            }
            accumulate(probability, token * experts + expert, probability_gradient);
        }
    }});
    return result;
}

Tensor rotary_position_embedding(const Tensor& value, float base) {
    const auto rank = value.shape().size();
    if ((rank != 2 && rank != 3) || !std::isfinite(base) || base <= 1.0f)
        throw std::invalid_argument("rotary_position_embedding: expected [S,D] or [B,S,D] and base > 1");
    const auto features = value.shape().back();
    const auto sequence = value.shape()[rank - 2];
    const auto batches = rank == 3 ? value.shape()[0] : 1;
    if (features == 0 || sequence == 0)
        throw std::invalid_argument("rotary_position_embedding: sequence and feature dimensions must be positive");

    std::vector<float> data(value.data());
    const auto pairs = features / 2;
    std::vector<float> inverse_frequencies(pairs);
    for (std::size_t pair = 0; pair < pairs; ++pair)
        inverse_frequencies[pair] = std::pow(base, -2.0f * static_cast<float>(pair) / static_cast<float>(features));
    std::vector<float> cosines(sequence * pairs);
    std::vector<float> sines(sequence * pairs);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(sequence * pairs >= 256)
#endif
    for (std::size_t position = 0; position < sequence; ++position) {
        for (std::size_t pair = 0; pair < pairs; ++pair) {
            const float angle = static_cast<float>(position) * inverse_frequencies[pair];
            const auto table_index = position * pairs + pair;
            cosines[table_index] = std::cos(angle);
            sines[table_index] = std::sin(angle);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batches * sequence >= 8 && features >= 64)
#endif
    for (std::size_t batch = 0; batch < batches; ++batch) {
        for (std::size_t position = 0; position < sequence; ++position) {
            const auto row = (batch * sequence + position) * features;
            const auto table_row = position * pairs;
            for (std::size_t pair = 0; pair < pairs; ++pair) {
                const float cosine = cosines[table_row + pair];
                const float sine = sines[table_row + pair];
                const float even = value.data()[row + 2 * pair];
                const float odd = value.data()[row + 2 * pair + 1];
                data[row + 2 * pair] = even * cosine - odd * sine;
                data[row + 2 * pair + 1] = even * sine + odd * cosine;
            }
        }
    }

    auto result = make_result(value.shape(), std::move(data), value.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {value.impl_}, [input = value.impl_, batches, sequence, features, pairs,
                            cosines = std::move(cosines), sines = std::move(sines)](const std::vector<float>& grad) {
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if(batches * sequence >= 8 && features >= 64)
#endif
                for (std::size_t batch = 0; batch < batches; ++batch) {
                    for (std::size_t position = 0; position < sequence; ++position) {
                        const auto row = (batch * sequence + position) * features;
                        const auto table_row = position * pairs;
                        for (std::size_t pair = 0; pair < pairs; ++pair) {
                            const float cosine = cosines[table_row + pair];
                            const float sine = sines[table_row + pair];
                            const float even_grad = grad[row + 2 * pair];
                            const float odd_grad = grad[row + 2 * pair + 1];
                            accumulate(input, row + 2 * pair, even_grad * cosine + odd_grad * sine);
                            accumulate(input, row + 2 * pair + 1, -even_grad * sine + odd_grad * cosine);
                        }
                        if (features % 2 != 0)
                            accumulate(input, row + features - 1, grad[row + features - 1]);
                    }
                }
            }});
    }
    return result;
}

Tensor mean_squared_error(const Tensor& prediction, const Tensor& target) {
    check_same_shape(prediction, target, "mean_squared_error");
    float loss = 0.0f;
    for (std::size_t i = 0; i < prediction.numel(); ++i) {
        const float delta = prediction.data()[i] - target.data()[i];
        loss += delta * delta;
    }
    loss /= static_cast<float>(prediction.numel());
    auto result = Tensor::scalar(loss, prediction.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {prediction.impl_}, [input = prediction.impl_, target_data = target.data()](const std::vector<float>& grad) {
                const float factor = 2.0f / static_cast<float>(input->data.size());
                for (std::size_t i = 0; i < input->data.size(); ++i) accumulate(input, i, grad[0] * factor * (input->data[i] - target_data[i]));
            }});
    }
    return result;
}

} // namespace nism
