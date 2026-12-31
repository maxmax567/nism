#include "nism/tensor.hpp"

#include <algorithm>
#include <cmath>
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
        .grad = std::vector<float>(count, 0.0f),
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

} // namespace

Tensor::Tensor(std::vector<std::size_t> shape, bool requires_grad)
    : impl_(std::make_shared<Impl>(Impl{
          .shape = std::move(shape),
          .data = {},
          .grad = {},
          .requires_grad = requires_grad,
          .node = nullptr,
      })) {
    impl_->data.resize(shape_numel(impl_->shape), 0.0f);
    impl_->grad.resize(impl_->data.size(), 0.0f);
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
    impl_->grad.resize(impl_->data.size(), 0.0f);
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
    if (!value) {
        std::fill(impl_->grad.begin(), impl_->grad.end(), 0.0f);
        impl_->node.reset();
    }
}
const std::vector<float>& Tensor::data() const { require_defined(); return impl_->data; }
std::vector<float>& Tensor::data() { require_defined(); return impl_->data; }
const std::vector<float>& Tensor::grad() const { require_defined(); return impl_->grad; }
std::vector<float>& Tensor::grad() { require_defined(); return impl_->grad; }

void Tensor::zero_grad() {
    require_defined();
    std::fill(impl_->grad.begin(), impl_->grad.end(), 0.0f);
}

void Tensor::backward(bool accumulate) {
    require_defined();
    if (numel() != 1) throw std::invalid_argument("Tensor::backward requires a scalar tensor");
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
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t k = 0; k < inner; ++k)
            for (std::size_t j = 0; j < cols; ++j)
                data[i * cols + j] += lhs.data()[i * inner + k] * rhs.data()[k * cols + j];
    auto result = make_result({rows, cols}, std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) {
        result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{
            {lhs.impl_, rhs.impl_}, [left = lhs.impl_, right = rhs.impl_, rows, inner, cols](const std::vector<float>& grad) {
                for (std::size_t i = 0; i < rows; ++i) {
                    for (std::size_t k = 0; k < inner; ++k) {
                        float value = 0.0f;
                        for (std::size_t j = 0; j < cols; ++j) value += grad[i * cols + j] * right->data[k * cols + j];
                        accumulate(left, i * inner + k, value);
                    }
                }
                for (std::size_t k = 0; k < inner; ++k) {
                    for (std::size_t j = 0; j < cols; ++j) {
                        float value = 0.0f;
                        for (std::size_t i = 0; i < rows; ++i) value += left->data[i * inner + k] * grad[i * cols + j];
                        accumulate(right, k * cols + j, value);
                    }
                }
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
    if (logits.shape().size() != 3 || targets.shape().size() != 2 || mask.shape() != targets.shape() || logits.shape()[0] != targets.shape()[0] || logits.shape()[1] != targets.shape()[1]) throw std::invalid_argument("batched_masked_cross_entropy: incompatible shapes");
    const auto batch = logits.shape()[0]; const auto rows = logits.shape()[1]; const auto cols = logits.shape()[2]; std::vector<float> probabilities(logits.numel()); float loss = 0.0f; float weight = 0.0f;
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) { const auto base = (b * rows + i) * cols; float maximum = logits.data()[base]; for (std::size_t j = 1; j < cols; ++j) maximum = std::max(maximum, logits.data()[base + j]); float total = 0.0f; for (std::size_t j = 0; j < cols; ++j) { probabilities[base + j] = std::exp(logits.data()[base + j] - maximum); total += probabilities[base + j]; } const auto target = static_cast<std::size_t>(targets.data()[b * rows + i]); if (target >= cols) throw std::invalid_argument("batched_masked_cross_entropy: target out of range"); for (std::size_t j = 0; j < cols; ++j) probabilities[base + j] /= total; const float current_mask = mask.data()[b * rows + i]; weight += current_mask; loss -= current_mask * std::log(probabilities[base + target]); }
    if (weight == 0.0f) return Tensor::scalar(0.0f, logits.requires_grad());
    loss /= weight; auto result = Tensor::scalar(loss, logits.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{logits.impl_}, [input = logits.impl_, probabilities = std::move(probabilities), targets_data = targets.data(), mask_data = mask.data(), batch, rows, cols, weight](const std::vector<float>& grad) { for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t j = 0; j < cols; ++j) { const auto target = static_cast<std::size_t>(targets_data[b * rows + i]); const float value = probabilities[(b * rows + i) * cols + j] - (j == target ? 1.0f : 0.0f); accumulate(input, (b * rows + i) * cols + j, grad[0] * mask_data[b * rows + i] * value / weight); } }});
    return result;
}

Tensor batched_matmul(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.shape().size() != 3 || (rhs.shape().size() != 2 && rhs.shape().size() != 3)) throw std::invalid_argument("batched_matmul: expected [B,M,K] and [K,N] or [B,K,N]");
    const auto batch = lhs.shape()[0]; const auto rows = lhs.shape()[1]; const auto inner = lhs.shape()[2]; const auto rhs_batch = rhs.shape().size() == 3 ? rhs.shape()[0] : 1; const auto cols = rhs.shape().back();
    if (rhs.shape()[rhs.shape().size() - 2] != inner || (rhs_batch != 1 && rhs_batch != batch)) throw std::invalid_argument("batched_matmul: incompatible shapes");
    std::vector<float> data(batch * rows * cols, 0.0f);
    for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < inner; ++k) for (std::size_t j = 0; j < cols; ++j) data[(b * rows + i) * cols + j] += lhs.data()[(b * rows + i) * inner + k] * rhs.data()[((rhs_batch == 1 ? 0 : b) * inner + k) * cols + j];
    auto result = make_result({batch, rows, cols}, std::move(data), lhs.requires_grad() || rhs.requires_grad());
    if (result.requires_grad()) result.impl_->node = std::make_shared<AutogradNode>(AutogradNode{{lhs.impl_, rhs.impl_}, [left = lhs.impl_, right = rhs.impl_, batch, rows, inner, cols, rhs_batch](const std::vector<float>& grad) { for (std::size_t b = 0; b < batch; ++b) for (std::size_t i = 0; i < rows; ++i) for (std::size_t k = 0; k < inner; ++k) { float value = 0.0f; for (std::size_t j = 0; j < cols; ++j) value += grad[(b * rows + i) * cols + j] * right->data[((rhs_batch == 1 ? 0 : b) * inner + k) * cols + j]; accumulate(left, (b * rows + i) * inner + k, value); } for (std::size_t b = 0; b < batch; ++b) for (std::size_t k = 0; k < inner; ++k) for (std::size_t j = 0; j < cols; ++j) { float value = 0.0f; for (std::size_t i = 0; i < rows; ++i) value += left->data[(b * rows + i) * inner + k] * grad[(b * rows + i) * cols + j]; accumulate(right, ((rhs_batch == 1 ? 0 : b) * inner + k) * cols + j, value); } }});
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
