#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nism {

class Tensor {
public:
    struct Impl;

    Tensor() = default;
    explicit Tensor(std::vector<std::size_t> shape, bool requires_grad = false);
    Tensor(std::vector<std::size_t> shape, std::vector<float> data, bool requires_grad = false);

    [[nodiscard]] const std::vector<std::size_t>& shape() const;
    [[nodiscard]] std::size_t numel() const;
    [[nodiscard]] bool requires_grad() const;
    [[nodiscard]] bool defined() const noexcept;
    void set_requires_grad(bool value);

    [[nodiscard]] const std::vector<float>& data() const;
    [[nodiscard]] std::vector<float>& data();
    [[nodiscard]] const std::vector<float>& grad() const;
    [[nodiscard]] std::vector<float>& grad();

    void zero_grad();
    void backward(bool accumulate = false);
    [[nodiscard]] float item() const;
    [[nodiscard]] std::string repr() const;

    static Tensor scalar(float value, bool requires_grad = false);
    static Tensor zeros(std::vector<std::size_t> shape, bool requires_grad = false);
    static Tensor ones(std::vector<std::size_t> shape, bool requires_grad = false);
    static Tensor full(std::vector<std::size_t> shape, float value, bool requires_grad = false);
    static Tensor randn(std::vector<std::size_t> shape, float scale = 1.0f, bool requires_grad = false);

    friend Tensor operator+(const Tensor& lhs, const Tensor& rhs);
    friend Tensor operator-(const Tensor& lhs, const Tensor& rhs);
    friend Tensor operator*(const Tensor& lhs, const Tensor& rhs);
    friend Tensor operator*(const Tensor& lhs, float rhs);
    friend Tensor operator*(float lhs, const Tensor& rhs);
    friend Tensor embedding_lookup(const Tensor& token_ids, const Tensor& weights);
    friend Tensor sum_all(const Tensor& value);
    friend Tensor reshape(const Tensor& value, std::vector<std::size_t> shape);
    friend Tensor matmul(const Tensor& lhs, const Tensor& rhs);
    friend Tensor gather_rows(const Tensor& matrix, const std::vector<std::size_t>& indices);
    friend Tensor scatter_rows(const Tensor& compact, const std::vector<std::size_t>& indices, std::size_t row_count);
    friend Tensor add_row_bias(const Tensor& matrix, const Tensor& bias);
    friend Tensor relu(const Tensor& value);
    friend Tensor sigmoid(const Tensor& value);
    friend Tensor exp(const Tensor& value);
    friend Tensor transpose_2d(const Tensor& value);
    friend Tensor softmax_rows(const Tensor& value);
    friend Tensor causal_softmax_rows(const Tensor& value);
    friend Tensor causal_attention(const Tensor& query, const Tensor& key, const Tensor& value, float scale);
    friend Tensor cross_entropy(const Tensor& logits, const Tensor& targets);
    friend Tensor masked_cross_entropy(const Tensor& logits, const Tensor& targets, const Tensor& mask);
    friend Tensor batched_masked_cross_entropy(const Tensor& logits, const Tensor& targets, const Tensor& mask);
    friend Tensor rms_norm_rows(const Tensor& value, float epsilon);
    friend Tensor batched_matmul(const Tensor& lhs, const Tensor& rhs);
    friend Tensor batched_transpose_2d(const Tensor& value);
    friend Tensor batched_add_row_bias(const Tensor& value, const Tensor& bias);
    friend Tensor batched_softmax_rows(const Tensor& value);
    friend Tensor batched_causal_softmax_rows(const Tensor& value);
    friend Tensor batched_causal_attention(const Tensor& query, const Tensor& key, const Tensor& value, float scale);
    friend Tensor batched_rms_norm_rows(const Tensor& value, float epsilon);
    friend Tensor rotary_position_embedding(const Tensor& value, float base);
    friend Tensor route_mix(const std::vector<Tensor>& expert_outputs, const Tensor& probabilities);
    friend Tensor mean_squared_error(const Tensor& prediction, const Tensor& target);

    explicit Tensor(std::shared_ptr<Impl> impl);

private:
    std::shared_ptr<Impl> impl_;

    void require_defined() const;
};

Tensor matmul(const Tensor& lhs, const Tensor& rhs);
Tensor embedding_lookup(const Tensor& token_ids, const Tensor& weights);
Tensor sum_all(const Tensor& value);
Tensor reshape(const Tensor& value, std::vector<std::size_t> shape);
Tensor gather_rows(const Tensor& matrix, const std::vector<std::size_t>& indices);
Tensor scatter_rows(const Tensor& compact, const std::vector<std::size_t>& indices, std::size_t row_count);
Tensor add_row_bias(const Tensor& matrix, const Tensor& bias);
Tensor relu(const Tensor& value);
Tensor sigmoid(const Tensor& value);
Tensor exp(const Tensor& value);
Tensor transpose_2d(const Tensor& value);
Tensor softmax_rows(const Tensor& value);
Tensor causal_softmax_rows(const Tensor& value);
Tensor causal_attention(const Tensor& query, const Tensor& key, const Tensor& value, float scale);
Tensor cross_entropy(const Tensor& logits, const Tensor& targets);
Tensor masked_cross_entropy(const Tensor& logits, const Tensor& targets, const Tensor& mask);
Tensor batched_masked_cross_entropy(const Tensor& logits, const Tensor& targets, const Tensor& mask);
Tensor rms_norm_rows(const Tensor& value, float epsilon = 1e-5f);
Tensor batched_matmul(const Tensor& lhs, const Tensor& rhs);
Tensor batched_transpose_2d(const Tensor& value);
Tensor batched_add_row_bias(const Tensor& value, const Tensor& bias);
Tensor batched_softmax_rows(const Tensor& value);
Tensor batched_causal_softmax_rows(const Tensor& value);
Tensor batched_causal_attention(const Tensor& query, const Tensor& key, const Tensor& value, float scale);
Tensor batched_rms_norm_rows(const Tensor& value, float epsilon = 1e-5f);
Tensor rotary_position_embedding(const Tensor& value, float base = 10000.0f);
Tensor route_mix(const std::vector<Tensor>& expert_outputs, const Tensor& probabilities);
Tensor mean_squared_error(const Tensor& prediction, const Tensor& target);

} // namespace nism
