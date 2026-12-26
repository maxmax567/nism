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

    [[nodiscard]] const std::vector<float>& data() const;
    [[nodiscard]] std::vector<float>& data();
    [[nodiscard]] const std::vector<float>& grad() const;
    [[nodiscard]] std::vector<float>& grad();

    void zero_grad();
    void backward();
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
    friend Tensor matmul(const Tensor& lhs, const Tensor& rhs);
    friend Tensor add_row_bias(const Tensor& matrix, const Tensor& bias);
    friend Tensor relu(const Tensor& value);
    friend Tensor mean_squared_error(const Tensor& prediction, const Tensor& target);

    explicit Tensor(std::shared_ptr<Impl> impl);

private:
    std::shared_ptr<Impl> impl_;

    void require_defined() const;
};

Tensor matmul(const Tensor& lhs, const Tensor& rhs);
Tensor add_row_bias(const Tensor& matrix, const Tensor& bias);
Tensor relu(const Tensor& value);
Tensor mean_squared_error(const Tensor& prediction, const Tensor& target);

} // namespace nism
