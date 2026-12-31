#pragma once

#include "nism/tensor.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nism {

struct NamedParameter {
    std::string name;
    Tensor tensor;
};

class Module {
public:
    virtual ~Module() = default;
    [[nodiscard]] virtual Tensor forward(const Tensor& input) const = 0;
    [[nodiscard]] virtual bool supports_batched_forward() const noexcept { return false; }
    [[nodiscard]] virtual Tensor forward_batched(const Tensor& input) const { return forward(input); }
    [[nodiscard]] virtual std::vector<NamedParameter> named_parameters() const = 0;
    [[nodiscard]] virtual Tensor auxiliary_loss() const { return Tensor::scalar(0.0f); }
    [[nodiscard]] std::vector<Tensor> parameters() const;
    [[nodiscard]] std::vector<Tensor> trainable_parameters() const;
};

class Linear final : public Module {
public:
    Linear(std::size_t input_features, std::size_t output_features);
    [[nodiscard]] Tensor forward(const Tensor& input) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
    [[nodiscard]] std::vector<Tensor> parameters() const;
    Tensor& weight() noexcept { return weight_; }
    Tensor& bias() noexcept { return bias_; }
    const Tensor& weight() const noexcept { return weight_; }
    const Tensor& bias() const noexcept { return bias_; }
private:
    Tensor weight_;
    Tensor bias_;
};

class Sequential final : public Module {
public:
    Sequential() = default;
    explicit Sequential(std::vector<std::shared_ptr<Module>> modules);

    void add(std::shared_ptr<Module> module);
    [[nodiscard]] std::size_t size() const noexcept { return modules_.size(); }
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;

private:
    std::vector<std::shared_ptr<Module>> modules_;
};

class SGD {
public:
    SGD(std::vector<Tensor> parameters, float learning_rate);
    void step();
    void zero_grad();
private:
    std::vector<Tensor> parameters_;
    float learning_rate_;
};

class AdamW {
public:
    AdamW(std::vector<Tensor> parameters, float learning_rate = 1e-3f,
          float beta1 = 0.9f, float beta2 = 0.999f, float epsilon = 1e-8f,
          float weight_decay = 1e-2f);
    void step();
    void zero_grad();
    [[nodiscard]] std::size_t step_count() const noexcept { return step_count_; }
    void set_step_count(std::size_t value) noexcept { step_count_ = value; }

    struct State {
        std::vector<float> first_moment;
        std::vector<float> second_moment;
    };
    [[nodiscard]] const std::vector<State>& states() const noexcept { return states_; }
    void load_states(std::vector<State> states, std::size_t step_count);

private:
    std::vector<Tensor> parameters_;
    std::vector<State> states_;
    float learning_rate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weight_decay_;
    std::size_t step_count_ = 0;
};

void save_checkpoint(const std::string& path, const Module& module, const AdamW* optimizer = nullptr);
void load_checkpoint(const std::string& path, Module& module, AdamW* optimizer = nullptr);

} // namespace nism
