#pragma once

#include "nism/training.hpp"

namespace nism {

class Embedding final : public Module {
public:
    Embedding(std::size_t vocabulary_size, std::size_t embedding_dimension);
    [[nodiscard]] Tensor forward(const Tensor& token_ids) const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
    Tensor& weight() noexcept { return weight_; }
    const Tensor& weight() const noexcept { return weight_; }
private:
    Tensor weight_;
    std::size_t vocabulary_size_;
};

class GELU final : public Module {
public:
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override { return {}; }
};

class RMSNorm final : public Module {
public:
    explicit RMSNorm(float epsilon = 1e-5f) : epsilon_(epsilon) {}
    [[nodiscard]] Tensor forward(const Tensor& input) const override { return rms_norm_rows(input, epsilon_); }
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override { return {}; }
private:
    float epsilon_;
};

class SwiGLU final : public Module {
public:
    SwiGLU(std::size_t input_dimension, std::size_t hidden_dimension);
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] Tensor forward_batched(const Tensor& input) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
private:
    Linear gate_;
    Linear value_;
    Linear output_;
};

class CausalSelfAttention final : public Module {
public:
    CausalSelfAttention(std::size_t embedding_dimension, std::size_t head_dimension, bool use_rotary = false);
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] Tensor forward_batched(const Tensor& input) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
private:
    Linear query_;
    Linear key_;
    Linear value_;
    Linear output_;
    float scale_;
    bool use_rotary_;
};

class TransformerBlock final : public Module {
public:
    TransformerBlock(std::size_t embedding_dimension, std::size_t feedforward_dimension);
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] Tensor forward_batched(const Tensor& input) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
private:
    CausalSelfAttention attention_;
    RMSNorm attention_norm_;
    RMSNorm feedforward_norm_;
    SwiGLU feedforward_;
};

class LanguageModel final : public Module {
public:
    LanguageModel(std::size_t vocabulary_size, std::size_t embedding_dimension,
                  std::size_t feedforward_dimension, std::size_t layers = 1);
    [[nodiscard]] Tensor forward(const Tensor& token_ids) const override;
    [[nodiscard]] bool supports_batched_forward() const noexcept override { return true; }
    [[nodiscard]] Tensor forward_batched(const Tensor& token_ids) const override;
    [[nodiscard]] std::vector<Tensor> forward_batch(const Tensor& token_ids) const;
    [[nodiscard]] Tensor logits(const Tensor& token_ids) const { return forward(token_ids); }
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return vocabulary_size_; }
private:
    Embedding embedding_;
    std::vector<std::shared_ptr<TransformerBlock>> blocks_;
    Linear language_head_;
    std::size_t vocabulary_size_;
};

} // namespace nism
