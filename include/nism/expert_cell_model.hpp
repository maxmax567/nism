#pragma once

#include "nism/experts.hpp"
#include "nism/language_model.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace nism {

struct Nism100MConfig {
    std::size_t vocabulary_size = 30000;
    std::size_t hidden_dimension = 512;
    std::size_t attention_layers = 8;
    std::size_t router_hidden_dimension = 2048;
    std::size_t expert_hidden_dimension = 6400;
    float capacity_factor = 1.25f;
};

class ExpertCell final : public Module {
public:
    ExpertCell(std::size_t hidden_dimension, std::size_t expert_hidden_dimension);
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;

private:
    SwiGLU first_;
    SwiGLU second_;
};

class Nism100M final : public Module {
public:
    explicit Nism100M(Nism100MConfig config = {});

    [[nodiscard]] Tensor forward(const Tensor& token_ids) const override;
    [[nodiscard]] bool supports_batched_forward() const noexcept override { return true; }
    [[nodiscard]] Tensor forward_batched(const Tensor& token_ids) const override;
    [[nodiscard]] Tensor auxiliary_loss() const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
    [[nodiscard]] std::size_t parameter_count() const;
    [[nodiscard]] static std::size_t expected_parameter_count(const Nism100MConfig& config = {});
    [[nodiscard]] const Nism100MConfig& config() const noexcept { return config_; }
    [[nodiscard]] ExpertCellBank& expert_bank() noexcept { return expert_bank_; }
    [[nodiscard]] const ExpertCellBank& expert_bank() const noexcept { return expert_bank_; }

private:
    Nism100MConfig config_;
    Embedding embedding_;
    std::vector<std::shared_ptr<CausalSelfAttention>> attention_blocks_;
    ExpertCellBank expert_bank_;
    Linear language_head_;
};

} // namespace nism
