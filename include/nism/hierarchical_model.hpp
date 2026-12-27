#pragma once

#include "nism/experts.hpp"
#include "nism/language_model.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace nism {

class HierarchicalLanguageModel final : public Module {
public:
    HierarchicalLanguageModel(std::size_t vocabulary_size,
                              std::size_t embedding_dimension,
                              std::size_t feedforward_dimension,
                              std::size_t layers = 1,
                              std::size_t math_feedforward_dimension = 0);

    [[nodiscard]] Tensor forward(const Tensor& token_ids) const override;
    [[nodiscard]] Tensor forward_batched(const Tensor& token_ids) const;
    [[nodiscard]] std::vector<Tensor> forward_batch(const Tensor& token_ids) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;

    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return vocabulary_size_; }
    [[nodiscard]] std::size_t embedding_dimension() const noexcept { return embedding_dimension_; }
    [[nodiscard]] ExpertCellBank& main_bank() noexcept { return *main_bank_; }
    [[nodiscard]] const ExpertCellBank& main_bank() const noexcept { return *main_bank_; }
    [[nodiscard]] ExpertCellBank& language_bank() noexcept { return *language_bank_; }
    [[nodiscard]] const ExpertCellBank& language_bank() const noexcept { return *language_bank_; }

private:
    Embedding embedding_;
    std::vector<std::shared_ptr<TransformerBlock>> blocks_;
    std::shared_ptr<ExpertCellBank> language_bank_;
    std::shared_ptr<ExpertCellBank> main_bank_;
    Linear language_head_;
    std::size_t vocabulary_size_;
    std::size_t embedding_dimension_;
};

} // namespace nism
