#include "nism/hierarchical_model.hpp"

#include <stdexcept>
#include <string>

namespace nism {

HierarchicalLanguageModel::HierarchicalLanguageModel(
    std::size_t vocabulary_size, std::size_t embedding_dimension,
    std::size_t feedforward_dimension, std::size_t layers,
    std::size_t math_feedforward_dimension)
    : embedding_(vocabulary_size, embedding_dimension), language_head_(embedding_dimension, vocabulary_size),
      vocabulary_size_(vocabulary_size), embedding_dimension_(embedding_dimension) {
    if (layers == 0) throw std::invalid_argument("HierarchicalLanguageModel: at least one layer is required");
    if (math_feedforward_dimension == 0) math_feedforward_dimension = feedforward_dimension;
    for (std::size_t i = 0; i < layers; ++i)
        blocks_.push_back(std::make_shared<TransformerBlock>(embedding_dimension, feedforward_dimension));

    std::vector<std::shared_ptr<Module>> language_experts;
    language_experts.push_back(std::make_shared<SwiGLU>(embedding_dimension, feedforward_dimension));
    language_experts.push_back(std::make_shared<SwiGLU>(embedding_dimension, feedforward_dimension));
    language_bank_ = std::make_shared<ExpertCellBank>(embedding_dimension, std::move(language_experts));
    language_bank_->set_routing_mode(RoutingMode::Top1);

    std::vector<std::shared_ptr<Module>> main_experts;
    main_experts.push_back(language_bank_);
    main_experts.push_back(std::make_shared<SwiGLU>(embedding_dimension, math_feedforward_dimension));
    main_bank_ = std::make_shared<ExpertCellBank>(embedding_dimension, std::move(main_experts));
    main_bank_->set_routing_mode(RoutingMode::Top1);
}

Tensor HierarchicalLanguageModel::forward(const Tensor& token_ids) const {
    Tensor hidden = embedding_.forward(token_ids);
    for (const auto& block : blocks_) hidden = block->forward(hidden);
    return language_head_.forward(main_bank_->forward(hidden));
}

Tensor HierarchicalLanguageModel::forward_batched(const Tensor& token_ids) const {
    if (token_ids.shape().size() != 2) throw std::invalid_argument("HierarchicalLanguageModel::forward_batched: expected [batch, sequence]");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    std::vector<float> logits(batch * sequence * vocabulary_size_, 0.0f);
    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<float> row(sequence);
        for (std::size_t t = 0; t < sequence; ++t) row[t] = token_ids.data()[b * sequence + t];
        const auto output = forward(Tensor({sequence}, std::move(row)));
        for (std::size_t t = 0; t < sequence; ++t)
            for (std::size_t v = 0; v < vocabulary_size_; ++v)
                logits[(b * sequence + t) * vocabulary_size_ + v] = output.data()[t * vocabulary_size_ + v];
    }
    return Tensor({batch, sequence, vocabulary_size_}, std::move(logits));
}

std::vector<Tensor> HierarchicalLanguageModel::forward_batch(const Tensor& token_ids) const {
    if (token_ids.shape().size() != 2) throw std::invalid_argument("HierarchicalLanguageModel::forward_batch: expected [batch, sequence]");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    std::vector<Tensor> result;
    result.reserve(batch);
    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<float> row(sequence);
        for (std::size_t t = 0; t < sequence; ++t) row[t] = token_ids.data()[b * sequence + t];
        result.push_back(forward(Tensor({sequence}, std::move(row))));
    }
    return result;
}

std::vector<NamedParameter> HierarchicalLanguageModel::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : embedding_.named_parameters()) result.push_back({"embedding." + item.name, item.tensor});
    for (std::size_t i = 0; i < blocks_.size(); ++i)
        for (const auto& item : blocks_[i]->named_parameters()) result.push_back({"blocks." + std::to_string(i) + "." + item.name, item.tensor});
    for (const auto& item : main_bank_->named_parameters()) result.push_back({"routing." + item.name, item.tensor});
    for (const auto& item : language_head_.named_parameters()) result.push_back({"language_head." + item.name, item.tensor});
    return result;
}

} // namespace nism
