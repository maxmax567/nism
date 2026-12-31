#include "nism/expert_cell_model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace nism {
namespace {
constexpr std::size_t kExpertCount = 3;

void validate_config(const Nism100MConfig& config) {
    if (config.vocabulary_size == 0 || config.hidden_dimension == 0 || config.attention_layers == 0 ||
        config.expert_hidden_dimension == 0)
        throw std::invalid_argument("Nism100M: vocabulary, hidden, attention, and expert dimensions must be positive");
    if (!std::isfinite(config.capacity_factor) || config.capacity_factor < 1.0f)
        throw std::invalid_argument("Nism100M: capacity_factor must be finite and at least 1");
}

std::vector<std::shared_ptr<Module>> make_experts(const Nism100MConfig& config) {
    validate_config(config);
    std::vector<std::shared_ptr<Module>> experts;
    experts.reserve(kExpertCount);
    for (std::size_t index = 0; index < kExpertCount; ++index)
        experts.push_back(std::make_shared<ExpertCell>(config.hidden_dimension, config.expert_hidden_dimension));
    return experts;
}

std::size_t linear_parameter_count(std::size_t input, std::size_t output) {
    return input * output + output;
}
} // namespace

ExpertCell::ExpertCell(std::size_t hidden_dimension, std::size_t expert_hidden_dimension)
    : first_(hidden_dimension, expert_hidden_dimension), second_(hidden_dimension, expert_hidden_dimension) {}

Tensor ExpertCell::forward(const Tensor& input) const {
    return second_.forward(first_.forward(input));
}

std::vector<NamedParameter> ExpertCell::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : first_.named_parameters()) result.push_back({"sublayers.0." + item.name, item.tensor});
    for (const auto& item : second_.named_parameters()) result.push_back({"sublayers.1." + item.name, item.tensor});
    return result;
}

Nism100M::Nism100M(Nism100MConfig config)
    : config_(config),
      embedding_(config.vocabulary_size, config.hidden_dimension),
      expert_bank_(config.hidden_dimension, make_experts(config), config.router_hidden_dimension),
      language_head_(config.hidden_dimension, config.vocabulary_size) {
    for (std::size_t index = 0; index < config_.attention_layers; ++index)
        attention_blocks_.push_back(std::make_shared<CausalSelfAttention>(config_.hidden_dimension, config_.hidden_dimension, true));
    expert_bank_.set_routing_mode(RoutingMode::Top1);
    expert_bank_.set_capacity_factor(config_.capacity_factor);
}

Tensor Nism100M::forward(const Tensor& token_ids) const {
    Tensor hidden = embedding_.forward(token_ids);
    for (const auto& attention : attention_blocks_)
        hidden = hidden + attention->forward(rms_norm_rows(hidden, 1e-5f));
    return language_head_.forward(expert_bank_.forward(hidden));
}

Tensor Nism100M::forward_batched(const Tensor& token_ids) const {
    if (token_ids.shape().size() != 2)
        throw std::invalid_argument("Nism100M::forward_batched: expected [batch, sequence]");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    Tensor hidden = embedding_lookup(token_ids, embedding_.weight());
    for (const auto& attention : attention_blocks_)
        hidden = hidden + attention->forward_batched(batched_rms_norm_rows(hidden, 1e-5f));
    const auto flat_hidden = reshape(hidden, {batch * sequence, config_.hidden_dimension});
    const auto flat_output = expert_bank_.forward(flat_hidden);
    const auto restored = reshape(flat_output, {batch, sequence, config_.hidden_dimension});
    return batched_add_row_bias(batched_matmul(restored, language_head_.weight()), language_head_.bias());
}

Tensor Nism100M::auxiliary_loss() const {
    return expert_bank_.load_balance_loss();
}

std::vector<NamedParameter> Nism100M::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : embedding_.named_parameters()) result.push_back({"shared.embedding." + item.name, item.tensor});
    for (std::size_t index = 0; index < attention_blocks_.size(); ++index)
        for (const auto& item : attention_blocks_[index]->named_parameters())
            result.push_back({"shared.blocks." + std::to_string(index) + ".attention." + item.name, item.tensor});
    for (const auto& item : expert_bank_.named_parameters()) result.push_back({item.name, item.tensor});
    for (const auto& item : language_head_.named_parameters()) result.push_back({"shared.language_head." + item.name, item.tensor});
    return result;
}

std::size_t Nism100M::parameter_count() const {
    std::size_t count = 0;
    for (const auto& parameter : parameters()) count += parameter.numel();
    return count;
}

std::size_t Nism100M::expected_parameter_count(const Nism100MConfig& config) {
    validate_config(config);
    const auto hidden = config.hidden_dimension;
    const auto vocabulary = config.vocabulary_size;
    const auto attention_parameters = config.attention_layers * 4 * linear_parameter_count(hidden, hidden);
    const auto router_parameters = config.router_hidden_dimension == 0
        ? linear_parameter_count(hidden, kExpertCount)
        : linear_parameter_count(hidden, config.router_hidden_dimension) +
          linear_parameter_count(config.router_hidden_dimension, kExpertCount);
    const auto swiglu_parameters = 3 * hidden * config.expert_hidden_dimension +
                                   2 * config.expert_hidden_dimension + hidden;
    const auto cell_parameters = 2 * swiglu_parameters;
    return vocabulary * hidden + attention_parameters + router_parameters +
           kExpertCount * cell_parameters + linear_parameter_count(hidden, vocabulary);
}

} // namespace nism
