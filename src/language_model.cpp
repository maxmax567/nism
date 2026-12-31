#include "nism/language_model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace nism {

namespace {
Tensor batched_linear(const Tensor& input, const Linear& layer) {
    return batched_add_row_bias(batched_matmul(input, layer.weight()), layer.bias());
}
Tensor batched_embedding(const Tensor& token_ids, const Embedding& embedding) {
    if (token_ids.shape().size() != 2) throw std::invalid_argument("LanguageModel::forward_batched: expected [batch, sequence]");
    return embedding_lookup(token_ids, embedding.weight());
}
}

Embedding::Embedding(std::size_t vocabulary_size, std::size_t embedding_dimension)
    : weight_(Tensor::randn({vocabulary_size, embedding_dimension}, 0.02f, true)), vocabulary_size_(vocabulary_size) {
    if (vocabulary_size == 0 || embedding_dimension == 0) throw std::invalid_argument("Embedding: dimensions must be positive");
}
Tensor Embedding::forward(const Tensor& token_ids) const {
    if (token_ids.shape().size() != 1) throw std::invalid_argument("Embedding: expected a 1D token tensor");
    if (weight_.shape()[0] != vocabulary_size_) throw std::logic_error("Embedding: corrupted vocabulary dimension");
    return embedding_lookup(token_ids, weight_);
}
std::vector<NamedParameter> Embedding::named_parameters() const { return {{"weight", weight_}}; }

Tensor GELU::forward(const Tensor& input) const {
    return input * sigmoid(input * 1.702f);
}

SwiGLU::SwiGLU(std::size_t input_dimension, std::size_t hidden_dimension)
    : gate_(input_dimension, hidden_dimension), value_(input_dimension, hidden_dimension), output_(hidden_dimension, input_dimension) {}
Tensor SwiGLU::forward(const Tensor& input) const {
    const auto gate = gate_.forward(input);
    return output_.forward((gate * sigmoid(gate)) * value_.forward(input));
}
Tensor SwiGLU::forward_batched(const Tensor& input) const {
    const auto gate = batched_linear(input, gate_);
    const auto value = batched_linear(input, value_);
    return batched_linear((gate * sigmoid(gate)) * value, output_);
}
std::vector<NamedParameter> SwiGLU::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : gate_.named_parameters()) result.push_back({"gate." + item.name, item.tensor});
    for (const auto& item : value_.named_parameters()) result.push_back({"value." + item.name, item.tensor});
    for (const auto& item : output_.named_parameters()) result.push_back({"output." + item.name, item.tensor});
    return result;
}

CausalSelfAttention::CausalSelfAttention(std::size_t embedding_dimension, std::size_t head_dimension, bool use_rotary)
    : query_(embedding_dimension, head_dimension), key_(embedding_dimension, head_dimension), value_(embedding_dimension, head_dimension), output_(head_dimension, embedding_dimension), scale_(1.0f / std::sqrt(static_cast<float>(head_dimension))), use_rotary_(use_rotary) {}
Tensor CausalSelfAttention::forward(const Tensor& input) const {
    if (input.shape().size() != 2) throw std::invalid_argument("CausalSelfAttention: expected [sequence, embedding]");
    auto query = query_.forward(input);
    auto key = key_.forward(input);
    if (use_rotary_) {
        query = rotary_position_embedding(query);
        key = rotary_position_embedding(key);
    }
    return output_.forward(causal_attention(query, key, value_.forward(input), scale_));
}
Tensor CausalSelfAttention::forward_batched(const Tensor& input) const {
    if (input.shape().size() != 3) throw std::invalid_argument("CausalSelfAttention::forward_batched: expected [batch, sequence, embedding]");
    auto query = batched_linear(input, query_);
    auto key = batched_linear(input, key_);
    if (use_rotary_) {
        query = rotary_position_embedding(query);
        key = rotary_position_embedding(key);
    }
    return batched_linear(batched_causal_attention(query, key, batched_linear(input, value_), scale_), output_);
}
std::vector<NamedParameter> CausalSelfAttention::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : query_.named_parameters()) result.push_back({"query." + item.name, item.tensor});
    for (const auto& item : key_.named_parameters()) result.push_back({"key." + item.name, item.tensor});
    for (const auto& item : value_.named_parameters()) result.push_back({"value." + item.name, item.tensor});
    for (const auto& item : output_.named_parameters()) result.push_back({"output." + item.name, item.tensor});
    return result;
}

TransformerBlock::TransformerBlock(std::size_t embedding_dimension, std::size_t feedforward_dimension)
    : attention_(embedding_dimension, embedding_dimension), attention_norm_(), feedforward_norm_(), feedforward_(embedding_dimension, feedforward_dimension) {}
Tensor TransformerBlock::forward(const Tensor& input) const {
    const auto residual = input + attention_.forward(attention_norm_.forward(input));
    return residual + feedforward_.forward(feedforward_norm_.forward(residual));
}
Tensor TransformerBlock::forward_batched(const Tensor& input) const {
    const auto residual = input + attention_.forward_batched(batched_rms_norm_rows(input, 1e-5f));
    return residual + feedforward_.forward_batched(batched_rms_norm_rows(residual, 1e-5f));
}
std::vector<NamedParameter> TransformerBlock::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : attention_.named_parameters()) result.push_back({"attention." + item.name, item.tensor});
    for (const auto& item : feedforward_.named_parameters()) result.push_back({"feedforward." + item.name, item.tensor});
    return result;
}

LanguageModel::LanguageModel(std::size_t vocabulary_size, std::size_t embedding_dimension, std::size_t feedforward_dimension, std::size_t layers)
    : embedding_(vocabulary_size, embedding_dimension), language_head_(embedding_dimension, vocabulary_size), vocabulary_size_(vocabulary_size) {
    if (layers == 0) throw std::invalid_argument("LanguageModel: at least one layer is required");
    for (std::size_t i = 0; i < layers; ++i) blocks_.push_back(std::make_shared<TransformerBlock>(embedding_dimension, feedforward_dimension));
}
Tensor LanguageModel::forward(const Tensor& token_ids) const {
    Tensor value = embedding_.forward(token_ids);
    for (const auto& block : blocks_) value = block->forward(value);
    return language_head_.forward(value);
}
Tensor LanguageModel::forward_batched(const Tensor& token_ids) const {
    Tensor value = batched_embedding(token_ids, embedding_);
    for (const auto& block : blocks_) value = block->forward_batched(value);
    return batched_linear(value, language_head_);
}
std::vector<Tensor> LanguageModel::forward_batch(const Tensor& token_ids) const {
    if (token_ids.shape().size() != 2) throw std::invalid_argument("LanguageModel::forward_batch: expected [batch, sequence]");
    const auto batch = token_ids.shape()[0]; const auto sequence = token_ids.shape()[1]; std::vector<Tensor> result; result.reserve(batch);
    for (std::size_t b = 0; b < batch; ++b) { std::vector<float> row(sequence); for (std::size_t t = 0; t < sequence; ++t) row[t] = token_ids.data()[b * sequence + t]; result.push_back(forward(Tensor({sequence}, std::move(row)))); }
    return result;
}
std::vector<NamedParameter> LanguageModel::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : embedding_.named_parameters()) result.push_back({"embedding." + item.name, item.tensor});
    for (std::size_t i = 0; i < blocks_.size(); ++i) for (const auto& item : blocks_[i]->named_parameters()) result.push_back({"blocks." + std::to_string(i) + "." + item.name, item.tensor});
    for (const auto& item : language_head_.named_parameters()) result.push_back({"language_head." + item.name, item.tensor});
    return result;
}

} // namespace nism
