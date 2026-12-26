#include "nism/cuda_language_model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace nism::cuda_runtime {
namespace {
const Tensor& parameter(const std::vector<NamedParameter>& parameters, const std::string& name) {
    for (const auto& item : parameters) {
        if (item.name == name) return item.tensor;
    }
    throw std::invalid_argument("nism cuda: missing model parameter " + name);
}
const Tensor* optional_parameter(const std::vector<NamedParameter>& parameters, const std::string& name) {
    for (const auto& item : parameters) {
        if (item.name == name) return &item.tensor;
    }
    return nullptr;
}
}

CudaLanguageModel::CudaLanguageModel(const LanguageModel& model, const Stream* stream) {
    const auto parameters = model.named_parameters();
    const auto& embedding_weight = parameter(parameters, "embedding.weight");
    const auto& head_weight = parameter(parameters, "language_head.weight");
    const auto& head_bias = parameter(parameters, "language_head.bias");
    if (embedding_weight.shape().size() != 2 || head_weight.shape().size() != 2) {
        throw std::invalid_argument("nism cuda: invalid language model parameter rank");
    }
    vocabulary_size_ = embedding_weight.shape()[0];
    embedding_dimension_ = embedding_weight.shape()[1];
    if (head_weight.shape()[0] != embedding_dimension_ || head_weight.shape()[1] != vocabulary_size_) {
        throw std::invalid_argument("nism cuda: language head shape mismatch");
    }
    embedding_ = std::make_unique<CudaTensor>(embedding_weight.shape(), embedding_weight.data(), stream);
    language_head_ = std::make_unique<CudaLinear>(head_weight, head_bias, stream);

    for (std::size_t index = 0;; ++index) {
        const auto prefix = "blocks." + std::to_string(index) + ".";
        const auto* query_weight = optional_parameter(parameters, prefix + "attention.query.weight");
        if (!query_weight) break;
        const auto& query_bias = parameter(parameters, prefix + "attention.query.bias");
        const auto& key_weight = parameter(parameters, prefix + "attention.key.weight");
        const auto& key_bias = parameter(parameters, prefix + "attention.key.bias");
        const auto& value_weight = parameter(parameters, prefix + "attention.value.weight");
        const auto& value_bias = parameter(parameters, prefix + "attention.value.bias");
        const auto& attention_output_weight = parameter(parameters, prefix + "attention.output.weight");
        const auto& attention_output_bias = parameter(parameters, prefix + "attention.output.bias");
        const auto& gate_weight = parameter(parameters, prefix + "feedforward.gate.weight");
        const auto& gate_bias = parameter(parameters, prefix + "feedforward.gate.bias");
        const auto& feedforward_value_weight = parameter(parameters, prefix + "feedforward.value.weight");
        const auto& feedforward_value_bias = parameter(parameters, prefix + "feedforward.value.bias");
        const auto& feedforward_output_weight = parameter(parameters, prefix + "feedforward.output.weight");
        const auto& feedforward_output_bias = parameter(parameters, prefix + "feedforward.output.bias");

        Block block;
        block.query = std::make_unique<CudaLinear>(*query_weight, query_bias, stream);
        block.key = std::make_unique<CudaLinear>(key_weight, key_bias, stream);
        block.value = std::make_unique<CudaLinear>(value_weight, value_bias, stream);
        block.attention_output = std::make_unique<CudaLinear>(attention_output_weight, attention_output_bias, stream);
        block.gate = std::make_unique<CudaLinear>(gate_weight, gate_bias, stream);
        block.feedforward_value = std::make_unique<CudaLinear>(feedforward_value_weight, feedforward_value_bias, stream);
        block.feedforward_output = std::make_unique<CudaLinear>(feedforward_output_weight, feedforward_output_bias, stream);
        block.head_dimension = query_weight->shape()[1];
        block.attention_scale = 1.0f / std::sqrt(static_cast<float>(block.head_dimension));
        blocks_.push_back(std::move(block));
    }
    if (blocks_.empty()) throw std::invalid_argument("nism cuda: language model has no transformer blocks");
}

CudaTensor CudaLanguageModel::forward_device(const Tensor& token_ids, const Stream* stream) const {
    if (token_ids.shape().size() != 2) throw std::invalid_argument("nism cuda: expected token IDs [B,T]");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    for (const auto token_value : token_ids.data()) {
        const auto token = static_cast<std::size_t>(token_value);
        if (token_value < 0.0f || token >= vocabulary_size_) throw std::invalid_argument("nism cuda: token out of vocabulary");
    }

    CudaTensor device_tokens(token_ids.shape(), token_ids.data(), stream);
    auto hidden = embedding_lookup(device_tokens, *embedding_, batch, sequence, vocabulary_size_, embedding_dimension_, stream);
    for (const auto& block : blocks_) {
        auto normalized = batched_rms_norm(hidden, 1e-5f, stream);
        auto query = block.query->forward(normalized, stream);
        auto key = block.key->forward(normalized, stream);
        auto value = block.value->forward(normalized, stream);
        auto attended = causal_attention(query, key, value, block.attention_scale, stream);
        auto attention_output = block.attention_output->forward(attended, stream);
        hidden = add(hidden, attention_output, stream);

        normalized = batched_rms_norm(hidden, 1e-5f, stream);
        auto gate = block.gate->forward(normalized, stream);
        auto feedforward_value = block.feedforward_value->forward(normalized, stream);
        auto activated = swiglu(gate, feedforward_value, stream);
        auto feedforward_output = block.feedforward_output->forward(activated, stream);
        hidden = add(hidden, feedforward_output, stream);
    }
    return language_head_->forward(hidden, stream);
}

Tensor CudaLanguageModel::forward(const Tensor& token_ids, const Stream* stream) const {
    return forward_device(token_ids, stream).to_cpu(stream);
}

} // namespace nism::cuda_runtime
