#include "nism/cuda_hierarchical_model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace nism::cuda_runtime {
namespace {
const Tensor* find_parameter(const std::vector<NamedParameter>& parameters,
                             const std::string& name) {
    for (const auto& item : parameters) {
        if (item.name == name) return &item.tensor;
    }
    return nullptr;
}
const Tensor& parameter(const std::vector<NamedParameter>& parameters, const std::string& name) {
    if (const auto* found = find_parameter(parameters, name)) return *found;
    throw std::invalid_argument("nism cuda: missing hierarchical parameter " + name);
}
Tensor& mutable_parameter(std::vector<NamedParameter>& parameters, const std::string& name) {
    for (auto& item : parameters) {
        if (item.name == name) return item.tensor;
    }
    throw std::invalid_argument("nism cuda: missing hierarchical parameter " + name);
}
void sync_tensor_to_host(const CudaTensor& source, Tensor& destination, const Stream* stream) {
    if (destination.shape() != source.shape())
        throw std::invalid_argument("nism cuda: hierarchical host sync shape mismatch");
    destination.data() = source.download(stream);
}
void sync_linear_to_host(const CudaLinear& linear, std::vector<NamedParameter>& parameters,
                         const std::string& prefix, const Stream* stream) {
    sync_tensor_to_host(linear.weight(), mutable_parameter(parameters, prefix + "weight"), stream);
    sync_tensor_to_host(linear.bias(), mutable_parameter(parameters, prefix + "bias"), stream);
}
}

CudaHierarchicalLanguageModel::CudaHierarchicalLanguageModel(
    const HierarchicalLanguageModel& model, const Stream* stream) {
    const auto model_parameters = model.named_parameters();
    const auto* embedding_weight = &parameter(model_parameters, "embedding.weight");
    const auto* head_weight = &parameter(model_parameters, "language_head.weight");
    const auto* head_bias = &parameter(model_parameters, "language_head.bias");
    if (embedding_weight->shape().size() != 2 || head_weight->shape().size() != 2)
        throw std::invalid_argument("nism cuda: invalid hierarchical parameter rank");
    vocabulary_size_ = embedding_weight->shape()[0];
    embedding_dimension_ = embedding_weight->shape()[1];
    if (head_weight->shape()[0] != embedding_dimension_ || head_weight->shape()[1] != vocabulary_size_)
        throw std::invalid_argument("nism cuda: hierarchical language head shape mismatch");

    embedding_ = std::make_unique<CudaTensor>(embedding_weight->shape(), embedding_weight->data(), stream);
    language_head_ = std::make_unique<CudaLinear>(*head_weight, *head_bias, stream);
    main_bank_ = std::make_unique<CudaNestedExpertBank>(
        model.main_bank(), stream, model.language_bank().routing_mode());

    for (std::size_t index = 0;; ++index) {
        const auto prefix = "blocks." + std::to_string(index) + ".";
        const auto* query_weight = find_parameter(
            model_parameters, prefix + "attention.query.weight");
        if (!query_weight) break;
        const auto* query_bias = &parameter(model_parameters, prefix + "attention.query.bias");
        const auto* key_weight = &parameter(model_parameters, prefix + "attention.key.weight");
        const auto* key_bias = &parameter(model_parameters, prefix + "attention.key.bias");
        const auto* value_weight = &parameter(model_parameters, prefix + "attention.value.weight");
        const auto* value_bias = &parameter(model_parameters, prefix + "attention.value.bias");
        const auto* attention_output_weight = &parameter(
            model_parameters, prefix + "attention.output.weight");
        const auto* attention_output_bias = &parameter(
            model_parameters, prefix + "attention.output.bias");
        const auto* gate_weight = &parameter(model_parameters, prefix + "feedforward.gate.weight");
        const auto* gate_bias = &parameter(model_parameters, prefix + "feedforward.gate.bias");
        const auto* feedforward_value_weight = &parameter(
            model_parameters, prefix + "feedforward.value.weight");
        const auto* feedforward_value_bias = &parameter(
            model_parameters, prefix + "feedforward.value.bias");
        const auto* feedforward_output_weight = &parameter(
            model_parameters, prefix + "feedforward.output.weight");
        const auto* feedforward_output_bias = &parameter(
            model_parameters, prefix + "feedforward.output.bias");

        Block block;
        block.query = std::make_unique<CudaLinear>(*query_weight, *query_bias, stream);
        block.key = std::make_unique<CudaLinear>(*key_weight, *key_bias, stream);
        block.value = std::make_unique<CudaLinear>(*value_weight, *value_bias, stream);
        block.attention_output = std::make_unique<CudaLinear>(
            *attention_output_weight, *attention_output_bias, stream);
        block.gate = std::make_unique<CudaLinear>(*gate_weight, *gate_bias, stream);
        block.feedforward_value = std::make_unique<CudaLinear>(
            *feedforward_value_weight, *feedforward_value_bias, stream);
        block.feedforward_output = std::make_unique<CudaLinear>(
            *feedforward_output_weight, *feedforward_output_bias, stream);
        block.attention_scale = 1.0f / std::sqrt(static_cast<float>(query_weight->shape()[1]));
        blocks_.push_back(std::move(block));
    }
    if (blocks_.empty())
        throw std::invalid_argument("nism cuda: hierarchical model has no transformer blocks");

    std::vector<CudaTensor*> parameters;
    parameters.push_back(embedding_.get());
    for (auto& block : blocks_) {
        parameters.push_back(&block.query->mutable_weight());
        parameters.push_back(&block.query->mutable_bias());
        parameters.push_back(&block.key->mutable_weight());
        parameters.push_back(&block.key->mutable_bias());
        parameters.push_back(&block.value->mutable_weight());
        parameters.push_back(&block.value->mutable_bias());
        parameters.push_back(&block.attention_output->mutable_weight());
        parameters.push_back(&block.attention_output->mutable_bias());
        parameters.push_back(&block.gate->mutable_weight());
        parameters.push_back(&block.gate->mutable_bias());
        parameters.push_back(&block.feedforward_value->mutable_weight());
        parameters.push_back(&block.feedforward_value->mutable_bias());
        parameters.push_back(&block.feedforward_output->mutable_weight());
        parameters.push_back(&block.feedforward_output->mutable_bias());
    }
    main_bank_->append_parameters(parameters);
    parameters.push_back(&language_head_->mutable_weight());
    parameters.push_back(&language_head_->mutable_bias());
    optimizer_ = std::make_unique<CudaAdamW>(std::move(parameters));
}

float CudaHierarchicalLanguageModel::train_step(const Tensor& token_ids, const Tensor& targets,
                                                const Stream* stream) {
    return train_step_single(token_ids, targets, nullptr, 1.0f, true, stream);
}

float CudaHierarchicalLanguageModel::train_step_microbatched(
    const Tensor& token_ids, const Tensor& targets, std::size_t microbatch_size,
    const Stream* stream) {
    if (token_ids.shape().size() != 2 || targets.shape() != token_ids.shape())
        throw std::invalid_argument("nism cuda: microbatch train_step expects [B,T]");
    if (microbatch_size == 0)
        throw std::invalid_argument("nism cuda: microbatch size must be positive");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    std::vector<CudaTensor> accumulated_gradients;
    float total_loss = 0.0f;
    std::size_t microbatches = 0;
    for (std::size_t begin = 0; begin < batch; begin += microbatch_size) {
        const auto count = std::min(microbatch_size, batch - begin);
        std::vector<float> input_values(count * sequence);
        std::vector<float> target_values(count * sequence);
        for (std::size_t row = 0; row < count; ++row) {
            std::copy_n(token_ids.data().begin() + (begin + row) * sequence,
                        sequence, input_values.begin() + row * sequence);
            std::copy_n(targets.data().begin() + (begin + row) * sequence,
                        sequence, target_values.begin() + row * sequence);
        }
        total_loss += train_step_single(
            Tensor({count, sequence}, std::move(input_values)),
            Tensor({count, sequence}, std::move(target_values)),
            &accumulated_gradients, static_cast<float>(count) / static_cast<float>(batch),
            false, stream) * static_cast<float>(count) / static_cast<float>(batch);
        ++microbatches;
    }
    if (microbatches == 0) throw std::invalid_argument("nism cuda: empty microbatch input");
    std::vector<const CudaTensor*> gradients;
    gradients.reserve(accumulated_gradients.size());
    for (auto& gradient : accumulated_gradients) {
        gradients.push_back(&gradient);
    }
    optimizer_->step(gradients, stream);
    return total_loss;
}

float CudaHierarchicalLanguageModel::train_step_single(
    const Tensor& token_ids, const Tensor& targets,
    std::vector<CudaTensor>* gradient_accumulator, float gradient_weight,
    bool apply_update,
    const Stream* stream) {
    if (token_ids.shape().size() != 2 || targets.shape() != token_ids.shape())
        throw std::invalid_argument("nism cuda: hierarchical train_step expects token and target tensors [B,T]");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    for (const auto value : token_ids.data()) {
        if (value < 0.0f || static_cast<std::size_t>(value) >= vocabulary_size_)
            throw std::invalid_argument("nism cuda: hierarchical token out of vocabulary");
    }
    for (const auto value : targets.data()) {
        if (value < 0.0f || static_cast<std::size_t>(value) >= vocabulary_size_)
            throw std::invalid_argument("nism cuda: hierarchical target out of vocabulary");
    }

    struct BlockCache {
        CudaTensor input;
        CudaTensor attention_norm;
        CudaTensor query;
        CudaTensor key;
        CudaTensor value;
        CudaTensor attended;
        CudaTensor attention_output;
        CudaTensor residual;
        CudaTensor feedforward_norm;
        CudaTensor gate;
        CudaTensor feedforward_value;
        CudaTensor activated;
        CudaTensor feedforward_output;
    };
    struct LinearGradients {
        CudaTensor weight;
        CudaTensor bias;
    };
    struct BlockGradients {
        LinearGradients query, key, value, attention_output;
        LinearGradients gate, feedforward_value, feedforward_output;
    };

    CudaTensor device_tokens(token_ids.shape(), token_ids.data(), stream);
    CudaTensor device_targets(targets.shape(), targets.data(), stream);
    CudaTensor hidden = embedding_lookup(device_tokens, *embedding_, batch, sequence,
                                         vocabulary_size_, embedding_dimension_, stream);
    std::vector<BlockCache> cache(blocks_.size());
    for (std::size_t index = 0; index < blocks_.size(); ++index) {
        auto& saved = cache[index];
        saved.input = std::move(hidden);
        saved.attention_norm = batched_rms_norm(saved.input, 1e-5f, stream);
        saved.query = blocks_[index].query->forward(saved.attention_norm, stream);
        saved.key = blocks_[index].key->forward(saved.attention_norm, stream);
        saved.value = blocks_[index].value->forward(saved.attention_norm, stream);
        saved.attended = causal_attention(saved.query, saved.key, saved.value,
                                          blocks_[index].attention_scale, stream);
        saved.attention_output = blocks_[index].attention_output->forward(saved.attended, stream);
        saved.residual = add(saved.input, saved.attention_output, stream);
        saved.feedforward_norm = batched_rms_norm(saved.residual, 1e-5f, stream);
        saved.gate = blocks_[index].gate->forward(saved.feedforward_norm, stream);
        saved.feedforward_value = blocks_[index].feedforward_value->forward(saved.feedforward_norm, stream);
        saved.activated = swiglu(saved.gate, saved.feedforward_value, stream);
        saved.feedforward_output = blocks_[index].feedforward_output->forward(saved.activated, stream);
        hidden = add(saved.residual, saved.feedforward_output, stream);
    }

    CudaTensor bank_input = std::move(hidden);
    hidden = main_bank_->forward(bank_input, stream);
    CudaTensor logits = language_head_->forward(hidden, stream);
    CudaTensor grad_logits;
    const float loss = cross_entropy_backward(logits, device_targets, grad_logits, stream);

    std::vector<BlockGradients> gradients(blocks_.size());
    LinearGradients head_gradients;
    CudaTensor grad_hidden;
    language_head_->backward(hidden, grad_logits, grad_hidden,
                             head_gradients.weight, head_gradients.bias, stream);
    CudaNestedExpertBankGradients bank_gradients;
    CudaTensor grad_bank_input;
    main_bank_->backward(bank_input, grad_hidden, grad_bank_input, bank_gradients, stream);
    grad_hidden = std::move(grad_bank_input);

    for (std::size_t reverse = blocks_.size(); reverse-- > 0;) {
        auto& saved = cache[reverse];
        auto& block = blocks_[reverse];
        auto& grad = gradients[reverse];
        CudaTensor grad_residual = std::move(grad_hidden);
        CudaTensor grad_activated;
        block.feedforward_output->backward(saved.activated, grad_residual, grad_activated,
                                           grad.feedforward_output.weight,
                                           grad.feedforward_output.bias, stream);
        CudaTensor grad_gate;
        CudaTensor grad_feedforward_value;
        swiglu_backward(saved.gate, saved.feedforward_value, grad_activated,
                        grad_gate, grad_feedforward_value, stream);
        CudaTensor grad_norm_gate;
        CudaTensor grad_norm_value;
        block.gate->backward(saved.feedforward_norm, grad_gate, grad_norm_gate,
                             grad.gate.weight, grad.gate.bias, stream);
        block.feedforward_value->backward(saved.feedforward_norm, grad_feedforward_value, grad_norm_value,
                                          grad.feedforward_value.weight,
                                          grad.feedforward_value.bias, stream);
        CudaTensor grad_norm = add(grad_norm_gate, grad_norm_value, stream);
        CudaTensor grad_from_norm;
        batched_rms_norm_backward(saved.residual, grad_norm, grad_from_norm, 1e-5f, stream);
        grad_residual = add(grad_residual, grad_from_norm, stream);

        CudaTensor grad_attended;
        block.attention_output->backward(saved.attended, grad_residual, grad_attended,
                                         grad.attention_output.weight,
                                         grad.attention_output.bias, stream);
        CudaTensor grad_query;
        CudaTensor grad_key;
        CudaTensor grad_value_attention;
        causal_attention_backward(saved.query, saved.key, saved.value, grad_attended,
                                  grad_query, grad_key, grad_value_attention,
                                  block.attention_scale, stream);
        CudaTensor grad_norm_query;
        CudaTensor grad_norm_key;
        CudaTensor grad_norm_value_attention;
        block.query->backward(saved.attention_norm, grad_query, grad_norm_query,
                              grad.query.weight, grad.query.bias, stream);
        block.key->backward(saved.attention_norm, grad_key, grad_norm_key,
                            grad.key.weight, grad.key.bias, stream);
        block.value->backward(saved.attention_norm, grad_value_attention,
                              grad_norm_value_attention, grad.value.weight,
                              grad.value.bias, stream);
        CudaTensor grad_attention_norm = add(grad_norm_query, grad_norm_key, stream);
        grad_attention_norm = add(grad_attention_norm, grad_norm_value_attention, stream);
        CudaTensor grad_input_norm;
        batched_rms_norm_backward(saved.input, grad_attention_norm, grad_input_norm, 1e-5f, stream);
        grad_hidden = add(grad_residual, grad_input_norm, stream);
    }

    CudaTensor embedding_gradient;
    embedding_lookup_backward(device_tokens, grad_hidden, embedding_gradient,
                              vocabulary_size_, embedding_dimension_, stream);

    std::vector<const CudaTensor*> parameter_gradients;
    parameter_gradients.push_back(&embedding_gradient);
    for (const auto& gradient : gradients) {
        parameter_gradients.push_back(&gradient.query.weight);
        parameter_gradients.push_back(&gradient.query.bias);
        parameter_gradients.push_back(&gradient.key.weight);
        parameter_gradients.push_back(&gradient.key.bias);
        parameter_gradients.push_back(&gradient.value.weight);
        parameter_gradients.push_back(&gradient.value.bias);
        parameter_gradients.push_back(&gradient.attention_output.weight);
        parameter_gradients.push_back(&gradient.attention_output.bias);
        parameter_gradients.push_back(&gradient.gate.weight);
        parameter_gradients.push_back(&gradient.gate.bias);
        parameter_gradients.push_back(&gradient.feedforward_value.weight);
        parameter_gradients.push_back(&gradient.feedforward_value.bias);
        parameter_gradients.push_back(&gradient.feedforward_output.weight);
        parameter_gradients.push_back(&gradient.feedforward_output.bias);
    }
    bank_gradients.append(parameter_gradients);
    parameter_gradients.push_back(&head_gradients.weight);
    parameter_gradients.push_back(&head_gradients.bias);
    if (gradient_accumulator) {
        if (gradient_accumulator->empty()) {
            gradient_accumulator->reserve(parameter_gradients.size());
            for (const auto* gradient : parameter_gradients)
                gradient_accumulator->push_back(scale(*gradient, gradient_weight, stream));
        } else {
            if (gradient_accumulator->size() != parameter_gradients.size())
                throw std::logic_error("nism cuda: gradient accumulator parameter mismatch");
            for (std::size_t index = 0; index < parameter_gradients.size(); ++index) {
                auto weighted = scale(*parameter_gradients[index], gradient_weight, stream);
                (*gradient_accumulator)[index] = add((*gradient_accumulator)[index], weighted, stream);
            }
        }
    } else if (apply_update) {
        optimizer_->step(parameter_gradients, stream);
    }
    return loss;
}

CudaTensor CudaHierarchicalLanguageModel::forward_device(const Tensor& token_ids,
                                                          const Stream* stream) const {
    if (token_ids.shape().size() != 2)
        throw std::invalid_argument("nism cuda: expected hierarchical token IDs [B,T]");
    const auto batch = token_ids.shape()[0];
    const auto sequence = token_ids.shape()[1];
    for (const auto token_value : token_ids.data()) {
        const auto token = static_cast<std::size_t>(token_value);
        if (token_value < 0.0f || token >= vocabulary_size_)
            throw std::invalid_argument("nism cuda: hierarchical token out of vocabulary");
    }

    CudaTensor device_tokens(token_ids.shape(), token_ids.data(), stream);
    auto hidden = embedding_lookup(device_tokens, *embedding_, batch, sequence,
                                   vocabulary_size_, embedding_dimension_, stream);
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
    hidden = main_bank_->forward(hidden, stream);
    return language_head_->forward(hidden, stream);
}

Tensor CudaHierarchicalLanguageModel::forward(const Tensor& token_ids,
                                              const Stream* stream) const {
    return forward_device(token_ids, stream).to_cpu(stream);
}

void CudaHierarchicalLanguageModel::sync_to_host(HierarchicalLanguageModel& model,
                                                 const Stream* stream) const {
    auto model_parameters = model.named_parameters();
    sync_tensor_to_host(*embedding_, mutable_parameter(model_parameters, "embedding.weight"), stream);
    for (std::size_t index = 0; index < blocks_.size(); ++index) {
        const auto prefix = "blocks." + std::to_string(index) + ".";
        sync_linear_to_host(*blocks_[index].query, model_parameters, prefix + "attention.query.", stream);
        sync_linear_to_host(*blocks_[index].key, model_parameters, prefix + "attention.key.", stream);
        sync_linear_to_host(*blocks_[index].value, model_parameters, prefix + "attention.value.", stream);
        sync_linear_to_host(*blocks_[index].attention_output, model_parameters,
                            prefix + "attention.output.", stream);
        sync_linear_to_host(*blocks_[index].gate, model_parameters, prefix + "feedforward.gate.", stream);
        sync_linear_to_host(*blocks_[index].feedforward_value, model_parameters,
                            prefix + "feedforward.value.", stream);
        sync_linear_to_host(*blocks_[index].feedforward_output, model_parameters,
                            prefix + "feedforward.output.", stream);
    }
    main_bank_->sync_to_host(model_parameters, "routing.", stream);
    sync_linear_to_host(*language_head_, model_parameters, "language_head.", stream);
}

} // namespace nism::cuda_runtime
