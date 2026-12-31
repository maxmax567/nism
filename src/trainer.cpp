#include "nism/trainer.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace nism {

Trainer::Trainer(Module& model, AdamW& optimizer, TrainConfig config) : model_(model), optimizer_(optimizer), config_(std::move(config)) {}

Tensor Trainer::batch_loss(const LanguageBatch& batch, bool include_auxiliary_loss) {
    if (model_.supports_batched_forward()) {
        auto loss = batched_masked_cross_entropy(
            model_.forward_batched(batch.inputs), batch.targets, batch.attention_mask);
        if (include_auxiliary_loss && config_.auxiliary_loss_weight != 0.0f)
            loss = loss + model_.auxiliary_loss() * config_.auxiliary_loss_weight;
        return loss;
    }
    Tensor total;
    for (std::size_t row = 0; row < batch.lengths.size(); ++row) {
        const auto length = batch.lengths[row];
        if (length == 0) continue;
        std::vector<float> input_values(length); std::vector<float> target_values(length); std::vector<float> mask_values(length, 1.0f);
        for (std::size_t t = 0; t < length; ++t) { input_values[t] = batch.inputs.data()[row * batch.inputs.shape()[1] + t]; target_values[t] = batch.targets.data()[row * batch.targets.shape()[1] + t]; }
        const Tensor inputs({length}, std::move(input_values)); const Tensor targets({length}, std::move(target_values)); const Tensor mask({length}, std::move(mask_values));
        auto loss = masked_cross_entropy(model_.forward(inputs), targets, mask);
        if (include_auxiliary_loss && config_.auxiliary_loss_weight != 0.0f)
            loss = loss + model_.auxiliary_loss() * config_.auxiliary_loss_weight;
        total = total.defined() ? total + loss : loss;
    }
    return total.defined() ? total * (1.0f / static_cast<float>(batch.lengths.size())) : Tensor::scalar(0.0f);
}

void Trainer::clip_gradients() {
    if (config_.max_gradient_norm <= 0.0f) return;
    float squared_norm = 0.0f; for (const auto& parameter : model_.parameters()) for (const auto gradient : parameter.grad()) squared_norm += gradient * gradient;
    const float norm = std::sqrt(squared_norm); if (norm <= config_.max_gradient_norm || norm == 0.0f) return;
    const float scale = config_.max_gradient_norm / norm; for (auto parameter : model_.parameters()) for (auto& gradient : parameter.grad()) gradient *= scale;
}

void Trainer::scale_gradients(float scale) {
    for (auto parameter : model_.parameters())
        for (auto& gradient : parameter.grad()) gradient *= scale;
}

TrainStats Trainer::fit(BatchLoader& loader) {
    if (config_.gradient_accumulation_steps == 0)
        throw std::invalid_argument("Trainer: gradient_accumulation_steps must be positive");
    TrainStats stats; float total_loss = 0.0f; std::size_t accumulated = 0;
    optimizer_.zero_grad();
    const auto apply_accumulated = [&]() {
        if (accumulated == 0) return;
        scale_gradients(1.0f / static_cast<float>(accumulated));
        clip_gradients();
        optimizer_.step();
        optimizer_.zero_grad();
        accumulated = 0;
    };
    for (std::size_t epoch = 0; epoch < config_.epochs; ++epoch) {
        loader.reset();
        while (loader.has_next()) {
            if (config_.max_steps != 0 && stats.steps >= config_.max_steps) {
                apply_accumulated();
                stats.mean_loss = stats.steps == 0 ? 0.0f : total_loss / static_cast<float>(stats.steps);
                return stats;
            }
            auto batch = loader.next(); auto loss = batch_loss(batch, true); stats.last_loss = loss.item(); total_loss += stats.last_loss; ++stats.steps;
            loss.backward(accumulated != 0);
            ++accumulated;
            if (accumulated == config_.gradient_accumulation_steps) apply_accumulated();
            if (config_.log_every != 0 && stats.steps % config_.log_every == 0) std::cout << "step=" << stats.steps << " loss=" << stats.last_loss << "\n";
            if (config_.checkpoint_every != 0 && stats.steps % config_.checkpoint_every == 0) save_checkpoint(config_.checkpoint_prefix + "-" + std::to_string(stats.steps) + ".nckp", model_, &optimizer_);
        }
        apply_accumulated();
    }
    stats.mean_loss = stats.steps == 0 ? 0.0f : total_loss / static_cast<float>(stats.steps); return stats;
}

float Trainer::evaluate(BatchLoader& loader) {
    loader.reset(); float total = 0.0f; std::size_t count = 0;
    while (loader.has_next()) { auto batch = loader.next(); auto loss = batch_loss(batch, false); total += loss.item(); ++count; }
    return count == 0 ? 0.0f : total / static_cast<float>(count);
}

} // namespace nism
