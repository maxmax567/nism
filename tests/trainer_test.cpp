#include "nism/trainer.hpp"
#include <cassert>
#include <cmath>

int main() {
    nism::LanguageModel model(4, 8, 16, 1);
    nism::AdamW optimizer(model.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    nism::BatchLoader loader({{0, 1, 2, 3, 1}, {0, 1, 2}}, 2, 5, 3);
    nism::TrainConfig config; config.epochs = 4; config.max_gradient_norm = 0.5f; config.gradient_accumulation_steps = 2; config.log_every = 0;
    nism::Trainer trainer(model, optimizer, config);
    const auto stats = trainer.fit(loader);
    assert(stats.steps == 4);
    assert(optimizer.step_count() > 0);
    assert(std::isfinite(stats.last_loss));
    assert(std::isfinite(trainer.evaluate(loader)));

    nism::LanguageModel accumulated_model(4, 8, 16, 1);
    nism::AdamW accumulated_optimizer(accumulated_model.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    nism::BatchLoader multi_batch_loader({{0, 1, 2}, {1, 2, 3}, {2, 3, 1}, {3, 1, 0}}, 2, 3, 2);
    nism::TrainConfig accumulated_config;
    accumulated_config.epochs = 1;
    accumulated_config.gradient_accumulation_steps = 2;
    accumulated_config.log_every = 0;
    nism::Trainer accumulated_trainer(accumulated_model, accumulated_optimizer, accumulated_config);
    const auto accumulated_stats = accumulated_trainer.fit(multi_batch_loader);
    assert(accumulated_stats.steps == 2);
    assert(accumulated_optimizer.step_count() == 1);
    return 0;
}
