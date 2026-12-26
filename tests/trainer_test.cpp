#include "nism/trainer.hpp"
#include <cassert>
#include <cmath>

int main() {
    nism::LanguageModel model(4, 8, 16, 1);
    nism::AdamW optimizer(model.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);
    nism::BatchLoader loader({{0, 1, 2, 3, 1}, {0, 1, 2}}, 2, 5, 3);
    nism::TrainConfig config; config.epochs = 4; config.max_gradient_norm = 0.5f; config.log_every = 0;
    nism::Trainer trainer(model, optimizer, config);
    const auto stats = trainer.fit(loader);
    assert(stats.steps == 4);
    assert(std::isfinite(stats.last_loss));
    assert(std::isfinite(trainer.evaluate(loader)));
    return 0;
}
