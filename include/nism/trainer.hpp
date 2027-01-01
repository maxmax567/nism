#pragma once

#include "nism/data.hpp"
#include "nism/language_model.hpp"
#include "nism/training.hpp"
#include <cstddef>
#include <string>

namespace nism {

struct TrainConfig {
    std::size_t epochs = 1;
    std::size_t max_steps = 0;
    float max_gradient_norm = 1.0f;
    std::size_t log_every = 10;
    std::size_t checkpoint_every = 0;
    std::size_t gradient_accumulation_steps = 1;
    float auxiliary_loss_weight = 0.01f;
    std::string checkpoint_prefix = "build/nism-checkpoint";
    std::size_t prefetch_batches = 0;
};

struct TrainStats {
    std::size_t steps = 0;
    float last_loss = 0.0f;
    float mean_loss = 0.0f;
};

class Trainer {
public:
    Trainer(Module& model, AdamW& optimizer, TrainConfig config = {});
    TrainStats fit(BatchLoader& loader);
    float evaluate(BatchLoader& loader);

private:
    Tensor batch_loss(const LanguageBatch& batch, bool include_auxiliary_loss);
    void clip_gradients();
    void scale_gradients(float scale);
    Module& model_;
    AdamW& optimizer_;
    TrainConfig config_;
};

} // namespace nism
