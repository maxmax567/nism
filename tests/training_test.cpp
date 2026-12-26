#include "nism/training.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    const nism::Tensor x({4, 1}, {0.0f, 1.0f, 2.0f, 3.0f});
    const nism::Tensor y({4, 1}, {2.0f, 5.0f, 8.0f, 11.0f});
    nism::Linear model(1, 1);
    nism::AdamW optimizer(model.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);

    float first_loss = 0.0f;
    float last_loss = 0.0f;
    for (int step = 0; step < 1000; ++step) {
        const auto prediction = model.forward(x);
        auto loss = nism::mean_squared_error(prediction, y);
        if (step == 0) first_loss = loss.item();
        last_loss = loss.item();
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
    }

    assert(last_loss < first_loss * 0.01f);
    const auto prediction = model.forward(x);
    assert(std::abs(prediction.data()[0] - 2.0f) < 0.1f);
    assert(std::abs(prediction.data()[3] - 11.0f) < 0.1f);

    const std::string checkpoint = "build/training-test.nckp";
    nism::save_checkpoint(checkpoint, model, &optimizer);
    nism::Linear restored(1, 1);
    nism::AdamW restored_optimizer(restored.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
    nism::load_checkpoint(checkpoint, restored, &restored_optimizer);
    assert(restored_optimizer.step_count() == optimizer.step_count());
    const auto restored_prediction = restored.forward(x);
    for (std::size_t i = 0; i < prediction.numel(); ++i) assert(std::abs(prediction.data()[i] - restored_prediction.data()[i]) < 1e-6f);
    std::remove(checkpoint.c_str());
    return 0;
}
