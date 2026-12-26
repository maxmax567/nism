#include "nism/training.hpp"
#include <cassert>
#include <cmath>

int main() {
    const nism::Tensor x({4, 1}, {0.0f, 1.0f, 2.0f, 3.0f});
    const nism::Tensor y({4, 1}, {2.0f, 5.0f, 8.0f, 11.0f});
    nism::Linear model(1, 1);
    nism::SGD optimizer(model.parameters(), 0.05f);

    float first_loss = 0.0f;
    float last_loss = 0.0f;
    for (int step = 0; step < 300; ++step) {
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
    return 0;
}
