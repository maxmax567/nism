#include "nism/training.hpp"

#include <cassert>
#include <cmath>

int main() {
    nism::Linear layer(2, 1);
    const auto frozen_before = layer.weight().data();
    layer.weight().set_requires_grad(false);
    nism::AdamW optimizer(layer.trainable_parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);

    const nism::Tensor input({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
    const nism::Tensor target({2, 1}, {2.0f, 2.0f});
    auto loss = nism::mean_squared_error(layer.forward(input), target);
    loss.backward();
    optimizer.step();

    assert(layer.weight().data() == frozen_before);
    assert(std::abs(layer.bias().data()[0]) > 0.0f);
    assert(layer.weight().grad()[0] == 0.0f);
    return 0;
}
