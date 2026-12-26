#include "nism/training.hpp"
#include <iostream>

int main() {
    const nism::Tensor x({4, 1}, {0.0f, 1.0f, 2.0f, 3.0f});
    const nism::Tensor y({4, 1}, {2.0f, 5.0f, 8.0f, 11.0f});
    nism::Linear model(1, 1);
    nism::SGD optimizer(model.parameters(), 0.05f);

    for (int step = 0; step < 300; ++step) {
        const auto prediction = model.forward(x);
        auto loss = nism::mean_squared_error(prediction, y);
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
        if (step % 50 == 0) std::cout << "step=" << step << " loss=" << loss.item() << "\n";
    }

    std::cout << "prediction=" << model.forward(x).repr() << "\n";
    return 0;
}
