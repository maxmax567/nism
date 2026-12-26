#include "nism/experts.hpp"
#include "nism/language_model.hpp"

#include <cmath>
#include <iostream>
#include <memory>

int main() {
    constexpr std::size_t hidden = 512;
    constexpr std::size_t expert_hidden = 9216;
    constexpr std::size_t output_size = 1024;
    constexpr std::size_t tokens = 16;

    std::vector<std::shared_ptr<nism::Module>> expert_layers;
    expert_layers.push_back(std::make_shared<nism::Linear>(hidden, expert_hidden));
    expert_layers.push_back(std::make_shared<nism::GELU>());
    expert_layers.push_back(std::make_shared<nism::Linear>(expert_hidden, hidden));
    auto expert = std::make_shared<nism::Sequential>(std::move(expert_layers));

    std::vector<std::shared_ptr<nism::Module>> experts;
    experts.push_back(expert);
    auto bank = std::make_shared<nism::ExpertCellBank>(hidden, std::move(experts));

    std::vector<std::shared_ptr<nism::Module>> model_layers;
    model_layers.push_back(bank);
    model_layers.push_back(std::make_shared<nism::Linear>(hidden, output_size));
    nism::Sequential model(std::move(model_layers));

    std::size_t parameter_count = 0;
    for (const auto& parameter : model.named_parameters()) parameter_count += parameter.tensor.numel();
    std::cout << "parameters=" << parameter_count << " experts=1 expert_hidden=" << expert_hidden << "\n";

    const auto input = nism::Tensor::randn({tokens, hidden}, 0.1f);
    const auto target = nism::Tensor::zeros({tokens, output_size});
    nism::AdamW optimizer(model.parameters(), 1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);
    for (int step = 1; step <= 4; ++step) {
        auto prediction = model.forward(input);
        auto loss = nism::mean_squared_error(prediction, target);
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
        std::cout << "step=" << step << " loss=" << loss.item() << "\n";
    }
    return 0;
}
