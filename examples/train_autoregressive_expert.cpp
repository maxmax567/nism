#include "nism/experts.hpp"
#include "nism/language_model.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <vector>

namespace {

class TinyAutoregressiveModel final : public nism::Module {
public:
    TinyAutoregressiveModel(std::size_t vocabulary, std::size_t hidden, std::size_t expert_hidden)
        : embedding_(vocabulary, hidden),
          expert_(make_expert(hidden, expert_hidden)),
          language_head_(hidden, vocabulary) {}

    nism::Tensor forward(const nism::Tensor& token_ids) const override {
        return language_head_.forward(expert_->forward(embedding_.forward(token_ids)));
    }

    std::vector<nism::NamedParameter> named_parameters() const override {
        std::vector<nism::NamedParameter> result;
        for (const auto& item : embedding_.named_parameters()) result.push_back({"embedding." + item.name, item.tensor});
        for (const auto& item : expert_->named_parameters()) result.push_back({"expert." + item.name, item.tensor});
        for (const auto& item : language_head_.named_parameters()) result.push_back({"language_head." + item.name, item.tensor});
        return result;
    }

    void set_soft_routing() { expert_->set_routing_mode(nism::RoutingMode::Soft); }

private:
    static std::shared_ptr<nism::ExpertCellBank> make_expert(std::size_t hidden, std::size_t expert_hidden) {
        std::vector<std::shared_ptr<nism::Module>> layers;
        layers.push_back(std::make_shared<nism::Linear>(hidden, expert_hidden));
        layers.push_back(std::make_shared<nism::GELU>());
        layers.push_back(std::make_shared<nism::Linear>(expert_hidden, hidden));
        auto cell = std::make_shared<nism::Sequential>(std::move(layers));
        std::vector<std::shared_ptr<nism::Module>> experts;
        experts.push_back(std::move(cell));
        return std::make_shared<nism::ExpertCellBank>(hidden, std::move(experts));
    }

    nism::Embedding embedding_;
    std::shared_ptr<nism::ExpertCellBank> expert_;
    nism::Linear language_head_;
};

std::size_t argmax_last_row(const nism::Tensor& logits) {
    const auto vocabulary = logits.shape()[1];
    const auto last = logits.shape()[0] - 1;
    return static_cast<std::size_t>(std::distance(
        logits.data().begin() + static_cast<std::ptrdiff_t>(last * vocabulary),
        std::max_element(logits.data().begin() + static_cast<std::ptrdiff_t>(last * vocabulary),
                         logits.data().begin() + static_cast<std::ptrdiff_t>((last + 1) * vocabulary))));
}

} // namespace

int main() {
    constexpr std::size_t vocabulary = 8;
    constexpr std::size_t hidden = 32;
    constexpr std::size_t expert_hidden = 96;

    TinyAutoregressiveModel model(vocabulary, hidden, expert_hidden);
    model.set_soft_routing();

    // Repetimos una secuencia sencilla para comprobar next-token prediction:
    // 1 -> 2 -> 3 -> 4 -> 1 -> ...
    const nism::Tensor input({8}, {1, 2, 3, 4, 1, 2, 3, 4});
    const nism::Tensor target({8}, {2, 3, 4, 1, 2, 3, 4, 1});
    nism::AdamW optimizer(model.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f);

    std::size_t parameter_count = 0;
    for (const auto& parameter : model.named_parameters()) parameter_count += parameter.tensor.numel();
    std::cout << "parameters=" << parameter_count << " vocabulary=" << vocabulary
              << " expert_cell=1" << "\n";

    float first_loss = 0.0f;
    float last_loss = 0.0f;
    for (int epoch = 1; epoch <= 80; ++epoch) {
        const auto logits = model.forward(input);
        auto loss = nism::cross_entropy(logits, target);
        if (epoch == 1) first_loss = loss.item();
        last_loss = loss.item();
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
        if (epoch == 1 || epoch % 20 == 0 || epoch == 80) {
            std::cout << "epoch=" << epoch << " loss=" << last_loss << "\n";
        }
    }

    nism::Tensor context({1}, std::vector<float>{1.0f});
    std::vector<std::size_t> generated{1};
    for (int step = 0; step < 7; ++step) {
        const auto logits = model.forward(context);
        const auto next = argmax_last_row(logits);
        generated.push_back(next);
        context = nism::Tensor({1}, std::vector<float>{static_cast<float>(next)});
    }

    std::cout << "first_loss=" << first_loss << " last_loss=" << last_loss << " generated=";
    for (const auto token : generated) std::cout << token << ' ';
    std::cout << "\n";
    return last_loss < first_loss ? 0 : 1;
}
