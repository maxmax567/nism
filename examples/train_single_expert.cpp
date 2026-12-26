#include "nism/experts.hpp"
#include "nism/language_model.hpp"

#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

class ThreeExpertLanguageModel final : public nism::Module {
public:
    ThreeExpertLanguageModel(std::size_t vocabulary, std::size_t hidden, std::size_t expert_hidden)
        : embedding_(vocabulary, hidden),
          experts_(hidden, make_experts(hidden, expert_hidden)),
          language_head_(hidden, vocabulary) {}

    nism::Tensor forward(const nism::Tensor& tokens) const override {
        return language_head_.forward(experts_.forward(embedding_.forward(tokens)));
    }

    std::vector<nism::NamedParameter> named_parameters() const override {
        std::vector<nism::NamedParameter> result;
        for (const auto& item : embedding_.named_parameters()) result.push_back({"embedding." + item.name, item.tensor});
        for (const auto& item : experts_.named_parameters()) result.push_back({"expert." + item.name, item.tensor});
        for (const auto& item : language_head_.named_parameters()) result.push_back({"language_head." + item.name, item.tensor});
        return result;
    }

private:
    static std::vector<std::shared_ptr<nism::Module>> make_experts(std::size_t hidden, std::size_t expert_hidden) {
        std::vector<std::shared_ptr<nism::Module>> experts;
        for (int index = 0; index < 3; ++index) {
            std::vector<std::shared_ptr<nism::Module>> layers;
            layers.push_back(std::make_shared<nism::SwiGLU>(hidden, expert_hidden));
            layers.push_back(std::make_shared<nism::SwiGLU>(hidden, expert_hidden));
            auto cell = std::make_shared<nism::Sequential>(std::move(layers));
            experts.push_back(std::move(cell));
        }
        return experts;
    }

    nism::Embedding embedding_;
    nism::ExpertCellBank experts_;
    nism::Linear language_head_;
};

float parameter_sum(const nism::Tensor& tensor) {
    float result = 0.0f;
    for (const auto value : tensor.data()) result += value;
    return result;
}

} // namespace

int main() {
    constexpr std::size_t vocabulary = 30000;
    constexpr std::size_t hidden = 512;
    constexpr std::size_t expert_hidden = 6400;
    constexpr std::size_t tokens = 12;

    ThreeExpertLanguageModel model(vocabulary, hidden, expert_hidden);
    const nism::Tensor input({tokens}, {
        7.0f, 19.0f, 42.0f, 91.0f, 7.0f, 19.0f,
        42.0f, 91.0f, 7.0f, 19.0f, 42.0f, 91.0f});
    const nism::Tensor target({tokens}, {
        19.0f, 42.0f, 91.0f, 7.0f, 19.0f, 42.0f,
        91.0f, 7.0f, 19.0f, 42.0f, 91.0f, 7.0f});

    std::size_t parameter_count = 0;
    std::vector<nism::Tensor> expert_zero_parameters;
    float expert_one_before = 0.0f;
    for (const auto& parameter : model.named_parameters()) {
        parameter_count += parameter.tensor.numel();
        if (parameter.name.rfind("expert.experts.0.", 0) == 0) expert_zero_parameters.push_back(parameter.tensor);
        if (parameter.name.rfind("expert.experts.1.", 0) == 0) expert_one_before += parameter_sum(parameter.tensor);
    }

    nism::AdamW optimizer(std::move(expert_zero_parameters), 0.001f, 0.9f, 0.999f, 1e-8f, 0.0f);
    std::cout << "parameters=" << parameter_count << " experts=3 selected_expert=0\n";

    const auto first_output = model.forward(input);
    auto first_loss = nism::cross_entropy(first_output, target);
    const float first_value = first_loss.item();
    first_loss.backward();
    float selected_gradient = 0.0f;
    for (const auto& parameter : model.named_parameters()) {
        if (parameter.name.rfind("expert.experts.0.", 0) == 0) {
            for (const auto value : parameter.tensor.grad()) selected_gradient += value < 0.0f ? -value : value;
        }
    }
    optimizer.step();
    optimizer.zero_grad();

    const auto second_output = model.forward(input);
    auto second_loss = nism::cross_entropy(second_output, target);
    const float second_value = second_loss.item();

    float expert_one_after = 0.0f;
    for (const auto& parameter : model.named_parameters()) {
        if (parameter.name.rfind("expert.experts.1.", 0) == 0) expert_one_after += parameter_sum(parameter.tensor);
    }

    std::cout << "loss_before=" << first_value << " loss_after=" << second_value
              << " selected_gradient_l1=" << selected_gradient
              << " frozen_expert_delta=" << (expert_one_after - expert_one_before) << "\n";
    return selected_gradient > 0.0f && expert_one_after == expert_one_before ? 0 : 1;
}
