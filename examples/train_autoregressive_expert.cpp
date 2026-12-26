#include "nism/data.hpp"
#include "nism/experts.hpp"
#include "nism/language_model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

namespace {

class TextAutoregressiveModel final : public nism::Module {
public:
    TextAutoregressiveModel(std::size_t vocabulary, std::size_t hidden, std::size_t expert_hidden)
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

std::vector<float> as_float_ids(const std::vector<std::uint32_t>& ids) {
    std::vector<float> values;
    values.reserve(ids.size());
    for (const auto id : ids) values.push_back(static_cast<float>(id));
    return values;
}

std::size_t argmax_last_row(const nism::Tensor& logits) {
    const auto vocabulary = logits.shape()[1];
    const auto last = logits.shape()[0] - 1;
    const auto begin = logits.data().begin() + static_cast<std::ptrdiff_t>(last * vocabulary);
    const auto end = begin + static_cast<std::ptrdiff_t>(vocabulary);
    return static_cast<std::size_t>(std::distance(begin, std::max_element(begin, end)));
}

} // namespace

int main() {
    constexpr std::size_t tokenizer_vocabulary = 384;
    constexpr std::size_t hidden = 64;
    constexpr std::size_t expert_hidden = 192;

    const std::vector<std::string> texts = {
        "Nism es un runtime local de inteligencia artificial.",
        "Nism entrena modelos pequenos con una Expert Cell.",
        "El router selecciona expertos segun el contexto.",
        "La inferencia autoregresiva predice el siguiente token.",
        "Los modelos locales pueden ejecutarse en hardware de consumo.",
        "Una Expert Cell intercambiable permite entrenar por separado.",
        "El lenguaje C++20 proporciona velocidad y control de memoria."
    };

    nism::BPETokenizer tokenizer;
    tokenizer.train(texts, tokenizer_vocabulary);

    std::vector<std::uint32_t> stream;
    for (const auto& text : texts) {
        const auto encoded = tokenizer.encode(text);
        stream.insert(stream.end(), encoded.begin(), encoded.end());
    }
    if (stream.size() < 2) return 1;

    TextAutoregressiveModel model(tokenizer.vocabulary_size(), hidden, expert_hidden);
    nism::AdamW optimizer(model.parameters(), 0.003f, 0.9f, 0.999f, 1e-8f, 0.01f);

    std::size_t parameter_count = 0;
    for (const auto& parameter : model.named_parameters()) parameter_count += parameter.tensor.numel();
    std::cout << "parameters=" << parameter_count
              << " vocabulary=" << tokenizer.vocabulary_size()
              << " training_tokens=" << stream.size()
              << " expert_cell=1\n";

    const std::vector<std::uint32_t> input_ids(stream.begin(), stream.end() - 1);
    const std::vector<std::uint32_t> target_ids(stream.begin() + 1, stream.end());
    const nism::Tensor input({input_ids.size()}, as_float_ids(input_ids));
    const nism::Tensor targets({target_ids.size()}, as_float_ids(target_ids));

    float first_loss = 0.0f;
    float last_loss = 0.0f;
    for (int epoch = 1; epoch <= 120; ++epoch) {
        const auto logits = model.forward(input);
        auto loss = nism::cross_entropy(logits, targets);
        if (epoch == 1) first_loss = loss.item();
        last_loss = loss.item();
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
        if (epoch == 1 || epoch % 30 == 0 || epoch == 120) {
            std::cout << "epoch=" << epoch << " loss=" << last_loss << "\n";
        }
    }

    const std::string prompt = "Nism ";
    auto prompt_ids = tokenizer.encode(prompt);
    if (!prompt_ids.empty() && prompt_ids.back() == nism::BPETokenizer::end_of_text_id) prompt_ids.pop_back();
    auto generated_ids = prompt_ids;
    for (int step = 0; step < 36; ++step) {
        const nism::Tensor context({generated_ids.size()}, as_float_ids(generated_ids));
        const auto logits = model.forward(context);
        generated_ids.push_back(static_cast<std::uint32_t>(argmax_last_row(logits)));
    }

    std::cout << "first_loss=" << first_loss << " last_loss=" << last_loss << "\n";
    std::cout << "prompt=" << prompt << "\n";
    std::cout << "generated=" << tokenizer.decode(generated_ids) << "\n";
    return last_loss < first_loss ? 0 : 1;
}
