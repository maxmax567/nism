#include "nism/trainer.hpp"
#include <iostream>

int main() {
    nism::BPETokenizer tokenizer;
    tokenizer.train({"nism aprende lenguaje", "nism entrena modelos locales", "lenguaje local"}, 300);
    std::vector<std::vector<std::uint32_t>> sequences;
    for (const auto& text : {"nism aprende lenguaje", "nism entrena modelos locales", "lenguaje local"}) sequences.push_back(tokenizer.encode(text));

    nism::LanguageModel model(tokenizer.vocabulary_size(), 32, 64, 1);
    nism::AdamW optimizer(model.parameters(), 0.002f, 0.9f, 0.999f, 1e-8f, 0.01f);
    nism::BatchLoader loader(sequences, 2, 32, tokenizer.end_of_text_id);
    nism::TrainConfig config; config.epochs = 3; config.log_every = 1; config.checkpoint_every = 0;
    nism::Trainer trainer(model, optimizer, config);
    const auto stats = trainer.fit(loader);
    std::cout << "steps=" << stats.steps << " mean_loss=" << stats.mean_loss << " last_loss=" << stats.last_loss << "\n";
    return 0;
}
