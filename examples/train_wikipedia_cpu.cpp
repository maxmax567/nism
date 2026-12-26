#include "nism/trainer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string json_string_field(const std::string& line, const std::string& field) {
    const std::string key = "\"" + field + "\"";
    const auto key_start = line.find(key);
    if (key_start == std::string::npos) return {};
    const auto colon = line.find(':', key_start + key.size());
    if (colon == std::string::npos) return {};
    const auto quote = line.find('"', colon + 1);
    if (quote == std::string::npos) return {};
    std::string value;
    bool escaped = false;
    for (std::size_t i = quote + 1; i < line.size(); ++i) {
        const char c = line[i];
        if (escaped) {
            switch (c) {
            case 'n': value.push_back('\n'); break;
            case 'r': value.push_back('\r'); break;
            case 't': value.push_back('\t'); break;
            case '"': value.push_back('"'); break;
            case '\\': value.push_back('\\'); break;
            default: value.push_back(c); break;
            }
            escaped = false;
        } else if (c == '\\') {
            escaped = true;
        } else if (c == '"') {
            break;
        } else {
            value.push_back(c);
        }
    }
    return value;
}

} // namespace

int main() {
    constexpr std::size_t tokenizer_vocabulary = 512;
    constexpr std::size_t train_articles = 256;
    constexpr std::size_t max_chars_per_article = 2000;
    constexpr std::size_t batch_size = 4;
    constexpr std::size_t sequence_length = 64;

    std::ifstream input_file("data/wikipedia_es_5000.jsonl");
    if (!input_file) throw std::runtime_error("cannot open data/wikipedia_es_5000.jsonl");

    std::vector<std::string> all_texts;
    std::vector<std::string> texts;
    std::string line;
    while (std::getline(input_file, line)) {
        const auto text = json_string_field(line, "text");
        if (text.empty()) continue;
        all_texts.push_back(text);
        if (texts.size() < train_articles) texts.push_back(text.substr(0, max_chars_per_article));
    }
    if (all_texts.size() < train_articles) throw std::runtime_error("not enough articles in local sample");

    nism::BPETokenizer tokenizer;
    tokenizer.train(texts, tokenizer_vocabulary);

    std::vector<std::vector<std::uint32_t>> sequences;
    sequences.reserve(texts.size());
    std::size_t token_count = 0;
    for (const auto& text : texts) {
        auto sequence = tokenizer.encode(text);
        if (sequence.size() >= 2) {
            token_count += sequence.size();
            sequences.push_back(std::move(sequence));
        }
    }

    nism::LanguageModel model(tokenizer.vocabulary_size(), 64, 128, 1);
    nism::AdamW optimizer(model.parameters(), 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f);
    nism::BatchLoader loader(std::move(sequences), batch_size, sequence_length,
                             nism::BPETokenizer::end_of_text_id);
    nism::TrainConfig config;
    config.epochs = 1;
    config.max_steps = 20;
    config.log_every = 5;
    config.max_gradient_norm = 1.0f;
    nism::Trainer trainer(model, optimizer, config);

    std::cout << "loaded_articles=" << all_texts.size()
              << " train_articles=" << texts.size()
              << " vocabulary=" << tokenizer.vocabulary_size()
              << " train_tokens=" << token_count << "\n";
    const auto stats = trainer.fit(loader);
    std::cout << "steps=" << stats.steps << " mean_loss=" << stats.mean_loss
              << " last_loss=" << stats.last_loss << "\n";
    return stats.steps > 0 && stats.last_loss > 0.0f ? 0 : 1;
}
