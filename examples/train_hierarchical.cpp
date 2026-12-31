#include "nism/hierarchical_model.hpp"
#include "nism/trainer.hpp"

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
        } else if (c == '\\') escaped = true;
        else if (c == '"') break;
        else value.push_back(c);
    }
    return value;
}

struct Options {
    std::string data_path = "data/wikipedia_es_5000.jsonl";
    bool full = false;
    std::size_t max_steps = 10;
    std::size_t articles = 256;
    std::size_t max_chars = 2000;
    std::size_t batch_size = 2;
    std::size_t sequence_length = 64;
    std::string phase = "joint";
    std::string routing = "soft";
    std::string checkpoint;
};

std::size_t parse_size(const std::string& value, const char* name) {
    try { return static_cast<std::size_t>(std::stoull(value)); }
    catch (...) { throw std::invalid_argument(std::string("invalid value for ") + name); }
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--full") options.full = true;
        else if (argument == "--tiny") options.full = false;
        else if (argument.rfind("--steps=", 0) == 0) options.max_steps = parse_size(argument.substr(8), "--steps");
        else if (argument.rfind("--articles=", 0) == 0) options.articles = parse_size(argument.substr(11), "--articles");
        else if (argument.rfind("--sequence=", 0) == 0) options.sequence_length = parse_size(argument.substr(11), "--sequence");
        else if (argument.rfind("--batch=", 0) == 0) options.batch_size = parse_size(argument.substr(8), "--batch");
        else if (argument.rfind("--data=", 0) == 0) options.data_path = argument.substr(7);
        else if (argument.rfind("--phase=", 0) == 0) options.phase = argument.substr(8);
        else if (argument.rfind("--routing=", 0) == 0) options.routing = argument.substr(10);
        else if (argument.rfind("--checkpoint=", 0) == 0) options.checkpoint = argument.substr(13);
        else throw std::invalid_argument("unknown argument: " + argument);
    }
    return options;
}

void configure_training_phase(nism::HierarchicalLanguageModel& model, const std::string& phase) {
    if (phase != "joint" && phase != "router" && phase != "spanish" && phase != "english" && phase != "math")
        throw std::invalid_argument("unknown phase: " + phase);
    for (const auto& item : model.named_parameters()) {
        bool train = phase == "joint";
        if (phase == "router") train = item.name.find("router.") != std::string::npos;
        if (phase == "spanish") train = item.name.rfind("routing.experts.0.experts.0.", 0) == 0;
        if (phase == "english") train = item.name.rfind("routing.experts.0.experts.1.", 0) == 0;
        if (phase == "math") train = item.name.rfind("routing.experts.1.", 0) == 0;
        const_cast<nism::Tensor&>(item.tensor).set_requires_grad(train);
    }
    if (model.trainable_parameters().empty()) throw std::invalid_argument("selected phase has no trainable parameters");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        if (options.full)
            throw std::invalid_argument("--full es la topologia jerarquica antigua, no Nism100M; no se inicia entrenamiento");
        const std::size_t tokenizer_vocabulary = options.full ? 30000 : 512;
        const std::size_t embedding_dimension = options.full ? 512 : 64;
        const std::size_t language_feedforward = options.full ? 3584 : 128;
        const std::size_t layers = options.full ? 8 : 1;
        const std::size_t math_feedforward = options.full ? 4096 : 96;

        std::ifstream input_file(options.data_path);
        if (!input_file) throw std::runtime_error("cannot open " + options.data_path);
        std::vector<std::string> texts;
        std::string line;
        while (texts.size() < options.articles && std::getline(input_file, line)) {
            const auto text = json_string_field(line, "text");
            if (!text.empty()) texts.push_back(text.substr(0, options.max_chars));
        }
        if (texts.empty()) throw std::runtime_error("dataset contains no usable text");

        nism::BPETokenizer tokenizer;
        tokenizer.train(texts, tokenizer_vocabulary);
        std::vector<std::vector<std::uint32_t>> sequences;
        std::size_t token_count = 0;
        for (const auto& text : texts) {
            auto sequence = tokenizer.encode(text);
            if (sequence.size() >= 2) {
                token_count += sequence.size();
                sequences.push_back(std::move(sequence));
            }
        }
        if (sequences.empty()) throw std::runtime_error("dataset produced no trainable sequences");

        nism::HierarchicalLanguageModel model(tokenizer.vocabulary_size(), embedding_dimension,
                                              language_feedforward, layers, math_feedforward);
        if (options.routing == "soft") {
            model.main_bank().set_routing_mode(nism::RoutingMode::Soft);
            model.language_bank().set_routing_mode(nism::RoutingMode::Soft);
        } else if (options.routing == "top1") {
            model.main_bank().set_routing_mode(nism::RoutingMode::Top1);
            model.language_bank().set_routing_mode(nism::RoutingMode::Top1);
        } else throw std::invalid_argument("routing must be soft or top1");
        model.main_bank().set_placement_mode(nism::PlacementMode::Automatic);
        model.language_bank().set_placement_mode(nism::PlacementMode::Automatic);
        model.main_bank().set_gpu_expert_capacity(1);
        model.language_bank().set_gpu_expert_capacity(1);
        model.main_bank().set_cpu_batch_threshold(32);
        model.language_bank().set_cpu_batch_threshold(32);
        configure_training_phase(model, options.phase);

        nism::AdamW optimizer(model.trainable_parameters(), options.full ? 1e-4f : 1e-3f);
        nism::BatchLoader loader(std::move(sequences), options.batch_size, options.sequence_length,
                                 nism::BPETokenizer::end_of_text_id);
        nism::TrainConfig config;
        config.epochs = 1;
        config.max_steps = options.max_steps;
        config.log_every = 1;
        config.max_gradient_norm = 1.0f;
        nism::Trainer trainer(model, optimizer, config);

        std::size_t parameter_count = 0;
        for (const auto& parameter : model.parameters()) parameter_count += parameter.numel();
        std::cout << "profile=" << (options.full ? "full-100m" : "tiny")
                  << " articles=" << texts.size()
                  << " vocabulary=" << tokenizer.vocabulary_size()
                  << " tokens=" << token_count
                  << " parameters=" << parameter_count
                  << " phase=" << options.phase
                  << " routing=" << options.routing << "\n";
        const auto stats = trainer.fit(loader);
        std::cout << "steps=" << stats.steps << " mean_loss=" << stats.mean_loss
                  << " last_loss=" << stats.last_loss << "\n";
        const auto& main_usage = model.main_bank().placement_policy().usage();
        std::cout << "main_routes=";
        for (const auto& item : main_usage) std::cout << ' ' << item.tokens;
        std::cout << "\n";
        if (!options.checkpoint.empty()) {
            nism::save_checkpoint(options.checkpoint, model, &optimizer);
            std::cout << "checkpoint=" << options.checkpoint << "\n";
        }
        return stats.steps > 0 && stats.last_loss > 0.0f ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "train-hierarchical: " << error.what() << '\n';
        return 2;
    }
}
