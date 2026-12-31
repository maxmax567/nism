#include "nism/training.hpp"

#include <cmath>
#include <cstdint>
#include <atomic>
#include <fstream>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace nism {
namespace {
constexpr std::uint32_t checkpoint_version = 1;
constexpr std::uint64_t max_checkpoint_string_size = 16ull * 1024ull * 1024ull;
constexpr std::uint64_t max_checkpoint_rank = 64;

template <typename T>
void write_value(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!out) throw std::runtime_error("checkpoint: write failed");
}

template <typename T>
T read_value(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("checkpoint: truncated file");
    return value;
}

void write_string(std::ofstream& out, const std::string& value) {
    write_value(out, static_cast<std::uint64_t>(value.size()));
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
    if (!out) throw std::runtime_error("checkpoint: write failed");
}

std::string read_string(std::ifstream& in) {
    const auto size = read_value<std::uint64_t>(in);
    if (size > max_checkpoint_string_size || size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::runtime_error("checkpoint: string size limit exceeded");
    std::string value(static_cast<std::size_t>(size), '\0');
    if (!value.empty()) in.read(value.data(), static_cast<std::streamsize>(value.size()));
    if (!in) throw std::runtime_error("checkpoint: truncated string");
    return value;
}

void write_vector(std::ofstream& out, const std::vector<float>& values) {
    write_value(out, static_cast<std::uint64_t>(values.size()));
    if (!values.empty()) {
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
        if (!out) throw std::runtime_error("checkpoint: write failed");
    }
}

std::vector<float> read_vector(std::ifstream& in, std::size_t expected_size) {
    const auto size = read_value<std::uint64_t>(in);
    if (size != expected_size)
        throw std::runtime_error("checkpoint: vector size mismatch");
    if (size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
        size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max() / sizeof(float)))
        throw std::runtime_error("checkpoint: vector size limit exceeded");
    std::vector<float> values(static_cast<std::size_t>(size));
    if (!values.empty()) {
        in.read(reinterpret_cast<char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(float)));
        if (!in) throw std::runtime_error("checkpoint: truncated vector");
    }
    return values;
}
}

std::vector<Tensor> Module::parameters() const { std::vector<Tensor> result; for (const auto& item : named_parameters()) result.push_back(item.tensor); return result; }
std::vector<Tensor> Module::trainable_parameters() const { std::vector<Tensor> result; for (const auto& item : named_parameters()) if (item.tensor.requires_grad()) result.push_back(item.tensor); return result; }
Linear::Linear(std::size_t input_features, std::size_t output_features) : weight_(Tensor::randn({input_features, output_features}, 0.1f, true)), bias_(Tensor::zeros({output_features}, true)) {}
Tensor Linear::forward(const Tensor& input) const { return add_row_bias(matmul(input, weight_), bias_); }
std::vector<NamedParameter> Linear::named_parameters() const { return {{"weight", weight_}, {"bias", bias_}}; }
std::vector<Tensor> Linear::parameters() const { return Module::parameters(); }

Sequential::Sequential(std::vector<std::shared_ptr<Module>> modules) : modules_(std::move(modules)) {
    for (const auto& module : modules_) if (!module) throw std::invalid_argument("Sequential: null module");
}
void Sequential::add(std::shared_ptr<Module> module) {
    if (!module) throw std::invalid_argument("Sequential: cannot add null module");
    modules_.push_back(std::move(module));
}
Tensor Sequential::forward(const Tensor& input) const {
    Tensor value = input;
    for (const auto& module : modules_) value = module->forward(value);
    return value;
}
std::vector<NamedParameter> Sequential::named_parameters() const {
    std::vector<NamedParameter> result;
    for (std::size_t index = 0; index < modules_.size(); ++index)
        for (const auto& parameter : modules_[index]->named_parameters())
            result.push_back({std::to_string(index) + "." + parameter.name, parameter.tensor});
    return result;
}

SGD::SGD(std::vector<Tensor> parameters, float learning_rate) : parameters_(std::move(parameters)), learning_rate_(learning_rate) { if (learning_rate <= 0.0f) throw std::invalid_argument("SGD: learning rate must be positive"); }
void SGD::step() { for (auto& parameter : parameters_) { auto& values = parameter.data(); const auto& gradients = parameter.grad(); for (std::size_t i = 0; i < values.size(); ++i) values[i] -= learning_rate_ * gradients[i]; } }
void SGD::zero_grad() { for (auto& parameter : parameters_) parameter.zero_grad(); }

AdamW::AdamW(std::vector<Tensor> parameters, float learning_rate, float beta1, float beta2, float epsilon, float weight_decay) : parameters_(std::move(parameters)), learning_rate_(learning_rate), beta1_(beta1), beta2_(beta2), epsilon_(epsilon), weight_decay_(weight_decay) {
    if (learning_rate <= 0.0f || beta1 < 0.0f || beta1 >= 1.0f || beta2 < 0.0f || beta2 >= 1.0f || epsilon <= 0.0f || weight_decay < 0.0f) throw std::invalid_argument("AdamW: invalid hyperparameter");
    for (const auto& parameter : parameters_) states_.push_back({std::vector<float>(parameter.numel(), 0.0f), std::vector<float>(parameter.numel(), 0.0f)});
}
void AdamW::step() {
    ++step_count_; const float correction1 = 1.0f - std::pow(beta1_, static_cast<float>(step_count_)); const float correction2 = 1.0f - std::pow(beta2_, static_cast<float>(step_count_));
    for (std::size_t p = 0; p < parameters_.size(); ++p) { auto& parameter = parameters_[p]; auto& values = parameter.data(); const auto& gradients = parameter.grad(); auto& state = states_[p]; for (std::size_t i = 0; i < values.size(); ++i) { state.first_moment[i] = beta1_ * state.first_moment[i] + (1.0f - beta1_) * gradients[i]; state.second_moment[i] = beta2_ * state.second_moment[i] + (1.0f - beta2_) * gradients[i] * gradients[i]; const float update = (state.first_moment[i] / correction1) / (std::sqrt(state.second_moment[i] / correction2) + epsilon_); values[i] -= learning_rate_ * (update + weight_decay_ * values[i]); } }
}
void AdamW::zero_grad() { for (auto& parameter : parameters_) parameter.zero_grad(); }
void AdamW::load_states(std::vector<State> states, std::size_t step_count) { if (states.size() != parameters_.size()) throw std::invalid_argument("AdamW: state parameter count mismatch"); for (std::size_t i = 0; i < states.size(); ++i) if (states[i].first_moment.size() != parameters_[i].numel() || states[i].second_moment.size() != parameters_[i].numel()) throw std::invalid_argument("AdamW: state shape mismatch"); states_ = std::move(states); step_count_ = step_count; }

void write_checkpoint_file(const std::string& path, const Module& module, const AdamW* optimizer) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("checkpoint: cannot open for writing");
    out.write("NCKP", 4);
    write_value(out, checkpoint_version);
    const auto parameters = module.named_parameters();
    write_value(out, static_cast<std::uint64_t>(parameters.size()));
    for (const auto& item : parameters) {
        write_string(out, item.name);
        write_value(out, static_cast<std::uint64_t>(item.tensor.shape().size()));
        for (auto dim : item.tensor.shape()) write_value(out, static_cast<std::uint64_t>(dim));
        write_vector(out, item.tensor.data());
    }
    write_value(out, static_cast<std::uint8_t>(optimizer ? 1 : 0));
    if (optimizer) {
        write_value(out, static_cast<std::uint64_t>(optimizer->step_count()));
        for (const auto& state : optimizer->states()) {
            write_vector(out, state.first_moment);
            write_vector(out, state.second_moment);
        }
    }
    out.flush();
    if (!out) throw std::runtime_error("checkpoint: flush failed");
    out.close();
    if (!out) throw std::runtime_error("checkpoint: close failed");
}

void save_checkpoint(const std::string& path, const Module& module, const AdamW* optimizer) {
    static std::atomic<std::uint64_t> temporary_counter{0};
    const auto temporary_path = path + ".tmp." + std::to_string(++temporary_counter);
    try {
        write_checkpoint_file(temporary_path, module, optimizer);
        std::error_code error;
        std::filesystem::rename(temporary_path, path, error);
        if (error) throw std::runtime_error("checkpoint: atomic rename failed: " + error.message());
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary_path, ignored);
        throw;
    }
}

void load_checkpoint(const std::string& path, Module& module, AdamW* optimizer) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("checkpoint: cannot open for reading");
    char magic[4]{};
    in.read(magic, 4);
    if (!in || std::string(magic, 4) != "NCKP" || read_value<std::uint32_t>(in) != checkpoint_version)
        throw std::runtime_error("checkpoint: unsupported format");

    const auto count = read_value<std::uint64_t>(in);
    auto parameters = module.named_parameters();
    if (count != parameters.size()) throw std::runtime_error("checkpoint: parameter count mismatch");

    // Parse everything into temporary storage. No model or optimizer mutation occurs here.
    std::vector<std::vector<float>> loaded_values;
    loaded_values.reserve(parameters.size());
    for (const auto& item : parameters) {
        if (read_string(in) != item.name) throw std::runtime_error("checkpoint: parameter name mismatch");
        const auto rank = read_value<std::uint64_t>(in);
        if (rank != item.tensor.shape().size() || rank > max_checkpoint_rank)
            throw std::runtime_error("checkpoint: rank mismatch");
        for (std::size_t d = 0; d < static_cast<std::size_t>(rank); ++d)
            if (read_value<std::uint64_t>(in) != item.tensor.shape()[d])
                throw std::runtime_error("checkpoint: shape mismatch");
        loaded_values.push_back(read_vector(in, item.tensor.numel()));
    }

    const auto optimizer_flag = read_value<std::uint8_t>(in);
    if (optimizer_flag > 1) throw std::runtime_error("checkpoint: invalid optimizer flag");
    std::vector<AdamW::State> loaded_states;
    std::uint64_t loaded_step = 0;
    if (optimizer_flag != 0) {
        if (!optimizer) throw std::runtime_error("checkpoint: optimizer state present but no optimizer supplied");
        loaded_step = read_value<std::uint64_t>(in);
        loaded_states.reserve(parameters.size());
        for (const auto& parameter : parameters)
            loaded_states.push_back({read_vector(in, parameter.tensor.numel()),
                                     read_vector(in, parameter.tensor.numel())});
    }

    // Commit phase: all validation and allocations succeeded.
    for (std::size_t index = 0; index < parameters.size(); ++index)
        parameters[index].tensor.data() = std::move(loaded_values[index]);
    if (optimizer_flag != 0) optimizer->load_states(std::move(loaded_states), loaded_step);
}
} // namespace nism
