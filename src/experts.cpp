#include "nism/experts.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace nism {
namespace {
void require_matrix(const Tensor& input, const char* operation) {
    if (input.shape().size() != 2) throw std::invalid_argument(std::string(operation) + ": expected [tokens, hidden]");
}
}

ExpertRouter::ExpertRouter(std::size_t input_dimension, std::size_t expert_count)
    : projection_(input_dimension, expert_count), expert_count_(expert_count) {
    if (input_dimension == 0 || expert_count == 0) throw std::invalid_argument("ExpertRouter: dimensions must be positive");
}

Tensor ExpertRouter::forward(const Tensor& input) const {
    require_matrix(input, "ExpertRouter::forward");
    return projection_.forward(input);
}

Tensor ExpertRouter::probabilities(const Tensor& input) const {
    return softmax_rows(forward(input));
}

std::vector<std::size_t> ExpertRouter::route(const Tensor& input) const {
    const auto probs = probabilities(input);
    std::vector<std::size_t> result(input.shape()[0], 0);
    for (std::size_t token = 0; token < input.shape()[0]; ++token) {
        result[token] = static_cast<std::size_t>(std::distance(
            probs.data().begin() + static_cast<std::ptrdiff_t>(token * expert_count_),
            std::max_element(probs.data().begin() + static_cast<std::ptrdiff_t>(token * expert_count_),
                             probs.data().begin() + static_cast<std::ptrdiff_t>((token + 1) * expert_count_))));
    }
    return result;
}

std::vector<NamedParameter> ExpertRouter::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : projection_.named_parameters()) result.push_back({"projection." + item.name, item.tensor});
    return result;
}

ExpertCellBank::ExpertCellBank(std::size_t input_dimension, std::vector<std::shared_ptr<Module>> experts)
    : router_(input_dimension, experts.size()), experts_(std::move(experts)) {
    if (experts_.empty()) throw std::invalid_argument("ExpertCellBank: at least one expert is required");
    for (const auto& expert : experts_) if (!expert) throw std::invalid_argument("ExpertCellBank: expert cannot be null");
}

Tensor ExpertCellBank::forward(const Tensor& input) const {
    require_matrix(input, "ExpertCellBank::forward");
    const auto probabilities = router_.probabilities(input);
    const auto routes = router_.route(input);
    const auto token_count = input.shape()[0];
    const auto hidden = input.shape()[1];
    std::vector<Tensor> outputs;
    outputs.reserve(experts_.size());
    for (const auto& expert : experts_) {
        auto output = expert->forward(input);
        if (output.shape() != input.shape()) throw std::invalid_argument("ExpertCellBank: expert must preserve [tokens, hidden]");
        outputs.push_back(std::move(output));
    }

    last_routes_ = routes;
    last_probabilities_ = probabilities.data();
    Tensor mixed = Tensor::zeros(input.shape());
    for (std::size_t expert_index = 0; expert_index < experts_.size(); ++expert_index) {
        std::vector<float> weights(token_count * hidden, 0.0f);
        for (std::size_t token = 0; token < token_count; ++token) {
            const float weight = mode_ == RoutingMode::Top1
                ? (routes[token] == expert_index ? 1.0f : 0.0f)
                : probabilities.data()[token * experts_.size() + expert_index];
            for (std::size_t dimension = 0; dimension < hidden; ++dimension) weights[token * hidden + dimension] = weight;
        }
        mixed = mixed + outputs[expert_index] * Tensor(input.shape(), std::move(weights));
    }
    return mixed;
}

std::vector<NamedParameter> ExpertCellBank::named_parameters() const {
    std::vector<NamedParameter> result;
    for (const auto& item : router_.named_parameters()) result.push_back({"router." + item.name, item.tensor});
    for (std::size_t index = 0; index < experts_.size(); ++index) {
        for (const auto& item : experts_[index]->named_parameters()) {
            result.push_back({"experts." + std::to_string(index) + "." + item.name, item.tensor});
        }
    }
    return result;
}

std::vector<std::size_t> ExpertCellBank::token_counts() const {
    std::vector<std::size_t> counts(experts_.size(), 0);
    for (const auto route : last_routes_) if (route < counts.size()) ++counts[route];
    return counts;
}

Tensor ExpertCellBank::load_balance_loss() const {
    if (last_routes_.empty()) return Tensor::scalar(0.0f);
    const auto counts = token_counts();
    const float expected = 1.0f / static_cast<float>(experts_.size());
    float loss = 0.0f;
    for (const auto count : counts) {
        const float actual = static_cast<float>(count) / static_cast<float>(last_routes_.size());
        const float delta = actual - expected;
        loss += delta * delta;
    }
    return Tensor::scalar(loss / static_cast<float>(experts_.size()));
}

} // namespace nism
