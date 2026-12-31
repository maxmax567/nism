#include "nism/experts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace nism {
namespace {
void require_matrix(const Tensor& input, const char* operation) {
    if (input.shape().size() != 2) throw std::invalid_argument(std::string(operation) + ": expected [tokens, hidden]");
}
}

ExpertPlacementPolicy::ExpertPlacementPolicy(std::size_t expert_count)
    : gpu_capacity_(expert_count), preferred_devices_(expert_count, ExpertDevice::CUDA),
      gpu_resident_(expert_count, true), usage_(expert_count) {
    if (expert_count == 0) throw std::invalid_argument("ExpertPlacementPolicy: expert count must be positive");
}

void ExpertPlacementPolicy::validate_index(std::size_t expert_index) const {
    if (expert_index >= usage_.size()) throw std::out_of_range("ExpertPlacementPolicy: expert index out of range");
}

void ExpertPlacementPolicy::set_gpu_capacity(std::size_t expert_count) {
    if (expert_count > usage_.size()) throw std::invalid_argument("ExpertPlacementPolicy: GPU capacity exceeds expert count");
    gpu_capacity_ = expert_count;
    refresh_automatic_residency();
}

void ExpertPlacementPolicy::set_cpu_batch_threshold(std::size_t token_count) {
    if (token_count == 0) throw std::invalid_argument("ExpertPlacementPolicy: CPU threshold must be positive");
    cpu_batch_threshold_ = token_count;
}

void ExpertPlacementPolicy::set_preferred_device(std::size_t expert_index, ExpertDevice device) {
    validate_index(expert_index);
    preferred_devices_[expert_index] = device;
    if (mode_ == PlacementMode::Manual) gpu_resident_[expert_index] = device == ExpertDevice::CUDA;
}

ExpertDevice ExpertPlacementPolicy::preferred_device(std::size_t expert_index) const {
    validate_index(expert_index);
    return preferred_devices_[expert_index];
}

bool ExpertPlacementPolicy::gpu_resident(std::size_t expert_index) const {
    validate_index(expert_index);
    return gpu_resident_[expert_index];
}

bool ExpertPlacementPolicy::should_use_cuda(std::size_t expert_index, std::size_t token_count) const {
    validate_index(expert_index);
    return gpu_resident_[expert_index] && preferred_devices_[expert_index] == ExpertDevice::CUDA && token_count >= cpu_batch_threshold_;
}

void ExpertPlacementPolicy::refresh_automatic_residency() {
    if (mode_ != PlacementMode::Automatic) return;
    std::vector<std::size_t> order(usage_.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [this](std::size_t lhs, std::size_t rhs) {
        return usage_[lhs].tokens > usage_[rhs].tokens;
    });
    std::fill(gpu_resident_.begin(), gpu_resident_.end(), false);
    std::size_t resident = 0;
    for (const auto index : order) {
        if (resident >= gpu_capacity_) break;
        if (preferred_devices_[index] == ExpertDevice::CUDA) {
            gpu_resident_[index] = true;
            ++resident;
        }
    }
}

void ExpertPlacementPolicy::observe(const std::vector<std::size_t>& routes) {
    std::vector<std::size_t> batch_counts(usage_.size(), 0);
    for (const auto route : routes) if (route < usage_.size()) ++batch_counts[route];
    for (std::size_t index = 0; index < usage_.size(); ++index) {
        usage_[index].last_tokens = batch_counts[index];
        if (batch_counts[index] != 0) {
            ++usage_[index].calls;
            usage_[index].tokens += batch_counts[index];
        }
    }
    refresh_automatic_residency();
}

void ExpertPlacementPolicy::record_dispatch(std::size_t expert_index, std::size_t token_count, bool cuda) {
    validate_index(expert_index);
    if (cuda) ++usage_[expert_index].cuda_dispatches;
    else ++usage_[expert_index].cpu_dispatches;
    usage_[expert_index].last_tokens = token_count;
}

ExpertRouter::ExpertRouter(std::size_t input_dimension, std::size_t expert_count,
                           std::size_t hidden_dimension)
    : expert_count_(expert_count) {
    if (input_dimension == 0 || expert_count == 0) throw std::invalid_argument("ExpertRouter: dimensions must be positive");
    if (hidden_dimension == 0) projection_.emplace(input_dimension, expert_count);
    else {
        hidden_projection_.emplace(input_dimension, hidden_dimension);
        output_projection_.emplace(hidden_dimension, expert_count);
    }
}

Tensor ExpertRouter::forward(const Tensor& input) const {
    require_matrix(input, "ExpertRouter::forward");
    if (projection_) return projection_->forward(input);
    return output_projection_->forward(relu(hidden_projection_->forward(input)));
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
    if (projection_) {
        for (const auto& item : projection_->named_parameters()) result.push_back({"projection." + item.name, item.tensor});
    } else {
        for (const auto& item : hidden_projection_->named_parameters()) result.push_back({"hidden." + item.name, item.tensor});
        for (const auto& item : output_projection_->named_parameters()) result.push_back({"output." + item.name, item.tensor});
    }
    return result;
}

ExpertCellBank::ExpertCellBank(std::size_t input_dimension, std::vector<std::shared_ptr<Module>> experts,
                               std::size_t router_hidden_dimension)
    : router_(input_dimension, experts.size(), router_hidden_dimension),
      experts_(std::move(experts)), placement_(experts_.size()) {
    if (experts_.empty()) throw std::invalid_argument("ExpertCellBank: at least one expert is required");
    for (const auto& expert : experts_) if (!expert) throw std::invalid_argument("ExpertCellBank: expert cannot be null");
}

void ExpertCellBank::set_capacity_factor(float factor) {
    if (!std::isfinite(factor) || factor < 1.0f)
        throw std::invalid_argument("ExpertCellBank: capacity factor must be finite and at least 1");
    capacity_factor_ = factor;
}

Tensor ExpertCellBank::forward(const Tensor& input) const {
    require_matrix(input, "ExpertCellBank::forward");
    const auto probabilities = router_.probabilities(input);
    const auto token_count = input.shape()[0];
    std::vector<std::size_t> primary_routes(token_count, 0);
    for (std::size_t token = 0; token < token_count; ++token) {
        const auto row_begin = probabilities.data().begin() + static_cast<std::ptrdiff_t>(token * experts_.size());
        const auto row_end = row_begin + static_cast<std::ptrdiff_t>(experts_.size());
        primary_routes[token] = static_cast<std::size_t>(std::distance(row_begin, std::max_element(row_begin, row_end)));
    }
    last_probabilities_ = probabilities;
    if (mode_ == RoutingMode::Soft) {
        last_routes_ = primary_routes;
        last_capacity_ = token_count;
        last_fallback_tokens_ = 0;
        placement_.observe(last_routes_);
        std::vector<Tensor> outputs;
        outputs.reserve(experts_.size());
        for (const auto& expert : experts_) {
            auto output = expert->forward(input);
            if (output.shape() != input.shape()) throw std::invalid_argument("ExpertCellBank: expert must preserve [tokens, hidden]");
            outputs.push_back(std::move(output));
        }
        return route_mix(outputs, probabilities);
    }

    const double requested_capacity = std::ceil(static_cast<double>(capacity_factor_) * static_cast<double>(token_count) / static_cast<double>(experts_.size()));
    if (requested_capacity >= static_cast<double>(std::numeric_limits<std::size_t>::max()))
        throw std::overflow_error("ExpertCellBank: capacity exceeds addressable range");
    last_capacity_ = std::max<std::size_t>(1, static_cast<std::size_t>(requested_capacity));
    last_fallback_tokens_ = 0;
    std::vector<std::size_t> routes(token_count, 0);
    std::vector<std::size_t> capacity_used(experts_.size(), 0);
    for (std::size_t token = 0; token < token_count; ++token) {
        const auto row_begin = probabilities.data().begin() + static_cast<std::ptrdiff_t>(token * experts_.size());
        std::size_t assigned = primary_routes[token];
        if (capacity_used[assigned] >= last_capacity_) {
            assigned = experts_.size();
            float best_available_probability = -1.0f;
            for (std::size_t candidate = 0; candidate < experts_.size(); ++candidate) {
                if (capacity_used[candidate] < last_capacity_ && row_begin[candidate] > best_available_probability) {
                    assigned = candidate;
                    best_available_probability = row_begin[candidate];
                }
            }
            if (assigned == experts_.size())
                throw std::logic_error("ExpertCellBank: capacity cannot dispatch every token");
            ++last_fallback_tokens_;
        }
        routes[token] = assigned;
        ++capacity_used[assigned];
    }
    last_routes_ = routes;
    placement_.observe(routes);

    Tensor mixed;
    for (std::size_t expert_index = 0; expert_index < experts_.size(); ++expert_index) {
        std::vector<std::size_t> indices;
        for (std::size_t token = 0; token < token_count; ++token) if (routes[token] == expert_index) indices.push_back(token);
        if (indices.empty()) continue;
        const auto compact_input = gather_rows(input, indices);
        const auto compact_output = experts_[expert_index]->forward(compact_input);
        if (compact_output.shape() != compact_input.shape()) throw std::invalid_argument("ExpertCellBank: expert must preserve dispatched shape");
        placement_.record_dispatch(expert_index, indices.size(), placement_.should_use_cuda(expert_index, indices.size()));
        const auto restored = scatter_rows(compact_output, indices, token_count);
        mixed = mixed.defined() ? mixed + restored : restored;
    }
    return mixed.defined() ? mixed : Tensor::zeros(input.shape());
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
    if (last_routes_.empty() || !last_probabilities_.defined()) return Tensor::scalar(0.0f);
    const auto counts = token_counts();
    const auto token_count = last_routes_.size();
    const auto expert_count = experts_.size();
    std::vector<float> token_weights(token_count, 1.0f / static_cast<float>(token_count));
    std::vector<float> hard_frequencies(expert_count);
    std::vector<float> reduction_weights(expert_count, 1.0f);
    for (std::size_t expert = 0; expert < expert_count; ++expert)
        hard_frequencies[expert] = static_cast<float>(counts[expert]) / static_cast<float>(token_count);
    const auto mean_probabilities = matmul(Tensor({1, token_count}, std::move(token_weights)), last_probabilities_);
    const auto weighted_probabilities = mean_probabilities * Tensor({1, expert_count}, std::move(hard_frequencies));
    const auto balance_matrix = matmul(weighted_probabilities, Tensor({expert_count, 1}, std::move(reduction_weights)));
    return sum_all(balance_matrix) * static_cast<float>(expert_count);
}

} // namespace nism
