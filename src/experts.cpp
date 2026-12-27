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
    : router_(input_dimension, experts.size()), experts_(std::move(experts)), placement_(experts_.size()) {
    if (experts_.empty()) throw std::invalid_argument("ExpertCellBank: at least one expert is required");
    for (const auto& expert : experts_) if (!expert) throw std::invalid_argument("ExpertCellBank: expert cannot be null");
}

Tensor ExpertCellBank::forward(const Tensor& input) const {
    require_matrix(input, "ExpertCellBank::forward");
    const auto probabilities = router_.probabilities(input);
    const auto routes = router_.route(input);
    const auto token_count = input.shape()[0];
    last_routes_ = routes;
    last_probabilities_ = probabilities.data();
    placement_.observe(routes);
    if (mode_ == RoutingMode::Soft) {
        std::vector<Tensor> outputs;
        outputs.reserve(experts_.size());
        for (const auto& expert : experts_) {
            auto output = expert->forward(input);
            if (output.shape() != input.shape()) throw std::invalid_argument("ExpertCellBank: expert must preserve [tokens, hidden]");
            outputs.push_back(std::move(output));
        }
        return route_mix(outputs, probabilities);
    }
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
