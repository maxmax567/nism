#include "nism/cuda_dispatcher.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace nism::cuda_runtime {

CudaExpertDispatcher::CudaExpertDispatcher(std::size_t expert_count, std::size_t gpu_memory_budget_bytes,
                                           std::size_t cpu_batch_threshold)
    : expert_count_(expert_count), gpu_memory_budget_bytes_(gpu_memory_budget_bytes),
      cpu_batch_threshold_(cpu_batch_threshold) {
    if (expert_count == 0) throw std::invalid_argument("CudaExpertDispatcher: expert count must be positive");
    if (cpu_batch_threshold == 0) throw std::invalid_argument("CudaExpertDispatcher: threshold must be positive");
}

void CudaExpertDispatcher::set_cpu_batch_threshold(std::size_t tokens) {
    if (tokens == 0) throw std::invalid_argument("CudaExpertDispatcher: threshold must be positive");
    cpu_batch_threshold_ = tokens;
}

DispatchPlan CudaExpertDispatcher::plan(const std::vector<std::size_t>& routes,
                                        const std::vector<std::size_t>& expert_bytes,
                                        bool cuda_available) const {
    if (expert_bytes.size() != expert_count_) throw std::invalid_argument("CudaExpertDispatcher: expert byte count mismatch");
    std::vector<std::vector<std::size_t>> indices(expert_count_);
    for (std::size_t token = 0; token < routes.size(); ++token) {
        if (routes[token] >= expert_count_) throw std::out_of_range("CudaExpertDispatcher: route out of range");
        indices[routes[token]].push_back(token);
    }

    std::vector<std::size_t> order(expert_count_);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&indices](std::size_t lhs, std::size_t rhs) {
        return indices[lhs].size() > indices[rhs].size();
    });

    std::vector<bool> on_gpu(expert_count_, false);
    std::size_t reserved = 0;
    if (cuda_available) {
        for (const auto expert : order) {
            if (indices[expert].size() < cpu_batch_threshold_) continue;
            if (expert_bytes[expert] > gpu_memory_budget_bytes_ - reserved) continue;
            on_gpu[expert] = true;
            reserved += expert_bytes[expert];
        }
    }

    DispatchPlan result;
    result.gpu_bytes_reserved = reserved;
    for (const auto expert : order) {
        if (indices[expert].empty()) continue;
        TokenGroup group;
        group.expert_index = expert;
        group.device = on_gpu[expert] ? DispatchDevice::CUDA : DispatchDevice::CPU;
        group.token_indices = std::move(indices[expert]);
        if (group.device == DispatchDevice::CUDA) result.cuda_tokens += group.token_indices.size();
        else result.cpu_tokens += group.token_indices.size();
        result.groups.push_back(std::move(group));
    }
    return result;
}

} // namespace nism::cuda_runtime
