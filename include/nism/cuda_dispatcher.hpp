#pragma once

#include <cstddef>
#include <vector>

namespace nism::cuda_runtime {

enum class DispatchDevice { CPU, CUDA };

struct TokenGroup {
    std::size_t expert_index = 0;
    DispatchDevice device = DispatchDevice::CPU;
    std::vector<std::size_t> token_indices;
};

struct DispatchPlan {
    std::vector<TokenGroup> groups;
    std::size_t gpu_bytes_reserved = 0;
    std::size_t cpu_tokens = 0;
    std::size_t cuda_tokens = 0;
};

class CudaExpertDispatcher {
public:
    CudaExpertDispatcher(std::size_t expert_count, std::size_t gpu_memory_budget_bytes,
                         std::size_t cpu_batch_threshold = 32);

    void set_gpu_memory_budget(std::size_t bytes) noexcept { gpu_memory_budget_bytes_ = bytes; }
    void set_cpu_batch_threshold(std::size_t tokens);
    [[nodiscard]] DispatchPlan plan(const std::vector<std::size_t>& routes,
                                    const std::vector<std::size_t>& expert_bytes,
                                    bool cuda_available) const;

private:
    std::size_t expert_count_;
    std::size_t gpu_memory_budget_bytes_;
    std::size_t cpu_batch_threshold_;
};

} // namespace nism::cuda_runtime
