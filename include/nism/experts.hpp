#pragma once

#include "nism/training.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nism {

enum class RoutingMode { Soft, Top1 };

enum class ExpertDevice { CPU, CUDA };
enum class PlacementMode { Manual, Automatic };

struct ExpertUsageStats {
    std::size_t calls = 0;
    std::size_t tokens = 0;
    std::size_t last_tokens = 0;
    std::size_t cpu_dispatches = 0;
    std::size_t cuda_dispatches = 0;
};

class ExpertPlacementPolicy {
public:
    explicit ExpertPlacementPolicy(std::size_t expert_count);

    void set_mode(PlacementMode mode) noexcept { mode_ = mode; }
    [[nodiscard]] PlacementMode mode() const noexcept { return mode_; }
    void set_gpu_capacity(std::size_t expert_count);
    [[nodiscard]] std::size_t gpu_capacity() const noexcept { return gpu_capacity_; }
    void set_cpu_batch_threshold(std::size_t token_count);
    [[nodiscard]] std::size_t cpu_batch_threshold() const noexcept { return cpu_batch_threshold_; }
    void set_preferred_device(std::size_t expert_index, ExpertDevice device);
    [[nodiscard]] ExpertDevice preferred_device(std::size_t expert_index) const;
    [[nodiscard]] bool gpu_resident(std::size_t expert_index) const;
    [[nodiscard]] bool should_use_cuda(std::size_t expert_index, std::size_t token_count) const;
    [[nodiscard]] const std::vector<ExpertUsageStats>& usage() const noexcept { return usage_; }
    void observe(const std::vector<std::size_t>& routes);
    void record_dispatch(std::size_t expert_index, std::size_t token_count, bool cuda);

private:
    void validate_index(std::size_t expert_index) const;
    void refresh_automatic_residency();

    PlacementMode mode_ = PlacementMode::Automatic;
    std::size_t gpu_capacity_ = 0;
    std::size_t cpu_batch_threshold_ = 32;
    std::vector<ExpertDevice> preferred_devices_;
    std::vector<bool> gpu_resident_;
    std::vector<ExpertUsageStats> usage_;
};

class ExpertRouter final : public Module {
public:
    ExpertRouter(std::size_t input_dimension, std::size_t expert_count,
                 std::size_t hidden_dimension = 0);
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] Tensor probabilities(const Tensor& input) const;
    [[nodiscard]] std::vector<std::size_t> route(const Tensor& input) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
    [[nodiscard]] std::size_t expert_count() const noexcept { return expert_count_; }

private:
    std::optional<Linear> projection_;
    std::optional<Linear> hidden_projection_;
    std::optional<Linear> output_projection_;
    std::size_t expert_count_;
};

class ExpertCellBank final : public Module {
public:
    ExpertCellBank(std::size_t input_dimension,
                   std::vector<std::shared_ptr<Module>> experts,
                   std::size_t router_hidden_dimension = 0);

    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;

    void set_routing_mode(RoutingMode mode) noexcept { mode_ = mode; }
    [[nodiscard]] RoutingMode routing_mode() const noexcept { return mode_; }
    void set_capacity_factor(float factor);
    [[nodiscard]] float capacity_factor() const noexcept { return capacity_factor_; }
    [[nodiscard]] std::size_t last_capacity() const noexcept { return last_capacity_; }
    [[nodiscard]] std::size_t last_fallback_tokens() const noexcept { return last_fallback_tokens_; }
    [[nodiscard]] const std::vector<std::size_t>& last_routes() const noexcept { return last_routes_; }
    [[nodiscard]] std::vector<std::size_t> token_counts() const;
    [[nodiscard]] Tensor load_balance_loss() const;
    [[nodiscard]] std::size_t size() const noexcept { return experts_.size(); }
    void set_placement_mode(PlacementMode mode) noexcept { placement_.set_mode(mode); }
    [[nodiscard]] PlacementMode placement_mode() const noexcept { return placement_.mode(); }
    void set_gpu_expert_capacity(std::size_t expert_count) { placement_.set_gpu_capacity(expert_count); }
    void set_cpu_batch_threshold(std::size_t token_count) { placement_.set_cpu_batch_threshold(token_count); }
    void set_expert_device(std::size_t expert_index, ExpertDevice device) { placement_.set_preferred_device(expert_index, device); }
    [[nodiscard]] const ExpertPlacementPolicy& placement_policy() const noexcept { return placement_; }

private:
    ExpertRouter router_;
    std::vector<std::shared_ptr<Module>> experts_;
    RoutingMode mode_ = RoutingMode::Soft;
    float capacity_factor_ = 1.25f;
    mutable std::vector<std::size_t> last_routes_;
    mutable Tensor last_probabilities_;
    mutable ExpertPlacementPolicy placement_;
    mutable std::size_t last_capacity_ = 0;
    mutable std::size_t last_fallback_tokens_ = 0;
};

} // namespace nism
