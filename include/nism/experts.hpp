#pragma once

#include "nism/training.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace nism {

enum class RoutingMode { Soft, Top1 };

class ExpertRouter final : public Module {
public:
    ExpertRouter(std::size_t input_dimension, std::size_t expert_count);
    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] Tensor probabilities(const Tensor& input) const;
    [[nodiscard]] std::vector<std::size_t> route(const Tensor& input) const;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;
    [[nodiscard]] std::size_t expert_count() const noexcept { return expert_count_; }

private:
    Linear projection_;
    std::size_t expert_count_;
};

class ExpertCellBank final : public Module {
public:
    ExpertCellBank(std::size_t input_dimension,
                   std::vector<std::shared_ptr<Module>> experts);

    [[nodiscard]] Tensor forward(const Tensor& input) const override;
    [[nodiscard]] std::vector<NamedParameter> named_parameters() const override;

    void set_routing_mode(RoutingMode mode) noexcept { mode_ = mode; }
    [[nodiscard]] RoutingMode routing_mode() const noexcept { return mode_; }
    [[nodiscard]] const std::vector<std::size_t>& last_routes() const noexcept { return last_routes_; }
    [[nodiscard]] std::vector<std::size_t> token_counts() const;
    [[nodiscard]] Tensor load_balance_loss() const;
    [[nodiscard]] std::size_t size() const noexcept { return experts_.size(); }

private:
    ExpertRouter router_;
    std::vector<std::shared_ptr<Module>> experts_;
    RoutingMode mode_ = RoutingMode::Soft;
    mutable std::vector<std::size_t> last_routes_;
    mutable std::vector<float> last_probabilities_;
};

} // namespace nism
