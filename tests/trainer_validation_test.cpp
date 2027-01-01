#include "nism/trainer.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
class FixedLogitModel final : public nism::Module {
public:
    explicit FixedLogitModel(bool non_finite) : non_finite_(non_finite) {}

    nism::Tensor forward(const nism::Tensor& input) const override {
        std::vector<float> logits(input.numel() * 2, 0.0f);
        if (non_finite_) logits[0] = std::numeric_limits<float>::quiet_NaN();
        return nism::Tensor({input.numel(), 2}, std::move(logits));
    }

    std::vector<nism::NamedParameter> named_parameters() const override { return {}; }

private:
    bool non_finite_;
};
} // namespace

int main() {
    nism::Tensor unused_parameter({1}, std::vector<float>{0.0f});
    nism::AdamW optimizer({unused_parameter}, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);
    nism::BatchLoader finite_loader({{0, 1, 0}}, 1, 2, 0);
    FixedLogitModel finite_model(false);
    nism::Trainer finite_trainer(finite_model, optimizer);
    assert(std::abs(finite_trainer.evaluate(finite_loader) - std::log(2.0f)) < 1e-6f);
    assert(optimizer.step_count() == 0);

    nism::BatchLoader invalid_loader({{0, 1, 0}}, 1, 2, 0);
    FixedLogitModel invalid_model(true);
    nism::Trainer invalid_trainer(invalid_model, optimizer);
    bool rejected = false;
    try {
        (void)invalid_trainer.evaluate(invalid_loader);
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("non-finite batch loss") != std::string::npos;
    }
    assert(rejected);
    assert(optimizer.step_count() == 0);
    return 0;
}
