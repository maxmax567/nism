#include "nism/language_model.hpp"
#include <cassert>
#include <cmath>

int main() {
    const nism::Tensor tokens({4}, {0.0f, 1.0f, 2.0f, 0.0f});
    const nism::Tensor targets({4}, {1.0f, 2.0f, 0.0f, 1.0f});
    nism::Embedding lookup(3, 2);
    const auto looked_up = lookup.forward(nism::Tensor({3}, {0.0f, 1.0f, 0.0f}));
    assert(looked_up.shape() == std::vector<std::size_t>({3, 2}));
    assert(looked_up.data()[0] == lookup.weight().data()[0]);
    assert(looked_up.data()[1] == lookup.weight().data()[1]);
    assert(looked_up.data()[4] == lookup.weight().data()[0]);
    auto lookup_loss = nism::mean_squared_error(looked_up, nism::Tensor::zeros({3, 2}));
    lookup_loss.backward();
    assert(std::isfinite(lookup_loss.item()));
    assert(lookup.weight().grad()[0] != 0.0f);

    nism::LanguageModel model(3, 8, 16, 1);
    assert(model.named_parameters().size() > 0);
    const auto initial_logits = model.forward(tokens);
    assert(initial_logits.shape() == std::vector<std::size_t>({4, 3}));
    const auto batched_logits = model.forward_batch(nism::Tensor({2, 4}, {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f, 0.0f, 1.0f}));
    assert(batched_logits.size() == 2);
    assert(batched_logits[0].shape() == std::vector<std::size_t>({4, 3}));
    auto fused_logits = model.forward_batched(nism::Tensor({2, 4}, {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f, 0.0f, 1.0f}));
    assert(fused_logits.shape() == std::vector<std::size_t>({2, 4, 3}));
    auto fused_loss = nism::mean_squared_error(fused_logits, nism::Tensor::zeros({2, 4, 3}));
    fused_loss.backward();
    assert(std::isfinite(fused_loss.item()));
    nism::Tensor masked_logits({1, 2, 3}, {2.0f, 0.0f, -1.0f, -1.0f, 0.0f, 2.0f}, true);
    const nism::Tensor masked_targets({1, 2}, {0.0f, 2.0f});
    const nism::Tensor partial_mask({1, 2}, {1.0f, 0.0f});
    auto masked_loss = nism::batched_masked_cross_entropy(masked_logits, masked_targets, partial_mask);
    masked_loss.backward();
    assert(std::isfinite(masked_loss.item()));
    assert(masked_logits.grad()[0] < 0.0f);
    assert(std::abs(masked_logits.grad()[3]) < 1e-6f);
    nism::AdamW optimizer(model.parameters(), 0.02f, 0.9f, 0.999f, 1e-8f, 0.0f);
    const float initial_loss = nism::cross_entropy(initial_logits, targets).item();
    float final_loss = initial_loss;
    for (int step = 0; step < 250; ++step) {
        auto loss = nism::cross_entropy(model.forward(tokens), targets);
        final_loss = loss.item();
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();
    }
    assert(std::isfinite(final_loss));
    assert(final_loss < initial_loss * 0.25f);
    return 0;
}
