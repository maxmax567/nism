#include "nism/expert_cell_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string>

int main() {
    nism::SwiGLU swiglu(1, 1);
    auto swiglu_parameters = swiglu.named_parameters();
    for (auto& parameter : swiglu_parameters) {
        std::fill(parameter.tensor.data().begin(), parameter.tensor.data().end(), 0.0f);
        if (parameter.name == "gate.weight" || parameter.name == "value.weight" ||
            parameter.name == "output.weight") parameter.tensor.data()[0] = 1.0f;
    }
    nism::Tensor swiglu_input({1, 1}, {1.0f}, true);
    const auto swiglu_output = swiglu.forward(swiglu_input);
    const float sigmoid_one = 1.0f / (1.0f + std::exp(-1.0f));
    assert(std::abs(swiglu_output.data()[0] - sigmoid_one) < 1e-6f);
    nism::sum_all(swiglu_output).backward();
    const float expected_swiglu_gradient = 2.0f * sigmoid_one + sigmoid_one * (1.0f - sigmoid_one);
    assert(std::abs(swiglu_input.grad()[0] - expected_swiglu_gradient) < 1e-5f);

    nism::Tensor batched_swiglu_input({1, 1, 1}, {1.0f}, true);
    const auto batched_swiglu_output = swiglu.forward_batched(batched_swiglu_input);
    assert(std::abs(batched_swiglu_output.data()[0] - sigmoid_one) < 1e-6f);
    nism::sum_all(batched_swiglu_output).backward();
    assert(std::abs(batched_swiglu_input.grad()[0] - expected_swiglu_gradient) < 1e-5f);

    nism::Tensor causal_logits({2, 2}, {0.0f, 100.0f, 0.0f, 0.0f}, true);
    const auto causal_probabilities = nism::causal_softmax_rows(causal_logits);
    assert(causal_probabilities.data()[0] == 1.0f);
    assert(causal_probabilities.data()[1] == 0.0f);
    assert(std::abs(causal_probabilities.data()[2] - 0.5f) < 1e-6f);
    assert(std::abs(causal_probabilities.data()[3] - 0.5f) < 1e-6f);
    nism::sum_all(causal_probabilities * nism::Tensor({2, 2}, {0.0f, 0.0f, 1.0f, -1.0f})).backward();
    assert(std::abs(causal_logits.grad()[1]) < 1e-6f);
    assert(std::abs(causal_logits.grad()[2] - 0.5f) < 1e-6f);
    assert(std::abs(causal_logits.grad()[3] + 0.5f) < 1e-6f);

    nism::Tensor batched_causal_logits({1, 2, 2}, {0.0f, 100.0f, 0.0f, 0.0f}, true);
    const auto batched_causal = nism::batched_causal_softmax_rows(batched_causal_logits);
    assert(batched_causal.data()[0] == 1.0f && batched_causal.data()[1] == 0.0f);
    assert(std::abs(batched_causal.data()[2] - 0.5f) < 1e-6f);
    nism::sum_all(batched_causal * nism::Tensor({1, 2, 2}, {0.0f, 0.0f, 1.0f, -1.0f})).backward();
    assert(std::abs(batched_causal_logits.grad()[2] - 0.5f) < 1e-6f);
    assert(std::abs(batched_causal_logits.grad()[3] + 0.5f) < 1e-6f);

    nism::Tensor query({2, 1}, {1.0f, 1.0f}, true);
    nism::Tensor key({2, 1}, {0.0f, std::log(3.0f)}, true);
    nism::Tensor value({2, 1}, {2.0f, 6.0f}, true);
    const auto attention = nism::causal_attention(query, key, value, 1.0f);
    assert(std::abs(attention.data()[0] - 2.0f) < 1e-6f);
    assert(std::abs(attention.data()[1] - 5.0f) < 1e-6f);
    nism::sum_all(attention).backward();
    assert(std::abs(query.grad()[1] - 0.75f * std::log(3.0f)) < 1e-6f);
    assert(std::abs(key.grad()[0] + 0.75f) < 1e-6f);
    assert(std::abs(key.grad()[1] - 0.75f) < 1e-6f);
    assert(std::abs(value.grad()[0] - 1.25f) < 1e-6f);
    assert(std::abs(value.grad()[1] - 0.75f) < 1e-6f);

    nism::Tensor batch_query({1, 2, 1}, {1.0f, 1.0f}, true);
    nism::Tensor batch_key({1, 2, 1}, {0.0f, std::log(3.0f)}, true);
    nism::Tensor batch_value({1, 2, 1}, {2.0f, 6.0f}, true);
    const auto batch_attention = nism::batched_causal_attention(batch_query, batch_key, batch_value, 1.0f);
    assert(std::abs(batch_attention.data()[0] - 2.0f) < 1e-6f);
    assert(std::abs(batch_attention.data()[1] - 5.0f) < 1e-6f);
    nism::sum_all(batch_attention).backward();
    assert(std::abs(batch_query.grad()[1] - 0.75f * std::log(3.0f)) < 1e-6f);
    assert(std::abs(batch_key.grad()[0] + 0.75f) < 1e-6f);
    assert(std::abs(batch_value.grad()[0] - 1.25f) < 1e-6f);

    nism::Tensor ce_logits({1, 2, 3}, {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, -1.0f}, true);
    const auto ce_targets = nism::Tensor({1, 2}, {1.0f, 2.0f});
    const auto ce_mask = nism::Tensor({1, 2}, {1.0f, 0.0f});
    auto ce_loss = nism::batched_masked_cross_entropy(ce_logits, ce_targets, ce_mask);
    assert(std::abs(ce_loss.item() - std::log(3.0f)) < 1e-6f);
    ce_loss.backward();
    assert(std::abs(ce_logits.grad()[0] - 1.0f / 3.0f) < 1e-6f);
    assert(std::abs(ce_logits.grad()[1] + 2.0f / 3.0f) < 1e-6f);
    assert(std::abs(ce_logits.grad()[3]) < 1e-6f);

    nism::Tensor rope_input({2, 4}, {1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f}, true);
    const auto rope = nism::rotary_position_embedding(rope_input);
    assert(rope.shape() == rope_input.shape());
    assert(std::abs(rope.data()[0] - 1.0f) < 1e-6f);
    assert(std::abs(rope.data()[4] - std::cos(1.0f)) < 1e-6f);
    assert(std::abs(rope.data()[5] - std::sin(1.0f)) < 1e-6f);
    nism::sum_all(rope).backward();
    assert(std::abs(rope_input.grad()[4] - (std::cos(1.0f) + std::sin(1.0f))) < 1e-5f);
    assert(std::abs(rope_input.grad()[5] - (std::cos(1.0f) - std::sin(1.0f))) < 1e-5f);

    nism::Embedding lookup(3, 2);
    const auto looked_up = lookup.forward(nism::Tensor({3}, {0.0f, 1.0f, 0.0f}));
    assert(looked_up.shape() == std::vector<std::size_t>({3, 2}));
    assert(looked_up.data()[0] == looked_up.data()[4]);
    auto lookup_loss = nism::mean_squared_error(looked_up, nism::Tensor::zeros({3, 2}));
    lookup_loss.backward();
    assert(lookup.weight().grad()[0] != 0.0f);
    assert(lookup.weight().grad()[4] == 0.0f);

    const nism::Nism100MConfig small{8, 4, 1, 6, 5};
    nism::Nism100M model(small);
    assert(model.parameter_count() == nism::Nism100M::expected_parameter_count(small));

    const auto tokens = nism::Tensor({4}, {0.0f, 1.0f, 2.0f, 3.0f});
    const auto logits = model.forward(tokens);
    assert(logits.shape() == std::vector<std::size_t>({4, 8}));
    const auto routes = model.expert_bank().token_counts();
    assert(routes.size() == 3);
    assert(routes[0] + routes[1] + routes[2] == 4);

    const auto targets = nism::Tensor({4}, {1.0f, 2.0f, 3.0f, 4.0f});
    const auto balance = model.auxiliary_loss();
    assert(std::isfinite(balance.item()));
    auto loss = nism::cross_entropy(logits, targets) + balance * 0.01f;
    loss.backward();
    assert(std::isfinite(loss.item()));

    float router_gradient = 0.0f;
    for (const auto& parameter : model.named_parameters()) {
        if (parameter.name.rfind("router.", 0) == 0)
            for (const auto value : parameter.tensor.grad()) router_gradient += std::abs(value);
    }
    assert(router_gradient > 0.0f);

    const nism::Tensor batch({2, 3}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    const auto batch_logits = model.forward_batched(batch);
    assert(batch_logits.shape() == std::vector<std::size_t>({2, 3, 8}));
    const auto batch_routes = model.expert_bank().token_counts();
    assert(batch_routes[0] + batch_routes[1] + batch_routes[2] == 6);
    const nism::Tensor batch_targets({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    const auto batch_mask = nism::Tensor::ones({2, 3});
    auto batch_loss = nism::batched_masked_cross_entropy(batch_logits, batch_targets, batch_mask) +
                      model.auxiliary_loss() * 0.01f;
    batch_loss.backward();
    assert(std::isfinite(batch_loss.item()));

    const nism::Nism100MConfig target{};
    assert(nism::Nism100M::expected_parameter_count(target) == 99'274'035);
    return 0;
}
