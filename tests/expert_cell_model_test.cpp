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

    nism::ExpertCell double_cell(1, 1);
    bool has_first_sublayer = false;
    bool has_second_sublayer = false;
    for (auto& parameter : double_cell.named_parameters()) {
        std::fill(parameter.tensor.data().begin(), parameter.tensor.data().end(), 0.0f);
        if (parameter.name.find(".weight") != std::string::npos) parameter.tensor.data()[0] = 1.0f;
        has_first_sublayer = has_first_sublayer || parameter.name.rfind("sublayers.0.", 0) == 0;
        has_second_sublayer = has_second_sublayer || parameter.name.rfind("sublayers.1.", 0) == 0;
    }
    assert(has_first_sublayer && has_second_sublayer);
    const auto double_cell_output = double_cell.forward(
        nism::Tensor({1, 1}, std::vector<float>{1.0f}));
    const float second_input = sigmoid_one;
    const float expected_double_cell = second_input * second_input /
                                       (1.0f + std::exp(-second_input));
    assert(std::abs(double_cell_output.data()[0] - expected_double_cell) < 1e-6f);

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

    std::vector<float> attention_query_values(24), attention_key_values(24), attention_value_values(40), attention_weights(40);
    for (std::size_t i = 0; i < attention_query_values.size(); ++i) {
        attention_query_values[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.13f;
        attention_key_values[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.11f;
    }
    for (std::size_t i = 0; i < attention_value_values.size(); ++i) {
        attention_value_values[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.07f;
        attention_weights[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.09f;
    }
    nism::Tensor multi_query({2, 4, 3}, attention_query_values, true);
    nism::Tensor multi_key({2, 4, 3}, attention_key_values, true);
    nism::Tensor multi_value({2, 4, 5}, attention_value_values, true);
    auto multi_attention = nism::batched_causal_attention(multi_query, multi_key, multi_value, 0.4f);
    assert(multi_attention.shape() == std::vector<std::size_t>({2, 4, 5}));
    nism::sum_all(multi_attention * nism::Tensor({2, 4, 5}, attention_weights)).backward();
    auto attention_loss = [&](const std::vector<float>& q_values, const std::vector<float>& k_values,
                              const std::vector<float>& v_values) {
        const nism::Tensor q({2, 4, 3}, q_values);
        const nism::Tensor k({2, 4, 3}, k_values);
        const nism::Tensor v({2, 4, 5}, v_values);
        return nism::sum_all(nism::batched_causal_attention(q, k, v, 0.4f) *
                             nism::Tensor({2, 4, 5}, attention_weights)).item();
    };
    auto check_attention_gradient = [&](const std::vector<float>& base, const std::vector<float>& actual, int which) {
        constexpr float epsilon = 1e-3f;
        for (std::size_t i = 0; i < base.size(); ++i) {
            auto q_plus = attention_query_values, k_plus = attention_key_values, v_plus = attention_value_values;
            auto q_minus = attention_query_values, k_minus = attention_key_values, v_minus = attention_value_values;
            auto& plus = which == 0 ? q_plus : (which == 1 ? k_plus : v_plus);
            auto& minus = which == 0 ? q_minus : (which == 1 ? k_minus : v_minus);
            plus[i] += epsilon;
            minus[i] -= epsilon;
            const float numeric = (attention_loss(q_plus, k_plus, v_plus) -
                                   attention_loss(q_minus, k_minus, v_minus)) / (2.0f * epsilon);
            assert(std::abs(numeric - actual[i]) < 3e-3f);
        }
    };
    check_attention_gradient(attention_query_values, multi_query.grad(), 0);
    check_attention_gradient(attention_key_values, multi_key.grad(), 1);
    check_attention_gradient(attention_value_values, multi_value.grad(), 2);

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

    constexpr std::size_t rope_batch = 2, rope_sequence = 128, rope_features = 64;
    std::vector<float> long_rope_values(rope_batch * rope_sequence * rope_features);
    for (std::size_t i = 0; i < long_rope_values.size(); ++i)
        long_rope_values[i] = static_cast<float>(static_cast<int>(i % 29) - 14) / 7.0f;
    nism::Tensor long_rope_input({rope_batch, rope_sequence, rope_features}, std::move(long_rope_values), true);
    auto long_rope = nism::rotary_position_embedding(long_rope_input);
    nism::sum_all(long_rope).backward();
    for (const auto batch_index : {std::size_t{0}, std::size_t{1}}) {
        for (const auto position : {std::size_t{0}, std::size_t{127}}) {
            for (const auto pair : {std::size_t{0}, std::size_t{11}, std::size_t{31}}) {
                const auto row = (batch_index * rope_sequence + position) * rope_features;
                const auto even_index = row + 2 * pair;
                const auto odd_index = even_index + 1;
                const float inverse_frequency = std::pow(10000.0f, -2.0f * static_cast<float>(pair) / static_cast<float>(rope_features));
                const float angle = static_cast<float>(position) * inverse_frequency;
                const float cosine = std::cos(angle);
                const float sine = std::sin(angle);
                const float even = long_rope_input.data()[even_index];
                const float odd = long_rope_input.data()[odd_index];
                assert(std::abs(long_rope.data()[even_index] - (even * cosine - odd * sine)) < 1e-5f);
                assert(std::abs(long_rope.data()[odd_index] - (even * sine + odd * cosine)) < 1e-5f);
                assert(std::abs(long_rope_input.grad()[even_index] - (cosine + sine)) < 1e-5f);
                assert(std::abs(long_rope_input.grad()[odd_index] - (cosine - sine)) < 1e-5f);
            }
        }
    }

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
