#include "nism/cuda_optimizer.hpp"
#include "nism/cuda_tensor.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    if (!nism::cuda_runtime::available()) {
        std::cout << "cuda-backward-test: CUDA unavailable, skipped\n";
        return 0;
    }

    using nism::cuda_runtime::CudaTensor;
    CudaTensor input({2, 3, 2}, {1, 2, 3, 4, 5, 6, 2, 1, 0, -1, 4, 2});
    CudaTensor weights({2, 2}, {1, 2, 3, 4});
    CudaTensor grad_output({2, 3, 2}, {1, 2, 2, 1, 1, 1, 3, 1, 1, 2, 2, 3});
    CudaTensor grad_input;
    CudaTensor grad_weights;
    nism::cuda_runtime::batched_matmul_backward(input, weights, grad_output, grad_input, grad_weights);

    const auto input_gradient = grad_input.download();
    const auto weight_gradient = grad_weights.download();
    assert(input_gradient.size() == input.numel());
    assert(weight_gradient.size() == weights.numel());
    // dA = dC * W^T for the first row, using W[k,j].
    assert(std::abs(input_gradient[0] - 5.0f) < 1e-5f);
    assert(std::abs(input_gradient[1] - 11.0f) < 1e-5f);
    // dW[0,0] = sum(A[...,0] * dC[...,0]).
    assert(std::abs(weight_gradient[0] - 26.0f) < 1e-5f);

    nism::Tensor linear_weight({2, 2}, {1, 2, 3, 4});
    nism::Tensor linear_bias({2}, {0, 0});
    nism::cuda_runtime::CudaLinear linear(linear_weight, linear_bias);
    CudaTensor linear_input({2, 3, 2}, {1, 2, 3, 4, 5, 6, 2, 1, 0, -1, 4, 2});
    CudaTensor linear_grad_input;
    CudaTensor linear_grad_weight;
    CudaTensor linear_grad_bias;
    linear.backward(linear_input, grad_output, linear_grad_input,
                    linear_grad_weight, linear_grad_bias);
    const auto bias_result = linear_grad_bias.download();
    assert(std::abs(bias_result[0] - 10.0f) < 1e-5f);
    assert(std::abs(bias_result[1] - 10.0f) < 1e-5f);

    CudaTensor token_ids({1, 3}, {0, 1, 0});
    CudaTensor embedding_gradient({1, 3, 2}, {1, 2, 3, 4, 5, 6});
    CudaTensor embedding_weights_gradient;
    nism::cuda_runtime::embedding_lookup_backward(token_ids, embedding_gradient,
                                                   embedding_weights_gradient, 3, 2);
    const auto embedding_result = embedding_weights_gradient.download();
    assert(std::abs(embedding_result[0] - 6.0f) < 1e-5f);
    assert(std::abs(embedding_result[1] - 8.0f) < 1e-5f);
    assert(std::abs(embedding_result[2] - 3.0f) < 1e-5f);
    assert(std::abs(embedding_result[3] - 4.0f) < 1e-5f);
    assert(std::abs(embedding_result[4]) < 1e-5f);
    assert(std::abs(embedding_result[5]) < 1e-5f);

    CudaTensor norm_input({1, 1, 4}, {1, 2, 3, 4});
    CudaTensor norm_gradient({1, 1, 4}, {1, -1, 2, -2});
    CudaTensor norm_input_gradient;
    nism::cuda_runtime::batched_rms_norm_backward(norm_input, norm_gradient,
                                                   norm_input_gradient, 1e-5f);
    const auto norm_result = norm_input_gradient.download();
    const float epsilon = 1e-5f;
    const float inverse = 1.0f / std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + epsilon);
    const float dot = 1.0f * 1.0f - 1.0f * 2.0f + 2.0f * 3.0f - 2.0f * 4.0f;
    const float correction = dot * inverse * inverse * inverse / 4.0f;
    const std::vector<float> expected_norm = {
        inverse * 1.0f - 1.0f * correction,
        inverse * -1.0f - 2.0f * correction,
        inverse * 2.0f - 3.0f * correction,
        inverse * -2.0f - 4.0f * correction};
    for (std::size_t index = 0; index < expected_norm.size(); ++index)
        assert(std::abs(norm_result[index] - expected_norm[index]) < 1e-5f);

    CudaTensor swiglu_gate({1, 1, 2}, {1.0f, 2.0f});
    CudaTensor swiglu_value({1, 1, 2}, {0.0f, 1.0f});
    CudaTensor swiglu_gradient({1, 1, 2}, {3.0f, 4.0f});
    const auto swiglu_output = nism::cuda_runtime::swiglu(swiglu_gate, swiglu_value);
    const auto swiglu_output_result = swiglu_output.download();
    const float sigmoid_gate_one = 1.0f / (1.0f + std::exp(-1.0f));
    const float sigmoid_gate_two = 1.0f / (1.0f + std::exp(-2.0f));
    assert(std::abs(swiglu_output_result[0]) < 1e-6f);
    assert(std::abs(swiglu_output_result[1] - 2.0f * sigmoid_gate_two) < 1e-5f);
    CudaTensor swiglu_gate_gradient;
    CudaTensor swiglu_value_gradient;
    nism::cuda_runtime::swiglu_backward(swiglu_gate, swiglu_value, swiglu_gradient,
                                         swiglu_gate_gradient, swiglu_value_gradient);
    const auto gate_result = swiglu_gate_gradient.download();
    const auto value_result = swiglu_value_gradient.download();
    assert(std::abs(gate_result[0]) < 1e-6f);
    assert(std::abs(gate_result[1] - 4.0f * sigmoid_gate_two *
                    (1.0f + 2.0f * (1.0f - sigmoid_gate_two))) < 1e-5f);
    assert(std::abs(value_result[0] - 3.0f * sigmoid_gate_one) < 1e-5f);
    assert(std::abs(value_result[1] - 4.0f * 2.0f * sigmoid_gate_two) < 1e-5f);

    CudaTensor query({1, 2, 1}, {1.0f, 2.0f});
    CudaTensor key({1, 2, 1}, {3.0f, 4.0f});
    CudaTensor value({1, 2, 1}, {5.0f, 6.0f});
    CudaTensor attention_gradient({1, 2, 1}, {1.0f, 2.0f});
    CudaTensor query_gradient;
    CudaTensor key_gradient;
    CudaTensor value_gradient;
    nism::cuda_runtime::causal_attention_backward(query, key, value, attention_gradient,
                                                   query_gradient, key_gradient, value_gradient, 1.0f);
    const auto query_result = query_gradient.download();
    const auto key_result = key_gradient.download();
    const auto value_attention_result = value_gradient.download();
    const float probability = 1.0f / (1.0f + std::exp(2.0f));
    const float score_gradient = probability * (1.0f - probability) * 2.0f;
    assert(std::abs(query_result[0]) < 1e-5f);
    // dQ = dS * K; with K=[3,4], the two score terms combine to score_gradient.
    assert(std::abs(query_result[1] - score_gradient) < 1e-5f);
    assert(std::abs(key_result[0] + score_gradient * 2.0f) < 1e-5f);
    assert(std::abs(key_result[1] - score_gradient * 2.0f) < 1e-5f);
    assert(std::abs(value_attention_result[0] - (1.0f + 2.0f * probability)) < 1e-5f);
    assert(std::abs(value_attention_result[1] - 2.0f * (1.0f - probability)) < 1e-5f);

    const std::vector<float> attention_q = {0.2f, -0.1f, 0.4f, 0.3f, -0.2f, 0.5f};
    const std::vector<float> attention_k = {-0.3f, 0.6f, 0.1f, 0.2f, 0.5f, -0.4f};
    const std::vector<float> attention_v = {0.7f, -0.2f, 0.3f, 0.9f, -0.5f, 0.4f};
    const std::vector<float> attention_dout = {0.3f, -0.5f, 0.8f, 0.2f, -0.1f, 0.6f};
    constexpr float attention_scale = 0.5f;
    const auto reference_attention = [](const std::vector<float>& q,
                                        const std::vector<float>& k,
                                        const std::vector<float>& v,
                                        float scale) {
        std::vector<float> output(6, 0.0f);
        for (std::size_t row = 0; row < 3; ++row) {
            std::vector<float> scores(row + 1, 0.0f);
            for (std::size_t column = 0; column <= row; ++column) {
                for (std::size_t d = 0; d < 2; ++d)
                    scores[column] += q[row * 2 + d] * k[column * 2 + d] * scale;
            }
            float maximum = scores[0];
            for (const auto score : scores) maximum = std::max(maximum, score);
            float denominator = 0.0f;
            for (auto& score : scores) {
                score = std::exp(score - maximum);
                denominator += score;
            }
            for (std::size_t d = 0; d < 2; ++d) {
                for (std::size_t column = 0; column <= row; ++column)
                    output[row * 2 + d] += scores[column] / denominator * v[column * 2 + d];
            }
        }
        return output;
    };
    const auto attention_loss = [&](const std::vector<float>& q,
                                    const std::vector<float>& k,
                                    const std::vector<float>& v) {
        const auto output = reference_attention(q, k, v, attention_scale);
        float loss = 0.0f;
        for (std::size_t index = 0; index < output.size(); ++index)
            loss += output[index] * attention_dout[index];
        return loss;
    };
    CudaTensor multi_query({1, 3, 2}, attention_q);
    CudaTensor multi_key({1, 3, 2}, attention_k);
    CudaTensor multi_value({1, 3, 2}, attention_v);
    const auto multi_output = nism::cuda_runtime::causal_attention(
        multi_query, multi_key, multi_value, attention_scale).download();
    const auto multi_expected = reference_attention(
        attention_q, attention_k, attention_v, attention_scale);
    for (std::size_t index = 0; index < multi_expected.size(); ++index)
        assert(std::abs(multi_output[index] - multi_expected[index]) < 1e-5f);
    const std::vector<float> batched_query = {
        0.2f, -0.1f, 0.4f, 0.3f, -0.2f, 0.5f,
        -0.6f, 0.2f, 0.3f, -0.7f, 0.8f, 0.1f};
    const std::vector<float> batched_key = {
        -0.3f, 0.6f, 0.1f, 0.2f, 0.5f, -0.4f,
        0.4f, -0.5f, -0.2f, 0.9f, 0.7f, 0.3f};
    const std::vector<float> batched_value = {
        0.7f, -0.2f, 0.3f, 0.9f, -0.5f, 0.4f,
        -0.1f, 0.8f, 0.6f, -0.3f, 0.2f, 0.5f};
    std::vector<float> batched_expected;
    for (std::size_t batch_index = 0; batch_index < 2; ++batch_index) {
        const auto begin = batched_query.begin() + static_cast<std::ptrdiff_t>(batch_index * 6);
        const std::vector<float> q(begin, begin + 6);
        const auto key_begin = batched_key.begin() + static_cast<std::ptrdiff_t>(batch_index * 6);
        const auto value_begin = batched_value.begin() + static_cast<std::ptrdiff_t>(batch_index * 6);
        const auto expected = reference_attention(
            q, std::vector<float>(key_begin, key_begin + 6),
            std::vector<float>(value_begin, value_begin + 6), attention_scale);
        batched_expected.insert(batched_expected.end(), expected.begin(), expected.end());
    }
    CudaTensor batch_query({2, 3, 2}, batched_query);
    CudaTensor batch_key({2, 3, 2}, batched_key);
    CudaTensor batch_value({2, 3, 2}, batched_value);
    const auto batched_output = nism::cuda_runtime::causal_attention(
        batch_query, batch_key, batch_value, attention_scale).download();
    for (std::size_t index = 0; index < batched_expected.size(); ++index)
        assert(std::abs(batched_output[index] - batched_expected[index]) < 1e-5f);
    CudaTensor multi_grad_output({1, 3, 2}, attention_dout);
    CudaTensor multi_grad_query;
    CudaTensor multi_grad_key;
    CudaTensor multi_grad_value;
    nism::cuda_runtime::causal_attention_backward(
        multi_query, multi_key, multi_value, multi_grad_output,
        multi_grad_query, multi_grad_key, multi_grad_value, attention_scale);
    const auto check_attention_gradient = [&](const std::vector<float>& source,
                                             const std::vector<float>& other_a,
                                             const std::vector<float>& other_b,
                                             const std::vector<float>& actual,
                                             int differentiated) {
        constexpr float epsilon = 1e-3f;
        for (std::size_t index = 0; index < source.size(); ++index) {
            auto plus = source;
            auto minus = source;
            plus[index] += epsilon;
            minus[index] -= epsilon;
            float finite_difference = 0.0f;
            if (differentiated == 0)
                finite_difference = (attention_loss(plus, other_a, other_b) -
                                     attention_loss(minus, other_a, other_b)) / (2.0f * epsilon);
            else if (differentiated == 1)
                finite_difference = (attention_loss(other_a, plus, other_b) -
                                     attention_loss(other_a, minus, other_b)) / (2.0f * epsilon);
            else
                finite_difference = (attention_loss(other_a, other_b, plus) -
                                     attention_loss(other_a, other_b, minus)) / (2.0f * epsilon);
            assert(std::abs(actual[index] - finite_difference) < 2e-3f);
        }
    };
    check_attention_gradient(attention_q, attention_k, attention_v,
                             multi_grad_query.download(), 0);
    check_attention_gradient(attention_k, attention_q, attention_v,
                             multi_grad_key.download(), 1);
    check_attention_gradient(attention_v, attention_q, attention_k,
                             multi_grad_value.download(), 2);

    CudaTensor parameter({2}, {1.0f, -2.0f});
    CudaTensor gradient({2}, {0.5f, -1.0f});
    nism::cuda_runtime::CudaAdamW optimizer({&parameter}, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.01f);
    optimizer.step({&gradient});
    const auto updated = parameter.download();
    const float expected_first = 1.0f - 0.01f * (1.0f + 0.01f);
    const float expected_second = -2.0f - 0.01f * (-1.0f - 0.02f);
    assert(std::abs(updated[0] - expected_first) < 1e-5f);
    assert(std::abs(updated[1] - expected_second) < 1e-5f);
    assert(optimizer.step_count() == 1);

    CudaTensor logits({1, 2, 3}, {2.0f, 0.0f, -1.0f, 0.0f, 1.0f, 2.0f});
    CudaTensor targets({1, 2}, {0.0f, 2.0f});
    CudaTensor logits_gradient;
    const float cross_entropy = nism::cuda_runtime::cross_entropy_backward(
        logits, targets, logits_gradient);
    const auto cross_entropy_gradient = logits_gradient.download();
    const float first_denominator = std::exp(2.0f) + 1.0f + std::exp(-1.0f);
    const float second_denominator = 1.0f + std::exp(1.0f) + std::exp(2.0f);
    const float expected_loss =
        (-std::log(std::exp(2.0f) / first_denominator) -
         std::log(std::exp(2.0f) / second_denominator)) / 2.0f;
    assert(std::abs(cross_entropy - expected_loss) < 1e-5f);
    assert(std::abs(cross_entropy_gradient[0] -
                    (std::exp(2.0f) / first_denominator - 1.0f) / 2.0f) < 1e-5f);
    assert(std::abs(cross_entropy_gradient[1] - (1.0f / first_denominator) / 2.0f) < 1e-5f);
    assert(std::abs(cross_entropy_gradient[5] -
                    (std::exp(2.0f) / second_denominator - 1.0f) / 2.0f) < 1e-5f);

    CudaTensor router_logits({1, 2, 3}, {1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f});
    const auto router_probabilities = nism::cuda_runtime::batched_softmax_rows(router_logits).download();
    const float router_denominator = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
    assert(std::abs(router_probabilities[0] - std::exp(1.0f) / router_denominator) < 1e-5f);
    assert(std::abs(router_probabilities[2] - std::exp(3.0f) / router_denominator) < 1e-5f);
    assert(std::abs(router_probabilities[3] - 1.0f / 3.0f) < 1e-5f);
    std::cout << "cuda-backward-test: backward primitives, cross-entropy and AdamW passed\n";
    return 0;
}
