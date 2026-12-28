#include "nism/cuda_optimizer.hpp"
#include "nism/cuda_tensor.hpp"

#include <cassert>
#include <cmath>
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
    // dA = dC * W^T for the first row.
    assert(std::abs(input_gradient[0] - 7.0f) < 1e-5f);
    assert(std::abs(input_gradient[1] - 10.0f) < 1e-5f);
    // dW[0,0] = sum(A[...,0] * dC[...,0]).
    assert(std::abs(weight_gradient[0] - 26.0f) < 1e-5f);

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
    std::cout << "cuda-backward-test: matmul backward and AdamW passed\n";
    return 0;
}
