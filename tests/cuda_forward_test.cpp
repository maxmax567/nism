#include "nism/cuda_language_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    if (!nism::cuda_runtime::available()) {
        std::cout << "cuda-forward-test: CUDA unavailable, skipped\n";
        return 0;
    }

    nism::LanguageModel model(16, 8, 16, 1);
    const nism::Tensor tokens({2, 4}, {
        0.0f, 1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f, 7.0f,
    });
    const auto cpu_logits = model.forward_batched(tokens);
    nism::cuda_runtime::CudaLanguageModel cuda_model(model);
    const auto gpu_logits = cuda_model.forward(tokens);
    assert(cpu_logits.shape() == gpu_logits.shape());

    float max_error = 0.0f;
    for (std::size_t i = 0; i < cpu_logits.numel(); ++i)
        max_error = std::max(max_error, std::abs(cpu_logits.data()[i] - gpu_logits.data()[i]));
    std::cout << "cuda-forward-test: max_abs_error=" << max_error << "\n";
    assert(std::isfinite(max_error));
    assert(max_error < 5e-2f);

    const float first_loss = cuda_model.train_step(tokens, tokens);
    float last_loss = first_loss;
    for (int step = 0; step < 7; ++step) last_loss = cuda_model.train_step(tokens, tokens);
    std::cout << "cuda-forward-test: train_loss_first=" << first_loss
              << " train_loss_last=" << last_loss << "\n";
    assert(std::isfinite(first_loss) && std::isfinite(last_loss));
    assert(last_loss < first_loss);
    return 0;
}
