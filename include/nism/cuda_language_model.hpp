#pragma once

#include "nism/cuda_tensor.hpp"
#include "nism/cuda_optimizer.hpp"
#include "nism/language_model.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace nism::cuda_runtime {

class CudaLanguageModel {
public:
    explicit CudaLanguageModel(const LanguageModel& model, const Stream* stream = nullptr);
    CudaLanguageModel(const CudaLanguageModel&) = delete;
    CudaLanguageModel& operator=(const CudaLanguageModel&) = delete;

    [[nodiscard]] CudaTensor forward_device(const Tensor& token_ids, const Stream* stream = nullptr) const;
    [[nodiscard]] Tensor forward(const Tensor& token_ids, const Stream* stream = nullptr) const;
    // Runs one teacher-forced language-model update entirely on CUDA.
    [[nodiscard]] float train_step(const Tensor& token_ids, const Tensor& targets,
                                   const Stream* stream = nullptr);
    [[nodiscard]] std::size_t vocabulary_size() const noexcept { return vocabulary_size_; }
    [[nodiscard]] std::size_t embedding_dimension() const noexcept { return embedding_dimension_; }
    [[nodiscard]] std::size_t layers() const noexcept { return blocks_.size(); }

private:
    struct Block {
        std::unique_ptr<CudaLinear> query;
        std::unique_ptr<CudaLinear> key;
        std::unique_ptr<CudaLinear> value;
        std::unique_ptr<CudaLinear> attention_output;
        std::unique_ptr<CudaLinear> gate;
        std::unique_ptr<CudaLinear> feedforward_value;
        std::unique_ptr<CudaLinear> feedforward_output;
        std::size_t head_dimension = 0;
        float attention_scale = 1.0f;
    };

    struct BlockCache {
        CudaTensor input;
        CudaTensor attention_norm;
        CudaTensor query;
        CudaTensor key;
        CudaTensor value;
        CudaTensor attended;
        CudaTensor attention_output;
        CudaTensor residual;
        CudaTensor feedforward_norm;
        CudaTensor gate;
        CudaTensor feedforward_value;
        CudaTensor activated;
        CudaTensor feedforward_output;
    };

    std::unique_ptr<CudaTensor> embedding_;
    std::vector<Block> blocks_;
    std::unique_ptr<CudaLinear> language_head_;
    std::unique_ptr<CudaAdamW> optimizer_;
    std::size_t vocabulary_size_ = 0;
    std::size_t embedding_dimension_ = 0;
};

} // namespace nism::cuda_runtime
