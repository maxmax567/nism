#pragma once

#include "nism/cuda_experts.hpp"
#include "nism/cuda_optimizer.hpp"
#include "nism/cuda_tensor.hpp"
#include "nism/hierarchical_model.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace nism::cuda_runtime {

class CudaHierarchicalLanguageModel {
public:
    explicit CudaHierarchicalLanguageModel(const HierarchicalLanguageModel& model,
                                           const Stream* stream = nullptr);
    CudaHierarchicalLanguageModel(const CudaHierarchicalLanguageModel&) = delete;
    CudaHierarchicalLanguageModel& operator=(const CudaHierarchicalLanguageModel&) = delete;

    [[nodiscard]] CudaTensor forward_device(const Tensor& token_ids,
                                            const Stream* stream = nullptr) const;
    [[nodiscard]] Tensor forward(const Tensor& token_ids,
                                 const Stream* stream = nullptr) const;
    // Runs one teacher-forced hierarchical update entirely on CUDA.
    [[nodiscard]] float train_step(const Tensor& token_ids, const Tensor& targets,
                                   const Stream* stream = nullptr);
    [[nodiscard]] float train_step_microbatched(const Tensor& token_ids, const Tensor& targets,
                                                std::size_t microbatch_size,
                                                const Stream* stream = nullptr);
    void sync_to_host(HierarchicalLanguageModel& model,
                      const Stream* stream = nullptr) const;
    [[nodiscard]] const std::vector<std::size_t>& last_main_routes() const noexcept {
        return main_bank_->last_routes();
    }
    [[nodiscard]] const std::vector<std::size_t>& last_language_routes() const noexcept {
        return main_bank_->last_language_routes();
    }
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
        float attention_scale = 1.0f;
    };

    std::unique_ptr<CudaTensor> embedding_;
    std::vector<Block> blocks_;
    std::unique_ptr<CudaNestedExpertBank> main_bank_;
    std::unique_ptr<CudaLinear> language_head_;
    std::unique_ptr<CudaAdamW> optimizer_;
    std::size_t vocabulary_size_ = 0;
    std::size_t embedding_dimension_ = 0;

    [[nodiscard]] float train_step_single(
        const Tensor& token_ids, const Tensor& targets,
        std::vector<CudaTensor>* gradient_accumulator, float gradient_weight,
        bool apply_update,
        const Stream* stream);
};

} // namespace nism::cuda_runtime
