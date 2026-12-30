#pragma once

#include "nism/cuda_tensor.hpp"
#include "nism/experts.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace nism::cuda_runtime {

struct CudaLinearGradients {
    CudaTensor weight;
    CudaTensor bias;
};

struct CudaSwiGLUExpertGradients {
    CudaLinearGradients gate;
    CudaLinearGradients value;
    CudaLinearGradients output;
};

struct CudaExpertCellBankGradients {
    CudaLinearGradients router;
    std::vector<CudaSwiGLUExpertGradients> experts;
};

class CudaSwiGLUExpert {
public:
    CudaSwiGLUExpert(const Tensor& gate_weight, const Tensor& gate_bias,
                     const Tensor& value_weight, const Tensor& value_bias,
                     const Tensor& output_weight, const Tensor& output_bias,
                     const Stream* stream = nullptr);

    [[nodiscard]] CudaTensor forward(const CudaTensor& input,
                                     const Stream* stream = nullptr) const;
    void backward(const CudaTensor& input, const CudaTensor& grad_output,
                  CudaTensor& grad_input, CudaSwiGLUExpertGradients& gradients,
                  const Stream* stream = nullptr) const;

private:
    CudaLinear gate_;
    CudaLinear value_;
    CudaLinear output_;
};

class CudaExpertCellBank {
public:
    explicit CudaExpertCellBank(const ExpertCellBank& bank,
                                const Stream* stream = nullptr);
    CudaExpertCellBank(const std::vector<NamedParameter>& parameters,
                       const std::string& prefix, std::size_t expert_count,
                       const Stream* stream = nullptr);
    CudaExpertCellBank(const CudaExpertCellBank&) = delete;
    CudaExpertCellBank& operator=(const CudaExpertCellBank&) = delete;

    // The first implementation intentionally supports the bank's Top1 path.
    [[nodiscard]] CudaTensor forward(const CudaTensor& input,
                                     const Stream* stream = nullptr);
    void backward(const CudaTensor& input, const CudaTensor& grad_output,
                  CudaTensor& grad_input, CudaExpertCellBankGradients& gradients,
                  const Stream* stream = nullptr) const;
    [[nodiscard]] const std::vector<std::size_t>& last_routes() const noexcept {
        return last_routes_;
    }
    [[nodiscard]] std::size_t size() const noexcept { return experts_.size(); }

private:
    std::unique_ptr<CudaLinear> router_;
    std::vector<std::unique_ptr<CudaSwiGLUExpert>> experts_;
    std::vector<std::size_t> last_routes_;
};

class CudaNestedExpertBank {
public:
    explicit CudaNestedExpertBank(const ExpertCellBank& main_bank,
                                  const Stream* stream = nullptr);
    CudaNestedExpertBank(const CudaNestedExpertBank&) = delete;
    CudaNestedExpertBank& operator=(const CudaNestedExpertBank&) = delete;

    [[nodiscard]] CudaTensor forward(const CudaTensor& input,
                                     const Stream* stream = nullptr);
    [[nodiscard]] const std::vector<std::size_t>& last_routes() const noexcept {
        return last_routes_;
    }

private:
    std::unique_ptr<CudaLinear> router_;
    CudaExpertCellBank language_bank_;
    std::unique_ptr<CudaSwiGLUExpert> math_expert_;
    std::vector<std::size_t> last_routes_;
};

} // namespace nism::cuda_runtime
