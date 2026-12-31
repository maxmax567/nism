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

inline void append_linear_gradients(const CudaLinearGradients& gradients,
                                    std::vector<const CudaTensor*>& parameters) {
    parameters.push_back(&gradients.weight);
    parameters.push_back(&gradients.bias);
}

struct CudaSwiGLUExpertGradients {
    CudaLinearGradients gate;
    CudaLinearGradients value;
    CudaLinearGradients output;

    void append(std::vector<const CudaTensor*>& parameters) const {
        append_linear_gradients(gate, parameters);
        append_linear_gradients(value, parameters);
        append_linear_gradients(output, parameters);
    }
};

struct CudaExpertCellBankGradients {
    CudaLinearGradients router;
    std::vector<CudaSwiGLUExpertGradients> experts;

    void append(std::vector<const CudaTensor*>& parameters) const {
        append_linear_gradients(router, parameters);
        for (const auto& expert : experts) expert.append(parameters);
    }
};

struct CudaNestedExpertBankGradients {
    CudaLinearGradients router;
    CudaExpertCellBankGradients language;
    CudaSwiGLUExpertGradients math;

    void append(std::vector<const CudaTensor*>& parameters) const {
        append_linear_gradients(router, parameters);
        language.append(parameters);
        math.append(parameters);
    }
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
    void append_parameters(std::vector<CudaTensor*>& parameters);
    void sync_to_host(std::vector<NamedParameter>& parameters,
                      const std::string& prefix,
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
                       RoutingMode mode = RoutingMode::Top1,
                       const Stream* stream = nullptr);
    CudaExpertCellBank(const CudaExpertCellBank&) = delete;
    CudaExpertCellBank& operator=(const CudaExpertCellBank&) = delete;

    [[nodiscard]] CudaTensor forward(const CudaTensor& input,
                                     const Stream* stream = nullptr);
    void backward(const CudaTensor& input, const CudaTensor& grad_output,
                  CudaTensor& grad_input, CudaExpertCellBankGradients& gradients,
                  const Stream* stream = nullptr) const;
    void append_parameters(std::vector<CudaTensor*>& parameters);
    void sync_to_host(std::vector<NamedParameter>& parameters,
                      const std::string& prefix,
                      const Stream* stream = nullptr) const;
    [[nodiscard]] const std::vector<std::size_t>& last_routes() const noexcept {
        return last_routes_;
    }
    [[nodiscard]] RoutingMode routing_mode() const noexcept { return mode_; }
    [[nodiscard]] std::size_t size() const noexcept { return experts_.size(); }

private:
    std::unique_ptr<CudaLinear> router_;
    std::vector<std::unique_ptr<CudaSwiGLUExpert>> experts_;
    RoutingMode mode_ = RoutingMode::Top1;
    CudaTensor last_probabilities_;
    std::vector<std::size_t> last_routes_;
    RoutingMode mode_ = RoutingMode::Top1;
};

class CudaNestedExpertBank {
public:
    explicit CudaNestedExpertBank(const ExpertCellBank& main_bank,
                                  const Stream* stream = nullptr,
                                  RoutingMode language_mode = RoutingMode::Top1);
    CudaNestedExpertBank(const CudaNestedExpertBank&) = delete;
    CudaNestedExpertBank& operator=(const CudaNestedExpertBank&) = delete;

    [[nodiscard]] CudaTensor forward(const CudaTensor& input,
                                     const Stream* stream = nullptr);
    void backward(const CudaTensor& input, const CudaTensor& grad_output,
                  CudaTensor& grad_input, CudaNestedExpertBankGradients& gradients,
                  const Stream* stream = nullptr);
    void append_parameters(std::vector<CudaTensor*>& parameters);
    void sync_to_host(std::vector<NamedParameter>& parameters,
                      const std::string& prefix,
                      const Stream* stream = nullptr) const;
    [[nodiscard]] const std::vector<std::size_t>& last_routes() const noexcept {
        return last_routes_;
    }
    [[nodiscard]] const std::vector<std::size_t>& last_language_routes() const noexcept {
        return language_bank_.last_routes();
    }
    [[nodiscard]] RoutingMode routing_mode() const noexcept { return mode_; }

private:
    std::unique_ptr<CudaLinear> router_;
    CudaExpertCellBank language_bank_;
    std::unique_ptr<CudaSwiGLUExpert> math_expert_;
    std::vector<std::size_t> last_routes_;
    RoutingMode mode_ = RoutingMode::Top1;
};

} // namespace nism::cuda_runtime
