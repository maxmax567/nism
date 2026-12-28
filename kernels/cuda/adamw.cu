#include "nism/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace nism::cuda_backend {
namespace {
__global__ void adamw_kernel(float* parameters, const float* gradients,
                             float* first_moment, float* second_moment,
                             int elements, float learning_rate, float beta1,
                             float beta2, float epsilon, float weight_decay,
                             float correction1, float correction2) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const float gradient = gradients[index];
    const float first = beta1 * first_moment[index] + (1.0f - beta1) * gradient;
    const float second = beta2 * second_moment[index] + (1.0f - beta2) * gradient * gradient;
    first_moment[index] = first;
    second_moment[index] = second;
    const float normalized = (first / correction1) / (sqrtf(second / correction2) + epsilon);
    parameters[index] -= learning_rate * (normalized + weight_decay * parameters[index]);
}
} // namespace

void adamw_update(float* parameters, const float* gradients, float* first_moment,
                  float* second_moment, int elements, float learning_rate,
                  float beta1, float beta2, float epsilon, float weight_decay,
                  float correction1, float correction2, void* stream) {
    if (!parameters || !gradients || !first_moment || !second_moment || elements <= 0)
        throw std::invalid_argument("nism cuda: invalid AdamW arguments");
    adamw_kernel<<<(elements + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parameters, gradients, first_moment, second_moment, elements, learning_rate,
        beta1, beta2, epsilon, weight_decay, correction1, correction2);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace nism::cuda_backend
