#include "nism/cuda_dispatcher.hpp"
#include "nism/hierarchical_model.hpp"

#include <cassert>
#include <cmath>

int main() {
    nism::HierarchicalLanguageModel model(8, 4, 8, 1, 4);
    nism::Tensor tokens({2, 4}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});
    const auto batched = model.forward_batched(tokens);
    assert(batched.shape() == std::vector<std::size_t>({2, 4, 8}));
    assert(model.forward_batch(tokens).size() == 2);
    auto loss = nism::mean_squared_error(model.forward(nism::Tensor({4}, {0.0f, 1.0f, 2.0f, 3.0f})), nism::Tensor::zeros({4, 8}));
    loss.backward();
    assert(std::isfinite(loss.item()));
    assert(!model.named_parameters().empty());

    nism::cuda_runtime::CudaExpertDispatcher dispatcher(3, 100, 2);
    const auto plan = dispatcher.plan({0, 1, 0, 2, 1}, {50, 60, 10}, true);
    assert(plan.groups.size() == 3);
    assert(plan.cuda_tokens == 2);
    assert(plan.cpu_tokens == 3);
    assert(plan.gpu_bytes_reserved == 50);
    const auto cpu_plan = dispatcher.plan({0, 1}, {50, 60, 10}, false);
    assert(cpu_plan.cuda_tokens == 0);
    assert(cpu_plan.cpu_tokens == 2);
    return 0;
}
