#include "nism/core.hpp"
#include <cassert>
#include <string>

int main() {
    const auto info = nism::runtime_info();
    assert(info.backend == nism::Backend::GenericCPU);
    assert(nism::backend_name(info.backend) == "generic-cpu");
    assert(nism::precision_name(nism::Precision::Ternary) == "ternary");

    nism::ExpertCellDescriptor cell;
    cell.contract.cell_id = "math.arithmetic";
    cell.contract.group_id = "math";
    cell.contract.hidden_size = 4096;
    cell.variants = {nism::Precision::Binary, nism::Precision::Ternary,
                     nism::Precision::FP16};
    assert(cell.contract.supports_cpu);
    assert(cell.variants.size() == 3);
    return 0;
}
