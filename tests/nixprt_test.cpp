#include "nism/nixprt.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>

int main() {
    const std::string path = "build/test-cell.nixprt";
    nism::nixprt::Package package;
    package.manifest = "{\"format\":\"nixprt\",\"cell_id\":\"math.arithmetic\"}";
    package.cell.contract.cell_id = "math.arithmetic";
    package.cell.contract.group_id = "math";
    package.cell.contract.hidden_size = 4096;
    package.variants = {
        {"binary", nism::Precision::Binary, {1, 2, 3, 4}},
        {"ternary", nism::Precision::Ternary, {9, 8, 7}},
    };

    nism::nixprt::write(path, package);
    const auto loaded = nism::nixprt::read(path);
    assert(loaded.manifest == package.manifest);
    assert(loaded.variants.size() == 2);
    assert(loaded.variants[0].name == "binary");
    assert(loaded.variants[0].precision == nism::Precision::Binary);
    assert(loaded.variants[0].data == package.variants[0].data);
    assert(loaded.variants[1].precision == nism::Precision::Ternary);
    std::remove(path.c_str());
    return 0;
}
