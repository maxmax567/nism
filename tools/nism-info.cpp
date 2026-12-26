#include "nism/core.hpp"
#include <iostream>

int main() {
    const auto info = nism::runtime_info();
    std::cout << "Nism runtime\n"
              << "backend: " << nism::backend_name(info.backend) << "\n"
              << "memory_bytes: " << info.memory_bytes << "\n";
    return 0;
}
