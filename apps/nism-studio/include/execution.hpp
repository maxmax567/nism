#pragma once

#include "studio.hpp"
#include <string>

namespace nism::studio {

struct ExecutionResult {
    bool success = false;
    int exit_code = -1;
    std::string output;
};

// Local execution prototype. A sandboxed executor will replace this in a later phase.
ExecutionResult execute_cell(Cell& cell);

} // namespace nism::studio
