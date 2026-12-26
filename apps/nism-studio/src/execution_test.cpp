#include "execution.hpp"
#include <cassert>

int main() {
    nism::studio::Cell markdown{1, nism::studio::CellKind::Markdown, nism::studio::CellState::Idle, "hello", {}};
    auto result = nism::studio::execute_cell(markdown);
    assert(result.success);
    assert(markdown.output == "hello");

    nism::studio::Cell python{2, nism::studio::CellKind::Python, nism::studio::CellState::Idle, "print(2 + 2)", {}};
    result = nism::studio::execute_cell(python);
    assert(result.success);
    assert(python.output.find("4") != std::string::npos);

    nism::studio::Cell terminal{3, nism::studio::CellKind::Terminal, nism::studio::CellState::Idle, "printf nism", {}};
    result = nism::studio::execute_cell(terminal);
    assert(result.success);
    assert(terminal.output == "nism");
    return 0;
}
