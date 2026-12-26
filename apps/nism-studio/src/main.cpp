#include "studio.hpp"
#include <iostream>

int main() {
    nism::studio::Notebook notebook;
    notebook.add_cell(nism::studio::CellKind::Markdown, "# Nism Studio");
    notebook.add_cell(nism::studio::CellKind::Python, "print('hello from Nism')");
    notebook.add_cell(nism::studio::CellKind::Cpp, "auto x = 2 + 2;");
    notebook.add_cell(nism::studio::CellKind::Terminal, "nism-info");

    std::cout << "Nism Studio notebook\n";
    for (const auto& cell : notebook.cells()) {
        std::cout << "[" << cell.id << "] "
                  << nism::studio::Notebook::kind_name(cell.kind)
                  << " (" << nism::studio::Notebook::state_name(cell.state) << ")\n";
    }
    return 0;
}
