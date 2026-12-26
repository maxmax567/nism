#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nism::studio {

enum class CellKind { Markdown, Python, Cpp, Terminal };
enum class CellState { Idle, Running, Finished, Failed };

struct Cell {
    std::uint64_t id = 0;
    CellKind kind = CellKind::Markdown;
    CellState state = CellState::Idle;
    std::string source;
    std::string output;
};

class Notebook {
public:
    std::uint64_t add_cell(CellKind kind, std::string source = {});
    bool remove_cell(std::uint64_t id);
    Cell* find_cell(std::uint64_t id);
    std::vector<Cell>& cells() noexcept { return cells_; }
    const std::vector<Cell>& cells() const noexcept { return cells_; }

    static const char* kind_name(CellKind kind) noexcept;
    static const char* state_name(CellState state) noexcept;

private:
    std::uint64_t next_id_ = 1;
    std::vector<Cell> cells_;
};

} // namespace nism::studio
