#include "studio.hpp"

#include <algorithm>
#include <utility>

namespace nism::studio {

std::uint64_t Notebook::add_cell(CellKind kind, std::string source) {
    const auto id = next_id_++;
    cells_.push_back(Cell{
        .id = id,
        .kind = kind,
        .state = CellState::Idle,
        .source = std::move(source),
        .output = {},
    });
    return id;
}

bool Notebook::remove_cell(std::uint64_t id) {
    const auto old_size = cells_.size();
    cells_.erase(
        std::remove_if(cells_.begin(), cells_.end(), [id](const Cell& cell) { return cell.id == id; }),
        cells_.end());
    return cells_.size() != old_size;
}

Cell* Notebook::find_cell(std::uint64_t id) {
    const auto it = std::find_if(cells_.begin(), cells_.end(), [id](const Cell& cell) { return cell.id == id; });
    return it == cells_.end() ? nullptr : &*it;
}

const char* Notebook::kind_name(CellKind kind) noexcept {
    switch (kind) {
        case CellKind::Markdown: return "markdown";
        case CellKind::Python: return "python";
        case CellKind::Cpp: return "cpp";
        case CellKind::Terminal: return "terminal";
    }
    return "unknown";
}

const char* Notebook::state_name(CellState state) noexcept {
    switch (state) {
        case CellState::Idle: return "idle";
        case CellState::Running: return "running";
        case CellState::Finished: return "finished";
        case CellState::Failed: return "failed";
    }
    return "unknown";
}

} // namespace nism::studio
