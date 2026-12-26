#include "imgui_frontend.hpp"

#ifdef NISM_ENABLE_IMGUI
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#endif

namespace nism::studio {

#ifdef NISM_ENABLE_IMGUI

bool imgui_available() noexcept { return true; }

void render_imgui(Notebook& notebook) {
    ImGui::Begin("Nism Studio");
    if (ImGui::Button("+ Markdown")) notebook.add_cell(CellKind::Markdown);
    ImGui::SameLine();
    if (ImGui::Button("+ Python")) notebook.add_cell(CellKind::Python);
    ImGui::SameLine();
    if (ImGui::Button("+ C++")) notebook.add_cell(CellKind::Cpp);
    ImGui::SameLine();
    if (ImGui::Button("+ Terminal")) notebook.add_cell(CellKind::Terminal);

    for (auto& cell : notebook.cells()) {
        ImGui::PushID(static_cast<int>(cell.id));
        ImGui::Separator();
        ImGui::Text("Cell %llu · %s · %s",
                    static_cast<unsigned long long>(cell.id),
                    Notebook::kind_name(cell.kind),
                    Notebook::state_name(cell.state));
        std::string label = "##cell-" + std::to_string(cell.id);
        ImGui::InputTextMultiline(label.c_str(), &cell.source, ImVec2(-1, 120));
        if (ImGui::Button("Run")) {
            cell.state = CellState::Running;
            // Execution is delegated to the future Python/C++/terminal managers.
        }
        ImGui::SameLine();
        ImGui::TextUnformatted(cell.output.c_str());
        ImGui::PopID();
    }
    ImGui::End();
}

#else

bool imgui_available() noexcept { return false; }
void render_imgui(Notebook&) {}

#endif

} // namespace nism::studio
