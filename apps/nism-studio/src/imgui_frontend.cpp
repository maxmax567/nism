#include "imgui_frontend.hpp"
#include "execution.hpp"

#ifdef NISM_ENABLE_IMGUI
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#endif

namespace nism::studio {

#ifdef NISM_ENABLE_IMGUI

bool imgui_available() noexcept { return true; }

namespace {

void add_cell_button(Notebook& notebook, CellKind kind, const char* label) {
    if (ImGui::Button(label)) notebook.add_cell(kind);
}

void render_cell(Cell& cell) {
    ImGui::PushID(static_cast<int>(cell.id));
    ImGui::Separator();
    ImGui::Text("%s  #%llu  [%s]",
                Notebook::kind_name(cell.kind),
                static_cast<unsigned long long>(cell.id),
                Notebook::state_name(cell.state));

    const std::string editor_id = "##source-" + std::to_string(cell.id);
    ImGui::InputTextMultiline(editor_id.c_str(), &cell.source, ImVec2(-1, 140), ImGuiInputTextFlags_AllowTabInput);

    if (ImGui::Button("Ejecutar")) execute_cell(cell);
    ImGui::SameLine();
    if (ImGui::Button("Limpiar salida")) cell.output.clear();

    if (!cell.output.empty()) {
        ImGui::TextUnformatted("Salida:");
        const std::string output_id = "##output-" + std::to_string(cell.id);
        ImGui::InputTextMultiline(output_id.c_str(), &cell.output, ImVec2(-1, 90), ImGuiInputTextFlags_ReadOnly);
    }
    ImGui::PopID();
}

} // namespace

void render_imgui(Notebook& notebook) {
    ImGui::SetNextWindowSize(ImVec2(1100, 720), ImGuiCond_FirstUseEver);
    ImGui::Begin("Nism Studio");

    ImGui::BeginChild("toolbar", ImVec2(0, 42), true);
    add_cell_button(notebook, CellKind::Markdown, "+ Markdown");
    ImGui::SameLine();
    add_cell_button(notebook, CellKind::Python, "+ Python");
    ImGui::SameLine();
    add_cell_button(notebook, CellKind::Cpp, "+ C++");
    ImGui::SameLine();
    add_cell_button(notebook, CellKind::Terminal, "+ Terminal");
    ImGui::EndChild();

    ImGui::Columns(2, "studio-columns", true);
    ImGui::BeginChild("notebook", ImVec2(0, 0), false);
    for (auto& cell : notebook.cells()) render_cell(cell);
    ImGui::EndChild();

    ImGui::NextColumn();
    ImGui::BeginChild("terminal-panel", ImVec2(0, 0), true);
    ImGui::TextUnformatted("Terminal local");
    static std::string command = "nism-info";
    ImGui::InputText("Comando", &command);
    ImGui::SameLine();
    if (ImGui::Button("Ejecutar##terminal")) {
        Cell terminal{0, CellKind::Terminal, CellState::Idle, command, {}};
        execute_cell(terminal);
        ImGui::OpenPopup("terminal-result");
        static std::string terminal_output;
        terminal_output = terminal.output;
    }
    if (ImGui::BeginPopup("terminal-result")) {
        ImGui::TextUnformatted("Resultado");
        ImGui::Separator();
        ImGui::TextWrapped("La salida se muestra en la celda Terminal creada desde el notebook.");
        ImGui::EndPopup();
    }
    ImGui::Separator();
    ImGui::TextWrapped("La terminal ejecuta comandos locales. La sandboxing y los procesos asíncronos se incorporarán antes de habilitar ejecución no confiable.");
    ImGui::EndChild();

    ImGui::Columns(1);
    ImGui::End();
}

#else

bool imgui_available() noexcept { return false; }
void render_imgui(Notebook&) {}

#endif

} // namespace nism::studio
