#pragma once

#include "studio.hpp"

namespace nism::studio {

// Returns true when the optional Dear ImGui frontend is compiled in.
bool imgui_available() noexcept;

// Renders the notebook window when NISM_ENABLE_IMGUI is enabled.
void render_imgui(Notebook& notebook);

} // namespace nism::studio
