# Nism Studio y CUDA

## Dear ImGui

Nism Studio tiene una capa `imgui_frontend` opcional. Cuando se compila con `NISM_ENABLE_IMGUI` y se añaden Dear ImGui y un backend de ventana/renderizado, muestra celdas Markdown, Python, C++ y terminal.

El núcleo de notebook sigue siendo independiente de la UI. Esto permite probarlo en CPU y añadir SDL2, GLFW o el backend de ventana elegido más adelante.

## CUDA

La primera operación CUDA implementada es `ternary_matvec`. Usa dos bits por peso y el mapping:

```text
00 →  0
01 → +1
10 → -1
```

El kernel se compila con `make cuda` cuando `nvcc` está instalado. La validación completa requiere una máquina con CUDA y una GPU compatible.

## RISC-V

RISC-V queda fuera de Nism 1.x y se reserva para Nism 2.0. El backend CPU mantiene una interfaz portable para añadir RV64 y RVV sin cambiar `.nism` ni `.nixprt`.
