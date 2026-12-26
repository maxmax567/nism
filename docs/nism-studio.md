# Nism Studio

Nism Studio será la aplicación de escritorio tipo notebook para Nism. El núcleo de notebook soporta cuatro tipos de celda: Markdown, Python, C++ y terminal.

La capa Dear ImGui ofrece una ventana con una barra para crear celdas, editor multilinea, botones de ejecución, salidas por celda y un panel de terminal local.

## Arquitectura

```text
Dear ImGui frontend
        ↓
Studio notebook model
        ↓
Execution manager
├── Markdown renderer
├── Python process
├── C++ compile-and-run process
├── terminal process
└── Nism runtime
```

El ejecutor actual es un prototipo local basado en procesos del sistema. Python usa `python3`; C++ usa `g++ -std=c++20`; la terminal usa `/bin/sh`. Antes de ejecutar código no confiable se debe añadir sandboxing, límites de tiempo, límites de memoria y ejecución asíncrona.

La UI no bloquea el diseño del core. Sin Dear ImGui, el notebook y el ejecutor se pueden compilar y probar desde consola.
