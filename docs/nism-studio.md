# Nism Studio

Nism Studio será la aplicación de escritorio de Nism. El núcleo de notebook está separado de la UI y soporta cuatro tipos de celda:

- Markdown para documentación.
- Python para experimentar con modelos y datasets.
- C++ para kernels, Expert Cells y código de alto rendimiento.
- Terminal para comandos locales.

La UI se implementará con C++ y Dear ImGui. La primera iteración del repositorio contiene el modelo de notebook y un ejecutable de consola para probarlo sin dependencias gráficas.

## Arquitectura

```text
Dear ImGui frontend
        ↓
Studio notebook model
        ↓
Execution managers
├── Python kernel
├── C++ cell compiler
├── terminal process
└── Nism runtime
```

Cada ejecución debe ocurrir en un proceso o contexto controlado. Las celdas no deben bloquear la interfaz ni compartir memoria mutable sin una política explícita.

La integración de Dear ImGui se añadirá cuando se incorpore la dependencia gráfica. El backend inicial se mantendrá independiente de CUDA para que la aplicación pueda abrir notebooks en cualquier CPU.
