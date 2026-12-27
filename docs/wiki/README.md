# Wiki técnica de Nism

Esta wiki reúne la arquitectura, la API, los formatos, el entrenamiento, la estrategia hot/cold y las instrucciones de compilación de Nism.

## Rutas principales

- [Compilación y uso básico](usage.md)
- [Guía técnica completa](complete-guide.md)
- [Política hot/cold de Expert Cells](hot-cold.md)
- [HierarchicalLanguageModel y dispatcher CUDA](hierarchical-model.md)
- [Preparar el entrenamiento jerárquico](training-hierarchical.md)
- [Backend RISC-V experimental](riscv.md)
- [LLM de 100M con tres Expert Cells de 20M](llm-100m-3-experts.md)
- [Formato `.nixprt` v0.1](../nixprt-v0.1.md)
- [Batches, Trainer y CUDA](../batched-cuda.md)
- [Licencia Apache 2.0](../../LICENSE)

## Estado de esta wiki

El núcleo CPU y la ruta de inferencia CUDA tienen código en el repositorio. El backend RISC-V es experimental. Su ruta escalar sirve como referencia portable y la detección de RVV ya forma parte de la API de capacidades. La vectorización RVV específica por microarquitectura se añadirá después de validar una placa o un simulador concreto.
