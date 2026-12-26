# CUDA backend

Este directorio alojará los kernels CUDA C++ de Nism.

La primera implementación prevista incluye:

- Matmul binario y ternario.
- Dispatch de Expert Cells.
- GQA y KV cache.
- Operaciones fused.
- Transferencias asíncronas y pinned memory.

El entorno inicial no incluye `nvcc`, por lo que este backend no se compila todavía.
