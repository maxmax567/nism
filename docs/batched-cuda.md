# Batches reales y CUDA

`BatchLoader` produce tensores `[batch, sequence]` con targets desplazados, máscara y longitudes. `LanguageModel::forward_batched()` acepta esa forma y mantiene internamente la representación `[batch, sequence, embedding]`, devolviendo logits `[batch, sequence, vocabulary]` con un único grafo de autograd.

La ruta fused incluye proyecciones lineales 3D, `QKᵀV` batched, máscara causal triangular por batch, softmax por fila y RMSNorm por secuencia. `forward_batch()` se conserva como API de compatibilidad que devuelve una lista de logits; la ruta nueva para rendimiento es `forward_batched()`.

## CUDA

El backend CUDA incluye ahora:

- `ternary_matvec`: matvec con pesos ternarios empaquetados a 2 bits.
- `batched_matmul`: `C[b,m,n] = A[b,m,k] * B[k,n]` en memoria row-major.

El kernel batched comparte el layout row-major de las primitivas CPU y está preparado para sustituir las proyecciones lineales de la ruta fused cuando el runtime gestione memoria device y streams.

Compilación:

```bash
make cuda CUDA_ARCH=sm_86
```

El entorno de desarrollo actual no incluye `nvcc`, por lo que la compilación GPU queda preparada pero no se puede ejecutar aquí. El kernel batched debe ser la base de las proyecciones Q/K/V, MLP y cabeza de vocabulario cuando se conecte el runtime CUDA con almacenamiento device y gestión de streams.
