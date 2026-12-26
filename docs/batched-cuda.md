# Batches reales y CUDA

`BatchLoader` produce tensores `[batch, sequence]` con targets desplazados, máscara y longitudes. `LanguageModel::forward_batch()` acepta esa forma y devuelve una salida de logits por secuencia, conservando el grafo de autograd de cada elemento para que `Trainer` pueda acumular una única pérdida.

La ruta actual es funcional y segura para CPU, pero cada secuencia todavía ejecuta atención por separado. El siguiente paso de rendimiento será una representación `[batch, sequence, embedding]` interna y kernels batched de atención.

## CUDA

El backend CUDA incluye ahora:

- `ternary_matvec`: matvec con pesos ternarios empaquetados a 2 bits.
- `batched_matmul`: `C[b,m,n] = A[b,m,k] * B[k,n]` en memoria row-major.

Compilación:

```bash
make cuda CUDA_ARCH=sm_86
```

El entorno de desarrollo actual no incluye `nvcc`, por lo que la compilación GPU queda preparada pero no se puede ejecutar aquí. El kernel batched debe ser la base de las proyecciones Q/K/V, MLP y cabeza de vocabulario cuando se conecte el runtime CUDA con almacenamiento device y gestión de streams.
