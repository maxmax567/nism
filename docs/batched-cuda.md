# Batches reales y CUDA

`BatchLoader` produce tensores `[batch, sequence]` con targets desplazados, máscara y longitudes. `LanguageModel::forward_batched()` acepta esa forma y mantiene internamente la representación `[batch, sequence, embedding]`, devolviendo logits `[batch, sequence, vocabulary]` con un único grafo de autograd.

La ruta fused incluye proyecciones lineales 3D, `QKᵀV` batched, máscara causal triangular por batch, softmax por fila y RMSNorm por secuencia. `forward_batch()` se conserva como API de compatibilidad que devuelve una lista de logits; la ruta nueva para rendimiento es `forward_batched()`.

## CUDA

El backend CUDA incluye ahora:

- `ternary_matvec`: matvec con pesos ternarios empaquetados a 2 bits.
- `batched_matmul`: `C[b,m,n] = A[b,m,k] * B[k,n]` en memoria row-major, con bloques `16×16` y memoria compartida para reutilizar tiles de `A` y `B`.
- `batched_softmax_rows`: softmax estable numéricamente por cada fila `[B, M, N]`.
- `batched_rms_norm`: normalización RMS por cada fila `[B, M, N]`.
- `cuda_runtime::DeviceBuffer`: memoria device con ownership RAII, `upload()` y `download()`.
- `cuda_runtime::Stream`: stream no bloqueante con sincronización explícita.
- `cuda_runtime::CudaTensor`: shape + almacenamiento device, conversión a/desde `Tensor` y wrappers de `batched_matmul`/RMSNorm.
- `cuda_runtime::CudaLinear`: pesos y bias subidos una vez a VRAM, con forward `[B,T,D] -> [B,T,O]`.
- `cuda_runtime::CudaLanguageModel`: caché CUDA del embedding, bloques transformer y cabeza de vocabulario.
- `embedding_lookup`: embedding por índices sin construir one-hot.
- `batched_add_bias` y `add`: bias 3D y conexiones residuales en device.
- `swiglu`: activación `gate * sigmoid(value)` en device.
- `causal_attention`: atención causal batched con máscara triangular implícita.

Los kernels comparten el layout row-major de las primitivas CPU y aceptan un stream opcional. `DeviceBuffer` permite mantener activaciones y pesos en VRAM entre operaciones, evitando copias implícitas; las copias se pueden asociar a un `Stream` y sincronizarse cuando el consumidor necesite los datos. La multiplicación tiled asume que `B` es una matriz compartida `[K,N]` para todo el batch, igual que la API actual. `CudaLanguageModel` construye una vez el caché de pesos a partir de `LanguageModel::named_parameters()` y ejecuta embedding, RMSNorm, Q/K/V, atención causal, residuales, SwiGLU y language head sin devolver activaciones intermedias a CPU. `forward_device()` conserva los logits en VRAM y `forward()` los descarga al final. El backward CUDA y la conexión directa al `Trainer` quedan para la siguiente fase.

Compilación:

```bash
make cuda CUDA_ARCH=sm_86
```

El entorno de desarrollo actual no incluye `nvcc`, por lo que la compilación GPU queda preparada pero no se puede ejecutar aquí. El kernel batched debe ser la base de las proyecciones Q/K/V, MLP y cabeza de vocabulario cuando se conecte el runtime CUDA con almacenamiento device y gestión de streams.
