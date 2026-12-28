# Continuar el desarrollo de Nism

Este archivo contiene el contexto operativo para continuar el desarrollo de Nism en otra conversación.

## Mensaje para iniciar la siguiente conversación

> Continuar Nism desde `/home/ubuntu/nism` y desde el commit `c750e65`. El objetivo sigue siendo implementar el entrenamiento CUDA completo del modelo jerárquico de aproximadamente 100M de parámetros para una RTX 3060. Lee `CONTINUAR_NISM.md`, verifica el estado del repositorio y continúa por el siguiente bloque pendiente sin rehacer lo ya implementado.

## Proyecto

Nism es un framework/runtime local de IA en C++20 para hardware de consumidor. La primera plataforma GPU es CUDA. La CPU genérica sigue siendo la ruta de referencia. Los módulos intercambiables se llaman oficialmente **Expert Cells**.

Formatos previstos:

- `.nism`: modelo completo.
- `.nixprt`: expertos y Expert Cells intercambiables.

Repositorio:

```text
/home/ubuntu/nism
https://github.com/maxmax567/nism.git
rama: master
```

El repositorio usa Apache License 2.0.

## Hardware de validación

El ordenador de validación del usuario es un Pop!_OS con:

```text
GPU: RTX 3060 de 12 GB
nvcc: CUDA Toolkit 12.0, V12.0.140
arquitectura: sm_86
```

La sandbox actual no tiene GPU ni `nvcc`. Las pruebas CUDA reales deben ejecutarse en el ordenador del usuario.

## Estado validado antes de CUDA backward

Ya estaban funcionando:

- Tensor y autograd CPU.
- módulos compuestos y `Sequential`.
- `AdamW` CPU.
- checkpoints `.nckp` para módulo y optimizador.
- BPE tokenizer y batching.
- `LanguageModel` CPU.
- `HierarchicalLanguageModel` CPU.
- routing jerárquico principal y secundario.
- modos `Soft` y `Top1`.
- entrenamiento de routers con `Soft` routing.
- congelación de routers y expertos por fase.
- entrenamiento individual de Expert Cells.
- política hot/cold y `CudaExpertDispatcher` host-side.
- forward CUDA de `CudaLanguageModel`.
- `make cuda-test CUDA_ARCH=sm_86` en la RTX 3060.
- error forward CPU/CUDA validado:

```text
cuda-forward-test: max_abs_error=2.23517e-08
```

El smoke test jerárquico tiny validado anteriormente tenía:

```text
profile=tiny
parameters=176324
10 pasos ejecutados
loss final aproximada: 6.12306
main_routes=259 381
```

## Commits publicados recientemente

```text
36ac264 Fix CUDA test includes
99d041e Add phased hierarchical training
d129abc Add CUDA matmul backward and AdamW
cd16907 Add CUDA embedding and RMSNorm backward
c750e65 Add CUDA SwiGLU and causal attention backward
```

El commit actual esperado es:

```text
c750e65 (HEAD -> master, origin/master)
Add CUDA SwiGLU and causal attention backward
```

## Entrenamiento jerárquico CPU

`examples/train_hierarchical.cpp` tiene estas opciones:

```text
--tiny
--full
--steps=N
--articles=N
--sequence=N
--batch=N
--data=PATH
--phase=joint|router|spanish|english|math
--routing=soft|top1
--checkpoint=PATH
```

`Soft` es el modo recomendado para entrenar routers porque el `Top1` actual selecciona rutas discretas y no proporciona un gradiente útil al router.

Ejemplos:

```bash
./build/train-hierarchical \
  --tiny \
  --phase=joint \
  --routing=soft \
  --steps=10 \
  --articles=32 \
  --sequence=32 \
  --batch=2 \
  --checkpoint=build/hierarchical-smoke.nckp
```

Entrenar solo routers:

```bash
./build/train-hierarchical \
  --tiny \
  --phase=router \
  --routing=soft \
  --steps=100
```

Entrenar el experto matemático:

```bash
./build/train-hierarchical \
  --tiny \
  --phase=math \
  --routing=soft \
  --steps=100
```

## CUDA backward ya implementado

### Matmul

En `kernels/cuda/batched_matmul.cu`:

- forward batched matmul.
- `dA`.
- `dB`.

La API host está en `include/nism/cuda_tensor.hpp`:

```cpp
void batched_matmul_backward(...);
```

### CudaLinear

`CudaLinear::backward(...)` calcula:

- gradiente de entrada;
- gradiente de pesos;
- gradiente de bias.

El gradiente del bias todavía hace una descarga temporal a CPU para la reducción. Debe moverse a un kernel CUDA en una fase de optimización posterior.

### AdamW CUDA

Archivos:

```text
include/nism/cuda_optimizer.hpp
src/cuda_optimizer.cpp
kernels/cuda/adamw.cu
```

`CudaAdamW` mantiene `m` y `v` en buffers CUDA y actualiza los parámetros en GPU. Tiene bias correction, weight decay desacoplado y contador de pasos.

### Embedding backward

En `kernels/cuda/batched_norm.cu`:

- acumulación de gradientes de embedding mediante `atomicAdd`;
- tokens repetidos correctamente acumulados;
- buffer de gradiente inicializado en GPU.

API:

```cpp
void embedding_lookup_backward(...);
```

### RMSNorm backward

Implementado para tensores `[B, T, D]`:

```text
dx = inv_rms * dy
     - x * inv_rms^3 * dot(dy, x) / D
```

API:

```cpp
void batched_rms_norm_backward(...);
```

### SwiGLU backward

En `kernels/cuda/tensor.cu`:

```text
y = gate * sigmoid(value)

d_gate  = dy * sigmoid(value)

d_value = dy * gate * sigmoid(value) * (1 - sigmoid(value))
```

API:

```cpp
void swiglu_backward(...);
```

### Atención causal backward

En `kernels/cuda/tensor.cu` se implementaron:

- `dQ`;
- `dK`;
- `dV`;
- máscara causal `j <= i`;
- softmax estable;
- escala configurable.

API:

```cpp
void causal_attention_backward(...);
```

La versión actual recomputa las probabilidades softmax varias veces. Prioriza corrección y sirve para validar gradientes. Para secuencias largas habrá que optimizarla con caché, memoria compartida o un kernel tipo FlashAttention.

## Prueba CUDA

El Makefile mantiene:

```bash
make cuda CUDA_ARCH=sm_86
make cuda-test CUDA_ARCH=sm_86
```

`cuda-test` compila y ejecuta:

- `cuda-forward-test`;
- `cuda-backward-test`.

La prueba backward incluye:

- backward de matmul;
- AdamW CUDA;
- embedding con tokens repetidos;
- RMSNorm analítico;
- SwiGLU analítico;
- atención causal analítica de dos tokens.

Comandos para el ordenador del usuario:

```bash
cd ~/Documentos/nism
git pull origin master
make clean
make -j$(nproc)
make test
make cuda-test CUDA_ARCH=sm_86
```

## Limitaciones actuales

Todavía no existe un `CudaLanguageModel::train_step()` completo.

El modelo CUDA actual solo tiene forward. Falta encadenar una caché de activaciones y ejecutar el backward completo del Transformer:

1. embedding backward ya disponible;
2. RMSNorm backward ya disponible;
3. query/key/value projections;
4. atención causal backward ya disponible;
5. output projection;
6. conexión residual;
7. segunda RMSNorm;
8. gate/value projections;
9. SwiGLU backward ya disponible;
10. feedforward output projection;
11. segunda conexión residual;
12. language head;
13. cross-entropy CUDA;
14. embedding gradient acumulado;
15. `CudaAdamW::step()`;
16. integración de todo en un `train_step()`.

También faltan:

- actualizar pesos CUDA desde el optimizador de forma persistente;
- evitar copias host-side del gradiente de bias;
- checkpointing de pesos y estados CUDA;
- gradient clipping CUDA;
- microbatching y acumulación de gradientes;
- integración CUDA del `HierarchicalLanguageModel`;
- dispatcher físico de Expert Cells entre RAM y VRAM;
- caché LRU de expertos por bytes;
- streams, eventos y prefetch de expertos.

## Siguiente bloque recomendado

El siguiente trabajo debe ser `CudaLanguageModel::train_step()` para un `LanguageModel` normal antes de conectar el modelo jerárquico.

Diseño recomendado:

1. Crear estructuras privadas de caché por bloque que guarden:
   - embedding output;
   - RMSNorm output;
   - query, key y value;
   - attended output;
   - attention projection output;
   - segundo RMSNorm output;
   - gate y feedforward value;
   - SwiGLU output;
   - feedforward output;
   - estados necesarios para el language head.
2. Añadir `forward_training()` que devuelva logits y conserve activaciones en GPU.
3. Añadir `backward_training(grad_logits, gradients)`.
4. Añadir cross-entropy CUDA con gradiente de logits.
5. Crear buffers CUDA persistentes para gradientes de cada parámetro.
6. Ejecutar `CudaAdamW::step()` sin traer gradientes a CPU.
7. Añadir una prueba de gradiente numérico para un modelo pequeño.
8. Comparar un paso CPU y CUDA con los mismos pesos y datos.

La primera versión puede ser lenta y correcta. La optimización de atención y reducción de bias debe hacerse después de conseguir que la pérdida disminuya en CUDA.

## Reglas de trabajo

- Mantener C++20 para el core CPU.
- Mantener CUDA como backend separado.
- Compilar CUDA con `-arch=sm_86` para la RTX 3060.
- No afirmar que el entrenamiento de 100M usa GPU hasta validar un `train_step()` CUDA real.
- Ejecutar siempre `make test` después de tocar headers compartidos.
- Ejecutar `make cuda-test CUDA_ARCH=sm_86` en el ordenador del usuario después de tocar kernels CUDA.
- Crear pruebas analíticas pequeñas antes de integrar operaciones en el modelo completo.
- Para cada commit creado por el agente usar el trailer:

```text
Co-authored-by: Manus <dev-agent@manus.ai>
```
