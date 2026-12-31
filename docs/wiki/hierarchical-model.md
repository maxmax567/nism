# HierarchicalLanguageModel y dispatcher CUDA

> **Nota:** esta API documenta la topología jerárquica anterior. No es la arquitectura objetivo de tres Expert Cells de [Nism100M](llm-100m-3-experts.md), y su ejemplo F=3584 no debe usarse como el perfil acordado. No iniciar entrenamiento hasta cerrar la optimización CUDA y los bloqueos de la guía de preparación.

## Modelo jerárquico

`HierarchicalLanguageModel` es el primer modelo de lenguaje de Nism que compone Expert Cell Banks de forma anidada:

```text
backbone compartido
├── embedding
├── transformer blocks
├── main_bank
│   ├── language_bank
│   │   ├── spanish Expert Cell
│   │   └── english Expert Cell
│   └── math Expert Cell
└── language head
```

El banco principal decide entre lenguaje y matemáticas. Cuando decide lenguaje, el banco secundario decide entre español e inglés.

## Construcción

```cpp
#include "nism/hierarchical_model.hpp"

nism::HierarchicalLanguageModel model(
    30000,  // vocabulary size
    512,    // embedding dimension
    3584,   // hidden de la topología jerárquica antigua; no es el perfil objetivo
    8,      // shared transformer blocks
    4096    // mathematics Expert Cell hidden dimension
);
```

Para una prueba pequeña:

```cpp
nism::HierarchicalLanguageModel model(512, 64, 128, 2, 96);
```

## Forward

Forward de una secuencia:

```cpp
nism::Tensor tokens({sequence}, token_values);
auto logits = model.forward(tokens);
```

La salida tiene forma `[sequence, vocabulary_size]`.

Forward por batch:

```cpp
nism::Tensor batch({batch_size, sequence_length}, values);
auto logits = model.forward_batched(batch);
```

La salida tiene forma `[batch_size, sequence_length, vocabulary_size]`. La implementación actual conserva la semántica correcta y reutiliza la ruta por secuencia para que el routing anidado mantenga sus estadísticas y su autograd. La optimización futura fusionará el dispatch por lote.

## Configurar routing y placement

```cpp
model.main_bank().set_routing_mode(nism::RoutingMode::Top1);
model.language_bank().set_routing_mode(nism::RoutingMode::Top1);

model.main_bank().set_placement_mode(nism::PlacementMode::Automatic);
model.main_bank().set_gpu_expert_capacity(1);
model.main_bank().set_cpu_batch_threshold(32);

model.language_bank().set_placement_mode(nism::PlacementMode::Manual);
model.language_bank().set_expert_device(0, nism::ExpertDevice::CUDA);
model.language_bank().set_expert_device(1, nism::ExpertDevice::CPU);
```

Los dos bancos tienen políticas independientes. Esto permite mantener la rama de lenguaje en GPU y dejar matemáticas en CPU, o hacer que español sea caliente e inglés sea cold.

## Parámetros y entrenamiento

Los nombres son jerárquicos y estables:

```text
embedding.weight
blocks.0.attention.query.weight
routing.router.projection.weight
routing.experts.0.router.projection.weight
routing.experts.0.experts.0.gate.weight
routing.experts.1.gate.weight
language_head.weight
```

Para entrenar una sola Expert Cell:

```cpp
for (const auto& item : model.named_parameters()) {
    const bool spanish = item.name.find("routing.experts.0.experts.0.") == 0;
    if (!spanish) item.tensor.set_requires_grad(false);
}
nism::AdamW optimizer(model.trainable_parameters(), 1e-4f);
```

En producción se añadirá una API de selección por prefijo para no depender de cadenas escritas a mano.

## Dispatcher CUDA

`CudaExpertDispatcher` es el planificador que precede a la ejecución física CUDA. Recibe:

- ruta Top-1 por token;
- tamaño de cada experto en bytes;
- presupuesto disponible de GPU;
- disponibilidad de CUDA.

Ejemplo:

```cpp
#include "nism/cuda_dispatcher.hpp"

nism::cuda_runtime::CudaExpertDispatcher dispatcher(
    3,
    8ull * 1024 * 1024 * 1024,
    32
);

auto plan = dispatcher.plan(routes, expert_bytes, true);
```

`DispatchPlan` contiene grupos compactos:

```cpp
for (const auto& group : plan.groups) {
    if (group.device == nism::cuda_runtime::DispatchDevice::CUDA) {
        // gather en host/pinned memory y ejecución CUDA futura
    } else {
        // gather y ejecución CPU
    }
}
```

Cada grupo conserva los índices originales para reconstruir la salida mediante scatter.

## Regla de planificación

El dispatcher:

1. agrupa token indices por experto;
2. ordena por cantidad de tokens;
3. descarta candidatos con lotes menores que el umbral CPU;
4. reserva expertos completos mientras quepan en el presupuesto de bytes;
5. asigna el resto a CPU;
6. devuelve el plan sin perder el orden original.

Si CUDA no está disponible, todos los grupos se asignan a CPU.

## Lo que falta para CUDA físico

El planificador es código C++ normal y se puede probar sin GPU. La siguiente capa conectará cada `TokenGroup` a:

- `CudaTensor` compacto;
- `Stream` dedicado o compartido;
- carga de pesos del experto;
- kernels de la Expert Cell;
- descarga o permanencia en caché;
- `scatter_rows` sobre la salida;
- eventos para medir latencia.

Por tanto, esta fase ya resuelve la decisión y partición, pero no pretende afirmar que los pesos de un `.nixprt` se muevan automáticamente entre RAM y VRAM.
