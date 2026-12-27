# Nism: guía técnica completa

Nism es un framework y runtime local de IA escrito en C++20, diseñado para entrenar y ejecutar modelos heterogéneos en hardware de consumidor. La prioridad del proyecto es utilizar de forma eficiente la VRAM, la RAM y la CPU disponibles, manteniendo una arquitectura en la que los expertos puedan entrenarse, distribuirse y sustituirse de forma independiente.

Esta guía describe el diseño actual, los contratos de la API, la estrategia hot/cold de expertos, la receta inicial de aproximadamente 100M de parámetros, el flujo de entrenamiento, los formatos de archivo, la integración futura con CUDA y Colab, y las limitaciones conocidas.

## 1. Principios del proyecto

Nism sigue estos principios:

1. **Local primero**: el modelo debe poder ejecutarse en el ordenador del usuario sin depender de un servidor remoto.
2. **VRAM como recurso escaso**: la memoria GPU se reserva para el backbone, los routers y los Expert Cells que aporten mayor beneficio.
3. **Expertos intercambiables**: un experto puede reemplazarse sin reconstruir todo el modelo si respeta el contrato de entrada y salida.
4. **Entrenamiento modular**: se puede entrenar el modelo completo, solo un experto, solo un router o una combinación congelada/descongelada.
5. **Heterogeneidad explícita**: distintos expertos pueden tener arquitecturas o precisiones diferentes, siempre que cumplan el contrato de la célula.
6. **CPU como fallback real**: una GPU ausente, llena o poco rentable no debe impedir la inferencia.
7. **Medición antes que intuición**: el runtime debe registrar uso, latencia, memoria y distribución de tokens antes de fijar una política de colocación.
8. **No declarar soporte antes de probarlo**: el forward CUDA y el entrenamiento CUDA son capacidades diferentes; el segundo requiere backward y pruebas numéricas completas.

## 2. Estado actual

### Implementado y probado

- Tensor CPU FP32 con autograd.
- Operaciones 2D y batched para la ruta CPU.
- `Linear`, `Sequential`, `AdamW`, checkpoints y congelación de parámetros.
- Tokenización BPE y batching.
- Pipeline CPU de artículos de Wikipedia en español.
- `ExpertRouter` y `ExpertCellBank`.
- Routing Soft y Top-1.
- Dispatch Top-1 CPU por `gather_rows`/`scatter_rows` diferenciables.
- Entrenamiento aislado de un experto.
- Política hot/cold para registrar preferencias CPU/CUDA, capacidad de expertos residentes, umbral de lote, promociones automáticas y estadísticas de dispatch.
- `HierarchicalLanguageModel` CPU con router principal lenguaje/matemáticas y router secundario español/inglés.
- `CudaExpertDispatcher` host-side con agrupación de tokens, presupuesto de bytes y fallback CPU.
- Pruebas nativas ejecutables con `make test`.
- Kernels CUDA separados y forward CUDA experimental.
- Formato inicial `.nixprt`.
- Nism Studio como núcleo de notebook con celdas Markdown, Python, C++ y terminal.

### En desarrollo

- Integración del `HierarchicalLanguageModel` con backward batched optimizado; la ruta actual de entrenamiento usa secuencias individuales para conservar autograd.
- Migración real de pesos y activaciones entre RAM y VRAM.
- Caché CUDA LRU real con eventos y streams.
- FP16/BF16 ejecutable de extremo a extremo.
- Backward CUDA y entrenamiento completo sobre GPU.
- Sustitución validada de paquetes `.nixprt` dentro de un `.nism`.
- API Python estable.
- Interfaz gráfica completa de Nism Studio.

## 3. Compilación

### CPU

En Ubuntu o Pop!_OS:

```bash
sudo apt update
sudo apt install build-essential git

git clone https://github.com/maxmax567/nism.git
cd nism
make clean
make
make test
```

`make test` compila y ejecuta Tensor/autograd, entrenamiento, congelación, modelo de lenguaje, datos, Trainer, RISC-V experimental, Expert Cells y Studio.

### CUDA

La primera GPU objetivo es CUDA. Para una RTX 3060 se utiliza normalmente `sm_86`:

```bash
make cuda CUDA_ARCH=sm_86
```

El target CUDA compila kernels separados. Antes de usarlo se debe confirmar que el driver y `nvcc` corresponden a una instalación CUDA compatible:

```bash
nvidia-smi
nvcc --version
```

La existencia de kernels compilables no implica todavía que el entrenamiento CUDA completo esté listo.

### RISC-V

El backend RISC-V es experimental y mantiene una ruta escalar portable:

```bash
sudo apt install g++-riscv64-linux-gnu
make riscv
```

## 4. Estructura del repositorio

```text
include/nism/          API C++ pública
src/                   Implementación CPU y runtime
kernels/cuda/          Kernels CUDA independientes
examples/              Ejemplos ejecutables
 tests/                Pruebas nativas
 tools/                Herramientas de datos e inspección
docs/                  Documentación técnica
apps/nism-studio/      Notebook y terminal de Nism Studio
assets/                Iconos del proyecto
```

Los módulos internos se denominan oficialmente **Expert Cells**. Un `ExpertCellBank` agrupa Expert Cells compatibles y un `ExpertRouter` decide qué ruta recibe cada token.

## 5. Modelo mental: backbone, router y Expert Cells

Un modelo Nism se divide en tres capas:

```text
Tokens
  │
  ▼
Embedding y backbone compartido
  │
  ▼
Router principal
  ├── rama lenguaje
  │     └── router español / inglés
  │            ├── Expert Cell español
  │            └── Expert Cell inglés
  └── rama matemáticas
        └── Expert Cell matemática
  │
  ▼
Language head compartida o compatible
  │
  ▼
Logits
```

El backbone compartido contiene las representaciones que conviene mantener calientes. Los expertos contienen capacidad especializada que puede colocarse en GPU o CPU según su frecuencia y tamaño.

Cada Expert Cell recibe una matriz `[tokens, hidden]` y debe devolver otra matriz con exactamente la misma forma. Este contrato permite sustituir una implementación por otra.

## 6. ExpertRouter y ExpertCellBank

### Router

`ExpertRouter` contiene una proyección lineal que produce un logit por experto y token:

```cpp
nism::ExpertRouter router(hidden_size, expert_count);
auto logits = router.forward(hidden_states);
auto probabilities = router.probabilities(hidden_states);
auto routes = router.route(hidden_states);
```

`routes` contiene el índice Top-1 de cada token. `probabilities` conserva las probabilidades softmax para la ruta Soft o para métricas.

### Banco

```cpp
std::vector<std::shared_ptr<nism::Module>> experts;
experts.push_back(std::make_shared<nism::Linear>(512, 512));
experts.push_back(std::make_shared<nism::Linear>(512, 512));

nism::ExpertCellBank bank(512, std::move(experts));
bank.set_routing_mode(nism::RoutingMode::Top1);
```

El banco expone:

```cpp
bank.last_routes();
bank.token_counts();
bank.load_balance_loss();
bank.placement_policy();
```

### Routing Soft

La ruta Soft ejecuta todos los expertos y mezcla sus salidas con las probabilidades del router. Es útil para prototipos y para entrenar inicialmente el router, pero consume más cómputo.

### Routing Top-1

La ruta Top-1 agrupa los tokens por experto:

```text
expert 0: tokens [0, 4, 8]
expert 1: tokens [1, 2, 7]
expert 2: tokens [3, 5, 6]
```

Después ejecuta cada experto solo sobre sus tokens, reconstruye la matriz original y suma las salidas. `gather_rows` acumula gradientes hacia las filas originales y `scatter_rows` devuelve los gradientes a las filas compactadas.

## 7. Política hot/cold

### Objetivo

No todos los expertos deben ocupar VRAM todo el tiempo. Un experto caliente se utiliza con frecuencia y merece permanecer residente. Un experto frío se usa poco y puede mantenerse en RAM o ejecutarse en CPU.

La política se aplica sobre el dispatch Top-1. La ruta Soft sigue siendo densa y, por definición, ejecuta todos los expertos.

### Conceptos

- **Hot**: experto seleccionado frecuentemente y candidato a permanecer en GPU.
- **Cold**: experto con poca actividad, candidato a CPU/RAM.
- **GPU capacity**: número de expertos que la política permite considerar residentes.
- **CPU batch threshold**: número mínimo de tokens asignados para que una ruta GPU sea rentable.
- **Manual**: el usuario fija la preferencia de cada experto.
- **Automatic**: Nism ordena expertos por tokens acumulados y selecciona los más utilizados.

### API

```cpp
bank.set_placement_mode(nism::PlacementMode::Automatic);
bank.set_gpu_expert_capacity(2);
bank.set_cpu_batch_threshold(32);
```

Configuración manual:

```cpp
bank.set_placement_mode(nism::PlacementMode::Manual);
bank.set_expert_device(0, nism::ExpertDevice::CUDA);
bank.set_expert_device(1, nism::ExpertDevice::CPU);
bank.set_expert_device(2, nism::ExpertDevice::CPU);
```

La política registra:

```cpp
const auto& usage = bank.placement_policy().usage();
for (std::size_t i = 0; i < usage.size(); ++i) {
    std::cout << "expert=" << i
              << " calls=" << usage[i].calls
              << " tokens=" << usage[i].tokens
              << " last_tokens=" << usage[i].last_tokens
              << " cpu=" << usage[i].cpu_dispatches
              << " cuda=" << usage[i].cuda_dispatches << '\n';
}
```

### Regla de decisión

La política automática hace lo siguiente:

1. Cuenta los tokens asignados a cada experto.
2. Acumula el uso histórico.
3. Ordena expertos por tokens acumulados.
4. Marca como residentes los más utilizados hasta `gpu_capacity`.
5. Si el grupo de tokens es menor que `cpu_batch_threshold`, evita recomendar CUDA.
6. En el backend actual, la ejecución efectiva continúa siendo CPU hasta que exista el dispatcher CUDA real.

Esta última regla es intencional: la API ya puede planificar, pero el runtime no debe declarar que ha movido pesos a VRAM cuando todavía no lo hace.

### Por qué existe el umbral

Transferir pesos o activaciones por uno o dos tokens puede costar más que ejecutar una Expert Cell pequeña en CPU. La decisión depende de:

```text
coste_CPU(experto, tokens)
vs.
coste_transferencia(pesos, activaciones)
 + coste_GPU(experto, tokens)
```

Por eso un experto grande con muchos tokens suele ir a GPU y uno pequeño con pocos tokens suele quedarse en CPU.

### Estado actual y siguiente fase

La versión actual implementa la política, el ranking y las métricas. Todavía falta conectar:

- allocator CUDA para pesos residentes;
- transferencia asíncrona con streams;
- caché LRU por bytes, no solo por cantidad de expertos;
- eventos CUDA para medir disponibilidad real;
- prefetch del experto predicho por el router;
- descarga segura de pesos y estados AdamW;
- ejecución CUDA efectiva de la Expert Cell.

## 8. Diseño hot/cold objetivo para la RTX 3060

Para el primer modelo de aproximadamente 100M:

```text
Backbone compartido       GPU permanente
Router principal          GPU permanente
Router español/inglés     GPU permanente
Expert Cell español       GPU caliente
Expert Cell inglés        GPU caliente o caché
Expert Cell matemáticas   CPU por defecto, GPU si recibe muchos tokens
```

La memoria del modelo completo puede ser mayor que la VRAM disponible porque no todos los expertos tienen que estar cargados simultáneamente.

Durante inferencia, el runtime debería agrupar por dispositivo:

```text
lote GPU: tokens de español e inglés
lote CPU: tokens matemáticos fríos
```

El resultado se reordena antes de continuar con la siguiente capa.

## 9. Congelación y entrenamiento modular

Un parámetro congelado deja de participar en el autograd y no aparece en `trainable_parameters()`:

```cpp
for (auto& parameter : expert.named_parameters()) {
    parameter.tensor.set_requires_grad(false);
}

nism::AdamW optimizer(expert.trainable_parameters(), learning_rate);
```

Casos recomendados:

### Entrenar una Expert Cell

- Backbone congelado.
- Router congelado o sustituido por rutas etiquetadas.
- Solo la Expert Cell seleccionada en `trainable_parameters()`.

### Entrenar el router

- Backbone congelado.
- Expert Cells congeladas.
- Router entrenable.
- Usar pérdida principal más pérdida de balance.

### Fine-tuning conjunto

- Descongelar la Expert Cell objetivo.
- Mantener otros expertos congelados.
- Usar una tasa de aprendizaje menor en el backbone.

### Pérdida de balance

`load_balance_loss()` mide la desviación cuadrática entre la carga observada y una distribución uniforme. En un Trainer jerárquico se sumará al objetivo:

```text
loss_total = loss_language_model
           + router_loss_weight * loss_balance
```

No se debe aumentar demasiado este peso: un router perfectamente uniforme puede ser peor que uno especializado.

## 10. Receta inicial de aproximadamente 100M

La variante inicial para la RTX 3060 usa un backbone compartido y tres Expert Cells lógicas:

| Componente | Configuración | Parámetros aproximados |
|---|---:|---:|
| Embedding | 30.000 × 512 | 15,36M |
| Atención compartida | 8 bloques, hidden 512 | 8,41M |
| Router | 512 → 2.048 → 3 | 2,11M |
| Lenguaje español | 2 SwiGLU, hidden interno 6.400 | 19,70M |
| Lenguaje inglés | 2 SwiGLU, hidden interno 6.400 | 19,70M |
| Matemáticas | 2 SwiGLU, hidden interno 4.096 | 12,60M |
| Language head | 512 → 30.000 | 15,36M |

La suma exacta depende de biases, normalizaciones, atención, shared weights y redondeos. El objetivo es una clase de aproximadamente 100M, no una cifra exacta de parámetros.

Arquitectura jerárquica:

```text
router principal
├── language
│   └── router secundario
│       ├── spanish
│       └── english
└── math
```

Contratos de cada Expert Cell:

```text
input hidden size:   512
output hidden size:  512
CPU:                 requerido
CUDA:                objetivo de primera GPU
training:            requerido para baseline
precision:           declarada por variante
```

## 11. Plan de entrenamiento recomendado

### Fase A: pruebas sintéticas

1. Crear tensores pequeños.
2. Verificar shapes.
3. Ejecutar backward.
4. Confirmar que Top-1 no ejecuta expertos sin tokens.
5. Confirmar congelación.
6. Confirmar checkpoints.

### Fase B: baseline denso

Entrenar un modelo sin routing con el mismo vocabulario, hidden size y número de bloques. Sirve para comparar pérdida, estabilidad y throughput.

### Fase C: expertos independientes

Entrenar por separado:

- español de España;
- inglés;
- matemáticas.

Guardar cada experto como checkpoint y, cuando el formato esté completo, como `.nixprt`.

### Fase D: router secundario

Congelar las Expert Cells de lenguaje, alimentar datos etiquetados como español o inglés y entrenar solo el router secundario.

### Fase E: router principal

Congelar las ramas y entrenar lenguaje frente a matemáticas. Registrar distribución de tokens y pérdida de balance.

### Fase F: conjunto

Descongelar router y expertos relevantes. Mantener el backbone congelado durante la primera etapa conjunta y descongelarlo gradualmente.

### Fase G: hot/cold profiling

Ejecutar un corpus representativo, recoger:

- frecuencia por experto;
- tokens por lote;
- latencia CPU;
- latencia CUDA;
- bytes de pesos;
- tiempo de transferencia;
- porcentaje de fallback CPU.

Usar esas medidas para fijar capacidad GPU y umbral de lote.

## 12. Dataset, tokenizer y batching

Para la validación inicial se usa una muestra local de 5.000 artículos de Wikipedia en español. La prueba existente demuestra el flujo:

```text
JSONL → BPE → BatchLoader → LanguageModel → Trainer → AdamW
```

Descarga reproducible:

```bash
python3 tools/download_hf_wikipedia_es.py
```

La configuración de depuración usa secuencias cortas y pocos pasos. No debe confundirse con un entrenamiento de calidad final.

Configuración inicial recomendada:

```text
vocabulario:              30.000
sequence_length debug:    256
sequence_length objetivo: 1.024
micro_batch_size:         1–2
gradient accumulation:    8 o más según VRAM
routing:                  Top-1
router_loss_weight:       0,01 como punto inicial
```

## 13. Formato `.nixprt`

`.nixprt` es el paquete intercambiable de una Expert Cell. Debe declarar al menos:

```text
cell_id
architecture
input_hidden_size
output_hidden_size
input_precision
output_precision
supports_cpu
supports_cuda
supports_training
weights
metadata
checksum
```

Un paquete compatible debe conservar la forma de entrada y salida. La arquitectura interna puede cambiar si el contrato se mantiene.

Ejemplo conceptual:

```json
{
  "cell_id": "language.spanish.v1",
  "architecture": "swiglu",
  "input_hidden_size": 512,
  "output_hidden_size": 512,
  "input_precision": "fp16",
  "output_precision": "fp16",
  "supports_cpu": true,
  "supports_cuda": true,
  "supports_training": true,
  "variants": ["fp16-base", "bf16-base"]
}
```

La implementación binaria v0.1 es un formato inicial y todavía requiere completar el round-trip de `Package::cell` y la validación exhaustiva del header. No debe tratarse como formato definitivo ni como firma criptográfica.

## 14. Formato `.nism`

`.nism` representa el modelo completo. Debe contener o referenciar:

```text
model manifest
backbone
routers
expert cell references
vocabulary/tokenizer
precision policy
placement policy
training metadata
checksums
```

El manifest debe registrar qué `.nixprt` se utilizó y el checksum correspondiente. Al sustituir una célula, Nism debe comprobar:

1. `cell_id` y versión.
2. hidden size de entrada y salida.
3. contrato de precisión.
4. capacidades CPU/CUDA.
5. arquitectura permitida por el router.
6. checksum y compatibilidad del formato.

## 15. CUDA y precisiones

La primera fase CUDA debe seguir este orden:

1. Forward FP32.
2. Comparación CPU/CUDA.
3. Kernels batched.
4. Dispatch Top-1 CUDA.
5. Backward CUDA.
6. FP16/BF16 ejecutable.
7. Entrenamiento con AdamW en GPU.
8. Migración hot/cold con streams.

FP16/BF16 no debe declararse soportado por el simple hecho de guardar un metadato de precisión. Debe existir almacenamiento, conversión, kernel y backward comprobados.

## 16. Google Colab

Nism puede publicarse como repositorio clonable para Colab:

```python
!git clone https://github.com/maxmax567/nism.git
%cd nism
!make
!make test
```

La disponibilidad de GPU en Colab depende del plan y de la demanda. Un notebook debe detectar el entorno:

```python
!nvidia-smi || true
!nvcc --version || true
```

La documentación de Colab no garantiza una GPU concreta para cada sesión. Por eso el notebook debe tener modo CPU de validación y modo CUDA opcional.

## 17. Nism Studio

Nism Studio está diseñado como notebook local con:

- celdas Markdown;
- celdas Python;
- celdas C++;
- terminal integrada;
- inspección de tensores;
- selección de dispositivo;
- métricas de expertos;
- perfiles hot/cold;
- exportación de checkpoints y `.nixprt`.

La integración Dear ImGui es progresiva. El núcleo de ejecución de celdas ya existe, pero el host gráfico completo y el backend de ventana aún deben terminarse.

## 18. Troubleshooting

### `nvcc is required`

El equipo no tiene el compilador CUDA en `PATH` o la instalación no está completa. La ruta CPU sigue siendo válida.

### Todos los tokens caen en un experto

Revisar:

- inicialización del router;
- pérdida de balance;
- tasa de aprendizaje;
- capacidad del experto;
- si el router está congelado accidentalmente.

### El experto matemático no aparece como caliente

Aumentar el número de tokens de profiling o reducir el umbral de promoción. Un experto con pocos tokens puede ser correctamente clasificado como cold.

### La ruta CUDA aparece en estadísticas pero se ejecuta CPU

Es esperado en la fase actual si el backend CUDA de Expert Cells todavía no está conectado. Las estadísticas expresan la decisión planificada; la ejecución real debe verificarse con el backend y sus eventos.

### La VRAM se agota

Reducir, en este orden:

1. número de expertos residentes;
2. micro-batch;
3. longitud de secuencia;
4. estados AdamW residentes;
5. precisión;
6. tamaño del backbone.

### El entrenamiento aislado cambia expertos congelados

Comprobar que el optimizador se construyó con `trainable_parameters()` y que `set_requires_grad(false)` se llamó antes de la primera operación forward.

## 19. Criterios de calidad

Una implementación se considera lista para la siguiente fase cuando:

- `make test` pasa de forma reproducible;
- Top-1 ejecuta solo expertos asignados;
- los gradientes de gather/scatter coinciden con una referencia densa;
- los parámetros congelados no cambian;
- el router produce una distribución medible;
- el planificador registra CPU, CUDA y fallback;
- la transferencia se mide, no se supone;
- el modelo completo restaura checkpoints;
- los `.nixprt` compatibles se pueden sustituir;
- CPU y CUDA coinciden dentro de una tolerancia documentada;
- la variante cuantizada se compara con el baseline FP16.

## 20. Roadmap

### Próximo bloque

- `HierarchicalLanguageModel`.
- Entradas y salidas batched del modelo jerárquico.
- Entrenamiento separado de español, inglés, matemáticas y routers.
- Tests de reemplazo de Expert Cells.

### Bloque CUDA

- Dispatcher CUDA real.
- Carga y descarga de pesos.
- Streams por dispositivo.
- Eventos de latencia.
- FP16/BF16 ejecutable.
- Backward.

### Bloque de producción

- Formato `.nism` estable.
- `.nixprt` con round-trip completo.
- Firma y verificación opcionales.
- API Python.
- Nism Studio completo.
- Benchmarks públicos CPU/CUDA/RAM/VRAM.

## 21. Regla de oro

Nism no intenta que todo esté en GPU. Intenta que cada parte esté en el dispositivo donde resulte más eficiente, con una política medible y reemplazable:

```text
lo frecuente y grande → GPU
lo pequeño o poco frecuente → CPU
lo que no cabe → RAM y caché
lo que se puede congelar → fuera del optimizador
lo que se puede reemplazar → .nixprt
el modelo completo → .nism
```
