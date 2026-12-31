# Diseño objetivo: LLM de 100M con tres Expert Cells de 20M

Esta es la arquitectura objetivo acordada para el primer modelo heterogéneo de Nism: routing top-1 entre tres Expert Cells con atención, embedding y language head compartidos. El objetivo es aproximadamente 100M de parámetros; los metadatos, estados del optimizador y padding de cuantización no forman parte de la cuenta.

> **Estado:** el perfil `--full` de `train-hierarchical` sigue usando la topología jerárquica antigua y ahora se rechaza para evitar entrenar el modelo equivocado. La referencia CPU `Nism100M` incorpora RoPE (sin parámetros extra), el router MLP, capacity top-1 de 1,25 y fallback al siguiente experto disponible. Antes de entrenar faltan los ports y validación CUDA, dispatch optimizado, runner CUDA completo y pruebas de memoria/throughput en la RTX 3060.

## Presupuesto de parámetros

| Parte | Configuración | Parámetros aproximados |
|---|---|---:|
| Embedding | vocabulario de 30.000, dimensión 512 | 15,36M |
| Atención compartida | 8 bloques, Q/K/V/O de 512 | 8,41M |
| Router | MLP 512 → 2.048 → 3, ReLU y bias | 1,06M |
| Expert Cell 0 | 2 subcapas SwiGLU, hidden 6.400 | 19,70M |
| Expert Cell 1 | 2 subcapas SwiGLU, hidden 6.400 | 19,70M |
| Expert Cell 2 | 2 subcapas SwiGLU, hidden 6.400 | 19,70M |
| Language head | salida 512 → 30.000, con bias y compartida por las celdas | 15,39M |
| **Total** | | **aprox. 99,27M** |

El conteo exacto con las capas `Linear` actuales es 99.274.035 parámetros: embedding 15.360.000; ocho atenciones Q/K/V/O 8.404.992; router 1.056.771; tres celdas 19.687.424 cada una; y language head 15.390.000. La cifra anterior de 2,11M para el router duplicaba por error el conteo de `512 → 2.048 → 3`.

Cada Expert Cell contiene dos subcapas SwiGLU. La atención, el embedding y la cabeza de vocabulario son compartidos por los tres expertos. El router elige un experto por token.

## Precisión inicial

Para la primera ejecución usa FP32 en CPU y FP16 o BF16 en CUDA si el kernel y la GPU lo permiten. Guarda una variante FP16 o BF16 de cada experto en su propio `.nixprt` cuando el entrenamiento haya producido un checkpoint estable.

Una combinación inicial razonable es:

```text
embedding: BF16/FP16
atención compartida: BF16/FP16
router: FP32
Expert Cell 0: FP16
Expert Cell 1: FP16
Expert Cell 2: ternario experimental después del baseline
language head: FP16
```

No conviertas un experto a ternario antes de tener un baseline denso. Primero mide pérdida, estabilidad y calidad con FP16.

## Routing recomendado

Usa top-1 routing durante el primer prototipo. El router produce tres logits por token. Aplica softmax y envía cada token al experto con mayor probabilidad.

Añade una pérdida auxiliar diferenciable de balance para evitar que todos los tokens caigan en una sola Expert Cell. El forward CPU ya conserva las probabilidades del router y permite propagar este gradiente. El primer valor de prueba puede ser:

```text
router_loss_weight = 0,01
capacity_factor = 1,25
route = top_1
```

La implementación CPU calcula `capacity = ceil(capacity_factor × tokens / expertos)`. Si un experto está lleno, cada token busca el experto disponible con mayor probabilidad y registra el fallback; el dispatch CUDA equivalente aún está pendiente.

## Datos y tokenizer

Empieza con un corpus pequeño para validar el sistema, no para medir la calidad final. Entrena un BPE byte-level de 30.000 tokens y guarda el vocabulario junto al manifiesto del modelo.

La secuencia inicial puede ser de 1.024 tokens. Usa batches pequeños y acumulación de gradiente si la VRAM no alcanza. La configuración de depuración debe poder ejecutarse con:

```text
sequence_length = 256
micro_batch_size = 2
gradient_accumulation_steps = 8
```

Después aumenta a 1.024 tokens cuando el forward, el routing y el checkpoint funcionen.

## Organización del modelo

```text
Nism100M
├── shared.embedding
├── shared.blocks[0..7].attention
├── router
├── experts[0].blocks[0..1].swiglu
├── experts[1].blocks[0..1].swiglu
├── experts[2].blocks[0..1].swiglu
└── shared.language_head
```

Cada experto debe tener un contrato estable. El contrato debe declarar:

```text
cell_id
hidden_size = 512
input_precision
output_precision
supports_training
supports_cpu
supports_cuda
```

Los tres expertos deben aceptar y devolver el mismo tamaño oculto. Así se puede sustituir un `.nixprt` sin cambiar la atención ni el router.

## Paquetes `.nixprt`

Genera tres paquetes independientes:

```text
expert-cell-0.nixprt
expert-cell-1.nixprt
expert-cell-2.nixprt
```

Usa nombres de variantes como:

```text
fp16-base
bf16-base
ternary-calibration
```

El modelo completo debe guardar referencias a los tres `cell_id` y a los checksums de sus paquetes. Si se reemplaza un experto, valida primero `hidden_size`, contrato y precisión de entrada/salida.

## Plan de entrenamiento

### Fase 1: baseline denso

Entrena una versión sin routing con la misma dimensión, vocabulario y longitud. Comprueba que el Trainer reduce la masked cross-entropy y que los checkpoints restauran el estado.

### Fase 2: expertos independientes

Inicializa tres Expert Cells y entrena cada una con una partición temática o con una copia distinta del corpus. Conserva tres checkpoints y mide cada experto en el mismo conjunto de validación.

### Fase 3: router

Activa top-1 routing y la pérdida de balance. Al principio deja congelados los expertos durante varios cientos de pasos. Después descongela router y expertos juntos.

### Fase 4: sustitución

Reemplaza un experto por otro `.nixprt`. Ejecuta una validación corta y comprueba que el modelo rechaza paquetes con tamaño oculto, contrato o precisión incompatibles.

### Fase 5: cuantización

Cuantiza un único experto. Compara pérdida, throughput y memoria con su variante FP16 antes de cuantizar los otros dos.

## Criterios de aceptación

El prototipo se considera listo cuando:

- la pérdida de validación baja respecto al baseline aleatorio;
- los tres expertos reciben tokens durante el entrenamiento;
- la desviación de carga del router queda registrada;
- se puede guardar y restaurar el modelo y los tres expertos;
- se puede sustituir un `.nixprt` compatible;
- el forward CPU y CUDA producen logits con una diferencia numérica acotada;
- la variante cuantizada conserva una calidad aceptable frente a FP16.

`Nism100M`, `ExpertCell` y el banco Top-1 viven en `include/nism/expert_cell_model.hpp` y `include/nism/experts.hpp`. La pérdida auxiliar de balance conserva gradiente hacia el MLP router y el Trainer puede sumarla al objetivo de entrenamiento. El test de arquitectura verifica el conteo nominal de 99.274.035 sin crear el modelo completo; todavía no se ejecuta ningún entrenamiento.
