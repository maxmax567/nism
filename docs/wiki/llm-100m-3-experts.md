# LLM de 100M con tres Expert Cells de 20M

Esta configuración sirve como primer modelo heterogéneo para probar entrenamiento desde cero, routing e intercambio de expertos. El tamaño total es aproximado porque los metadatos, estados del optimizador y padding de cuantización no forman parte de la cuenta de parámetros.

## Presupuesto de parámetros

| Parte | Configuración | Parámetros aproximados |
|---|---|---:|
| Embedding | vocabulario de 30.000, dimensión 512 | 15,36M |
| Atención compartida | 8 bloques, Q/K/V/O de 512 | 8,41M |
| Router | MLP 512 → 2.048 → 3 | 2,11M |
| Expert Cell 0 | 2 subcapas SwiGLU, hidden 6.400 | 19,70M |
| Expert Cell 1 | 2 subcapas SwiGLU, hidden 6.400 | 19,70M |
| Expert Cell 2 | 2 subcapas SwiGLU, hidden 6.400 | 19,70M |
| Language head | salida 512 → 30.000, no compartida | 15,36M |
| **Total** | | **aprox. 100,3M** |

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

Añade una pérdida auxiliar de balance para evitar que todos los tokens caigan en una sola Expert Cell. El primer valor de prueba puede ser:

```text
router_loss_weight = 0,01
capacity_factor = 1,25
route = top_1
```

Si un experto supera su capacidad de batch, envía los tokens sobrantes al segundo experto durante el entrenamiento. Registra la fracción de tokens descartados y la distribución de carga por experto.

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

`ExpertRouter` y `ExpertCellBank` ya están disponibles en `include/nism/experts.hpp`. `ExpertCellBank` acepta módulos compatibles con forma `[tokens, hidden]`, conserva el grafo de autograd de los expertos y expone `last_routes()`, `token_counts()` y `load_balance_loss()`. El Trainer todavía necesita una integración específica para sumar la pérdida auxiliar del router al objetivo principal.
