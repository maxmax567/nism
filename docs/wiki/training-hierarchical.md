# Preparar Nism para el modelo de tres Expert Cells

## No iniciar entrenamiento todavía

La instrucción vigente es optimizar antes de entrenar. No ejecutar `train-hierarchical --full` ni ningún `fit` del modelo objetivo: ese perfil todavía crea la arquitectura jerárquica antigua y no la propuesta de tres Expert Cells.

La arquitectura objetivo está descrita en [llm-100m-3-experts.md](llm-100m-3-experts.md). El código añade una referencia CPU `Nism100M` con tres celdas, router MLP y pérdida auxiliar diferenciable. El conteo nominal es 99.274.035 parámetros con vocabulario 30.000.

## Preparar una muestra acotada de datos

El descargador consulta la API pública de filas de Hugging Face y escribe JSONL sin instalar `datasets`. Cada fuente tiene límite positivo; por defecto son 3.000 documentos por fuente.

```bash
python3 tools/download_training_corpus.py \
  --output data/nism_training.jsonl \
  --limit-per-source 3000
```

El archivo contiene `text`, `source`, `dataset`, `config` y `group`. Los grupos son `spanish`, `english` y `math`; el entrenador todavía no usa esos campos como objetivos supervisados del router. Si el archivo ya existe, el script exige `--append` o `--overwrite`.

Fuentes configuradas:

- [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), `20231101.es`; la tarjeta describe GFDL y CC BY-SA.
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT`; se conservan documentos con `int_score >= 4`; licencia ODC-BY según la tarjeta.
- [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math), `default`; la tarjeta indica ODC-BY y remite también a términos de Common Crawl.

## Validaciones que no entrenan el modelo

Para compilar y ejecutar únicamente el test pequeño del modelo objetivo:

```bash
make -j2 build/expert-cell-model-test
./build/expert-cell-model-test
```

El test hace forward y backward sobre datos sintéticos, verifica la forma del output, el conteo del modelo pequeño y el gradiente del router; no aplica pasos del optimizador ni actualiza parámetros. Para una comprobación de sintaxis del descargador:

```bash
python3 -m py_compile tools/download_training_corpus.py
python3 tools/download_training_corpus.py --list-sources
```

La suite completa incluye tests de entrenamiento sintético de otros modelos; no hace falta ejecutarla para esta validación mientras la orden de no entrenar siga vigente.

## Bloqueos antes de una primera corrida

1. Portar y validar en CUDA RoPE, que ya está implementado en la referencia CPU sin añadir parámetros.
2. Portar `Nism100M` a CUDA y obtener equivalencia CPU/CUDA. En este entorno no hay `nvcc` ni GPU.
3. Portar a CUDA el dispatch top-1 compacto con capacity 1,25 y fallback al siguiente experto disponible; la referencia CPU ya aplica esta regla y registra los fallbacks.
4. Conectar la pérdida auxiliar del router y los estados de AdamW/checkpoints al runner CUDA completo.
5. Verificar uso de VRAM, estabilidad numérica y throughput en una RTX 3060 de 12 GB antes de estimar duración.
6. Implementar y probar los contratos/intercambio de paquetes `.nixprt` para cada Expert Cell.
7. Decidir cómo aprovechar `group` para entrenamiento por especialidad, con validación separada por idioma y matemáticas.

Como referencia de escala, extrapolar 20 tokens por parámetro sugiere cerca de 2,0B tokens para un modelo de este tamaño; es una regla aproximada, no un criterio de calidad. No se debe convertir en una estimación de días hasta medir tokens/segundo en la GPU objetivo.
