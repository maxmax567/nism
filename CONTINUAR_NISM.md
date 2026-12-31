# Continuar el desarrollo de Nism

Este archivo resume el estado operativo del proyecto para retomar el trabajo sin repetir bloques ya implementados. Antes de empezar, consulta el `HEAD` actual de `master`; no dependas de un hash antiguo ni de la lista de commits de este documento.

## Proyecto y entorno de validación

Nism es un framework local en C++20 para entrenamiento e inferencia en hardware de consumidor. La CPU portable es la referencia y CUDA es el primer backend GPU. Los módulos intercambiables se denominan **Expert Cells**. El repositorio es `https://github.com/maxmax567/nism`, rama principal `master`, licencia Apache-2.0.

El hardware CUDA de referencia es una NVIDIA RTX 3060 de 12 GB, CUDA Toolkit 12.0.140 y arquitectura `sm_86`. La sandbox de desarrollo no dispone de `nvcc` ni de GPU; las pruebas CUDA reales deben ejecutarse en el equipo de validación.

## Estado actual

El estado documentado en el repositorio ya incluye estas validaciones en RTX 3060:

- `CudaLanguageModel` tiene forward y `train_step()`; el smoke test de entrenamiento reduce la pérdida.
- El forward jerárquico anidado coincide con la referencia CPU para los modos Top1 y Soft.
- El backward jerárquico y el entrenamiento jerárquico tiny están validados; el smoke test tiny reduce la pérdida.
- La acumulación/microbatching jerárquica se probó en el camino CUDA.
- El soporte de checkpoints transaccionales y la acumulación de gradientes están implementados para su alcance actual.

Lo siguiente **no** debe darse por terminado: corridas largas estables, evaluación de calidad y balance de rutas, la escala de aproximadamente 100M de parámetros y el movimiento físico de Expert Cells entre RAM y VRAM. El dispatcher existente calcula un plan host-side; todavía quedan las transferencias reales, una caché LRU limitada por bytes y el prefetch/asynchrony.

## Validación

Pruebas CPU:

```bash
make -j$(nproc) test
```

Build y pruebas CUDA en el equipo RTX 3060:

```bash
make clean
make -j$(nproc)
make test
make cuda-test CUDA_ARCH=sm_86
```

`cuda-test` compila y ejecuta las pruebas de forward del modelo, primitivas backward y expertos/modelo jerárquico. Entre otras cosas, cubre comparación CPU/CUDA, rutas Top1/Soft, gradientes, un smoke test de entrenamiento jerárquico tiny y microbatching.

No afirmes que el modelo jerárquico de aproximadamente 100M parámetros entrena en GPU hasta tener una corrida real de ese tamaño validada. Un smoke test tiny solo valida esa etapa pequeña.

## Entrenamiento jerárquico CPU

`examples/train_hierarchical.cpp` acepta `--tiny`, `--full`, `--steps=N`, `--articles=N`, `--sequence=N`, `--batch=N`, `--data=PATH`, `--phase=joint|router|spanish|english|math`, `--routing=soft|top1` y `--checkpoint=PATH`.

`Soft` es el modo recomendado para entrenar routers; la selección discreta Top1 no proporciona por sí sola un gradiente útil al router. Ejemplo tiny:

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

## Próximos bloques recomendados

1. Ejecutar corridas CUDA más largas en la RTX 3060; registrar pérdida, duración, VRAM máxima y comportamiento de guardar/reanudar checkpoints.
2. Medir el escalado con varios tamaños de modelo, secuencia, batch y microbatch para establecer límites reproducibles.
3. Implementar el movimiento real de Expert Cells RAM/VRAM con presupuesto en bytes y política LRU; probar colocación y fallback.
4. Añadir streams/eventos y prefetch asíncrono después de validar las transferencias básicas.
5. Escalar gradualmente hacia 100M de parámetros y validar ese tamaño antes de anunciar soporte.

Mantén CUDA separado del core CPU; después de cambios en headers compartidos ejecuta `make test`, y después de tocar kernels ejecuta `make cuda-test CUDA_ARCH=sm_86` en el equipo GPU. Añade primero pruebas pequeñas y analíticas para nuevas operaciones.
