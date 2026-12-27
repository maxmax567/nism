# Preparar el entrenamiento jerárquico

Esta página deja una secuencia reproducible para comenzar con Nism cuando el repositorio esté en el ordenador de entrenamiento.

## 1. Actualizar el repositorio

```bash
git pull origin master
make clean
make -j$(nproc)
make test
```

## 2. Comprobar CUDA

```bash
nvidia-smi
nvcc --version
```

Para una RTX 3060, la arquitectura CUDA habitual es `sm_86`:

```bash
make cuda CUDA_ARCH=sm_86
```

La compilación CUDA actual valida kernels y el forward CUDA experimental. El entrenamiento jerárquico completo todavía utiliza la ruta CPU/autograd hasta conectar backward CUDA y el executor de Expert Cells.

## 3. Preparar los datos

Si todavía no existe la muestra local:

```bash
python3 tools/download_hf_wikipedia_es.py
```

Debe aparecer:

```text
data/wikipedia_es_5000.jsonl
```

El dataset no se sube al repositorio porque `data/*.jsonl` está excluido por `.gitignore`.

## 4. Smoke test tiny

Antes de reservar memoria para el modelo grande:

```bash
./build/train-hierarchical \
  --tiny \
  --articles=32 \
  --steps=10 \
  --sequence=32 \
  --batch=2
```

Se espera una pérdida finita, pasos mayores que cero y una línea `main_routes` con tokens en las dos ramas principales.

## 5. Perfil de depuración más grande

```bash
./build/train-hierarchical \
  --tiny \
  --articles=256 \
  --steps=100 \
  --sequence=64 \
  --batch=2
```

Este perfil sirve para medir estabilidad del routing, pérdida, tiempo por paso y consumo de RAM antes de iniciar el modelo completo.

## 6. Perfil full-100M

El ejecutable tiene una configuración `--full` con:

```text
vocabulary:                 30.000
embedding/hidden:           512
shared transformer blocks:  8
language Expert Cells:      SwiGLU hidden 6.400
math Expert Cell:           SwiGLU hidden 4.096
```

Lanzamiento conservador inicial:

```bash
./build/train-hierarchical \
  --full \
  --articles=256 \
  --steps=1 \
  --sequence=64 \
  --batch=1
```

Este primer paso no es todavía el entrenamiento CUDA final; sirve para verificar que el modelo de la escala objetivo puede construirse y ejecutar un paso en la máquina. Si la memoria o el tiempo son excesivos, volver a `--tiny` y reducir longitud/batch.

Después se puede probar:

```bash
./build/train-hierarchical \
  --full \
  --articles=5000 \
  --steps=100 \
  --sequence=256 \
  --batch=1
```

## 7. Opciones disponibles

```text
--tiny                 configuración pequeña de validación
--full                 configuración de aproximadamente 100M
--steps=N              número máximo de pasos
--articles=N           artículos leídos del JSONL
--sequence=N           longitud de secuencia del BatchLoader
--batch=N              microbatch
--data=PATH            ruta alternativa al JSONL
```

Ejemplo con otro archivo:

```bash
./build/train-hierarchical --tiny --data=data/custom.jsonl --steps=20
```

## 8. Qué medir al llegar

Guardar estos datos de cada prueba:

```text
pérdida inicial y final
tiempo por paso
RAM utilizada
VRAM utilizada
main_routes
uso de language_bank
uso de math Expert Cell
```

Comandos útiles:

```bash
/usr/bin/time -v ./build/train-hierarchical --tiny --steps=20
watch -n 1 nvidia-smi
```

## 9. Interpretación del routing

`main_routes` muestra el número acumulado de tokens que han recibido las dos ramas del router principal:

```text
main_routes= 1200 980
```

Una rama que recibe cero tokens indica un problema de inicialización, datos o router. Una distribución muy desequilibrada debe analizarse junto a `load_balance_loss()` antes de cambiar agresivamente la arquitectura.

## 10. Limitación actual

El modelo jerárquico se entrena actualmente mediante Tensor CPU/autograd. El dispatcher CUDA ya puede crear un plan de grupos CPU/CUDA basado en rutas, bytes y umbrales, pero todavía falta conectar ese plan con:

- pesos CUDA de cada Expert Cell;
- streams y eventos;
- kernels de las celdas;
- backward CUDA;
- estados de AdamW en GPU/RAM;
- caché LRU física por bytes.

Por eso el primer objetivo al llegar es validar el pipeline y obtener métricas de referencia. No se debe asumir todavía que `--full` esté ejecutando el modelo en la RTX 3060 aunque CUDA esté instalado.
