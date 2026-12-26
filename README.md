# Nism

Nism es un framework local de entrenamiento e inferencia para modelos heterogéneos orientados a hardware de consumidor.

## Estado

Repositorio inicial. Esta primera iteración contiene un núcleo C++20 CPU portable y la base del formato de paquetes `.nixprt`.

## Decisiones actuales

- Núcleo: C++20.
- Primera plataforma: CPU genérica; CUDA se añadirá como backend separado.
- API futura: Python sobre ABI C/C++.
- Modelo completo: `.nism`.
- Expertos y Expert Cells intercambiables: `.nixprt`.
- RISC-V: reservado para Nism 2.0.

## Compilar

```bash
make
make test
```

## Estructura

```text
include/nism/  API C++ pública
src/           implementación del núcleo
kernels/       kernels por backend
python/        API Python futura
tools/         herramientas de conversión e inspección
tests/         pruebas nativas
```
