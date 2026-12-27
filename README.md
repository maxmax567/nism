# Nism

Nism es un framework local de entrenamiento e inferencia para modelos heterogéneos orientados a hardware de consumidor.

## Estado

Repositorio inicial. Esta primera iteración contiene un núcleo C++20 CPU portable y la base del formato de paquetes `.nixprt`.

## Decisiones actuales

- Núcleo: C++20.
- Primera plataforma: CPU genérica y CUDA como backend separado.
- API futura: Python sobre ABI C/C++.
- Modelo completo: `.nism`.
- Expertos y Expert Cells intercambiables: `.nixprt`.
- RISC-V: backend experimental con ruta escalar portable y detección opcional de RVV.

## Licencia

Nism se distribuye bajo la [Apache License 2.0](LICENSE). Esta licencia permite usar, modificar, distribuir y utilizar comercialmente Nism, incluyendo integrarlo en productos o componentes propietarios, siempre respetando sus condiciones de redistribución y atribución. Las dependencias de terceros conservan sus propias licencias.

## Compilar

```bash
make
make test
```

Backend RISC-V experimental:

```bash
make riscv
```

La wiki técnica completa está en [`docs/wiki`](docs/wiki/README.md). Incluye arquitectura, entrenamiento modular, formatos `.nism`/`.nixprt`, CUDA, Colab, Nism Studio, la receta jerárquica de aproximadamente 100M y la política hot/cold para distribuir Expert Cells entre GPU, RAM y CPU.

## Estructura

```text
include/nism/  API C++ pública
src/           implementación del núcleo
kernels/       kernels por backend
python/        API Python futura
tools/         herramientas de conversión e inspección
tests/         pruebas nativas
```

## Nism Studio

Nism Studio será la aplicación de escritorio tipo notebook para trabajar con Nism. El núcleo inicial ya soporta celdas Markdown, Python, C++ y terminal; la interfaz gráfica se conectará mediante Dear ImGui en la siguiente fase.

![Nism application icon](assets/nism-app-icon.png)

Iconos vectoriales:

- [Icono de aplicación SVG](assets/nism-app-icon.svg)
- [Avatar de usuario SVG](assets/nism-user-avatar.svg)

## Nism Studio y CUDA

La capa opcional de Dear ImGui está en `apps/nism-studio`. El núcleo compila sin la dependencia gráfica y activa el frontend cuando se define `NISM_ENABLE_IMGUI`.

Inicializa la dependencia y compila sus objetos con:

```bash
git submodule update --init --recursive
make imgui
```

El host de ventana y renderizado —SDL2 o GLFW más OpenGL/Vulkan— se conectará en la siguiente fase.

El primer kernel CUDA es `ternary_matvec`. Para compilarlo en una máquina con CUDA:

```bash
make cuda CUDA_ARCH=sm_86
```
