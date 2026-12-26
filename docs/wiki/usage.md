# Compilar y usar Nism

## Requisitos CPU

En Pop!_OS o Ubuntu instala las herramientas básicas:

```bash
sudo apt update
sudo apt install build-essential git
```

Clona el repositorio y ejecuta la batería CPU:

```bash
git clone https://github.com/maxmax567/nism.git
cd nism
make clean
make
make test
```

El comando `make test` comprueba Tensor/autograd, entrenamiento, BPE, batching, Trainer, Studio y el modelo de lenguaje causal.

## CUDA

Con el driver NVIDIA y `nvcc` instalados, compila los kernels para una RTX 30:

```bash
make cuda CUDA_ARCH=sm_86
```

Para otra GPU cambia `CUDA_ARCH`. La compilación actual genera objetos CUDA separados. La API `CudaLanguageModel` mantiene los pesos y las activaciones del forward en VRAM.

## RISC-V

Instala un cross-compiler en el host. En Debian o Ubuntu suele llamarse `riscv64-linux-gnu-g++`:

```bash
sudo apt install g++-riscv64-linux-gnu
make riscv
```

Si el compilador usa otro nombre:

```bash
make riscv RISCV_CXX=/ruta/a/riscv64-unknown-linux-gnu-g++
```

## Inspección del runtime

El ejecutable de información del núcleo se construye con `make`:

```bash
./build/nism-info
```

Los paquetes de Expert Cells se leen y escriben con la API C++:

```cpp
nism::nixprt::write("expert.nixprt", package);
auto loaded = nism::nixprt::read("expert.nixprt");
```

Cada paquete debe declarar su contrato, implementación y variantes de precisión. El checksum de `.nixprt` v0.1 detecta corrupción accidental, pero no sustituye una firma criptográfica.
