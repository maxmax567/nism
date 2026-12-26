# Backend RISC-V experimental

Nism incorpora una primera ruta RISC-V separada del backend CPU genérico. El objetivo de esta fase es mantener una implementación portable y establecer el contrato que después podrá usar RVV.

## Qué incluye

`nism::riscv_backend` expone:

- `capabilities()`, que indica si el binario fue compilado para RISC-V y si el compilador habilitó `__riscv_vector`.
- `ternary_matvec()`, que ejecuta un matvec con pesos ternarios empaquetados a 2 bits.

La implementación actual usa un bucle escalar válido para RISC-V y otros hosts. Esto permite probar la API sin depender de intrinsics concretas. Cuando se seleccione una placa RV64GC/RVV se añadirá una ruta vectorial bajo `__riscv_vector`.

## Compilación cruzada

En un host Debian o Ubuntu:

```bash
sudo apt update
sudo apt install g++-riscv64-linux-gnu
cd nism
make riscv
```

El target genera:

```text
build/riscv_core.o
build/riscv_backend.o
```

Para un toolchain con otro nombre:

```bash
make riscv RISCV_CXX=riscv64-unknown-linux-gnu-g++
```

## Compilación nativa

En una máquina RISC-V con GCC instalado:

```bash
make clean
make CXX=g++
make test
```

`runtime_info()` devolverá `riscv-experimental` cuando el compilador defina `__riscv`.

## Limitaciones actuales

Esta fase no ofrece todavía intrinsics RVV, kernels de atención vectoriales ni un planificador NUMA. El matvec ternario es una referencia funcional. La optimización RVV debe medirse con la longitud de vector y el ancho de memoria de la placa concreta.
