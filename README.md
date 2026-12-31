# Nism

Nism is a local C++20 framework for training and inference on heterogeneous consumer hardware. Its first GPU backend is CUDA, while the portable CPU implementation remains the reference backend.

The project is designed around interchangeable **Expert Cells** and hierarchical language models.

## Project status

The normal CUDA language model path and a tiny hierarchical training path are implemented and validated on an NVIDIA RTX 3060 12 GB with CUDA Toolkit 12.0 (`sm_86`). These smoke tests do not establish long-run stability or training at the approximately 100M-parameter target. The next milestones are longer runs, measured scaling, and real expert movement between RAM and VRAM.

| Area | Status | Notes |
|---|---|---|
| x86-64 CPU backend | Current target | Primary development and validation platform |
| ARM64 CPU backend | Planned | Future portable implementation |
| RISC-V CPU backend | Experimental | Scalar path exists; RVV detection is optional |
| C++20 CPU tensor and autograd | Complete | Portable reference implementation |
| Composite modules and `Sequential` | Complete | Includes parameter traversal and freezing |
| CPU `AdamW` | Complete | Used by the reference trainer |
| `.nckp` checkpoints | Complete | Module and optimizer state support |
| BPE tokenizer and batching | Complete | CPU data pipeline |
| CPU `LanguageModel` | Complete | Batched forward and training support |
| CPU `HierarchicalLanguageModel` | Complete | Main and secondary expert routing |
| Soft and Top1 routing | Complete | Soft routing is preferred for router training |
| Expert Cell training and phase freezing | Complete | Language, math, English and router phases |
| Host-side hot/cold expert policy | Complete | RAM/VRAM placement planning |
| CUDA tensor operations | Complete | Matmul, embedding, RMSNorm, SwiGLU and attention |
| CUDA backward primitives | Complete | Includes analytical tests |
| CUDA cross-entropy | Complete | Stable softmax/log-loss and logits gradient |
| CUDA router softmax | Complete | Row-wise softmax primitive and backward for expert routing |
| CUDA flat Expert Cell bank | Complete | Top1 and Soft routing, SwiGLU experts and GPU token recomposition |
| CUDA `AdamW` | Complete | Moments and parameter updates stay on device |
| CUDA `LanguageModel` forward | Validated | CPU/CUDA max error previously measured at `2.23517e-08` |
| CUDA `LanguageModel::train_step()` | Validated | End-to-end smoke test with decreasing loss on RTX 3060 |
| CUDA bias-gradient reduction | Validated | Runs on GPU without a temporary host download |
| CUDA loss reduction | Validated | Checked by the CUDA training smoke test |
| CUDA hierarchical forward | Validated | Nested main/language routing (Top1 and Soft) matches the CPU reference on RTX 3060 |
| CUDA hierarchical backward | Validated | Top1 and Soft routing-aware backward tested on RTX 3060 |
| CUDA hierarchical `train_step()` | Validated (tiny) | Tiny-model smoke test with decreasing loss on RTX 3060 |
| CUDA checkpointing and accumulation | Validated for current scope | Transactional checkpoints, GPU gradient accumulation, and hierarchical microbatching; long-run training remains |
| CUDA RAM/VRAM expert dispatcher | In progress | Host-side placement plan exists; physical expert movement, byte-bounded LRU, and prefetch remain |
| AMD GPU backend | Planned | Future GPU backend after CUDA stabilization |
| Intel GPU backend | Future | Planned after the AMD backend and common GPU abstractions |
| Apple GPU backend | Planned | Planned for a later Metal-based implementation |
| ~100M-parameter hierarchical training | Not validated | Tiny hierarchical training is validated; scaling and full-size training remain |
| Python API | Planned | Nanobind is the intended future binding layer |

The project does **not** claim that the approximately 100M-parameter hierarchical model is training on the GPU yet. The validated tiny-model smoke test is an earlier milestone; scaling, long-run stability, and full-size training remain.

## Completion dashboard

The percentages below are engineering progress estimates. A component is marked **100%** only when its implementation and its current validation scope are complete. “Implemented” components may still need larger-scale performance work.

### Component completion

| Component | Completion | Current state |
|---|---:|---|
| CPU tensor, autograd and modules | 100% | Reference implementation validated by the native test suite |
| CPU `LanguageModel` training | 100% | Training, batching, checkpoints and optimizer available |
| CPU hierarchical model | 100% | Main/secondary routing and phase training available |
| CPU gradient accumulation | 100% | Trainer averages configurable groups of batches before AdamW updates |
| x86-64 CPU target | 100% | Primary development and validation platform |
| ARM64 target | 0% | Planned future implementation |
| RISC-V target | 35% | Experimental scalar backend and optional RVV detection |
| CUDA tensor/runtime foundation | 100% | Device buffers, streams and core tensor operations |
| CUDA backward primitives | 100% | Analytical tests for matmul, RMSNorm, SwiGLU and attention |
| CUDA cross-entropy and logits gradient | 100% | Stable mean loss and device gradient |
| CUDA AdamW | 100% | Persistent moments and parameter updates on device |
| Normal CUDA `LanguageModel` forward | 100% | CPU/CUDA comparison validated on RTX 3060 |
| Normal CUDA `LanguageModel::train_step()` | 100% | Full Transformer backward and decreasing-loss smoke test |
| CUDA bias-gradient reduction | 100% | No temporary host-side reduction remains |
| CUDA router softmax | 100% | Row-wise routing probabilities tested analytically |
| Flat CUDA Expert Cell bank | 100% | Top1 routing, SwiGLU experts and GPU recomposition tested |
| Nested hierarchical CUDA forward | 100% | Main/language nested bank matches CPU reference on RTX 3060 |
| Nested hierarchical CUDA backward | 100% | Top1 and Soft routing-aware backward validated on RTX 3060 |
| Tiny hierarchical CUDA training | 100% | Hierarchical `train_step()` has a decreasing-loss RTX 3060 smoke test |
| RAM/VRAM expert movement | 20% | Host-side placement policy exists; physical transfers pending |
| Expert LRU cache, streams and prefetch | 0% | Planned optimization phase |
| CUDA checkpointing and accumulation | 75% | Transactional checkpoints, GPU gradient accumulation and hierarchical microbatching validated on RTX 3060; long-run training remains |
| AMD GPU backend | 0% | Planned after CUDA stabilization |
| Intel GPU backend | 0% | Future backend |
| Apple GPU backend | 0% | Future Metal-based backend |
| Nanobind Python API | 0% | Planned after the C++ API stabilizes |

### Progress toward training milestones

These milestones distinguish a validated training step from a useful long-running model and from the approximately 100M-parameter target.

| Milestone | Status | Meaning |
|---|---|---|
| First normal CUDA language model training step | Validated | End-to-end smoke test on RTX 3060 with decreasing loss |
| Small normal CUDA training run | In progress | Longer-run stability and performance tuning remain |
| First flat Expert Cell CUDA forward | Validated | CPU/CUDA bank comparison is implemented and tested |
| First nested hierarchical CUDA forward | Validated | Nested routing matches the CPU reference on RTX 3060 |
| First tiny hierarchical CUDA training run | Validated | Tiny `train_step()` smoke test on RTX 3060 has decreasing loss |
| First useful hierarchical CUDA model | In progress | Longer runs and routing/load-balance evaluation remain |
| Approximately 100M-parameter hierarchical CUDA model | Not validated | Full-size training and the required memory/scaling work remain |

The first hierarchical CUDA training step is no longer the pending milestone: the tiny-model path has been validated. The main gap is scaling that result into stable, useful training; the approximately 100M-parameter target has not yet been validated.

## Current CUDA validation

On the validation computer, run:

```bash
cd ~/Documentos/nism
git pull origin master
make clean
make -j$(nproc)
make test
make cuda-test CUDA_ARCH=sm_86
```

The CUDA tests cover:

- CPU/CUDA forward comparison for a normal language model;
- CUDA Transformer training steps with decreasing loss;
- batched matmul backward;
- CUDA bias-gradient reduction;
- repeated-token embedding backward;
- RMSNorm backward;
- SwiGLU backward;
- causal attention backward;
- CUDA AdamW updates;
- CUDA cross-entropy and logits gradients;
- nested hierarchical forward and routing-aware backward;
- tiny hierarchical training with decreasing loss and microbatching.

The current validation GPU is:

```text
GPU: NVIDIA RTX 3060 12 GB
CUDA Toolkit: 12.0.140
Architecture: sm_86
```

## Roadmap

The next development sequence is:

1. Run longer CUDA training on the RTX 3060 and record loss, runtime, peak VRAM, and checkpoint-resume behavior.
2. Benchmark model, sequence, batch, and microbatch sizes to establish a measured scaling envelope.
3. Implement actual RAM/VRAM Expert Cell transfers with a byte-bounded LRU policy; verify placement and fallback behavior.
4. Add asynchronous transfer, streams/events, and prefetch after the movement path is correct.
5. Scale incrementally toward the approximately 100M-parameter model and validate full-size training before making that claim.
6. Add a thin Python API using nanobind once the C++ API is stable.

## Design decisions

- Core language: C++20.
- Primary CPU target: x86-64.
- Future CPU targets: ARM64 and RISC-V; RISC-V currently remains experimental.
- Reference backend: portable CPU.
- First GPU backend: CUDA/NVIDIA, compiled separately from the CPU core.
- Future GPU backends: AMD first, followed by Intel GPU and Apple GPU support.
- Target GPU architecture: `sm_86` for the RTX 3060 validation system.
- Complete model format: `.nism`.
- Interchangeable experts and Expert Cells: `.nixprt`.
- Future Python bindings: nanobind over the stable C++ API.
- Experimental RISC-V backend: portable scalar path with optional RVV detection.

## Build

CPU build and tests:

```bash
make
make test
```

Experimental RISC-V backend:

```bash
make riscv
```

CUDA build:

```bash
make cuda CUDA_ARCH=sm_86
```

The complete technical wiki is available in [`docs/wiki`](docs/wiki/README.md). It covers the architecture, modular training, `.nism`/`.nixprt` formats, CUDA, Colab, Nism Studio, the approximately 100M-parameter hierarchical recipe, and hot/cold Expert Cell placement across GPU, RAM and CPU.

## Repository structure

```text
include/nism/  public C++ API
src/           core implementation
kernels/       backend-specific kernels
python/        future Python API
tools/         conversion and inspection tools
tests/         native tests
apps/          applications, including Nism Studio
```

## Nism Studio

Nism Studio is the planned notebook-style desktop application for Nism. The initial core supports Markdown, Python, C++ and terminal cells. The graphical frontend is being developed with Dear ImGui.

The optional Dear ImGui layer is in `apps/nism-studio`. The core builds without the graphical dependency. Initialize the dependency and compile its objects with:

```bash
git submodule update --init --recursive
make imgui
```

The windowing and rendering host — SDL2 or GLFW with OpenGL/Vulkan — will be connected in a later phase.

## License

Nism is distributed under the [Apache License 2.0](LICENSE). This permits using, modifying, distributing and commercially using Nism, including integrating it into proprietary products or components, subject to the license's redistribution and attribution conditions. Third-party dependencies retain their own licenses.
