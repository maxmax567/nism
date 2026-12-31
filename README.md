# Nism

Nism is a local C++20 framework for training and inference on heterogeneous consumer hardware. Its first GPU backend is CUDA, while the portable CPU implementation remains the reference backend.

The project is designed around interchangeable **Expert Cells** and hierarchical language models.

## Project status

The normal CUDA language model training path is implemented and is being validated on an NVIDIA RTX 3060 12 GB with CUDA Toolkit 12.0 (`sm_86`). The hierarchical CUDA training path is the next major milestone.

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
| CUDA `LanguageModel::train_step()` | Implemented | Full Transformer forward/backward and AdamW update |
| CUDA bias-gradient reduction | Implemented | Runs on GPU without a temporary host download |
| CUDA loss reduction | Validating | RTX 3060 smoke test checks that loss decreases |
| CUDA hierarchical forward | Implemented | Nested main/language routing (Top1 and Soft); RTX 3060 validation pending |
| CUDA hierarchical backward | Implemented | Top1 and Soft routing-aware backward; RTX 3060 validation pending |
| CUDA hierarchical `train_step()` | Implemented | Tiny-model path exists; decreasing-loss validation pending on RTX 3060 |
| CUDA RAM/VRAM expert dispatcher | Pending | Physical expert movement, LRU cache and prefetch |
| AMD GPU backend | Planned | Future GPU backend after CUDA stabilization |
| Intel GPU backend | Future | Planned after the AMD backend and common GPU abstractions |
| Apple GPU backend | Future | Planned for a later Metal-based implementation |
| ~100M-parameter hierarchical training | Pending | Must follow successful tiny-model validation |
| Python API | Planned | Nanobind is the intended future binding layer |

The project does **not** claim that the approximately 100M-parameter hierarchical model is training on the GPU yet. That claim will only be made after a real hierarchical CUDA training step has been validated on the RTX 3060.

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
| Nested hierarchical CUDA forward | 80% | Main/language nested bank implemented; RTX 3060 comparison pending |
| Nested hierarchical CUDA backward | 60% | Top1 and Soft routing-aware backward implemented; GPU validation pending |
| Tiny hierarchical CUDA training | 35% | `train_step()` path exists; decreasing-loss validation remains |
| RAM/VRAM expert movement | 20% | Host-side placement policy exists; physical transfers pending |
| Expert LRU cache, streams and prefetch | 0% | Planned optimization phase |
| CUDA checkpointing and accumulation | 60% | Transactional checkpoints, GPU gradient accumulation and hierarchical microbatching are implemented; RTX 3060 validation pending |
| AMD GPU backend | 0% | Planned after CUDA stabilization |
| Intel GPU backend | 0% | Future backend |
| Apple GPU backend | 0% | Future Metal-based backend |
| Nanobind Python API | 0% | Planned after the C++ API stabilizes |

### Progress toward training milestones

These milestones are intentionally separate because the normal CUDA language model and the hierarchical 100M model have very different remaining work.

| Milestone | Progress | Meaning |
|---|---:|---|
| First normal CUDA language model training step | 100% | Implemented and validated on the RTX 3060 |
| Small normal CUDA training run | 90% | Core works; longer-run stability and performance tuning remain |
| First flat Expert Cell CUDA forward | 100% | CPU/CUDA bank comparison is implemented and tested |
| First nested hierarchical CUDA forward | 20% | Router softmax and flat bank are ready; nested composition remains |
| First tiny hierarchical CUDA training run | 15% | Infrastructure exists, but hierarchical backward is still pending |
| First useful hierarchical CUDA model | 10% | Requires routing-aware backward, balancing and longer training |
| Approximately 100M-parameter hierarchical CUDA model | 5% | Requires all hierarchical, memory and scaling phases |

For the immediate objective — **the first hierarchical model that actually trains on CUDA** — the project is approximately **15% complete**. The normal non-hierarchical CUDA training path is already at **100% for its current functional scope**. The approximately 100M-parameter target is a separate, later milestone and is currently estimated at **5%** because the essential hierarchical backward and memory orchestration are still ahead.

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
- CUDA cross-entropy and logits gradients.

The current validation GPU is:

```text
GPU: NVIDIA RTX 3060 12 GB
CUDA Toolkit: 12.0.140
Architecture: sm_86
```

## Roadmap

The next development sequence is:

1. Finish RTX 3060 validation of the normal CUDA `train_step()`.
2. Implement CUDA forward for the hierarchical model with nested Top1/Soft routing.
3. Add routing-aware activation caches and backward for hierarchical experts.
4. Validate a tiny hierarchical CUDA model with Soft routing and a decreasing loss.
5. Add CUDA gather/scatter kernels for expert dispatch.
6. Add physical RAM/VRAM Expert Cell movement, byte-based LRU caching, streams, events and prefetch.
7. Add gradient clipping, microbatching, gradient accumulation and CUDA checkpointing.
8. Scale the validated implementation toward the approximately 100M-parameter model.
9. Add a thin Python API using nanobind once the C++ API is stable.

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
