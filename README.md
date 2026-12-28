<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo-light.png" alt="StackKernels logo" width="560">
  </picture>
</p>
<p align="center">
  <a href="https://pypi.org/project/stackkernels/"><img src="https://img.shields.io/pypi/v/stackkernels.svg" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/stackkernels/"><img src="https://img.shields.io/pypi/pyversions/stackkernels.svg" alt="Python versions" /></a>
  <a href="https://github.com/stackformer-labs/stackkernels/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" /></a>
  <a href="https://github.com/stackformer-labs/stackkernels/actions">
    <img src="https://img.shields.io/github/actions/workflow/status/stackformer-labs/stackkernels/test.yml?branch=main&label=CI" alt="CI status" />
  </a>
</p>

# StackKernels
 
**Fast, fused Triton kernels for transformer models — PyTorch Triton frontend with pure JAX reference backend (`v0.2.0`).**

---

## What is StackKernels?

StackKernels is a library of fused GPU kernels written in OpenAI Triton for transformer training and inference on PyTorch, paired with pure JAX reference implementations (`custom_vjp` / autodiff-compatible, no Triton kernels yet). While originally engineered as the kernel engine for the Stackformer architecture, StackKernels can be used as a standalone dependency in any deep learning project.

---

## Why StackKernels?

Standard deep learning frameworks evaluate multi-step neural network layers by launching separate GPU kernels for each elementary arithmetic operation. This pattern writes intermediate tensors to high-bandwidth memory (HBM) only to read them back immediately in the subsequent kernel, saturating memory bandwidth and driving up peak memory consumption.

StackKernels addresses these limitations:
- **Memory Fusion**: Fuses residual additions with normalizations, non-linearities with gating multiplications, and attention forward/backward passes inside GPU registers and SRAM.
- **Chunked Linear Cross-Entropy**: `fused_linear_cross_entropy` chunks over the token dimension with `torch.matmul` and runs Triton online-softmax cross-entropy per chunk, avoiding materializing the full `(M, V)` logits matrix in global memory (it is not a single fused SRAM GEMM kernel).
- **Device-Aware Execution**: Block dimensions, warp counts, and pipeline stages are derived directly from the physical characteristics of your GPU (SM count, register limits, shared memory) rather than fragile static constants.
- **CPU Reference Fallback**: Automatically routes execution to pure PyTorch or JAX reference code on CPU (and for `bfloat16` on pre-Ampere GPUs such as Tesla T4 `sm75`), allowing local debugging and CI test execution without requiring a CUDA GPU.

---

## Supported Operations Status

The table below reflects the real implementation status of operations in `v0.2.0`:

| Operation | PyTorch (Triton on CUDA) | JAX (`stackkernels.jax`) | Backward Pass | Notes |
|:---|:---:|:---:|:---:|:---|
| `rms_norm` | Yes | Ref only | Yes | Functional + `RMSNorm` module. Chunked loop when `D > BLOCK_SIZE` (e.g. `D > 8192`). `dW` uses `float32` `tl.atomic_add` (nondeterministic rounding). |
| `layer_norm` | Yes | Ref only | Yes | Functional + `LayerNorm` module. Single-pass row reduction. `dW`/`dB` use `float32` `tl.atomic_add` (nondeterministic rounding). |
| `fused_add_norm` | Yes | Ref only | Yes | Fused residual add + norm (RMSNorm or LayerNorm). `dW`/`dB` use `float32` `tl.atomic_add` (nondeterministic rounding). |
| `swiglu` | Yes | Ref only | Yes | Fused `silu(gate) * up`. Automatic chunking if `up` is None. |
| `geglu` | Yes | Ref only | Yes | Fused `gelu(gate) * up` (numerically stable tanh approximation). |
| `reglu` | Yes | Ref only | Yes | Fused `relu(gate) * up`. |
| `glu` | Yes | Ref only | Yes | General GLU dispatcher (`silu`, `gelu`, `relu`). Validates `gate.shape == up.shape`. |
| `gelu` | Yes | Ref only | Yes | Elementwise GELU (exact erf or numerically stable tanh approximation). |
| `silu` | Yes | Ref only | Yes | Elementwise SiLU (Swish). |
| `relu` | Yes | Ref only | Yes | Elementwise ReLU. |
| `leaky_relu` | Yes | Ref only | Yes | Elementwise LeakyReLU with configurable negative slope. |
| `sigmoid` | Yes | Ref only | Yes | Elementwise Sigmoid. |
| `apply_rope` | Yes | Ref only | Yes | Functional + `RoPE` module. Supports GQA/MQA, `start_pos >= 0` with bounds validation. |
| `cross_entropy` | Yes | Ref only | Yes | Online softmax CE, `ignore_index`, `label_smoothing`, scalar/per-token grads, sync-free autograd. |
| `fused_linear_cross_entropy` | Yes | Ref only | Yes | Chunked token-level `torch.matmul` + Triton online-softmax CE (not a single SRAM GEMM kernel). Accumulates `dweight`/`dbias` in `float32`. |
| `flash_attention` | Yes | Ref only | Yes | FlashAttention-2 fwd & bwd. MHA, GQA, MQA, causal bottom-right mask (all-masked rows guarded). |
| `flash_decode` | Yes | Ref only | No (inf. only) | Split-KV FlashDecode for single-token generation (`S_q = 1`). Supports non-power-of-2 splits; `float32` accumulation. |
| `dropout` | Yes | Ref only | Yes | Low-memory Philox PRNG dropout (PyTorch) / pure JAX (requires explicit `key` when training). Pass explicit `seed` for CUDA Graphs. |
| `fused_dropout_add` | Yes | Ref only | Yes | Fused dropout + residual addition. Pass explicit `seed` for CUDA Graphs (PyTorch) and explicit `key` when training (JAX). |

> **Note on JAX**: `stackkernels.jax` currently executes pure JAX reference implementations (`_reference/jax`) with `custom_vjp` gradients where defined; it does **not** invoke Triton kernels in `v0.2.0`.
>
> **Note on `torch.compile`**: Unused `torch.library.custom_op` stubs were removed in `v0.2.0`. Public PyTorch operators invoke `torch.autograd.Function.apply(...)` directly; graph-break-free `torch.library.custom_op` integration (with `register_autograd` and `opcheck` coverage) is planned for a future release.

### Unimplemented Roadmap Stubs

The following files exist only as minimal placeholder stubs and are **not implemented** in `v0.2.0`:
- Paged KV attention (`src/stackkernels/_core/attention/paged.py`)
- Packed varlen FlashAttention (`src/stackkernels/_core/attention/varlen.py`)
- In-place KV-cache update (`src/stackkernels/_core/cache/kv_update.py`)
- Fused Top-K / Top-P sampling (`src/stackkernels/_core/sampling/topk_topp.py`)

---

## Installation

StackKernels requires Python 3.9 or newer. `triton>=2.3` is an **optional peer dependency** (typically bundled with PyTorch on Linux CUDA, or installable via the `[triton]` extra) so CPU, macOS, Windows, and ROCm installs do not break.

```bash
# Core package (no mandatory Triton dependency)
pip install stackkernels

# PyTorch extra (plus optional Triton peer extra)
pip install "stackkernels[torch]"
pip install "stackkernels[torch,triton]"

# JAX extra (pure JAX reference implementations)
pip install "stackkernels[jax]"

# Editable source install for development
git clone https://github.com/stackformer-labs/stackkernels.git
cd stackkernels
pip install -e ".[torch,dev,docs]"
```

### Platform & Hardware Requirements

- **Linux**: Supported natively with CUDA 11.8+ or 12.0+.
- **Windows**: OpenAI Triton does not officially support native Windows compilers. When running on native Windows without a custom Triton toolchain, StackKernels automatically routes execution to CPU reference implementations. To run Triton GPU kernels on Windows, use **WSL2** with CUDA driver passthrough.
- **Google Colab & Kaggle**: Works out of the box on Linux GPU runtimes.
- **Data Types & Compute Capabilities**:
  - `float16` and `float32`: Supported on all compute capabilities sm70+ (Volta, Turing, Ampere, Ada, Hopper).
  - `bfloat16`: Requires compute capability **sm80 or newer** (Ampere A100/RTX 3090, Hopper H100). On sm75 (Tesla T4), BF16 operations fall back to reference implementations.

---

## Quick Start

### 1. Zero-Configuration Usage (Functional API)

```python
import torch
from stackkernels.torch import flash_attention, rms_norm, swiglu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fused RMSNorm
x = torch.randn(2, 512, 1024, device=device, requires_grad=True)
weight = torch.ones(1024, device=device)
y = rms_norm(x, weight)
y.sum().backward()

# Fused SwiGLU
gate = torch.randn(2, 512, 2048, device=device)
up = torch.randn(2, 512, 2048, device=device)
act = swiglu(gate, up)

# FlashAttention (MHA / GQA / MQA)
q = torch.randn(2, 8, 512, 64, device=device)
k = torch.randn(2, 2, 512, 64, device=device)  # 2 KV heads (GQA)
v = torch.randn(2, 2, 512, 64, device=device)
attn_out = flash_attention(q, k, v, is_causal=True)
```

### 2. Object-Oriented Drop-in Modules

```python
import torch
import torch.nn as nn
from stackkernels.torch import CrossEntropyLoss, RMSNorm, RoPE

# Replace nn.LayerNorm
norm = RMSNorm(dim=1024)

# Rotary Position Embedding module caching frequencies
rope = RoPE(dim=64, max_seq_len=4096)

# Online Cross-Entropy Loss
criterion = CrossEntropyLoss(ignore_index=-100)
```

### 3. Optimization Overrides and Autotuning

```python
from stackkernels._opt import pick, tune

# Inspect why a configuration was chosen
cfg, explanation = pick("rms_norm", shape=(2048, 1024), dtype="float16", explain=True)
print(explanation)

# Or trigger offline autotuning on active hardware
best_config = tune("rms_norm", shape=(2048, 1024), dtype="float16")
```

### 4. JAX Frontend

```python
import jax
import jax.numpy as jnp
from stackkernels.jax import rms_norm, swiglu

x = jnp.ones((2, 128, 512), dtype=jnp.float32)
w = jnp.ones((512,), dtype=jnp.float32)

# Full JIT and autodiff compatibility
grad_x = jax.grad(lambda x_in: jnp.sum(rms_norm(x_in, w)))(x)
```

---

## How It Works: Layered Architecture

StackKernels strictly enforces isolation between computational layers:

```text
┌────────────────────────────────────────────────────────┐
│                   User Applications                    │
└───────────────────────────┬────────────────────────────┘
                            │
       ┌────────────────────┴────────────────────┐
       ▼                                         ▼
┌───────────────────────┐               ┌───────────────────────┐
│ stackkernels.torch    │               │ stackkernels.jax      │
│ (Autograd functions,  │               │ (Pure JAX reference   │
│  nn.Modules, fallback │               │  implementations &    │
│  routing)             │               │  custom_vjp; no       │
└──────────┬────────────┘               │  Triton kernels yet)  │
           │                            └───────────────────────┘
           ▼
┌─────────────────────────┐
│ stackkernels._opt       │
│ (pick, tune, occupancy, │
│  classes, constraints)  │
└────────────┬────────────┘
             ▼
┌─────────────────────────┐
│ stackkernels._core      │
│ (Triton kernels,        │
│  PyTorch launchers,     │
│  KERNEL_REV integers)   │
└─────────────────────────┘
```

- **Layer 1: Core (`_core/`)**: Triton GPU kernels and their Python/PyTorch launcher functions (currently importing `torch` and helper utilities from `_opt`).
- **Layer 2: Optimization (`_opt/`)**: Pure Python heuristics, constraint verification, occupancy models, benchmarking harness, and persistent tuning cache.
- **Layer 3: Bindings (`torch/`, `jax/`)**: Framework adapters handling tensor layout, autograd graphs, and fallback routing. `stackkernels.jax` currently wraps pure JAX reference code (`_reference/jax/`) without Triton kernels.

---

## Tuning and Device Awareness

Configuration decisions in StackKernels follow a strict 4-stage resolution hierarchy:
1. **User Override**: Explicit parameters passed directly by the user.
2. **User Cache**: Winning configurations tuned offline on your specific device (`~/.cache/stackkernels/user_cache.json`).
3. **Shipped Defaults**: Validated configurations shipped with the package for known GPU models.
4. **Class Heuristics**: Pure Python rules deriving block sizes and warp counts from your GPU's active `DeviceProfile`.

To inspect your hardware profile and calibrated bandwidth peaks from your terminal:

```bash
python -m stackkernels info
```

For detailed instructions, see the [Tuning Guide](docs/optimization/tuning_guide.md).

---

## Performance

<!-- PERFORMANCE:START -->
**Environment:** `Tesla T4 (sm75, 14.56 GB)` · `dtype: float16` (native BF16 unavailable on `sm75`) · `PyTorch: 2.14.1+cu130` · `Triton: 3.8.0` · `Liger-Kernel: unknown` · `StackKernels: v0.1.0` (commit `a1cd1f5`, identical code to `v0.2.0`) · `warmup=20, iters=50, L2 flush=on`

Numbers show **median latency (ms) / peak activation VRAM delta (MB)** above baseline inputs & weights.

| Operator | Shape | Mode | StackKernels (ms / MB) | PyTorch Eager (ms / MB) | `torch.compile` / SDPA (ms / MB) | Liger-Kernel (ms / MB) | Speedup vs Eager | Peak VRAM Δ vs Eager |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `rms_norm` | `4096x1024` | Fwd+Bwd | acc_fail (`max_err=0.125`)¹ | 2.60 ms / 104 MB | acc_fail (`max_err=0.125`)¹ | 0.57 ms / 16 MB | — | — |
| `rms_norm` | `4096x2048` | Fwd+Bwd | acc_fail (`max_err=0.125`)¹ | 5.00 ms / 208 MB | acc_fail (`max_err=0.125`)¹ | 0.62 ms / 32 MB | — | — |
| `rms_norm` | `4096x4096` | Fwd+Bwd | acc_fail (`max_err=0.125`)¹ | 9.14 ms / 416 MB | acc_fail (`max_err=0.125`)¹ | 0.73 ms / 65 MB | — | — |
| `swiglu` | `4096x2048` | Fwd+Bwd | **0.54 ms / 48 MB** | 3.40 ms / 208 MB | 0.99 ms / 48 MB | 0.56 ms / 16 MB | **6.35×** | -160 MB |
| `swiglu` | `4096x4096` | Fwd+Bwd | **1.06 ms / 96 MB** | 6.65 ms / 416 MB | 1.04 ms / 96 MB | 1.10 ms / 32 MB | **6.29×** | -320 MB |
| `swiglu` | `4096x8192` | Fwd+Bwd | **2.12 ms / 192 MB** | 13.08 ms / 832 MB | 2.12 ms / 192 MB | 2.25 ms / 64 MB | **6.18×** | -640 MB |
| `rope` | `2x1024x(16/4)x64` | Fwd+Bwd | **0.58 ms / 10 MB** | 1.55 ms / 40 MB | 0.48 ms / 10 MB | 0.67 ms / 14 MB | **2.66×** | -30 MB |
| `rope` | `2x1024x(16/4)x128` | Fwd+Bwd | **0.53 ms / 20 MB** | 3.15 ms / 81 MB | 0.48 ms / 20 MB | 0.73 ms / 28 MB | **5.91×** | -61 MB |
| `fused_linear_ce` | `2048x2048 -> 32000` | Fwd+Bwd | 95.97 ms / **509 MB** | 39.74 ms / 750 MB | N/A (dynamic chunked loss) | 105.69 ms / 517 MB | **0.41×** (1.10× vs Liger) | **-241 MB** |
| `fused_linear_ce` | `2048x2048 -> 64000` | Fwd+Bwd | 192.53 ms / **1008 MB** | 78.31 ms / 1500 MB | N/A (dynamic chunked loss) | 382.46 ms / 1016 MB | **0.41×** (1.99× vs Liger) | **-492 MB** |
| `flash_attention` (MHA) | `2x(8/8)x512x64` | Fwd+Bwd | 13.84 ms / **4 MB** | 3.24 ms / 70 MB | SDPA: 0.57 ms / 7 MB | N/A | 0.23× | **-66 MB** |
| `flash_attention` (MHA) | `2x(8/8)x1024x64` | Fwd+Bwd | 50.62 ms / **8 MB** | 9.45 ms / 269 MB | SDPA: 0.87 ms / 14 MB | N/A | 0.19× | **-261 MB** |
| `flash_attention` (MHA) | `2x(8/8)x2048x64` | Fwd+Bwd | 195.09 ms / **16 MB** | 36.05 ms / 1052 MB | SDPA: 3.66 ms / 28 MB | N/A | 0.18× | **-1036 MB** |
| `flash_attention` (GQA) | `2x(8/2)x1024x64` | Fwd+Bwd | 51.72 ms / **5 MB** | 9.70 ms / 269 MB | SDPA: 0.86 ms / 15 MB | N/A | 0.19× | **-264 MB** |
| `mini_block` | `2x1024x1024` | Fwd+Bwd | 108.11 ms / 99 MB | 15.76 ms / 190 MB | 10.00 ms / 83 MB | 11.29 ms / 82 MB | 0.15× | -92 MB |

### Key Takeaways (Honest T4 `fp16` Summary)
- **Clear latency + VRAM wins:** `swiglu` is **6.18–6.35× faster** than Eager (and slightly faster than Liger-Kernel) with **-160 to -640 MB** peak VRAM delta. `rope` is **2.66–5.91× faster** than Eager (and faster than Liger-Kernel) with **-30 to -61 MB** peak VRAM delta.
- **Memory-bound loss tradeoff:** `fused_linear_ce` cuts peak activation VRAM by **-241 MB (`V=32k`) and -492 MB (`V=64k`)** vs Eager and runs **1.10×–1.99× faster than Liger-Kernel**, while running slower than unfused Eager (`0.41×`) because chunking trades extra kernel launches and recomputation for VRAM savings.
- **Known `v0.2.0` bottleneck:** `flash_attention` saves substantial VRAM (**-1036 MB** vs Eager at `S=2048`, lower peak delta than SDPA), but its Triton `sm75` latency is currently **much slower than PyTorch SDPA** (`195.09 ms` vs `3.66 ms` at `S=2048`), which dominates `mini_block` end-to-end runtime. On T4, prefer PyTorch SDPA for speed unless optimizing the Triton attention kernel in a future release.
- ¹ **Note on `rms_norm` accuracy gate:** Both StackKernels and `torch.compile` triggered the harness's strict `atol=2e-2` gate with `max_err=0.125` on `M=4096` `fp16` runs (1–2 ULPs in `fp16` when summing 4096 rows for `dW`; Liger-Kernel passed with `max_err=0.0625`). Re-timing with an `fp32` reference / appropriate `dW` reduction tolerance is planned for `v0.2.1`.
<!-- PERFORMANCE:END -->

---

## Stackformer Integration

You can replace transformer blocks in Stackformer with StackKernels in a few lines of code:

```python
import torch
import torch.nn as nn
from stackkernels.torch import RMSNorm, flash_attention, swiglu

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, hidden_dim: int):
        super().__init__()
        self.input_norm = RMSNorm(dim)
        self.post_attn_norm = RMSNorm(dim)
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fused Attention
        normed = self.input_norm(x)
        q, k, v = self.qkv_proj(normed).chunk(3, dim=-1)
        # Reshape to (B, H, S, D)
        b, s, d = x.shape
        q = q.view(b, s, 8, d // 8).transpose(1, 2)
        k = k.view(b, s, 8, d // 8).transpose(1, 2)
        v = v.view(b, s, 8, d // 8).transpose(1, 2)
        attn = flash_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, d)
        h = x + self.out_proj(attn)

        # Fused SwiGLU MLP
        normed_h = self.post_attn_norm(h)
        mlp = self.down_proj(swiglu(self.gate_proj(normed_h), self.up_proj(normed_h)))
        return h + mlp
```

For the complete runnable example, see `examples/stackformer_integration.py` and the [Integration Guide](docs/stackformer_integration.md).

---

## Repository Structure

```text
stackkernels/
├── .github/workflows/          # CI and documentation workflows
├── docs/                       # MkDocs documentation site source
│   ├── api/                    # Autogenerated API references
│   ├── optimization/           # Tuning guides and design documentation
│   └── user_guide/             # Per-operator guides and tutorials
├── examples/                   # Runnable PyTorch, JAX, and Stackformer examples
├── src/stackkernels/
│   ├── _core/                  # Triton kernels and PyTorch launchers (Layer 1)
│   ├── _opt/                   # Device-aware optimization and cache (Layer 2)
│   ├── _reference/             # Pure PyTorch and JAX reference fallbacks
│   ├── torch/                  # PyTorch autograd bindings and modules (Layer 3a)
│   └── jax/                    # Pure JAX reference bindings (Layer 3b)
├── tests/                      # Unit tests covering CPU, GPU, and optimization logic
├── mkdocs.yml                  # Material for MkDocs configuration
└── pyproject.toml              # Build specifications and optional dependencies
```

---

## Roadmap & Known Limitations

- **Hardware Validation**: GPU kernel fixes in `v0.2.0` include CUDA-gated regression tests in `tests/test_audit_regressions.py` and should be re-run on CUDA hardware (e.g., Tesla T4 / Ampere / Hopper) prior to release tagging.
- **Native BF16**: Requires compute capability sm80 or newer; sm75 (T4) falls back to reference code.
- **JAX Backend**: `stackkernels.jax` currently uses pure JAX reference implementations (no Triton kernels yet).
- **`torch.compile`**: Unused `torch.library.custom_op` stubs were removed in `v0.2.0`; full `register_autograd` + `opcheck` support is deferred to a future release.
- **Tuning (`tune`)**: GPU tuning currently supports `rms_norm`, `dropout`, and `fused_dropout_add`; other ops raise `NotImplementedError` until their launchers accept `config`.
- **Norm Backward Determinism**: `rms_norm`, `layer_norm`, and `fused_add_norm` backward kernels accumulate `dW`/`dB` in `float32` via `tl.atomic_add`, which avoids race corruption but can exhibit nondeterministic floating-point rounding across runs.
- **Unimplemented Stubs**: `paged.py`, `varlen.py`, `kv_update.py`, and `topk_topp.py` remain unimplemented placeholder stubs.

---

## Contributing and License

- Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and testing workflows.
- Changes across versions are tracked in [CHANGELOG.md](CHANGELOG.md).
- Distributed under the [MIT License](LICENSE).
