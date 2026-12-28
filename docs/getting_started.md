# Getting Started with StackKernels

This guide walks you through installing StackKernels `v0.2.0`, checking your GPU capabilities, and running your first fused operator.

---

## Installation

StackKernels requires Python 3.9 or newer. `triton>=2.3` is an **optional peer dependency** (typically bundled with PyTorch on Linux CUDA, or installed via the `[triton]` extra) so CPU, macOS, Windows, and ROCm installs succeed cleanly.

### Linux and WSL2

```bash
# Core package (no mandatory Triton dependency)
pip install stackkernels

# PyTorch extra (plus optional Triton peer extra if not bundled with PyTorch)
pip install "stackkernels[torch]"
pip install "stackkernels[torch,triton]"

# JAX extra (pure JAX reference implementations; no Triton kernels in v0.2.0)
pip install "stackkernels[jax]"

# Development and documentation tools
pip install "stackkernels[torch,dev,docs]"
```

To install from source in editable mode:

```bash
git clone https://github.com/stackformer-labs/stackkernels.git
cd stackkernels
pip install -e ".[torch,dev]"
```

### Google Colab and Kaggle

Google Colab and Kaggle Linux runtimes already include CUDA drivers and PyTorch. Install directly from the repo root:

```bash
!pip install --no-deps -e .
```

Verify the installed version:

```python
import stackkernels
print(stackkernels.__version__)  # "0.2.0"
```

### Windows Native Notes

OpenAI Triton does not officially support native Windows compiler toolchains. On native Windows without a custom Triton setup, StackKernels automatically routes execution to pure PyTorch and JAX reference implementations. To run Triton GPU kernels on Windows, use **WSL2 (Ubuntu 22.04 or 24.04)** with CUDA driver passthrough.

### Compute Capability: Tesla T4 (`sm75`) and `bfloat16`

- **`float16` and `float32`**: Run natively on CUDA compute capabilities `sm70+` (including Tesla T4 `sm75`, Ampere `sm80`, Ada `sm89`, and Hopper `sm90`).
- **`bfloat16`**: Native Triton BF16 requires compute capability **`sm80` or newer**. On pre-Ampere GPUs such as Tesla T4 (`sm75`), `should_use_triton()` **automatically falls back to the PyTorch reference implementation** for `bfloat16` tensors.

---

## Verifying Your Setup with the CLI

Run `info` to inspect installed versions, device profile, and calibration status:

```bash
python -m stackkernels info
```

Example output on a Tesla T4 (`sm75`):

```text
=== StackKernels System & Hardware Info ===
StackKernels version: 0.2.0
PyTorch version:      2.5.1+cu121
Triton version:       3.1.0
Active backend:       auto
--- Device Profile ---
Device name:          Tesla T4
Compute capability:   sm_75
SM / Core count:      40
Total memory:         14.56 GB
Has cp.async:         False
Has native BF16:      False
Device fingerprint:   tesla-t4_sm75_40sm_14912mb
--- Calibrated Peaks ---
Status:               spec / uncalibrated
Peak bandwidth:       320.0 GB/s
FP16 compute:         65.0 TFLOPs
FP32 compute:         8.1 TFLOPs
```

You can also run a quick self-contained microbenchmark with `bench` (no separate `benchmarks/` folder required):

```bash
python -m stackkernels bench --op rms_norm --shape 2 1024 4096
```

---

## Your First Kernel Call

This snippet runs Root Mean Square Normalization (`rms_norm`) identically on GPU (Triton) or CPU (PyTorch reference fallback):

```python
import torch
from stackkernels.torch import rms_norm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

x = torch.randn(2, 512, 1024, device=device, dtype=dtype, requires_grad=True)
weight = torch.ones(1024, device=device, dtype=dtype)

y = rms_norm(x, weight=weight, eps=1e-6)
y.sum().backward()

print(f"Input shape:  {x.shape}")
print(f"Output shape: {y.shape}")
print(f"Grad norm:    {x.grad.float().norm().item():.4f}")
```

**Why use it?** Standard PyTorch RMSNorm launches separate elementwise, reduction, reciprocal-sqrt, and multiply kernels. StackKernels fuses those steps into a single row reduction kernel on CUDA (with a chunked loop automatically enabled when `D > BLOCK_SIZE`, including `D > 8192`).

---

## Controlling Execution Backends

StackKernels supports three backend modes:

1. `"auto"` (default): Uses Triton on CUDA GPUs (except `bfloat16` on `< sm80`, and `layer_norm`/`fused_add_norm` when `D > 8192`), and PyTorch reference on CPU.
2. `"triton"`: Forces Triton (still automatically falls back for `bfloat16` on `< sm80` and `layer_norm`/`fused_add_norm` when `D > 8192`).
3. `"reference"`: Forces pure PyTorch or JAX reference code everywhere.

```python
import stackkernels

stackkernels.set_backend("reference")
print(stackkernels.get_backend())  # "reference"

stackkernels.options(backend="auto")
```

Or via environment variable:

```bash
export STACKKERNELS_BACKEND=reference
python train.py
```

