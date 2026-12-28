# Backends and Fallback System

This page explains how StackKernels `v0.2.0` selects execution backends, handles hardware capability fallbacks (including Tesla T4 `bfloat16`), and runs reference implementations for debugging and CPU testing.

---

## Backend Selection Overview

StackKernels supports three backend modes configured via `stackkernels.options`:

| Backend Name | Behavior | Target Use Case |
|:---|:---|:---|
| `"auto"` (default) | Executes Triton kernels on CUDA devices (automatically falling back for `bfloat16` on `< sm80`, and for `layer_norm`/`fused_add_norm` when `N > 8192`); routes CPU tensors to pure reference code. | Training and inference across GPU and CPU environments. |
| `"triton"` | Requests Triton execution (still automatically falls back to PyTorch reference for `bfloat16` on pre-Ampere GPUs `< sm80`, and `layer_norm`/`fused_add_norm` when `N > 8192`). | Kernel validation and GPU benchmarking. |
| `"reference"` | Bypasses Triton kernels entirely, executing pure PyTorch or JAX reference code. | CPU unit tests, gradient checks, and numerical debugging. |

---

## Configuring the Backend

```python
import stackkernels

# Switch to reference mode
stackkernels.options(backend="reference")
print(stackkernels.get_backend())  # "reference"

# Switch back to automatic routing
stackkernels.set_backend("auto")
```

Or via environment variable before launching Python:

```bash
export STACKKERNELS_BACKEND=reference
pytest tests/ops/test_rms_norm.py
```

---

## How Dispatch Works Under the Hood

### PyTorch Dispatch Pipeline

In `stackkernels.torch`, each operator delegates to a `torch.autograd.Function` that checks `should_use_triton(tensor)`:

1. If `get_backend() == "reference"`, return `False`.
2. If `tensor.is_cuda and tensor.dtype == torch.bfloat16` and `torch.cuda.get_device_capability(tensor.device) < (8, 0)` (e.g., Tesla T4 `sm75`), return `False` (automatic reference fallback).
3. If `get_backend() == "triton"`, return `True`.
4. If `get_backend() == "auto"`, return `True` if `tensor.is_cuda`, else `False`.

Additionally, `LayerNormFunction` and `FusedAddNormFunction` check `x.shape[-1] <= 8192` and route wider hidden dimensions cleanly to the PyTorch reference implementation (`rms_norm` handles `N > 8192` directly in Triton via a chunked loop).

When Triton is selected, inputs are made contiguous (`ensure_contiguous()`), flattened to 2D where required, and passed to the `_core` launcher. When reference fallback is selected, standard PyTorch ops run with `float32` accumulation where appropriate.

### JAX Execution Path

In `v0.2.0`, `stackkernels.jax` executes **pure JAX reference implementations** from `src/stackkernels/_reference/jax/` (wrapped with `jax.custom_vjp` where defined). It does **not** invoke Triton kernels.

---

## Environment Variables Reference

- `STACKKERNELS_BACKEND`: Default backend mode (`auto`, `triton`, or `reference`).
- `STACKKERNELS_CACHE_DIR`: Directory path for tuning and calibration JSON cache files (default: `~/.cache/stackkernels/`).
- `STACKKERNELS_GPU_ARCH`: Overrides architecture string returned by `get_gpu_arch()` (setting `"cpu"` forces a CPU `DeviceProfile`).

