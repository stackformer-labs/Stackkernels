# Troubleshooting

This guide details common installation and runtime issues encountered with StackKernels and how to resolve them.

---

## 1. Triton Installation Issues on Windows

### Problem
Attempting to install or run Triton directly on native Windows generates compiler errors or warnings:
```text
UserWarning: Failed to find CUDA. Install CUDA Toolkit or set CUDA_HOME / CUDA_PATH
```

### Cause
OpenAI Triton is designed for Linux environments and does not provide native Windows compiler toolchains in official releases.

### Solution
- **For GPU execution on Windows**: Install **WSL2** with Ubuntu 22.04 or 24.04 and install NVIDIA drivers with CUDA support.
- **For CPU execution / testing**: Run with `stackkernels.options(backend="reference")`. StackKernels will automatically execute reference implementations without invoking Triton.

---

## 2. BF16 on Tesla T4 / Pre-Ampere GPUs (`< sm80`)

### Behavior in `v0.2.0`
NVIDIA Turing GPUs (`sm75`, including Tesla T4) lack native hardware BF16 Tensor Core instructions. In `v0.2.0`, `should_use_triton()` **automatically returns `False`** for CUDA `torch.bfloat16` tensors on compute capability `< (8, 0)` and routes them to the PyTorch reference implementation.

### Recommendation
For native Triton speed on Tesla T4, cast inputs and model parameters to `torch.float16`:
```python
x = x.to(torch.float16)
```

---

## 3. Large Hidden Dimensions (`N > 8192`)

- **`rms_norm`**: Supports `N > 8192` natively in Triton via a chunked loop (`SINGLE_PASS=False`).
- **`layer_norm` and `fused_add_norm`**: Triton kernels are single-pass (`N <= 8192`); the PyTorch wrappers automatically route `N > 8192` to the PyTorch reference implementation (calling `_core` directly with `N > 8192` raises `ValueError`).

---

## 4. `tune()` Raises `NotImplementedError`

In `v0.2.0`, GPU `tune()` supports `rms_norm`, `dropout`, and `fused_dropout_add`. Other operators raise `NotImplementedError` listing the tunable ops instead of silently benchmarking `rms_norm`.

---

## 5. PyTorch and Triton Version Mismatches

`triton>=2.3` is an optional peer dependency (`pip install "stackkernels[triton]"`) because PyTorch normally bundles its matching Triton version on Linux CUDA. If ABI mismatches occur after upgrading PyTorch:
```bash
pip install --force-reinstall "torch>=2.3,<3.0"
```
Check active versions with:
```bash
python -m stackkernels info
```

---

## 6. Dropout Warnings and CUDA Graphs

- Passing `Dropout(inplace=True)` emits a `UserWarning` because StackKernels executes out-of-place.
- When using `dropout` or `fused_dropout_add` under CUDA Graphs, pass an explicit `seed` per step; omitting `seed` samples one on the host via `.item()`, which freezes during graph capture.
- In `stackkernels.jax`, pass an explicit `key` whenever `training=True` and `0 < p < 1` (otherwise `ValueError` is raised).

---

## 7. Non-Contiguous Tensors in Direct `_core` Calls

Public `stackkernels.torch` wrappers automatically call `ensure_contiguous()`. When calling low-level `_core` launchers directly, call `.contiguous()` on input tensors first.

