# Dropout and Fused Dropout + Residual Add

This guide documents StackKernels' stateless Philox PRNG dropout (`dropout`) and fused dropout with residual addition (`fused_dropout_add`).

---

## 1. What It Fuses & When to Use It

Standard dropout allocates and writes a boolean/byte mask matching `x.shape` to HBM in the forward pass and reads it back in the backward pass.

StackKernels uses **stateless Philox PRNG dropout**:
- **Zero-mask memory overhead**: Only the integer `seed` is saved for backward; `tl.rand(seed, offsets)` regenerates the exact same mask in registers.
- **`fused_dropout_add`** computes `dropout(x, p) + residual` in a single pass, avoiding both the dropped-activation temporary and the mask allocation.

---

## 2. PyTorch Usage

```python
import torch
from stackkernels.torch import Dropout, FusedDropoutAdd, dropout, fused_dropout_add

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32

x = torch.randn(2, 512, 1024, device=device, dtype=dtype, requires_grad=True)
residual = torch.randn_like(x)

# 1. Functional dropout (pass explicit seed for CUDA Graphs / determinism)
y = dropout(x, p=0.1, training=True, seed=42)
y.sum().backward()

# 2. Fused dropout + residual add
out = fused_dropout_add(x, residual, p=0.1, training=True, seed=42)

# 3. nn.Module interfaces
drop_layer = Dropout(p=0.1)
fused_layer = FusedDropoutAdd(p=0.1)
out_mod = fused_layer(x, residual, seed=42)
```

### Important Caveats (`v0.2.0`)
- **`inplace=True`**: Passing `Dropout(inplace=True)` emits a `UserWarning` and runs out-of-place.
- **CUDA Graphs**: When `seed=None`, a host-side random seed is sampled with `torch.randint(...).item()`, which causes a host sync and freezes the seed during CUDA Graph capture. Pass an explicit `seed` per step when capturing/replaying CUDA Graphs.
- **T4 (`sm75`) & BF16**: `float16` and `float32` run natively on T4; `bfloat16` automatically falls back to PyTorch reference on GPUs with compute capability `< (8, 0)`.

---

## 3. JAX Usage (Pure JAX Reference)

`stackkernels.jax` provides pure JAX reference implementations with `custom_vjp` (no Triton kernels in `v0.2.0`). An explicit `key` (JAX `PRNGKey` or integer seed) is **required** whenever `training=True` and `0 < p < 1`:

```python
import jax
import jax.numpy as jnp
import stackkernels.jax as sk_jax

x = jnp.ones((2, 128, 512), dtype=jnp.float32)
residual = jnp.ones_like(x)
key = jax.random.PRNGKey(42)

out = sk_jax.dropout(x, p=0.1, training=True, key=key)
out_fused = sk_jax.fused_dropout_add(x, residual, p=0.1, training=True, key=key)
```

Passing `key=None` with `training=True` and `0 < p < 1` raises `ValueError` (silent fallback to `PRNGKey(0)` was removed in `v0.2.0`).

---

## 4. Unimplemented Roadmap Stubs

The following operations are **not implemented** in `v0.2.0` (only minimal placeholder stub files remain under `src/stackkernels/_core/`):
- Paged KV attention (`_core/attention/paged.py`)
- Packed varlen FlashAttention (`_core/attention/varlen.py`)
- In-place KV-cache update (`_core/cache/kv_update.py`)
- Top-K / Top-P sampling (`_core/sampling/topk_topp.py`)
