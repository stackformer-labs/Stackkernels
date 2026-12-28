# JAX User Guide (Pure JAX Reference)

This guide explains how to use `stackkernels.jax` in `v0.2.0`.

> **Important (`v0.2.0`):** `stackkernels.jax` currently uses **pure JAX reference implementations** (`src/stackkernels/_reference/jax/`) with `jax.custom_vjp` where defined. It does **not** invoke Triton kernels.

---

## 1. Overview

Unlike `stackkernels.torch` (which provides stateful `nn.Module` wrappers and Triton CUDA kernels), `stackkernels.jax` is strictly functional:

- Operates on immutable `jax.Array` objects.
- Composes cleanly with `jax.grad`, `jax.value_and_grad`, `jax.jit`, and `jax.vmap`.
- Matches PyTorch API shapes and reference semantics for cross-framework testing and JAX experiments.

---

## 2. API Parity with PyTorch

| Operation Family | JAX Function | PyTorch Equivalent | Gradient Support |
|:---|:---|:---|:---:|
| **Normalization** | `rms_norm(x, weight=None, eps=1e-6)` | `rms_norm` | Yes (`custom_vjp`) |
| | `layer_norm(x, weight=None, bias=None, eps=1e-5)` | `layer_norm` | Yes (`custom_vjp`) |
| | `fused_add_norm(x, res, weight=None, bias=None, eps=1e-6, norm_type="rms_norm")` | `fused_add_norm` | Yes (JAX autodiff) |
| **Gated Activations** | `swiglu(gate, up)` | `swiglu` | Yes (JAX autodiff) |
| | `geglu(gate, up, approximate=False)` | `geglu` | Yes (JAX autodiff) |
| | `reglu(gate, up)` | `reglu` | Yes (JAX autodiff) |
| | `glu(gate, up, act="silu")` | `glu` | Yes (JAX autodiff) |
| **Elementwise** | `gelu`, `silu`, `relu`, `leaky_relu`, `sigmoid` | Same | Yes (JAX autodiff) |
| **Positional** | `apply_rope(q, k=None, cos=None, sin=None, start_pos=0)` | `apply_rope` | Yes (JAX autodiff) |
| | `precompute_freqs(dim, max_seq_len=4096, base=10000.0)` | `precompute_freqs` | N/A |
| **Loss Functions** | `cross_entropy(logits, target, ignore_index=-100, label_smoothing=0.0, reduction="mean")` | `cross_entropy` | Yes (JAX autodiff) |
| | `fused_linear_cross_entropy(x, weight, target, bias=None, ...)` | `fused_linear_cross_entropy` | Yes (JAX autodiff) |
| **Attention** | `flash_attention(q, k, v, is_causal=False, sm_scale=None)` | `flash_attention` | Yes (JAX autodiff) |
| | `flash_decode(q, k, v, sm_scale=None)` | `flash_decode` | Inference helper |
| **Dropout** | `dropout(x, p=0.5, training=True, key=None)` | `dropout` | Yes (`custom_vjp`; `key` required when training & `0 < p < 1`) |
| | `fused_dropout_add(x, residual, p=0.5, training=True, key=None)` | `fused_dropout_add` | Yes (`custom_vjp`; `key` required when training & `0 < p < 1`) |

---

## 3. Key Differences from PyTorch

1. **Explicit `gate` and `up` Arrays**: `swiglu(gate, up)` requires both arrays explicitly rather than auto-chunking a single `2*D` tensor.
2. **Explicit `key` for Dropout**: Calling `dropout` or `fused_dropout_add` with `training=True` and `0 < p < 1` requires an explicit JAX `PRNGKey` or integer seed (raises `ValueError` if `key is None`).
3. **Stateless Functions**: Manage parameters in your JAX framework (Flax/Equinox/PyTrees) instead of `nn.Module`.
4. **No Triton Kernels Yet**: All `stackkernels.jax` ops execute pure JAX reference code in `v0.2.0`.

---

## 4. Minimal Runnable Example with JIT and Autodiff

```python
import jax
import jax.numpy as jnp
from stackkernels.jax import apply_rope, precompute_freqs, rms_norm, swiglu

# 1. Normalization with automatic differentiation
def loss_fn(x, weight):
    normed = rms_norm(x, weight, eps=1e-6)
    return jnp.sum(normed)

x = jnp.ones((2, 128, 512), dtype=jnp.float32)
weight = jnp.ones((512,), dtype=jnp.float32)

# Compute gradients with respect to x and weight
grad_x, grad_w = jax.grad(loss_fn, argnums=(0, 1))(x, weight)
print(f"grad_x shape: {grad_x.shape}, grad_w shape: {grad_w.shape}")

# 2. Rotary Position Embedding with JIT compilation
cos, sin = precompute_freqs(dim=64, max_seq_len=512)

@jax.jit
def rotate_and_gate(q, k, gate, up):
    q_rot, k_rot = apply_rope(q, k, cos=cos, sin=sin)
    act = swiglu(gate, up)
    return q_rot, k_rot, act

q = jnp.ones((2, 128, 8, 64), dtype=jnp.float32)
k = jnp.ones((2, 128, 2, 64), dtype=jnp.float32)
gate = jnp.ones((2, 128, 512), dtype=jnp.float32)
up = jnp.ones((2, 128, 512), dtype=jnp.float32)

q_rot, k_rot, act = rotate_and_gate(q, k, gate, up)
print(f"JIT rotated Q shape: {q_rot.shape}, Act shape: {act.shape}")
```

