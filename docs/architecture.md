# StackKernels Architecture

StackKernels `v0.2.0` is organized into three layers separating Triton kernels and launchers, device-aware optimization helpers, and framework bindings:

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
   │  classes, constraints,  │
   │  bench, cache)          │
   └────────────┬────────────┘
                ▼
   ┌─────────────────────────┐
   │ stackkernels._core      │
   │ (Triton kernels,        │
   │  PyTorch launchers,     │
   │  KERNEL_REV integers)   │
   └─────────────────────────┘
```

---

## Layers

### Layer 1: Core (`src/stackkernels/_core/`)
- Contains Triton GPU kernels and their Python/PyTorch launcher functions.
- Launchers currently import `torch` and helper utilities from `stackkernels._opt` (such as `determine_num_warps`, layout validation, and workspace allocators).
- Tuning parameters (`BLOCK_SIZE`, `num_warps`, etc.) are passed explicitly into kernels rather than using `@triton.autotune`.
- Each kernel module defines a module-level `KERNEL_REV` integer for cache invalidation (for example, `rms_norm.py` uses `KERNEL_REV = 2` after adding chunked row looping).
- Unimplemented roadmap stubs currently remain in `_core` only: `attention/paged.py`, `attention/varlen.py`, `cache/kv_update.py`, and `sampling/topk_topp.py`.

### Layer 2: Optimization (`src/stackkernels/_opt/`)
- Determines *how* to run kernels on specific hardware.
- Public entry points are `pick()` and `tune()`.
- **Submodules**:
  - `hardware.py`: Queries device properties into a frozen `DeviceProfile` with fallback tables and stable `fingerprint()`.
  - `classes/`: Pure Python seed rules for the 4 kernel classes (`row`, `elementwise`, `tiled`, `decode`).
  - `constraints.py`: Static validation (`check()`) pruning invalid configurations (smem 10% safety margin, accumulator register budgets, thread limits, BF16 capability).
  - `occupancy.py`: Analytical SM occupancy calculations (`programs_per_sm`, `waves`) and compiler probe adapter `probe()`.
  - `search_spaces.py`: Generates candidate neighbors around seeds, filtered by constraints (capped at 12).
  - `calibrate.py`: CUDA copy bandwidth and matmul TFLOPs calibration (returns `calibrated=False` with `None` peaks on CPU).
  - `cache.py`: Manages in-memory and disk cache (`user_cache.json`, auto-loaded on init) keyed by 6-tuple `(op, fingerprint, triton_ver, kernel_rev, dtype, bucket)`.
  - `profile/bench.py` & `profile/cost_model.py`: CUDA-event timing harness (with explicit `device` and L2 flush) and byte-traffic cost models.
  - `heuristics/`: Backward-compatible thin wrappers delegating to `_opt/classes/`.
- Version and `KERNEL_REV` lookups are cached with `functools.lru_cache` so `pick()` avoids repeated imports on the forward hot path.

### Layer 3a: PyTorch Bindings (`src/stackkernels/torch/`)
- Implements `torch.autograd.Function` and `nn.Module` frontends.
- Unused `torch.library.custom_op` stubs were removed in `v0.2.0`; public operators invoke `Function.apply(...)` directly.
- Handles contiguity, 2D flattening, `_opt.pick()` config resolution (for `rms_norm`), and fallback routing (`cpu`, `bfloat16` on `< sm80`, and `layer_norm`/`fused_add_norm` when `N > 8192`).

### Layer 3b: JAX Bindings (`src/stackkernels/jax/`)
- Functional API backed by **pure JAX reference implementations** (`src/stackkernels/_reference/jax/`) with `custom_vjp` where defined.
- Does **not** invoke Triton kernels in `v0.2.0`.

### Hub (`src/stackkernels/hub/`)
- Op name to implementation registry per backend (`get_op`, `is_supported`).

---

## Architectural Principles

1. **Lazy Package Root**: `import stackkernels` never imports `torch` or `jax`.
2. **Framework Isolation**: PyTorch and JAX bindings are mutually independent; blocking one does not prevent using the other.
3. **CPU Compatibility**: Heuristics, profiles, search spaces, constraints, and fallback paths run and pass unit tests on CPU-only machines.
4. **Honest Metrics & Fallbacks**: Unsupported ops raise `NotImplementedError` rather than silently running another kernel, unavailable probe/calibration metrics report `None`, and unimplemented roadmap stubs are documented openly.
