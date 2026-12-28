# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added
- Comprehensive documentation site built with Material for MkDocs and `mkdocstrings`.
- User guides for Normalization, Activations, RoPE, Loss functions, Attention, and JAX.
- Runnable integration examples in `examples/stackformer_integration.py`, `examples/pytorch_usage.py`, and `examples/jax_usage.py`.
- Documentation workflow `.github/workflows/docs.yml` checking `mkdocs build --strict`.
- Documentation example test suite `tests/test_docs_examples.py`.
- Google-style docstrings across all public functions and classes in `stackkernels.torch` and `stackkernels.jax`.

---

## [0.2.0]

### Added
- **Device-Aware Optimization Layer (`stackkernels._opt`)**:
    - Multi-tier device profiling (`DeviceProfile`) querying active CUDA SM count, shared memory, and register files, with fallback tables for offline and CPU execution.
    - Stable hardware fingerprinting (`fingerprint()`) incorporating architecture, compute capability, SM count, and VRAM.
    - Device calibration module (`calibrate.py`) measuring achieved memory bandwidth and arithmetic throughput.
    - Static constraint checker (`constraints.py`) evaluating thread limits, shared memory safety margins (10% buffer), accumulator register budgets, and architecture capabilities (BF16, cp.async).
    - Kernel taxonomy classes (`row`, `elementwise`, `tiled`, `decode`) providing pure Python configuration seeds.
    - Neighbor candidate generator (`search_spaces.py`) producing constraint-pruned candidate sets capped at 12 configurations.
    - Tuning pipeline (`tune.py`) combining seeds, constraint pruning, compiler register/spill probing, and timing.
    - Persistent tuning cache (`TuningCache`) keyed by 6-tuple `(op, fingerprint, triton_ver, kernel_rev, dtype, bucket)` with support for `$STACKKERNELS_CACHE_DIR`.
    - Resolution order in `pick()`: User Override > User Cache > Shipped Tuned Configuration > Class Heuristic.
    - `pick(..., explain=True)` reporting detailed resolution rationale and candidate rejections.
    - Persistent grid-stride forward variant for RMSNorm on high-SM devices.
- **CLI Commands**:
    - `python -m stackkernels info`: Displays system environment, GPU profile, and calibrated peaks.
    - `python -m stackkernels calibrate`: Microbenchmarks hardware bandwidth and throughput.
    - `python -m stackkernels tune`: Autotunes supported operators (`rms_norm`, `dropout`, `fused_dropout_add`) and persists winning configurations to disk cache.
    - `python -m stackkernels bench`: Self-contained operator benchmarking via `bench_fn` without depending on external `benchmarks/` modules.
- **Regression Suite**: Added `tests/test_audit_regressions.py` covering bugs B1–B20 (CPU tests plus CUDA-gated GPU kernel tests).

### Changed
- Unified package version to `0.2.0` across `pyproject.toml`, `src/stackkernels/__init__.py`, and `CHANGELOG.md`.
- Moved `triton>=2.3` from required `project.dependencies` to optional extra `stackkernels[triton]` so CPU, macOS, Windows, and ROCm installs succeed cleanly.
- Removed unused `torch.library.custom_op` stubs across `src/stackkernels/torch/*.py` (full `torch.compile` graph-break-free integration is not yet wired in `v0.2.0`).
- Removed unused dead `_fused_linear_ce_fwd_kernel` from `fused_linear_ce.py` and documented chunked `torch.matmul` + Triton online-softmax CE accurately.
- Bumped `rms_norm` `KERNEL_REV` to `2` to invalidate stale tuning entries after adding chunked row looping.
- Updated `README.md` to accurately reflect pure-JAX reference status, `_core` imports, chunked linear CE, unimplemented stub files, and `v0.2.0` limitations.

### Fixed
- **Optimization & Timing (B1–B5)**:
    - `tune()` now dispatches to the requested op's launcher with candidate `cfg` (and raises `NotImplementedError` for ops without `config` support instead of silently running `rms_norm`).
    - `bench_fn()` now supports an explicit `device` parameter, detects CUDA for zero-arg lambdas and kwarg tensors, synchronizes CUDA events properly, and avoids crashing on non-tensor `args[0]`.
    - `tune()` now passes real Triton kernel objects and arguments to `probe()` and records `None` instead of fake `n_regs=32, n_spills=0, occ=4` when probing is unavailable.
    - `tune()` now computes bytes moved per op (honoring `has_weight` for `rms_norm`) and omits bandwidth stats when no cost model exists.
    - `TuningCache.__init__()` now automatically loads `user_cache.json` on startup (with safe handling and warning for corrupted JSON).
    - Cached `get_current_triton_version()`, `get_current_kernel_rev()`, `get_kernel_rev()`, and `get_triton_version()` with `functools.lru_cache`, and hoisted `pick` import in `torch/norm.py`.
- **Core Kernels & Numerics (B6–B16)**:
    - Fixed out-of-bounds read in `_cross_entropy_bwd_kernel` for scalar `grad_output` (`reduction="mean"` / `"sum"`) via `IS_SCALAR_GRAD` and `stride_dloss`.
    - Accumulated `dweight` and `dbias` in `float32` across chunks in `fused_linear_cross_entropy_bwd`, and removed `.item()` CPU-GPU syncs from `CrossEntropyFunction` and `FusedLinearCrossEntropyFunction`.
    - Added chunked loops for `N > BLOCK_SIZE` (including `N > 8192`) in `rms_norm` forward, persistent forward, and backward kernels.
    - Injected `prof.sm_count` into `chosen_config["sm_count"]` in `pick()` when selecting RMSNorm's `"persistent"` variant and removed hardcoded `40`-SM fallback in `rms_norm_fwd`.
    - Documented `tl.atomic_add` contention and floating-point nondeterminism in norm backward kernels while preserving `float32` accumulation.
    - Fixed `gelu_tanh` overflow/NaN (`x >= 10.1`) in elementwise and GLU forward/backward kernels using a numerically stable `tanh` helper.
    - Cast row/block program IDs to `tl.int64` before stride multiplication in norm, loss, and activation kernels, and validated matching shapes in `glu_fwd`/`glu_bwd`.
    - Fixed non-power-of-2 `SPLIT_KV` crash and promoted `q`, `k`, `v` to `float32` in `flash_decode`.
    - Guarded all-masked causal rows (`S_q > S_k`) against `(-inf) - (-inf) = NaN` in `flash_fwd`.
    - Fixed ignored batch strides in `_bwd_preprocess_kernel` and kept `do` in input dtype (Tensor Cores) in `_flash_bwd_dkv_kernel`.
- **Dispatch & Validation (B17–B19)**:
    - `should_use_triton()` now returns `False` for `torch.bfloat16` CUDA tensors on GPUs with compute capability `< (8, 0)` (e.g. Tesla T4 `sm75`).
    - Added `start_pos >= 0` and `start_pos + S <= cos/sin.shape[0]` bounds checks in `rope_fwd`/`rope_bwd`.
    - `Dropout(inplace=True)` now emits a `UserWarning`, and dropout docstrings document CUDA-graph seed behavior.
    - `stackkernels.jax.dropout` and `fused_dropout_add` now raise `ValueError` when `key is None` during training with `0 < p < 1`.
- Isolated `_util.py` to be pure Python without module-level `triton` imports.
- Corrected single-pass row tile bounds in `_opt/classes/row.py` up to $N=8192$.
- Made `TRITON_INTERPRET` conditional in test configurations to avoid disabling CUDA execution on GPU environments.
- Fixed test discovery by configuring `pythonpath` in `pyproject.toml` and adding package markers.
