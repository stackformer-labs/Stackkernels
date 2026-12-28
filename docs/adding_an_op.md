# Adding a New Operation to StackKernels

Follow this checklist when introducing a new kernel operation after `v0.2.0`.

---

## 1. Implement Reference Implementations
- Add the PyTorch reference in `src/stackkernels/_reference/torch/<category>.py` (using `float32` accumulation).
- Add the JAX reference in `src/stackkernels/_reference/jax/<category>.py`.
- Add numerical parity tests in `tests/ops/test_<op>.py`.

---

## 2. Implement Triton Kernel and Launcher
- Place the kernel and its PyTorch launcher in `src/stackkernels/_core/<category>/<op>.py`.
- Define a module-level revision integer:
  ```python
  KERNEL_REV = 1
  ```
- Cast program IDs to `tl.int64` before multiplying by large row/block strides.
- Accept an optional `config: dict[str, Any] | None = None` in the launcher if the op should support `tune()`.
- Keep tuning knobs (`BLOCK_SIZE`, `BLOCK_M`, `BLOCK_N`, `num_warps`, `num_stages`) as explicit kernel arguments rather than `@triton.autotune`.

---

## 3. Register Op in Optimization Layer
1. **Assign Kernel Class**: Add op mapping to `OP_TO_CLASS` in `src/stackkernels/_opt/search_spaces.py`.
2. **Register Module for Revision Tracking**: Add op module path to `OP_TO_MODULE` in `src/stackkernels/_opt/tune.py`.
3. **Optional Tuning Support**: If the launcher accepts `config`, add it to `TUNABLE_OPS`, `_build_candidate_runner()`, and `_compute_bytes_moved()` in `src/stackkernels/_opt/tune.py`.
4. **Heuristic Wrapper**: Add a pure-Python wrapper in `src/stackkernels/_opt/heuristics/<op>.py` delegating to `_opt/classes/` and export it in `heuristics/__init__.py`.

---

## 4. Implement Framework Wrappers
- **PyTorch** (`src/stackkernels/torch/<category>.py`):
  - Wrap forward/backward in `torch.autograd.Function` and check `should_use_triton(x)`.
  - Fall back cleanly to `_reference/torch` on CPU, for unsupported dtypes (e.g., `bfloat16` on `< sm80`), or unsupported shapes.
- **JAX** (`src/stackkernels/jax/<category>.py`):
  - Expose a pure functional wrapper delegating to `_reference/jax` (with `jax.custom_vjp` where needed). Document clearly if no Triton kernel is wired yet.
- Register both backends in `src/stackkernels/hub/registry.py`.

---

## 5. Verify and Test
1. Verify `pick("<new_op>", shape=...)` and `pick(..., explain=True)`.
2. Run CPU unit tests and add CUDA-gated GPU tests:
   ```bash
   pytest tests/test_opt tests/ops/test_<op>.py
   ```
3. Run `mkdocs build --strict` after updating documentation.
