"""Device-aware candidate tuning pipeline with compiler probing and benchmarking."""

import functools
import importlib
import math
from typing import Any, Callable

from stackkernels._opt.calibrate import measured_peaks
from stackkernels._opt.hardware import DeviceProfile, get_device_profile, is_gpu_available
from stackkernels._opt.occupancy import probe
from stackkernels._opt.profile.cost_model import (
    calculate_achieved_gbps,
    get_dtype_bytes,
    rms_norm_bytes_moved,
)
from stackkernels._opt.search_spaces import get_search_space

OP_TO_MODULE = {
    "rms_norm": "stackkernels._core.norm.rms_norm",
    "rmsnorm": "stackkernels._core.norm.rms_norm",
    "layer_norm": "stackkernels._core.norm.layer_norm",
    "layernorm": "stackkernels._core.norm.layer_norm",
    "fused_add_norm": "stackkernels._core.norm.fused_add_norm",
    "elementwise": "stackkernels._core.activation.elementwise",
    "gelu": "stackkernels._core.activation.elementwise",
    "silu": "stackkernels._core.activation.elementwise",
    "relu": "stackkernels._core.activation.elementwise",
    "glu": "stackkernels._core.activation.glu",
    "swiglu": "stackkernels._core.activation.glu",
    "dropout": "stackkernels._core.dropout.dropout",
    "fused_dropout_add": "stackkernels._core.dropout.fused_dropout_add",
    "rope": "stackkernels._core.positional.rope",
    "cross_entropy": "stackkernels._core.loss.cross_entropy",
    "fused_linear_ce": "stackkernels._core.loss.fused_linear_ce",
    "flash_fwd": "stackkernels._core.attention.flash_fwd",
    "flash_attn": "stackkernels._core.attention.flash_fwd",
    "flash_bwd": "stackkernels._core.attention.flash_bwd",
    "decode": "stackkernels._core.attention.decode",
    "flash_decode": "stackkernels._core.attention.decode",
}

TUNABLE_OPS = frozenset({"rms_norm", "rmsnorm", "dropout", "fused_dropout_add"})


@functools.lru_cache(maxsize=64)
def get_kernel_rev(op: str) -> int:
    """Retrieve KERNEL_REV integer from the op's _core kernel module (cached)."""
    mod_name = OP_TO_MODULE.get(op.strip().lower())
    if mod_name:
        try:
            mod = importlib.import_module(mod_name)
            return int(getattr(mod, "KERNEL_REV", 1))
        except Exception:
            pass
    return 1


@functools.lru_cache(maxsize=1)
def get_triton_version() -> str:
    """Retrieve Triton version string (cached)."""
    try:
        import triton

        return str(getattr(triton, "__version__", "unknown"))
    except Exception:
        return "unknown"


def _compute_bytes_moved(
    op_name: str,
    shape: Any,
    dtype: str,
    **kwargs: Any,
) -> int | None:
    """Compute theoretical bytes moved for ops with a cost model, or None."""
    if not isinstance(shape, (list, tuple)) or len(shape) == 0:
        return None
    if op_name in ("rms_norm", "rmsnorm"):
        has_weight = bool(kwargs.get("has_weight", True))
        return rms_norm_bytes_moved(shape, dtype=dtype, mode="fwd", has_weight=has_weight)
    elem_bytes = get_dtype_bytes(dtype)
    total_elems = math.prod(shape)
    if op_name == "dropout":
        return 2 * total_elems * elem_bytes
    if op_name == "fused_dropout_add":
        return 3 * total_elems * elem_bytes
    return None


def _build_candidate_runner(
    op_name: str,
    shape: tuple[int, ...],
    torch_dtype: Any,
    device: str,
    prof: DeviceProfile,
    **kwargs: Any,
) -> Callable[[dict[str, Any]], tuple[Callable[[], Any], tuple[Any, tuple[Any, ...], dict[str, Any]] | None]]:
    """Return a factory mapping candidate config -> (run_fn, probe_spec).

    Raises ``NotImplementedError`` for operators whose launchers do not accept a
    ``config`` dict yet, instead of silently benchmarking another operator.
    """
    import torch

    if op_name in ("rms_norm", "rmsnorm"):
        from stackkernels._core.norm.rms_norm import (
            _rms_norm_fwd_kernel,
            _rms_norm_fwd_persistent_kernel,
            rms_norm_fwd,
        )

        has_weight = bool(kwargs.get("has_weight", True))
        eps = float(kwargs.get("eps", 1e-6))
        if len(shape) >= 2:
            M = math.prod(shape[:-1])
            N = shape[-1]
        else:
            M = 1
            N = shape[0]
        x_2d = torch.randn((M, N), dtype=torch_dtype, device=device)
        w = torch.ones((N,), dtype=torch_dtype, device=device) if has_weight else None

        def _make_rms(cfg: dict[str, Any]):
            launch_cfg = dict(cfg)
            if launch_cfg.get("variant") == "persistent" and "sm_count" not in launch_cfg:
                launch_cfg["sm_count"] = prof.sm_count

            y_buf = torch.empty_like(x_2d)
            rstd_buf = torch.empty((M,), dtype=torch.float32, device=device)
            block_size = int(launch_cfg.get("BLOCK_SIZE", 1024))
            num_warps = int(launch_cfg.get("num_warps", 4))
            w_arg = w if w is not None else x_2d

            if launch_cfg.get("variant") == "persistent":
                sm_count = int(launch_cfg.get("sm_count", prof.sm_count))
                num_programs = min(M, max(1, sm_count * 2))
                probe_spec = (
                    _rms_norm_fwd_persistent_kernel,
                    (x_2d, y_buf, w_arg, rstd_buf, x_2d.stride(0), y_buf.stride(0), M, N, eps),
                    {
                        "BLOCK_SIZE": block_size,
                        "HAS_WEIGHT": has_weight,
                        "SINGLE_PASS": block_size >= N,
                        "num_warps": num_warps,
                        "grid": (num_programs,),
                    },
                )
            else:
                probe_spec = (
                    _rms_norm_fwd_kernel,
                    (x_2d, y_buf, w_arg, rstd_buf, x_2d.stride(0), y_buf.stride(0), N, eps),
                    {
                        "BLOCK_SIZE": block_size,
                        "HAS_WEIGHT": has_weight,
                        "SINGLE_PASS": block_size >= N,
                        "num_warps": num_warps,
                        "grid": (M,),
                    },
                )

            return (lambda: rms_norm_fwd(x_2d, w, eps=eps, config=launch_cfg)), probe_spec

        return _make_rms

    if op_name == "dropout":
        from stackkernels._core.dropout.dropout import _dropout_fwd_kernel, dropout_fwd

        p = float(kwargs.get("p", 0.5))
        seed = int(kwargs.get("seed", 0))
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        n_elements = x.numel()
        scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0

        def _make_dropout(cfg: dict[str, Any]):
            launch_cfg = dict(cfg)
            y_buf = torch.empty_like(x)
            block_size = int(launch_cfg.get("BLOCK_SIZE", 1024))
            num_warps = int(launch_cfg.get("num_warps", 4))
            num_stages = int(launch_cfg.get("num_stages", 1))
            grid = ((n_elements + block_size - 1) // block_size,)
            probe_spec = (
                _dropout_fwd_kernel,
                (x, y_buf, n_elements, p, seed, scale),
                {
                    "BLOCK_SIZE": block_size,
                    "num_warps": num_warps,
                    "num_stages": num_stages,
                    "grid": grid,
                },
            )
            return (lambda: dropout_fwd(x, p=p, seed=seed, config=launch_cfg)), probe_spec

        return _make_dropout

    if op_name == "fused_dropout_add":
        from stackkernels._core.dropout.fused_dropout_add import (
            _fused_dropout_add_fwd_kernel,
            fused_dropout_add_fwd,
        )

        p = float(kwargs.get("p", 0.5))
        seed = int(kwargs.get("seed", 0))
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        res = torch.randn(shape, dtype=torch_dtype, device=device)
        n_elements = x.numel()
        scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0

        def _make_fused_dropout_add(cfg: dict[str, Any]):
            launch_cfg = dict(cfg)
            y_buf = torch.empty_like(x)
            block_size = int(launch_cfg.get("BLOCK_SIZE", 1024))
            num_warps = int(launch_cfg.get("num_warps", 4))
            num_stages = int(launch_cfg.get("num_stages", 1))
            grid = ((n_elements + block_size - 1) // block_size,)
            probe_spec = (
                _fused_dropout_add_fwd_kernel,
                (x, res, y_buf, n_elements, p, seed, scale),
                {
                    "BLOCK_SIZE": block_size,
                    "num_warps": num_warps,
                    "num_stages": num_stages,
                    "grid": grid,
                },
            )
            return (
                lambda: fused_dropout_add_fwd(x, res, p=p, seed=seed, config=launch_cfg)
            ), probe_spec

        return _make_fused_dropout_add

    raise NotImplementedError(
        f"Tuning not yet supported for {op_name}. Tunable ops: {', '.join(sorted(TUNABLE_OPS))}"
    )


def _write_cache(
    target_cache: Any,
    op: str,
    fingerprint: str,
    dtype: str,
    bucket: Any,
    best_config: dict[str, Any],
    metadata: dict[str, Any],
    triton_ver: str,
    kernel_rev: int,
    write_to_disk: bool,
) -> None:
    try:
        target_cache.set(
            op=op,
            arch=fingerprint,
            dtype=dtype,
            bucket=bucket,
            config=best_config,
            metadata=metadata,
            triton_version=triton_ver,
            kernel_rev=kernel_rev,
        )
    except TypeError:
        target_cache.set(
            op=op,
            arch=fingerprint,
            dtype=dtype,
            bucket=bucket,
            config=best_config,
        )
    if write_to_disk:
        try:
            target_cache.save_user_cache()
        except Exception:
            pass


def tune(
    op: str,
    shape: Any,
    dtype: str = "float16",
    arch: str | None = None,
    candidate_configs: list[dict[str, Any]] | None = None,
    cache: Any = None,
    write_to_disk: bool = True,
    profile: DeviceProfile | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute the full tuning pipeline:

    seeds -> constraints -> probe -> benchmark -> pick best -> write cache
    """
    from stackkernels._opt.cache import get_global_cache

    op_name = str(op).strip().lower()
    prof = profile or get_device_profile()
    fingerprint = arch or prof.fingerprint()
    kernel_rev = get_kernel_rev(op_name)
    triton_ver = get_triton_version()
    target_cache = cache if cache is not None else get_global_cache()
    bucket = kwargs.get("bucket", shape)

    # 1. Generate constraint-pruned candidates
    candidates = candidate_configs or get_search_space(
        op_name, shape=shape, profile=prof, dtype=dtype, **kwargs
    )
    if not candidates:
        from stackkernels._opt.pick import pick

        return pick(op=op_name, shape=shape, dtype=dtype, profile=prof, cache=target_cache, **kwargs)

    best_config = dict(candidates[0])

    # 2. On CPU or when CUDA unavailable, record heuristic baseline honestly
    if not is_gpu_available() or not prof.is_cuda:
        metadata = {
            "config": best_config,
            "median_ms": None,
            "n_regs": None,
            "n_spills": None,
            "programs_per_sm": None,
            "gain_over_heuristic_pct": None,
            "triton_version": triton_ver,
            "kernel_rev": kernel_rev,
        }
        _write_cache(
            target_cache,
            op_name,
            fingerprint,
            dtype,
            bucket,
            best_config,
            metadata,
            triton_ver,
            kernel_rev,
            write_to_disk,
        )
        return best_config

    # 3. GPU tuning with real op dispatch, synchronized timing, and real probing
    if op_name not in TUNABLE_OPS:
        raise NotImplementedError(
            f"Tuning not yet supported for {op}. Tunable ops: {', '.join(sorted(TUNABLE_OPS))}"
        )

    import torch
    from stackkernels._opt.profile.bench import bench_fn

    device = "cuda"
    torch_dtype = getattr(torch, dtype, torch.float16)
    shape_tuple = tuple(shape) if isinstance(shape, (list, tuple)) else (int(shape),)
    make_runner = _build_candidate_runner(op_name, shape_tuple, torch_dtype, device, prof, **kwargs)

    best_latency = float("inf")
    best_spills: int | None = None
    best_regs: int | None = None
    best_occ: int | None = None
    baseline_ms: float | None = None
    any_succeeded = False
    last_exc: Exception | None = None

    for idx, cfg in enumerate(candidates):
        try:
            run_fn, probe_spec = make_runner(cfg)
            res = bench_fn(run_fn, warmup=5, iters=15, device=device)
            lat = res.median_ms
            any_succeeded = True

            if idx == 0 or baseline_ms is None:
                baseline_ms = lat

            # Probe compiler metrics from the actual Triton kernel when supported
            n_regs: int | None = None
            n_spills: int | None = None
            occ: int | None = None
            if probe_spec is not None:
                kernel_obj, k_args, k_kwargs = probe_spec
                probe_res = probe(
                    kernel_obj,
                    args=k_args,
                    kwargs=k_kwargs,
                    profile=prof,
                    num_warps=cfg.get("num_warps", 4),
                )
                if probe_res is not None:
                    n_regs = probe_res.n_regs
                    n_spills = probe_res.n_spills
                    occ = probe_res.programs_per_sm

            # Filter out spills when we already have a non-spilling candidate
            if (
                n_spills is not None
                and n_spills > 0
                and best_spills == 0
            ):
                continue

            # Decision: within 2% tie-break toward fewer registers and higher occupancy
            is_first = best_latency == float("inf")
            is_significantly_better = lat < (best_latency * 0.98)
            is_within_2pct = (
                not is_first
                and abs(lat - best_latency) / max(best_latency, 1e-6) <= 0.02
            )
            better_occupancy = (
                n_regs is not None
                and best_regs is not None
                and (
                    n_regs < best_regs
                    or (
                        n_regs == best_regs
                        and occ is not None
                        and best_occ is not None
                        and occ > best_occ
                    )
                )
            )

            if is_first or is_significantly_better or (is_within_2pct and better_occupancy):
                best_latency = lat
                best_config = dict(cfg)
                best_regs = n_regs
                best_spills = n_spills
                best_occ = occ
        except Exception as exc:
            last_exc = exc
            continue

    if not any_succeeded:
        raise RuntimeError(f"All tuning candidates failed for {op}") from last_exc

    gain_pct = (
        round(((baseline_ms - best_latency) / max(baseline_ms, 1e-6)) * 100.0, 2)
        if baseline_ms is not None and baseline_ms > 0
        else None
    )

    metadata: dict[str, Any] = {
        "config": best_config,
        "median_ms": round(best_latency, 4),
        "n_regs": best_regs,
        "n_spills": best_spills,
        "programs_per_sm": best_occ,
        "gain_over_heuristic_pct": gain_pct,
        "triton_version": triton_ver,
        "kernel_rev": kernel_rev,
    }

    # Only include bandwidth metrics when a cost model exists for this op
    bytes_moved = _compute_bytes_moved(op_name, shape_tuple, dtype=dtype, **kwargs)
    if bytes_moved is not None and best_latency > 0:
        achieved_gbps = calculate_achieved_gbps(bytes_moved, best_latency)
        peaks = measured_peaks(prof)
        peak_bw = peaks.get("bandwidth_gbps") or prof.peak_bandwidth_gbps or 0.0
        metadata["achieved_gbps"] = round(achieved_gbps, 2)
        metadata["percent_of_peak"] = (
            round((achieved_gbps / peak_bw) * 100.0, 2) if peak_bw > 0 else None
        )

    _write_cache(
        target_cache,
        op_name,
        fingerprint,
        dtype,
        bucket,
        best_config,
        metadata,
        triton_ver,
        kernel_rev,
        write_to_disk,
    )
    return best_config


__all__ = ["tune", "get_kernel_rev", "get_triton_version", "TUNABLE_OPS"]
