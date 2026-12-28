"""Command line interface: info, calibrate, tune, bench."""

import argparse
import sys
from typing import Any, Callable, Sequence

import stackkernels
from stackkernels._opt.calibrate import calibrate_device, measured_peaks
from stackkernels._opt.hardware import get_device_profile
from stackkernels._opt.tune import tune


def _make_bench_callable(
    op_name: str,
    shape: tuple[int, ...],
    dtype_name: str,
    device: str,
) -> tuple[Callable[[], Any], int | None]:
    """Create a self-contained benchmark callable and optional bytes-moved count."""
    import math
    import torch
    import stackkernels.torch as sk_torch
    from stackkernels._opt.profile.cost_model import get_dtype_bytes, rms_norm_bytes_moved

    torch_dtype = getattr(torch, dtype_name, None)
    if torch_dtype is None or not isinstance(torch_dtype, torch.dtype):
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    elem_bytes = get_dtype_bytes(dtype_name)
    total_elems = math.prod(shape)

    if op_name in ("rms_norm", "rmsnorm"):
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        w = torch.ones((shape[-1],), dtype=torch_dtype, device=device)
        return (lambda: sk_torch.rms_norm(x, w)), rms_norm_bytes_moved(
            shape, dtype=dtype_name, mode="fwd", has_weight=True
        )
    if op_name in ("layer_norm", "layernorm"):
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        w = torch.ones((shape[-1],), dtype=torch_dtype, device=device)
        b = torch.zeros((shape[-1],), dtype=torch_dtype, device=device)
        return (lambda: sk_torch.layer_norm(x, w, b)), None
    if op_name == "fused_add_norm":
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        res = torch.randn(shape, dtype=torch_dtype, device=device)
        w = torch.ones((shape[-1],), dtype=torch_dtype, device=device)
        return (lambda: sk_torch.fused_add_norm(x, res, w)), None
    if op_name in ("silu", "gelu", "relu", "leaky_relu", "sigmoid"):
        fn = getattr(sk_torch, op_name)
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        return (lambda: fn(x)), 2 * total_elems * elem_bytes
    if op_name in ("swiglu", "geglu", "reglu"):
        fn = getattr(sk_torch, op_name)
        gate = torch.randn(shape, dtype=torch_dtype, device=device)
        up = torch.randn(shape, dtype=torch_dtype, device=device)
        return (lambda: fn(gate, up)), 3 * total_elems * elem_bytes
    if op_name == "dropout":
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        return (lambda: sk_torch.dropout(x, p=0.1, training=True, seed=0)), 2 * total_elems * elem_bytes
    if op_name == "fused_dropout_add":
        x = torch.randn(shape, dtype=torch_dtype, device=device)
        res = torch.randn(shape, dtype=torch_dtype, device=device)
        return (
            lambda: sk_torch.fused_dropout_add(x, res, p=0.1, training=True, seed=0)
        ), 3 * total_elems * elem_bytes
    if op_name in ("rope", "apply_rope"):
        if len(shape) != 4:
            raise ValueError(f"rope requires a 4D shape (B, S, H, D), got {shape}")
        _, seq_len, _, dim = shape
        q = torch.randn(shape, dtype=torch_dtype, device=device)
        cos, sin = sk_torch.precompute_freqs(dim=dim, max_seq_len=seq_len, device=device, dtype=torch_dtype)
        return (lambda: sk_torch.apply_rope(q, cos=cos, sin=sin)), None
    if op_name == "cross_entropy":
        if len(shape) < 2:
            raise ValueError(f"cross_entropy requires shape (*, V) with ndim >= 2, got {shape}")
        logits = torch.randn(shape, dtype=torch_dtype, device=device)
        target = torch.randint(0, shape[-1], shape[:-1], device=device)
        return (lambda: sk_torch.cross_entropy(logits, target)), None
    if op_name in ("flash_attention", "flash_attn"):
        if len(shape) != 4:
            raise ValueError(f"flash_attention requires a 4D shape (B, H, S, D), got {shape}")
        q = torch.randn(shape, dtype=torch_dtype, device=device)
        k = torch.randn(shape, dtype=torch_dtype, device=device)
        v = torch.randn(shape, dtype=torch_dtype, device=device)
        return (lambda: sk_torch.flash_attention(q, k, v, is_causal=True)), None
    if op_name == "flash_decode":
        if len(shape) != 4:
            raise ValueError(f"flash_decode requires a 4D shape (B, H, S_k, D), got {shape}")
        b, h, s_k, d = shape
        q = torch.randn((b, h, 1, d), dtype=torch_dtype, device=device)
        k = torch.randn((b, h, s_k, d), dtype=torch_dtype, device=device)
        v = torch.randn((b, h, s_k, d), dtype=torch_dtype, device=device)
        return (lambda: sk_torch.flash_decode(q, k, v)), None

    raise ValueError(f"Unsupported op '{op_name}'. Supported ops: {', '.join(SUPPORTED_BENCH_OPS)}")


SUPPORTED_BENCH_OPS = (
    "rms_norm",
    "layer_norm",
    "fused_add_norm",
    "silu",
    "gelu",
    "relu",
    "leaky_relu",
    "sigmoid",
    "swiglu",
    "geglu",
    "reglu",
    "dropout",
    "fused_dropout_add",
    "rope",
    "cross_entropy",
    "flash_attention",
    "flash_decode",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stackkernels",
        description="StackKernels CLI: high-performance Triton kernels for transformer models.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # Subcommand: info
    subparsers.add_parser("info", help="Display system, hardware, versions, and calibrated peaks.")

    # Subcommand: calibrate
    subparsers.add_parser("calibrate", help="Benchmark and record device peak bandwidth and throughput.")

    # Subcommand: tune
    tune_parser = subparsers.add_parser("tune", help="Autotune an operator and write to cache.")
    tune_parser.add_argument("--op", type=str, default="rms_norm", help="Operator name (e.g. rms_norm)")
    tune_parser.add_argument("--shape", type=int, nargs="+", default=[2, 2048, 4096], help="Problem shape")
    tune_parser.add_argument("--dtype", type=str, default="float16", help="Data type")

    # Subcommand: bench
    bench_parser = subparsers.add_parser("bench", help="Benchmark an operator.")
    bench_parser.add_argument(
        "--op",
        type=str,
        default="rms_norm",
        help=f"Operator name ({', '.join(SUPPORTED_BENCH_OPS)})",
    )
    bench_parser.add_argument("--shape", type=int, nargs="+", default=[2, 2048, 4096], help="Problem shape")
    bench_parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        help="Data type (default: float16 on CUDA, float32 on CPU)",
    )
    bench_parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    bench_parser.add_argument("--iters", type=int, default=30, help="Measured iterations")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "info":
        prof = get_device_profile()
        peaks = measured_peaks(prof)

        # Query versions
        torch_ver = "not installed"
        try:
            import torch
            torch_ver = torch.__version__
        except Exception:
            pass

        triton_ver = "not installed"
        try:
            import triton
            triton_ver = getattr(triton, "__version__", "unknown")
        except Exception:
            pass

        print("=== StackKernels System & Hardware Info ===")
        print(f"StackKernels version: {stackkernels.__version__}")
        print(f"PyTorch version:      {torch_ver}")
        print(f"Triton version:       {triton_ver}")
        print(f"Active backend:       {stackkernels.get_backend()}")
        print("--- Device Profile ---")
        print(f"Device name:          {prof.name}")
        maj, min_ = prof.compute_capability
        arch_str = f"sm_{maj}{min_}" if prof.is_cuda else "cpu"
        print(f"Compute capability:   {arch_str}")
        print(f"SM / Core count:      {prof.sm_count}")
        mem_gb = round(prof.total_memory_bytes / (1024**3), 2)
        print(f"Total memory:         {mem_gb} GB" if prof.is_cuda else "Total memory:         Host RAM")
        print(f"Has cp.async:         {prof.has_cp_async}")
        print(f"Has native BF16:      {prof.has_bf16}")
        print(f"Device fingerprint:   {prof.fingerprint()}")
        print("--- Calibrated Peaks ---")
        status_str = "measured" if peaks.get("calibrated") else "spec / uncalibrated"
        print(f"Status:               {status_str}")
        print(f"Peak bandwidth:       {peaks.get('bandwidth_gbps', 0.0)} GB/s")
        print(f"FP16 compute:         {peaks.get('tflops_fp16', 0.0)} TFLOPs")
        print(f"FP32 compute:         {peaks.get('tflops_fp32', 0.0)} TFLOPs")
        return 0

    elif args.subcommand == "calibrate":
        prof = get_device_profile()
        print(f"Calibrating device '{prof.name}' (fingerprint: {prof.fingerprint()})...")
        peaks = calibrate_device(prof, force=True)
        print("Calibration complete:")
        print(f"  Achieved Bandwidth: {peaks.get('bandwidth_gbps', 0.0)} GB/s")
        print(f"  FP16 Throughput:    {peaks.get('tflops_fp16', 0.0)} TFLOPs")
        print(f"  FP32 Throughput:    {peaks.get('tflops_fp32', 0.0)} TFLOPs")
        return 0

    elif args.subcommand == "tune":
        shape = tuple(args.shape)
        print(f"Tuning op '{args.op}' for shape {shape} ({args.dtype})...")
        try:
            best = tune(op=args.op, shape=shape, dtype=args.dtype)
        except NotImplementedError as exc:
            print(f"Tune error: {exc}", file=sys.stderr)
            return 2
        print(f"Best config: {best}")
        return 0

    elif args.subcommand == "bench":
        shape = tuple(args.shape)
        op_name = args.op.strip().lower()
        try:
            import torch
            from stackkernels._opt.profile.bench import bench_fn
            from stackkernels._opt.profile.cost_model import calculate_achieved_gbps
        except Exception as exc:
            print(f"Benchmark requires PyTorch: {exc}", file=sys.stderr)
            return 1

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype_name = args.dtype if args.dtype is not None else ("float16" if device == "cuda" else "float32")
        try:
            fn, bytes_moved = _make_bench_callable(op_name, shape, dtype_name, device)
        except ValueError as exc:
            print(f"Benchmark error: {exc}", file=sys.stderr)
            return 2

        print(f"Benchmarking {op_name} with shape={shape}, dtype={dtype_name}, device={device}...")
        res = bench_fn(fn, warmup=args.warmup, iters=args.iters, device=device)
        print(
            f"  median={res.median_ms:.4f} ms  mean={res.mean_ms:.4f} ms  "
            f"min={res.min_ms:.4f} ms  max={res.max_ms:.4f} ms  std={res.std_ms:.4f} ms"
        )
        if bytes_moved is not None and res.median_ms > 0:
            gbps = calculate_achieved_gbps(bytes_moved, res.median_ms)
            print(f"  achieved_bw={gbps:.2f} GB/s")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
