"""timing harness: warmup, CUDA events, L2 flush"""

import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass
class BenchResult:
    """Benchmark timing result statistics."""

    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    std_ms: float

    def __repr__(self) -> str:
        return f"BenchResult(median={self.median_ms:.4f} ms, mean={self.mean_ms:.4f} ms, min={self.min_ms:.4f} ms)"


def get_l2_cache_tensor(size_mb: int = 40, device: torch.device | str = "cuda") -> torch.Tensor | None:
    """Allocate a buffer large enough to flush L2 cache."""
    try:
        num_elements = (size_mb * 1024 * 1024) // 4
        return torch.empty(num_elements, dtype=torch.int32, device=device)
    except Exception:
        return None


def _resolve_cuda_device(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    device: torch.device | str | int | None,
) -> torch.device | None:
    """Resolve target CUDA device for benchmarking, or None for CPU timing."""
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        return None

    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda" or not cuda_available:
            return None
        if dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return dev

    if not cuda_available:
        return None

    tensors = [arg for arg in (*args, *kwargs.values()) if isinstance(arg, torch.Tensor)]
    if tensors:
        for tensor in tensors:
            if tensor.is_cuda:
                return tensor.device
        return None

    # Zero-arg or non-tensor-arg callables (e.g. lambdas wrapping GPU ops)
    # must synchronize on the current CUDA device instead of timing launch overhead.
    return torch.device("cuda", torch.cuda.current_device())


def bench_fn(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 20,
    iters: int = 50,
    l2_flush: bool = True,
    device: torch.device | str | int | None = None,
    **kwargs: Any,
) -> BenchResult:
    """Measure execution latency with warmups, CUDA events, and L2 cache flushing.

    Args:
        fn: Callable to benchmark.
        *args: Positional arguments forwarded to ``fn``.
        warmup: Number of unmeasured warmup calls.
        iters: Number of measured iterations.
        l2_flush: Whether to flush L2 cache between CUDA iterations.
        device: Optional explicit target device (``"cpu"``, ``"cuda"``, ``torch.device``,
            or CUDA index). If omitted, inferred from tensor arguments, or the current
            CUDA device for zero-arg/non-tensor callables when CUDA is available.
        **kwargs: Keyword arguments forwarded to ``fn``.
    """
    cuda_device = _resolve_cuda_device(args, kwargs, device)
    is_cuda = cuda_device is not None

    # 1. Warmup
    for _ in range(warmup):
        fn(*args, **kwargs)
    if is_cuda:
        torch.cuda.synchronize(cuda_device)

    # 2. Timing
    times_ms: list[float] = []

    if is_cuda:
        l2_tensor = get_l2_cache_tensor(40, cuda_device) if l2_flush else None

        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

        for i in range(iters):
            if l2_tensor is not None:
                l2_tensor.zero_()
            start_events[i].record()
            fn(*args, **kwargs)
            end_events[i].record()

        torch.cuda.synchronize(cuda_device)
        times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    else:
        for _ in range(iters):
            start = time.perf_counter()
            fn(*args, **kwargs)
            end = time.perf_counter()
            times_ms.append((end - start) * 1000.0)

    mean_val = statistics.mean(times_ms)
    median_val = statistics.median(times_ms)
    min_val = min(times_ms)
    max_val = max(times_ms)
    std_val = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0

    return BenchResult(
        mean_ms=mean_val,
        median_ms=median_val,
        min_ms=min_val,
        max_ms=max_val,
        std_ms=std_val,
    )
