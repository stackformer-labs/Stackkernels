"""RMSNorm forward and backward kernels in Triton."""

KERNEL_REV = 2

import os
from typing import Any

import torch
import triton
import triton.language as tl


def _determine_num_warps(block_size: int) -> int:
    if block_size <= 128:
        return 1 if block_size <= 64 else 2
    if block_size <= 512:
        return 4
    if block_size <= 2048:
        return 8
    return 16


@triton.jit
def _rms_norm_fwd_kernel(
    X_ptr,
    Y_ptr,
    W_ptr,
    Rstd_ptr,
    stride_x_row,
    stride_y_row,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Forward kernel: computes RMSNorm per row and saves rstd.

    Uses a single-pass register path when ``BLOCK_SIZE >= N`` and a chunked
    two-pass loop when ``N > BLOCK_SIZE`` (e.g. ``N > 8192`` or smaller tuned tiles).
    """
    row_idx = tl.program_id(0).to(tl.int64)
    base_x = X_ptr + row_idx * stride_x_row
    base_y = Y_ptr + row_idx * stride_y_row

    if SINGLE_PASS:
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < N

        # Load input row
        x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)

        # Compute variance = mean(x^2) in float32
        variance = tl.sum(x * x, axis=0) / N
        rstd = 1.0 / tl.sqrt(variance + eps)

        # Save rstd for backward pass
        tl.store(Rstd_ptr + row_idx, rstd)

        # Normalize
        normed = x * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)
            normed = normed * w

        # Store normalized output
        tl.store(base_y + col_offsets, normed, mask=mask)
    else:
        var_sum = 0.0
        for col_start in range(0, N, BLOCK_SIZE):
            col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
            mask = col_offsets < N
            x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)
            var_sum += tl.sum(x * x, axis=0)

        variance = var_sum / N
        rstd = 1.0 / tl.sqrt(variance + eps)
        tl.store(Rstd_ptr + row_idx, rstd)

        for col_start in range(0, N, BLOCK_SIZE):
            col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
            mask = col_offsets < N
            x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)
            normed = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)
                normed = normed * w
            tl.store(base_y + col_offsets, normed, mask=mask)


@triton.jit
def _rms_norm_fwd_persistent_kernel(
    X_ptr,
    Y_ptr,
    W_ptr,
    Rstd_ptr,
    stride_x_row,
    stride_y_row,
    M,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Persistent forward kernel: loops over rows with a fixed grid of SM count * 2 blocks."""
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0).to(tl.int64)

    if SINGLE_PASS:
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < N
        if HAS_WEIGHT:
            w = tl.load(W_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)

    row_idx = pid
    while row_idx < M:
        base_x = X_ptr + row_idx * stride_x_row
        base_y = Y_ptr + row_idx * stride_y_row

        if SINGLE_PASS:
            x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)
            variance = tl.sum(x * x, axis=0) / N
            rstd = 1.0 / tl.sqrt(variance + eps)
            tl.store(Rstd_ptr + row_idx, rstd)

            normed = x * rstd
            if HAS_WEIGHT:
                normed = normed * w
            tl.store(base_y + col_offsets, normed, mask=mask)
        else:
            var_sum = 0.0
            for col_start in range(0, N, BLOCK_SIZE):
                c_offs = col_start + tl.arange(0, BLOCK_SIZE)
                c_mask = c_offs < N
                x = tl.load(base_x + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                var_sum += tl.sum(x * x, axis=0)

            variance = var_sum / N
            rstd = 1.0 / tl.sqrt(variance + eps)
            tl.store(Rstd_ptr + row_idx, rstd)

            for col_start in range(0, N, BLOCK_SIZE):
                c_offs = col_start + tl.arange(0, BLOCK_SIZE)
                c_mask = c_offs < N
                x = tl.load(base_x + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                normed = x * rstd
                if HAS_WEIGHT:
                    w_chunk = tl.load(W_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
                    normed = normed * w_chunk
                tl.store(base_y + c_offs, normed, mask=c_mask)

        row_idx += num_programs


@triton.jit
def _rms_norm_bwd_kernel(
    dY_ptr,
    X_ptr,
    W_ptr,
    Rstd_ptr,
    dX_ptr,
    dW_ptr,
    stride_dy_row,
    stride_x_row,
    stride_dx_row,
    N,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Backward kernel computing dx and accumulating dw in float32.

    Note:
        ``dW`` is accumulated across ``grid=(M,)`` using ``tl.atomic_add`` in
        ``float32``. This avoids race corruption and keeps precision in FP32
        before casting back to ``weight.dtype``, but floating-point atomic
        addition order is nondeterministic across runs and can contend when
        ``M`` is very large.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    base_x = X_ptr + row_idx * stride_x_row
    base_dy = dY_ptr + row_idx * stride_dy_row
    base_dx = dX_ptr + row_idx * stride_dx_row
    rstd = tl.load(Rstd_ptr + row_idx).to(tl.float32)

    if SINGLE_PASS:
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < N

        # 1. Load inputs once
        x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(base_dy + col_offsets, mask=mask, other=0.0).to(tl.float32)
        x_hat = x * rstd

        if HAS_WEIGHT:
            w = tl.load(W_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)
            dy_w = dy * w
            # Float32 atomic accumulation (see docstring for nondeterminism note)
            tl.atomic_add(dW_ptr + col_offsets, dy * x_hat, mask=mask)
        else:
            dy_w = dy

        # 2. Compute dx in the same pass
        sum_dy_x_hat = tl.sum(dy_w * x_hat, axis=0)
        dx = rstd * (dy_w - (x_hat / N) * sum_dy_x_hat)

        # 3. Store dx
        tl.store(base_dx + col_offsets, dx, mask=mask)
    else:
        sum_dy_x_hat = 0.0
        for col_start in range(0, N, BLOCK_SIZE):
            col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
            mask = col_offsets < N
            x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(base_dy + col_offsets, mask=mask, other=0.0).to(tl.float32)
            x_hat = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)
                dy_w = dy * w
                tl.atomic_add(dW_ptr + col_offsets, dy * x_hat, mask=mask)
            else:
                dy_w = dy
            sum_dy_x_hat += tl.sum(dy_w * x_hat, axis=0)

        for col_start in range(0, N, BLOCK_SIZE):
            col_offsets = col_start + tl.arange(0, BLOCK_SIZE)
            mask = col_offsets < N
            x = tl.load(base_x + col_offsets, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(base_dy + col_offsets, mask=mask, other=0.0).to(tl.float32)
            x_hat = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + col_offsets, mask=mask, other=1.0).to(tl.float32)
                dy_w = dy * w
            else:
                dy_w = dy
            dx = rstd * (dy_w - (x_hat / N) * sum_dy_x_hat)
            tl.store(base_dx + col_offsets, dx, mask=mask)


def _resolve_sm_count(x: torch.Tensor, cfg: dict[str, Any]) -> int:
    sm_count = cfg.get("sm_count")
    if sm_count is not None:
        return max(1, int(sm_count))
    if x.is_cuda:
        return max(1, int(torch.cuda.get_device_properties(x.device).multi_processor_count))
    return max(1, int(os.cpu_count() or 1))


def rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    config: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch Triton forward kernel for RMSNorm (standard or persistent variant)."""
    M, N = x.shape
    y = torch.empty_like(x)
    rstd = torch.empty((M,), dtype=torch.float32, device=x.device)

    cfg = config or {}
    default_block = min(triton.next_power_of_2(N), 8192)
    BLOCK_SIZE = int(cfg.get("BLOCK_SIZE", default_block))
    num_warps = int(cfg.get("num_warps", _determine_num_warps(BLOCK_SIZE)))
    variant = cfg.get("variant", "default")
    single_pass = BLOCK_SIZE >= N

    if variant == "persistent":
        # Launch persistent thread blocks looping over rows
        sm_count = _resolve_sm_count(x, cfg)
        num_programs = min(M, max(1, sm_count * 2))
        grid = (num_programs,)
        _rms_norm_fwd_persistent_kernel[grid](
            x,
            y,
            weight if weight is not None else x,
            rstd,
            x.stride(0),
            y.stride(0),
            M,
            N,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_WEIGHT=(weight is not None),
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )
    else:
        grid = (M,)
        _rms_norm_fwd_kernel[grid](
            x,
            y,
            weight if weight is not None else x,
            rstd,
            x.stride(0),
            y.stride(0),
            N,
            eps,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_WEIGHT=(weight is not None),
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )
    return y, rstd


def rms_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch Triton backward kernel for RMSNorm.

    ``dW`` accumulation uses ``float32`` ``tl.atomic_add`` across rows, which
    is safe from race corruption but may exhibit nondeterministic floating-point
    rounding across runs.
    """
    M, N = x.shape
    dx = torch.empty_like(x)
    dw = torch.zeros_like(weight, dtype=torch.float32) if weight is not None else None

    BLOCK_SIZE = min(triton.next_power_of_2(N), 8192)
    num_warps = _determine_num_warps(BLOCK_SIZE)
    single_pass = BLOCK_SIZE >= N

    grid = (M,)
    _rms_norm_bwd_kernel[grid](
        dy,
        x,
        weight if weight is not None else x,
        rstd,
        dx,
        dw if dw is not None else x,
        dy.stride(0),
        x.stride(0),
        dx.stride(0),
        N,
        BLOCK_SIZE=BLOCK_SIZE,
        HAS_WEIGHT=(weight is not None),
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )

    if dw is not None:
        dw = dw.to(weight.dtype)

    return dx, dw
