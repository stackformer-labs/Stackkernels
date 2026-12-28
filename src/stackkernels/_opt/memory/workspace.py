"""Reusable buffers for attention: LSE and backward delta."""

import torch


def allocate_lse_buffer(
    batch_size: int,
    num_heads: int,
    seqlen: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate log-sum-exp buffer of shape (B, H, S) in float32."""
    return torch.empty((batch_size, num_heads, seqlen), dtype=torch.float32, device=device)


def allocate_delta_buffer(
    batch_size: int,
    num_heads: int,
    seqlen: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate backward delta buffer D = sum(dO * O) of shape (B, H, S) in float32."""
    return torch.empty((batch_size, num_heads, seqlen), dtype=torch.float32, device=device)


__all__ = [
    "allocate_lse_buffer",
    "allocate_delta_buffer",
]
