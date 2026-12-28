"""Chunked Linear + Cross Entropy forward and backward.

Avoids materializing the full (M, V) logits tensor in global memory by chunking
over the token (M) dimension with ``torch.matmul`` and running Triton
online-softmax cross-entropy kernels on each chunk.
"""

KERNEL_REV = 1

import torch

from stackkernels._core.loss.cross_entropy import cross_entropy_bwd, cross_entropy_fwd


def fused_linear_cross_entropy_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch chunked linear + Triton online-softmax cross entropy forward.

    Chunks over tokens M using ``torch.matmul`` to avoid materializing full
    ``(M, V)`` logits in memory, then runs ``cross_entropy_fwd`` per chunk.

    Args:
        x: Input tensor (M, K).
        weight: Weight tensor (V, K).
        target: Target tensor (M,).
        bias: Optional bias tensor (V,).
        ignore_index: Index to ignore.
        label_smoothing: Label smoothing factor.
        chunk_size: Token chunk size.

    Returns:
        tuple (loss_per_token, lse)
    """
    M, K = x.shape
    V = weight.shape[0]

    loss = torch.empty((M,), dtype=torch.float32, device=x.device)
    lse = torch.empty((M,), dtype=torch.float32, device=x.device)

    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        x_c = x[start:end]
        target_c = target[start:end]

        # Compute chunk logits (avoids full M x V materialization)
        logits_c = torch.matmul(x_c, weight.t())
        if bias is not None:
            logits_c += bias

        loss_c, lse_c = cross_entropy_fwd(
            logits_c,
            target_c,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        loss[start:end] = loss_c
        lse[start:end] = lse_c

    return loss, lse


def fused_linear_cross_entropy_bwd(
    dloss: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    lse: torch.Tensor,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    scale_grad: float = 1.0,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Launch chunked linear + Triton cross entropy backward.

    Computes dx, dweight, and dbias by chunking tokens M, avoiding materialization
    of full (M, V) gradient tensor in memory. Accumulates ``dweight`` and
    ``dbias`` in ``float32`` across chunks before casting back to parameter dtypes.

    Returns:
        tuple (dx, dweight, dbias)
    """
    M, K = x.shape

    dx = torch.empty_like(x)
    dweight_acc = torch.zeros_like(weight, dtype=torch.float32)
    dbias_acc = torch.zeros_like(bias, dtype=torch.float32) if bias is not None else None

    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        x_c = x[start:end]
        target_c = target[start:end]
        lse_c = lse[start:end]

        if dloss.numel() == 1:
            dloss_c = dloss
        else:
            dloss_c = dloss[start:end]

        # Recompute logits for this chunk
        logits_c = torch.matmul(x_c, weight.t())
        if bias is not None:
            logits_c += bias

        # Compute dlogits for this chunk
        dlogits_c = cross_entropy_bwd(
            dloss_c,
            logits_c,
            target_c,
            lse_c,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            scale_grad=scale_grad,
        )

        # dx chunk = dlogits_c @ weight
        dx[start:end] = torch.matmul(dlogits_c.to(weight.dtype), weight)

        # Accumulate dweight and dbias in float32 across chunks
        dlogits_f32 = dlogits_c.to(torch.float32)
        dweight_acc.addmm_(dlogits_f32.t(), x_c.to(torch.float32))

        if dbias_acc is not None:
            dbias_acc.add_(dlogits_f32.sum(dim=0))

    dweight = dweight_acc.to(weight.dtype)
    dbias = dbias_acc.to(bias.dtype) if dbias_acc is not None else None
    return dx, dweight, dbias


__all__ = [
    "fused_linear_cross_entropy_fwd",
    "fused_linear_cross_entropy_bwd",
]
