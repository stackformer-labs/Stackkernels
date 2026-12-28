"""chooses Triton or _reference"""

import torch
from stackkernels._options import get_backend


def should_use_triton(tensor: torch.Tensor) -> bool:
    """Determine whether to use Triton kernel or eager PyTorch reference."""
    backend = get_backend()

    if backend == "reference":
        return False

    # Native BF16 Triton kernels require Ampere (sm80) or newer; fall back on older GPUs (e.g. T4 sm75)
    if tensor.is_cuda and tensor.dtype == torch.bfloat16:
        if torch.cuda.get_device_capability(tensor.device) < (8, 0):
            return False

    if backend == "triton":
        # Force Triton if requested
        return True

    # 'auto' backend: use Triton on CUDA GPUs, PyTorch reference on CPU
    if tensor.is_cuda:
        return True

    return False
