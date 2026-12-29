"""Round activations without replacing floating-point matrix multiplication."""

from __future__ import annotations

import torch
from torch import Tensor

FORMATS = ("bf16", "e4m3fn", "e5m2")
SCALINGS = ("tensor", "row")


def fake_quantize(x: Tensor, format: str, *, scaling: str = "tensor") -> Tensor:
    """Round a dense FP32 input and pass the incoming gradient through unchanged.

    FP8 uses a dynamic scale for the entire input or for each vector along
    the last dimension. BF16 always uses an unscaled cast. All formats return
    FP32. The zero group is mapped to zero without dividing by zero.
    """
    if format not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    if scaling not in SCALINGS:
        raise ValueError(f"scaling must be one of {SCALINGS}")
    if not isinstance(x, Tensor) or x.dtype != torch.float32 or x.layout != torch.strided:
        raise TypeError("expected a dense FP32 activation")
    if x.device.type not in ("cpu", "cuda"):
        raise ValueError("use CPU or CUDA tensors")
    if x.numel() == 0:
        return x.clone()

    value = x.detach()
    if not torch.isfinite(value).all():
        raise ValueError("activation contains NaN or infinity")
    if format == "bf16":
        rounded = value.bfloat16().float()
    else:
        dtype = torch.float8_e4m3fn if format == "e4m3fn" else torch.float8_e5m2
        limit = torch.finfo(dtype).max
        peak = value.abs().amax(dim=-1, keepdim=True) if scaling == "row" else value.abs().amax()
        # Normalize before multiplying by the FP8 limit so a very small
        # peak cannot cause the reciprocal scale to overflow.
        safe_peak = torch.where(peak == 0, 1.0, peak)
        normalized = (value / safe_peak * limit).clamp(-limit, limit)
        rounded = normalized.to(dtype).float() / limit * safe_peak
    if not torch.isfinite(rounded).all():
        raise ValueError(f"{format} rounding produced a non-finite activation")

    # Exact forward value even when a small nonzero input rounds to zero.
    # Only the identity path participates in autograd, never the dynamic scale.
    return rounded + (x - value)
