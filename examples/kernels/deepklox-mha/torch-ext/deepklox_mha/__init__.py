import torch

from ._ops import ops


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
        raise ValueError("q, k and v must be on the same XPU device")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("this build requires BF16 q, k and v")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128:
        raise ValueError("q, k and v must have the same [batch, sequence, heads, 128] shape")

    batch, sequence, heads, head_dim = q.shape
    cu_seqlens = torch.arange(
        0, (batch + 1) * sequence, sequence, dtype=torch.int32, device=q.device
    )
    query = ops.probe(q).reshape(batch * sequence, heads, head_dim).contiguous()
    key = k.reshape(batch * sequence, heads, head_dim).contiguous()
    value = v.reshape(batch * sequence, heads, head_dim).contiguous()
    output = ops.mha_prefill(
        query, key, value, cu_seqlens, cu_seqlens, sequence, sequence, causal=causal
    )
    return output.reshape(batch, sequence, heads, head_dim)


__all__ = ["attention"]