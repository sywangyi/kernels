import torch

from ._ops import ops


def route(gating_output: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    if gating_output.device.type != "xpu":
        raise ValueError("gating_output must be on XPU")
    if gating_output.dtype != torch.float32 or gating_output.ndim != 2:
        raise ValueError("gating_output must have shape [tokens, experts] and dtype float32")
    if not 1 <= topk <= gating_output.shape[-1]:
        raise ValueError("topk must be between 1 and the number of experts")

    shape = (gating_output.shape[0], topk)
    weights = torch.empty(shape, dtype=torch.float32, device=gating_output.device)
    indices = torch.empty(shape, dtype=torch.int32, device=gating_output.device)
    ops.moe_softmax_topk(weights, indices, ops.probe(gating_output))
    return weights, indices


__all__ = ["route"]