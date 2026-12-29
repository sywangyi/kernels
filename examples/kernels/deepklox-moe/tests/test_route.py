from pathlib import Path

import pytest
import torch


def test_import():
    import kernels

    build_dir = Path(__file__).resolve().parents[1] / "build"
    if not any(build_dir.glob("*/metadata.json")):
        pytest.fail(f"No local DeepKLOX build variant at {build_dir}; run the local_install build target before testing")
    kernel = kernels.get_local_kernel(build_dir)
    assert callable(kernel.route)
    assert callable(kernel.ops.moe_softmax_topk)


def test_route():
    if not torch.xpu.is_available():
        pytest.skip("requires an Intel XPU with DeepKLOX MoE support")

    import kernels

    build_dir = Path(__file__).resolve().parents[1] / "build"
    if not any(build_dir.glob("*/metadata.json")):
        pytest.fail(f"No local DeepKLOX build variant at {build_dir}; run the local_install build target before testing")
    kernel = kernels.get_local_kernel(build_dir)
    torch.manual_seed(0)
    gating_output = torch.randn(17, 32, device="xpu", dtype=torch.float32)

    weights, indices = kernel.route(gating_output, topk=4)
    expected_values, expected_indices = torch.topk(gating_output, 4, dim=-1)
    torch.testing.assert_close(weights, torch.softmax(expected_values, dim=-1), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(indices, expected_indices.to(torch.int32), rtol=0, atol=0)