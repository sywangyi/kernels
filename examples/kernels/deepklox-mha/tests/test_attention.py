from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize("causal", [False, True])
def test_attention(causal):
    if not torch.xpu.is_available():
        pytest.skip("requires an Intel XPU with DeepKLOX MHA support")

    import kernels

    build_dir = Path(__file__).resolve().parents[1] / "build"
    if not any(build_dir.glob("*/metadata.json")):
        pytest.fail(f"No local DeepKLOX build variant at {build_dir}; run the local_install build target before testing")
    kernel = kernels.get_local_kernel(build_dir)
    torch.manual_seed(0)
    query = torch.randn(1, 128, 4, 128, device="xpu", dtype=torch.bfloat16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    actual = kernel.attention(query, key, value, causal=causal)
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2).float(),
        key.transpose(1, 2).float(),
        value.transpose(1, 2).float(),
        is_causal=causal,
    ).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, atol=3e-2, rtol=3e-2)