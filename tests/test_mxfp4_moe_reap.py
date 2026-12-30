"""Unit tests for OCP MXFP4 MoE Multi-Domain REAP and Scale-Free Hetero-REAP DP allocation."""

import torch

from src.method.mxfp4_moe_reap import (
    build_mxfp4_byte_lut,
    dequant_mxfp4,
    select_reap_multi_domain_experts,
    solve_hetero_moe_dp,
)


def test_mxfp4_dequant_exact_values():
    # Low nibble 0x2 -> +1.0, High nibble 0xB -> -1.5 (index 11 in E2M1 LUT)
    byte_val = (11 << 4) | 2
    packed = torch.full((2, 4, 16), byte_val, dtype=torch.uint8)
    # E8M0 exponent 128 -> scale 2^(128 - 127) = 2.0
    scales = torch.full((2, 4, 1), 128, dtype=torch.uint8)
    lut = build_mxfp4_byte_lut("cpu")
    out = dequant_mxfp4(packed, scales, lut, dtype=torch.float32)
    assert out.shape == (2, 4, 32)
    assert torch.allclose(out[..., 0::2], torch.full_like(out[..., 0::2], 2.0))
    assert torch.allclose(out[..., 1::2], torch.full_like(out[..., 1::2], -3.0))


def test_multi_domain_reap_preserves_domain_specialists():
    reap_tot = torch.linspace(1.0, 64.0, steps=64, dtype=torch.float64)
    reap_dom = torch.ones((4, 64), dtype=torch.float64)
    # Make expert 0 & 1 exclusive specialists for low-token-count domain 1 (tool_calling)
    reap_dom[1, :] = 0.01
    reap_dom[1, 0] = 50.0
    reap_dom[1, 1] = 40.0
    keep = select_reap_multi_domain_experts(reap_tot, reap_dom, target_k=24, domain_specialist_reserve_per_dom=2)
    assert keep.shape == (24,)
    assert torch.equal(keep, keep.sort().values)
    assert 0 in keep.tolist() and 1 in keep.tolist()


def test_solve_hetero_moe_dp_conserves_exact_budget_and_reduces_kl():
    grid = (120, 136, 160, 184, 200)
    profiles = []
    # Blocks 0, 1 are high-sensitivity (*E-like); blocks 2, 3 are low-sensitivity (ME-like)
    sensitivities = [0.090, 0.080, 0.015, 0.012]
    for kl_ref in sensitivities:
        curve = {str(k): round((160.0 / float(k)) ** 1.4, 6) for k in grid}
        profiles.append({
            "exact_leave1_kl_160": kl_ref,
            "owl_weight": 1.0,
            "val_write_mse_curve": curve,
        })
    sol = solve_hetero_moe_dp(profiles, k_grid=grid, target_avg_experts=160, step_unit=8)
    alloc = sol["moe_allocations"]
    assert len(alloc) == 4
    assert sum(alloc) == 4 * 160
    assert alloc[0] > 160 and alloc[1] > 160
    assert alloc[2] < 160 and alloc[3] < 160
    assert sol["pred_cal_kl_hetero"] < sol["pred_cal_kl_uniform"]
