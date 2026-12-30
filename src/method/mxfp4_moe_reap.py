"""Streaming OCP MXFP4 MoE Expert Pruning (Multi-Domain REAP + Non-Uniform Hetero-REAP DP).

Implements:
  * Lossless OCP MXFP4 (E2M1 + UE8M0 block-32) dequantization for calibration scoring
    while preserving surviving experts' raw packed uint8 weights + scales byte-for-byte.
  * Multi-domain debiased REAP (`select_reap_multi_domain_experts`), preventing low
    assistant-token-density domains (e.g., tool-calling schemas) from being starved by
    long-chain reasoning or prose tokens, with per-domain specialist reservation.
  * Scale-free nonlinear Dynamic Programming (`solve_hetero_moe_dp`) for hybrid
    attention/SSM-MoE architectures (e.g., GDP DeltaNet `ME` + DSA MQA `*E` blocks),
    allocating an exact global expert budget ``sum_b K_b = B * K_avg`` from leave-one-block
    final-logit KL sensitivities and empirical per-block distortion curves.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch


MXFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

DEFAULT_HETERO_K_GRID = (120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 208, 224, 240, 256)


@torch.no_grad()
def build_mxfp4_byte_lut(device: torch.device | str = "cpu") -> torch.Tensor:
    """Return a [256, 2] float32 lookup table mapping packed uint8 -> (low_nibble, high_nibble)."""
    dev = torch.device(device)
    e2m1 = torch.tensor(MXFP4_E2M1_LUT, device=dev, dtype=torch.float32)
    idx = torch.arange(256, device=dev, dtype=torch.long)
    return torch.stack((e2m1[idx & 0x0F], e2m1[(idx >> 4) & 0x0F]), dim=-1)


@torch.no_grad()
def dequant_mxfp4(
    packed_u8: torch.Tensor,
    scale_e8m0_u8: torch.Tensor,
    byte_lut: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize OCP MXFP4 packed uint8 [..., rows, cols//2] + E8M0 scale [..., rows, cols//32]."""
    if byte_lut is None:
        byte_lut = build_mxfp4_byte_lut(packed_u8.device)
    orig_prefix = packed_u8.shape[:-1]
    cols = packed_u8.shape[-1] * 2
    if cols % 32 != 0:
        raise ValueError(f"MXFP4 requires inner dimension ({cols}) divisible by 32.")
    n_blocks = cols // 32
    vals = byte_lut[packed_u8.to(torch.long)].reshape(*orig_prefix, n_blocks, 32)
    scales = torch.ldexp(
        torch.ones_like(scale_e8m0_u8, dtype=torch.float32),
        scale_e8m0_u8.to(torch.int32) - 127,
    ).unsqueeze(-1)
    return (vals * scales).reshape(*orig_prefix, cols).to(dtype)


@torch.no_grad()
def select_reap_multi_domain_experts(
    reap_tot: torch.Tensor,
    reap_dom: Optional[torch.Tensor],
    target_k: int,
    domain_specialist_reserve_per_dom: int = 12,
    domain_weights: Optional[Sequence[float]] = (0.32, 0.12, 0.24, 0.32),
) -> torch.Tensor:
    """Select `target_k` sorted expert indices using global REAP + domain-balanced REAP mass."""
    num_experts = int(reap_tot.numel())
    if target_k <= 0 or target_k > num_experts:
        raise ValueError(f"target_k ({target_k}) must be in [1, {num_experts}].")

    if reap_dom is None:
        return torch.topk(reap_tot, k=target_k, largest=True, sorted=False).indices.sort().values

    n_dom = int(reap_dom.shape[0])
    dom_sums = reap_dom.sum(dim=1, keepdim=True).clamp(min=1e-12)
    dom_normed = reap_dom / dom_sums

    if domain_weights is not None and len(domain_weights) == n_dom:
        dw_t = torch.tensor(domain_weights, device=reap_dom.device, dtype=torch.float64)
        dw_t = dw_t / dw_t.sum().clamp(min=1e-12)
        dom_mix = (dom_normed * dw_t.unsqueeze(1)).sum(dim=0)
    else:
        dw_t = torch.full((n_dom,), 1.0 / max(n_dom, 1), device=reap_dom.device, dtype=torch.float64)
        dom_mix = dom_normed.mean(dim=0)

    balanced_score = 0.45 * (reap_tot / reap_tot.sum().clamp(min=1e-12)) + 0.55 * dom_mix

    chosen = set()
    for dm in range(n_dom):
        scaled_res = max(1, int(round(target_k * float(dw_t[dm].item()) * 0.36)))
        base_res = min(domain_specialist_reserve_per_dom, target_k // max(n_dom, 1))
        res_k = min(max(base_res, scaled_res), target_k // max(n_dom, 1))
        if res_k > 0:
            top_d = torch.topk(dom_normed[dm], k=res_k, largest=True).indices.tolist()
            chosen.update(top_d)

    for eid in torch.argsort(balanced_score, descending=True).tolist():
        if len(chosen) >= target_k:
            break
        chosen.add(eid)

    keep = sorted(chosen)[:target_k]
    return torch.tensor(keep, device=reap_tot.device, dtype=torch.long)


def solve_hetero_moe_dp(
    block_profiles: Sequence[Dict[str, Any]],
    k_grid: Sequence[int] = DEFAULT_HETERO_K_GRID,
    target_avg_experts: int = 160,
    step_unit: int = 8,
    l2_waterfill_alpha: float = 0.35,
    ref_k_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Globally optimal scale-free dynamic programming solver for non-uniform MoE expert counts.

    Each entry in ``block_profiles`` provides:
      * ``exact_leave1_kl_160`` (or ``exact_leave1_kl``): single-block final-logit KL sensitivity
      * ``val_write_mse_curve``: dict mapping ``str(K) -> residual distortion E_b(K)``
      * ``owl_weight`` (optional, default 1.0): activation outlier kurtosis factor
    """
    n_moe = len(block_profiles)
    if n_moe == 0:
        raise ValueError("block_profiles must be non-empty.")

    ref_key = ref_k_key or str(target_avg_experts)
    total_budget = n_moe * target_avg_experts
    if total_budget % step_unit != 0 or any(int(k) % step_unit != 0 for k in k_grid):
        raise ValueError(f"target budget ({total_budget}) and all k_grid entries must be multiples of {step_unit}.")
    target_units = total_budget // step_unit

    raw_kls = [
        float(bp.get("exact_leave1_kl_160", bp.get("exact_leave1_kl", 1.0)))
        for bp in block_profiles
    ]
    mean_kl_ref = max(sum(raw_kls) / max(n_moe, 1), 1e-6)
    cal_kl_at_ref: List[float] = []
    for bp, kl_raw in zip(block_profiles, raw_kls):
        kl_b = 0.85 * max(kl_raw, 1e-6) + 0.15 * mean_kl_ref
        owl_w = float(bp.get("owl_weight", 1.0))
        cal_kl_at_ref.append(owl_w * kl_b)
    mean_c_ref = max(sum(cal_kl_at_ref) / max(len(cal_kl_at_ref), 1), 1e-8)

    dp = [1e30] * (target_units + 1)
    dp[0] = 0.0
    back: List[List[int]] = [[-1] * (target_units + 1) for _ in range(n_moe)]

    grid_list = sorted(int(k) for k in k_grid)
    for b_i, (bp, c_ref_b) in enumerate(zip(block_profiles, cal_kl_at_ref)):
        curve = bp["val_write_mse_curve"]
        e_ref_b = max(float(curve[ref_key]), 1e-8)
        new_dp = [1e30] * (target_units + 1)
        k_costs = []
        for k in grid_list:
            c_bk = c_ref_b * (float(curve[str(k)]) / e_ref_b)
            obj_bk = c_bk + l2_waterfill_alpha * (c_bk * c_bk) / mean_c_ref
            k_costs.append((k // step_unit, k, obj_bk))

        for u_prev in range(target_units + 1):
            if dp[u_prev] >= 1e29:
                continue
            base_v = dp[u_prev]
            for ku, k_val, cost_bk in k_costs:
                u_next = u_prev + ku
                if u_next <= target_units:
                    cand = base_v + cost_bk
                    if cand < new_dp[u_next]:
                        new_dp[u_next] = cand
                        back[b_i][u_next] = k_val
        dp = new_dp

    if dp[target_units] >= 1e29:
        raise RuntimeError(f"Infeasible DP budget target_units={target_units} on grid={grid_list}")

    alloc_moe: List[int] = [0] * n_moe
    cur_u = target_units
    for b_i in range(n_moe - 1, -1, -1):
        kv = back[b_i][cur_u]
        if kv <= 0:
            raise RuntimeError("DP backpointer reconstruction failed.")
        alloc_moe[b_i] = kv
        cur_u -= kv // step_unit
    if cur_u != 0 or sum(alloc_moe) != total_budget:
        raise RuntimeError("DP total budget conservation violated.")

    unif_c_sum = 0.0
    het_c_sum = 0.0
    unif_obj_sum = 0.0
    het_obj_sum = 0.0
    for b_i, (bp, c_ref_b) in enumerate(zip(block_profiles, cal_kl_at_ref)):
        e_ref_b = max(float(bp["val_write_mse_curve"][ref_key]), 1e-8)
        c_u = c_ref_b
        c_h = c_ref_b * (float(bp["val_write_mse_curve"][str(alloc_moe[b_i])]) / e_ref_b)
        unif_c_sum += c_u
        het_c_sum += c_h
        unif_obj_sum += c_u + l2_waterfill_alpha * (c_u * c_u) / mean_c_ref
        het_obj_sum += c_h + l2_waterfill_alpha * (c_h * c_h) / mean_c_ref

    return {
        "k_grid": grid_list,
        "target_avg_experts": target_avg_experts,
        "total_experts_budget": total_budget,
        "moe_allocations": alloc_moe,
        "min_experts": min(alloc_moe),
        "max_experts": max(alloc_moe),
        "pred_cal_kl_uniform": round(unif_c_sum, 5),
        "pred_cal_kl_hetero": round(het_c_sum, 5),
        "pred_cal_kl_reduction_pct": round(100.0 * (1.0 - het_c_sum / max(unif_c_sum, 1e-12)), 2),
        "pred_waterfill_obj_reduction_pct": round(100.0 * (1.0 - het_obj_sum / max(unif_obj_sum, 1e-12)), 2),
    }
