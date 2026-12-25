"""Closed-form MoE Ridge Reconstruction for REAP Expert Pruning.

Compensates surviving experts' ``down_proj`` (``w2``) weights in closed form
without backpropagation so that the pruned MoE block output matches the original
unpruned MoE block output on calibration tokens:

    E_t = y_full(x_t) - y_pruned(x_t)
    min_{dW_{2,s}} sum_t || sum_{s in S(t)} w_{t,s} dW_{2,s} a_{t,s} - E_t ||_2^2
                   + sum_s lambda_s || dW_{2,s} ||_F^2

Key design features:
  * Exact preservation anchors: unharmed tokens (where all top-k experts survived
    so E_t == 0) still accumulate into each expert's Gram matrix H_s, forcing
    updates into directions orthogonal to undamaged representations.
  * Held-out sequence-level validation split (80/20) selects optimal damping
    lambda and exact closed-form joint step scale alpha* per layer.
  * Per-expert quantization-aware acceptance gate for native NVFP4 / MXFP8
    checkpoints (e.g., Inkling-2-Mini): every candidate expert is packed and
    unpacked in its native format and accepted ONLY if it strictly reduces
    held-out validation MoE MSE after quantization; rejected experts keep their
    bit-exact original packed bytes.
  * Low-memory layer-streaming path for Inkling2Loop checkpoints (<8 GB RAM,
    <7 GB VRAM) that never materializes all 24 BF16 expert layers at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import types
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.method.moe_locate import MoEExpertsKind, ResolvedMoELayer, find_moe_layers
from src.method.moe_prune import _apply_fused_gate, _extract_batch_tensors
from src.method.reconstruct import _damped_cholesky


E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


# ---------------------------------------------------------------------------
# Native MXFP8 & NVFP4 Codecs (exact match to HF Inkling2Loop / vLLM Humming)
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_mxfp8(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack [E, R, C] tensor into MXFP8 (float8_e4m3fn + uint8 power-of-2 block-32 scales)."""
    e, r, c = w_bf16.shape
    wf = w_bf16.float().view(e, r, c // 32, 32)
    bmax = wf.abs().amax(dim=-1).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(bmax / 448.0)).clamp(-126, 127)
    u8_scale = (exp + 127).to(torch.uint8)
    s = torch.exp2(u8_scale.float() - 127.0)[..., None]
    w_fp8 = (wf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(e, r, c).contiguous()
    return w_fp8, u8_scale.contiguous()


@torch.no_grad()
def dequant_mxfp8(
    w_fp8: torch.Tensor,
    u8_scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    e, r, c = w_fp8.shape
    vals = w_fp8.float().view(e, r, c // 32, 32) * torch.exp2(u8_scale.float() - 127.0)[..., None]
    return vals.reshape(e, r, c).to(dtype)


@torch.no_grad()
def pack_nvfp4(
    w_bf16: torch.Tensor,
    denominator: float | torch.Tensor = 2688.0,
    orig_amax: Optional[torch.Tensor] = None,
    experts_per_chunk: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [E, R, C] tensor into NVFP4 (uint8 nibble pairs, FP8 block-16 scales, FP32 amax)."""
    e, r, c = w_bf16.shape
    dev = w_bf16.device
    pos = torch.tensor(E2M1_POS, device=dev, dtype=torch.float32)
    denom = float(denominator.item()) if torch.is_tensor(denominator) else float(denominator)

    packed = torch.empty((e, r, c // 2), dtype=torch.uint8, device=dev)
    s_fp8 = torch.empty((e, r, c // 16), dtype=torch.float8_e4m3fn, device=dev)
    amax_out = torch.empty((e,), dtype=torch.float32, device=dev)

    for start in range(0, e, experts_per_chunk):
        end = min(e, start + experts_per_chunk)
        wf = w_bf16[start:end].float().view(end - start, r, c // 16, 16)
        new_amax = wf.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)
        if orig_amax is not None:
            amax = torch.maximum(orig_amax[start:end].to(dev).float(), new_amax)
        else:
            amax = new_amax
        amax_out[start:end] = amax
        ef = (amax / denom)[:, None, None]

        bmax = wf.abs().amax(dim=-1)
        sc = (bmax / (6.0 * ef).clamp(min=1e-12)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        s_fp8[start:end] = sc
        eff_s = (sc.float() * ef).clamp(min=1e-12)[..., None]
        q = wf / eff_s
        neg = q < 0
        idx = (q.abs()[..., None] - pos).abs().argmin(dim=-1).to(torch.uint8)
        codes = (idx | (neg.to(torch.uint8) << 3)).reshape(end - start, r, c // 2, 2)
        packed[start:end] = codes[..., 0] | (codes[..., 1] << 4)
        del wf, bmax, sc, eff_s, q, neg, idx, codes

    return packed.contiguous(), s_fp8.contiguous(), amax_out.contiguous()


@torch.no_grad()
def dequant_nvfp4(
    packed: torch.Tensor,
    s_fp8: torch.Tensor,
    amax: torch.Tensor,
    denominator: float | torch.Tensor = 2688.0,
    dtype: torch.dtype = torch.bfloat16,
    experts_per_chunk: int = 8,
) -> torch.Tensor:
    e, r, half_c = packed.shape
    c = half_c * 2
    dev = packed.device
    denom = float(denominator.item()) if torch.is_tensor(denominator) else float(denominator)
    e2m1 = torch.tensor(E2M1_VALUES, device=dev, dtype=torch.float32)
    byte_lut = torch.arange(256, device=dev)
    b2v = torch.stack((e2m1[byte_lut & 0xF], e2m1[byte_lut >> 4]), dim=-1)
    out = torch.empty((e, r, c), dtype=dtype, device=dev)
    for start in range(0, e, experts_per_chunk):
        end = min(e, start + experts_per_chunk)
        ef = (amax[start:end].to(dev).float() / denom)[:, None, None, None]
        vals = b2v[packed[start:end].to(torch.uint8).long()].view(end - start, r, c // 16, 16)
        vals = vals * s_fp8[start:end].float()[..., None] * ef
        out[start:end] = vals.reshape(end - start, r, c).to(dtype)
        del vals
    return out


def deinterleave_dim1(tensor: torch.Tensor) -> torch.Tensor:
    """Exact match to HF transformers Interleave(dim=1) used on Inkling2Loop w13_weight."""
    shape = list(tensor.shape)
    shape[1:2] = [shape[1] // 2, 2]
    return tensor.reshape(shape).transpose(1, 2).reshape(tensor.shape).contiguous()


# ---------------------------------------------------------------------------
# Report Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class MoELayerReconstructReport:
    layer_idx: int
    kept_experts: int
    accepted_experts: int
    quant_mode: str
    best_damping: float
    best_alpha: float
    val_tokens: int
    val_mse_before: float
    val_mse_bf16: float
    val_mse_after: float
    val_rel_err_before: float
    val_rel_err_after: float
    mean_rel_dw: float

    @property
    def mse_reduction_pct(self) -> float:
        if self.val_mse_before <= 1e-18:
            return 0.0
        return 100.0 * (1.0 - self.val_mse_after / self.val_mse_before)


@dataclass
class MoEReconstructResult:
    w2_bf16_by_layer: Dict[int, torch.Tensor] = field(default_factory=dict)
    tensor_overrides: Dict[str, torch.Tensor] = field(default_factory=dict)
    reports: List[MoELayerReconstructReport] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Core Per-Layer Closed-Form MoE Ridge Solver + Quantization-Aware Gate
# ---------------------------------------------------------------------------
@torch.no_grad()
def solve_moe_layer_ridge(
    layer_idx: int,
    orig_w2: torch.Tensor,
    h_mats: torch.Tensor,
    g_mats: torch.Tensor,
    train_counts: torch.Tensor,
    val_a_by_expert: List[torch.Tensor],
    val_w_by_expert: List[torch.Tensor],
    val_tok_by_expert: List[torch.Tensor],
    val_err: torch.Tensor,
    val_y_full_sq: float,
    damping_grid: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0),
    min_tokens: int = 32,
    rho_max: float = 0.25,
    quant_mode: str = "none",
    orig_packed_w2: Optional[Dict[str, torch.Tensor]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], MoELayerReconstructReport]:
    """Solve per-expert closed-form Ridge compensation for one MoE layer.

    Parameters
    ----------
    orig_w2:
        Original surviving experts' down_proj weights ``[K, D, I]`` (CPU or GPU).
    h_mats:
        Per-expert weighted Gram matrices ``[K, I, I]`` float32 on CPU/GPU.
    g_mats:
        Per-expert weighted cross-moments ``[K, I, D]`` float32 on CPU/GPU.
    train_counts:
        Number of training tokens routed to each surviving expert ``[K]``.
    val_a_by_expert, val_w_by_expert, val_tok_by_expert:
        Length-K lists of held-out validation activations ``[n_s, I]``, weights ``[n_s]``,
        and token indices ``[n_s]`` into ``val_err``.
    val_err:
        Exact validation pruning error ``y_full - y_pruned`` of shape ``[T_val, D]``.
    val_y_full_sq:
        Sum of squared norms ``||y_full||_F^2`` on validation tokens for relative error reporting.
    quant_mode:
        One of ``"none"`` (BF16/FP16), ``"mxfp8"``, or ``"nvfp4"``.
    orig_packed_w2:
        For quantized modes, dict containing the already-sliced original packed tensors
        (``weight``, ``scale``, and for nvfp4 ``amax``, ``denominator``) so rejected
        experts preserve their bit-exact original bytes.
    """
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    k_experts, d_out, d_in = orig_w2.shape
    t_val = int(val_err.shape[0])

    val_err_dev = val_err.to(device=dev, dtype=torch.float32)
    base_se = float(val_err_dev.pow(2).sum().item())
    base_mse = base_se / max(t_val * d_out, 1)
    base_rel = (base_se ** 0.5) / ((max(val_y_full_sq, 1e-18)) ** 0.5)

    if t_val == 0 or base_se <= 1e-18:
        rep = MoELayerReconstructReport(
            layer_idx=layer_idx,
            kept_experts=k_experts,
            accepted_experts=0,
            quant_mode=quant_mode,
            best_damping=0.0,
            best_alpha=0.0,
            val_tokens=t_val,
            val_mse_before=base_mse,
            val_mse_bf16=base_mse,
            val_mse_after=base_mse,
            val_rel_err_before=base_rel,
            val_rel_err_after=base_rel,
            mean_rel_dw=0.0,
        )
        return orig_w2.clone(), {}, rep

    orig_w2_norms = orig_w2.float().reshape(k_experts, -1).norm(dim=-1).cpu()
    eligible = [s for s in range(k_experts) if int(train_counts[s].item()) >= min_tokens]

    # Single eigendecomposition per expert evaluates all dampings in one pass (4-5x faster).
    n_damp = len(damping_grid)
    dw_by_damp = [
        torch.zeros((k_experts, d_out, d_in), dtype=torch.float32, device="cpu")
        for _ in range(n_damp)
    ]
    dy_val_by_damp = [torch.zeros_like(val_err_dev) for _ in range(n_damp)]

    for s in eligible:
        h_s = h_mats[s].to(device=dev, dtype=torch.float32)
        diag_mean = float(h_s.diagonal().mean().item())
        if float(h_s.diagonal().max().item()) <= 1e-12 or diag_mean <= 1e-12:
            continue
        g_s = g_mats[s].to(device=dev, dtype=torch.float32)
        eigvals, eigvecs = torch.linalg.eigh(h_s)
        eigvals = eigvals.clamp(min=0.0)
        g_proj = eigvecs.t() @ g_s  # [I, D]

        has_val = val_tok_by_expert[s].numel() > 0
        if has_val:
            a_v = val_a_by_expert[s].to(device=dev, dtype=torch.float32)
            w_v = val_w_by_expert[s].to(device=dev, dtype=torch.float32)
            tok_v = val_tok_by_expert[s].to(device=dev, dtype=torch.long)

        w_norm = float(orig_w2_norms[s].item())
        for d_i, damp in enumerate(damping_grid):
            lam = max(float(damp), 1e-6) * diag_mean
            dw_t = eigvecs @ (g_proj / (eigvals + lam).unsqueeze(-1))  # [I, D]
            dw_s = dw_t.t()  # [D, I]
            dw_norm = float(dw_s.norm().item())
            if rho_max > 0.0 and w_norm > 1e-8 and dw_norm > rho_max * w_norm:
                dw_s.mul_((rho_max * w_norm) / (dw_norm + 1e-12))
            dw_by_damp[d_i][s] = dw_s.cpu()
            if has_val:
                contrib = F.linear(a_v, dw_s) * w_v.unsqueeze(-1)
                dy_val_by_damp[d_i].index_add_(0, tok_v, contrib)

    best_se = base_se
    best_damping = 0.0
    best_alpha = 0.0
    best_dw: Optional[torch.Tensor] = None

    for d_i, damp in enumerate(damping_grid):
        dy_val = dy_val_by_damp[d_i]
        denom = float(dy_val.pow(2).sum().item())
        if denom <= 1e-18:
            continue
        numer = float((dy_val * val_err_dev).sum().item())
        alpha = max(0.0, min(2.0, numer / (denom + 1e-12)))
        cand_se = float((val_err_dev - alpha * dy_val).pow(2).sum().item())
        if cand_se < best_se:
            best_se = cand_se
            best_damping = float(damp)
            best_alpha = float(alpha)
            best_dw = dw_by_damp[d_i]
    del dw_by_damp, dy_val_by_damp

    bf16_mse = best_se / max(t_val * d_out, 1)

    if best_dw is None or best_alpha <= 1e-6 or best_se >= base_se:
        rep = MoELayerReconstructReport(
            layer_idx=layer_idx,
            kept_experts=k_experts,
            accepted_experts=0,
            quant_mode=quant_mode,
            best_damping=best_damping,
            best_alpha=0.0,
            val_tokens=t_val,
            val_mse_before=base_mse,
            val_mse_bf16=bf16_mse,
            val_mse_after=base_mse,
            val_rel_err_before=base_rel,
            val_rel_err_after=base_rel,
            mean_rel_dw=0.0,
        )
        return orig_w2.clone(), {}, rep

    scaled_dw = best_dw * best_alpha
    cand_w2_bf16 = (orig_w2.float().cpu() + scaled_dw).to(orig_w2.dtype)

    # Unquantized path (BF16 / FP16)
    if quant_mode == "none":
        rel_dws = [
            float(scaled_dw[s].norm().item()) / (float(orig_w2_norms[s].item()) + 1e-12)
            for s in eligible
        ]
        rep = MoELayerReconstructReport(
            layer_idx=layer_idx,
            kept_experts=k_experts,
            accepted_experts=len(eligible),
            quant_mode=quant_mode,
            best_damping=best_damping,
            best_alpha=best_alpha,
            val_tokens=t_val,
            val_mse_before=base_mse,
            val_mse_bf16=bf16_mse,
            val_mse_after=bf16_mse,
            val_rel_err_before=base_rel,
            val_rel_err_after=(best_se ** 0.5) / ((max(val_y_full_sq, 1e-18)) ** 0.5),
            mean_rel_dw=(sum(rel_dws) / max(len(rel_dws), 1)),
        )
        return cand_w2_bf16, {}, rep

    # Quantization-aware per-expert greedy validation gate (MXFP8 / NVFP4)
    assert orig_packed_w2 is not None, f"orig_packed_w2 required for quant_mode={quant_mode}"
    cand_dev = cand_w2_bf16.to(device=dev)
    if quant_mode == "mxfp8":
        p_w, p_s = pack_mxfp8(cand_dev)
        q_w2 = dequant_mxfp8(p_w, p_s, dtype=torch.float32)
        p_a = None
    elif quant_mode == "nvfp4":
        p_w, p_s, p_a = pack_nvfp4(
            cand_dev,
            denominator=orig_packed_w2["denominator"],
            orig_amax=orig_packed_w2["amax"],
        )
        q_w2 = dequant_nvfp4(
            p_w, p_s, p_a, denominator=orig_packed_w2["denominator"], dtype=torch.float32
        )
    else:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    p_w_cpu = p_w.cpu()
    p_s_cpu = p_s.cpu()
    p_a_cpu = p_a.cpu() if p_a is not None else None
    dw_q_all = (q_w2 - orig_w2.to(device=dev, dtype=torch.float32)).cpu()
    del cand_dev, p_w, p_s, p_a, q_w2

    out_w = orig_packed_w2["weight"].clone()
    out_s = orig_packed_w2["scale"].clone()
    out_a = orig_packed_w2["amax"].clone() if "amax" in orig_packed_w2 else None
    final_w2_bf16 = orig_w2.clone()

    residual = val_err_dev.clone()
    accepted = 0
    rel_dws: List[float] = []

    # Evaluate experts in descending order of training token coverage.
    order = sorted(eligible, key=lambda s: int(train_counts[s].item()), reverse=True)
    for s in order:
        if val_tok_by_expert[s].numel() == 0:
            continue
        dw_qs = dw_q_all[s].to(device=dev, dtype=torch.float32)
        a_v = val_a_by_expert[s].to(device=dev, dtype=torch.float32)
        w_v = val_w_by_expert[s].to(device=dev, dtype=torch.float32)
        tok_v = val_tok_by_expert[s].to(device=dev, dtype=torch.long)
        dy_s = F.linear(a_v, dw_qs) * w_v.unsqueeze(-1)
        # Note: tokens can appear at most once per expert (top-k indices are distinct).
        delta_se = float(dy_s.pow(2).sum().item() - 2.0 * (residual[tok_v] * dy_s).sum().item())
        if delta_se < 0.0:
            residual.index_add_(0, tok_v, -dy_s)
            out_w[s] = p_w_cpu[s]
            out_s[s] = p_s_cpu[s]
            if out_a is not None and p_a_cpu is not None:
                out_a[s] = p_a_cpu[s]
            final_w2_bf16[s] = (orig_w2[s].float().cpu() + dw_q_all[s]).to(orig_w2.dtype)
            accepted += 1
            rel_dws.append(float(dw_q_all[s].norm().item()) / (float(orig_w2_norms[s].item()) + 1e-12))

    final_se = float(residual.pow(2).sum().item())
    final_mse = final_se / max(t_val * d_out, 1)
    final_rel = (final_se ** 0.5) / ((max(val_y_full_sq, 1e-18)) ** 0.5)

    packed_out: Dict[str, torch.Tensor] = {}
    if accepted > 0:
        packed_out["weight"] = out_w
        packed_out["scale"] = out_s
        if out_a is not None:
            packed_out["amax"] = out_a

    rep = MoELayerReconstructReport(
        layer_idx=layer_idx,
        kept_experts=k_experts,
        accepted_experts=accepted,
        quant_mode=quant_mode,
        best_damping=best_damping,
        best_alpha=best_alpha,
        val_tokens=t_val,
        val_mse_before=base_mse,
        val_mse_bf16=bf16_mse,
        val_mse_after=final_mse,
        val_rel_err_before=base_rel,
        val_rel_err_after=final_rel,
        mean_rel_dw=(sum(rel_dws) / max(len(rel_dws), 1)),
    )
    return final_w2_bf16, packed_out, rep


# ---------------------------------------------------------------------------
# Pruned Top-K Re-Routing Helper (matches Inkling2Loop / Qwen3Moe / Mixtral)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _compute_pruned_routing(
    router: nn.Module,
    hidden_flat: torch.Tensor,
    keep_idx: torch.Tensor,
    router_bias_attr: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute both full (E) and pruned (K) top-k routing indices & weights.

    Returns ``(w_full, idx_full, w_pruned, idx_pruned_local)`` where
    ``idx_pruned_local`` indexes into ``0..K-1`` (positions inside ``keep_idx``).
    """
    dev = hidden_flat.device
    w_r = router.weight.to(device=dev, dtype=torch.float32)
    logits = F.linear(hidden_flat.float(), w_r)

    score_fn = getattr(router, "score_fn", None)
    if score_fn is not None:
        scores = score_fn(logits)
        use_sigmoid = True
    else:
        scores = F.softmax(logits, dim=-1)
        use_sigmoid = False

    bias = None
    if router_bias_attr is not None:
        b_raw = getattr(router, router_bias_attr, None)
        if isinstance(b_raw, torch.Tensor):
            bias = b_raw.to(device=dev, dtype=torch.float32)

    top_k = int(getattr(router, "top_k", 1))
    scale = float(getattr(router, "routed_scaling_factor", 1.0))

    # Full E routing
    sel_full = (scores + bias) if bias is not None else scores
    idx_full = torch.topk(sel_full, k=top_k, dim=-1, sorted=False).indices
    w_full = scores.gather(1, idx_full)
    if use_sigmoid or getattr(router, "norm_topk_prob", True):
        w_full = w_full / (w_full.sum(dim=-1, keepdim=True) + 1e-20)
    w_full = w_full * scale

    # Pruned K routing (strictly restricted to keep_idx)
    k_dev = keep_idx.to(device=dev, dtype=torch.long)
    if use_sigmoid:
        scores_k = scores.index_select(1, k_dev)
    else:
        scores_k = F.softmax(logits.index_select(1, k_dev), dim=-1)
    bias_k = bias.index_select(0, k_dev) if bias is not None else None
    sel_k = (scores_k + bias_k) if bias_k is not None else scores_k
    idx_k_local = torch.topk(sel_k, k=top_k, dim=-1, sorted=False).indices
    w_k = scores_k.gather(1, idx_k_local)
    if use_sigmoid or getattr(router, "norm_topk_prob", True):
        w_k = w_k / (w_k.sum(dim=-1, keepdim=True) + 1e-20)
    w_k = w_k * scale

    return w_full, idx_full, w_k, idx_k_local


@torch.no_grad()
def _accumulate_layer_stats_from_inputs(
    layer_idx: int,
    x_chunks: List[torch.Tensor],
    is_val_chunks: List[bool],
    router: nn.Module,
    router_bias_attr: Optional[str],
    gate_up_full: torch.Tensor,
    down_full: torch.Tensor,
    act_module: nn.Module,
    keep_idx: torch.Tensor,
    device: torch.device,
    chunk_tokens: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], torch.Tensor, float]:
    """Stream tokens through full & pruned MoE for one physical layer to build Ridge normal equations."""
    num_e = int(gate_up_full.shape[0])
    d_out = int(down_full.shape[1])
    d_in = int(down_full.shape[2])
    k_experts = int(keep_idx.numel())
    keep_dev = keep_idx.to(device=device, dtype=torch.long)

    h_mats = torch.zeros((k_experts, d_in, d_in), dtype=torch.float32, device="cpu")
    g_mats = torch.zeros((k_experts, d_in, d_out), dtype=torch.float32, device="cpu")
    train_counts = torch.zeros(k_experts, dtype=torch.long, device="cpu")

    val_a_lists: List[List[torch.Tensor]] = [[] for _ in range(k_experts)]
    val_w_lists: List[List[torch.Tensor]] = [[] for _ in range(k_experts)]
    val_tok_lists: List[List[torch.Tensor]] = [[] for _ in range(k_experts)]
    val_err_chunks: List[torch.Tensor] = []
    val_y_full_sq = 0.0
    val_tok_offset = 0

    # Map global expert id -> local index in 0..K-1 (or -1 if pruned)
    global_to_local = torch.full((num_e,), -1, dtype=torch.long, device=device)
    global_to_local[keep_dev] = torch.arange(k_experts, device=device, dtype=torch.long)

    for x_raw, is_val in zip(x_chunks, is_val_chunks):
        n_tok = x_raw.shape[0]
        for start in range(0, n_tok, chunk_tokens):
            x = x_raw[start : start + chunk_tokens].to(device=device, dtype=gate_up_full.dtype)
            t_cur = x.shape[0]
            w_full, idx_full, w_k, idx_k_local = _compute_pruned_routing(
                router, x, keep_idx, router_bias_attr=router_bias_attr
            )
            idx_k_global = keep_dev[idx_k_local]

            # Compute exact y_full and y_pruned (and cache activated intermediates for kept experts).
            y_full = torch.zeros((t_cur, d_out), dtype=torch.float32, device=device)
            y_pruned = torch.zeros((t_cur, d_out), dtype=torch.float32, device=device)

            # Union of experts needed in this chunk (full + pruned)
            mask_full = F.one_hot(idx_full, num_classes=num_e).permute(2, 1, 0)  # [E, top_k, T]
            mask_pruned = F.one_hot(idx_k_local, num_classes=k_experts).permute(2, 1, 0)  # [K, top_k, T]

            full_hits = torch.greater(mask_full.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
            pruned_hits = torch.greater(mask_pruned.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

            # Compute full-only (pruned) experts first
            for e_glob in full_hits:
                if int(global_to_local[e_glob].item()) >= 0:
                    continue
                pos, tok = torch.where(mask_full[e_glob])
                gu = F.linear(x[tok], gate_up_full[e_glob])
                act = _apply_fused_gate(act_module, gu)
                out = F.linear(act, down_full[e_glob])
                y_full.index_add_(0, tok, (out.float() * w_full[tok, pos, None]))

            # Compute surviving experts (both full & pruned contributions + cache activations for pruned hits)
            cached_pruned: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            pruned_set = set(pruned_hits)
            full_set = set(full_hits)
            for s_loc in range(k_experts):
                e_glob = int(keep_dev[s_loc].item())
                in_full = e_glob in full_set
                in_pruned = s_loc in pruned_set
                if not in_full and not in_pruned:
                    continue

                if in_full:
                    pos_f, tok_f = torch.where(mask_full[e_glob])
                else:
                    pos_f = tok_f = None
                if in_pruned:
                    pos_p, tok_p = torch.where(mask_pruned[s_loc])
                else:
                    pos_p = tok_p = None

                # Compute gate_up + down once for the union of tokens if both hit, or directly.
                if in_full and in_pruned and torch.equal(tok_f, tok_p):
                    gu = F.linear(x[tok_p], gate_up_full[e_glob])
                    act = _apply_fused_gate(act_module, gu)
                    out = F.linear(act, down_full[e_glob]).float()
                    y_full.index_add_(0, tok_f, out * w_full[tok_f, pos_f, None])
                    y_pruned.index_add_(0, tok_p, out * w_k[tok_p, pos_p, None])
                    cached_pruned[s_loc] = (tok_p, pos_p, act)
                else:
                    if in_full:
                        gu_f = F.linear(x[tok_f], gate_up_full[e_glob])
                        act_f = _apply_fused_gate(act_module, gu_f)
                        out_f = F.linear(act_f, down_full[e_glob]).float()
                        y_full.index_add_(0, tok_f, out_f * w_full[tok_f, pos_f, None])
                    if in_pruned:
                        gu_p = F.linear(x[tok_p], gate_up_full[e_glob])
                        act_p = _apply_fused_gate(act_module, gu_p)
                        out_p = F.linear(act_p, down_full[e_glob]).float()
                        y_pruned.index_add_(0, tok_p, out_p * w_k[tok_p, pos_p, None])
                        cached_pruned[s_loc] = (tok_p, pos_p, act_p)

            err = y_full - y_pruned  # [T_cur, D]

            if is_val:
                val_y_full_sq += float(y_full.pow(2).sum().item())
                val_err_chunks.append(err.to(torch.bfloat16).cpu())
                for s_loc, (tok_p, pos_p, act_p) in cached_pruned.items():
                    val_a_lists[s_loc].append(act_p.to(torch.bfloat16).cpu())
                    val_w_lists[s_loc].append(w_k[tok_p, pos_p].float().cpu())
                    val_tok_lists[s_loc].append((tok_p + val_tok_offset).cpu())
                val_tok_offset += t_cur
            else:
                w_sum = w_k.sum(dim=-1).clamp(min=1e-12)  # [T_cur]
                for s_loc, (tok_p, pos_p, act_p) in cached_pruned.items():
                    ws = w_k[tok_p, pos_p].float()  # [n_s]
                    gamma = ws / w_sum[tok_p]  # [n_s], sums to 1 across active experts per token
                    wa = act_p.float() * ws.unsqueeze(-1)  # [n_s, I]
                    h_delta = wa.t() @ wa  # [I, I]
                    g_delta = (act_p.float() * (ws * gamma).unsqueeze(-1)).t() @ err[tok_p]  # [I, D]
                    h_mats[s_loc].add_(h_delta.cpu())
                    g_mats[s_loc].add_(g_delta.cpu())
                    train_counts[s_loc] += int(tok_p.numel())

            cached_pruned.clear()

    val_a_by_expert = [
        torch.cat(lst, dim=0) if lst else torch.empty((0, d_in), dtype=torch.bfloat16)
        for lst in val_a_lists
    ]
    val_w_by_expert = [
        torch.cat(lst, dim=0) if lst else torch.empty((0,), dtype=torch.float32)
        for lst in val_w_lists
    ]
    val_tok_by_expert = [
        torch.cat(lst, dim=0) if lst else torch.empty((0,), dtype=torch.long)
        for lst in val_tok_lists
    ]
    val_err = (
        torch.cat(val_err_chunks, dim=0)
        if val_err_chunks
        else torch.empty((0, d_out), dtype=torch.bfloat16)
    )
    return (
        h_mats,
        g_mats,
        train_counts,
        val_a_by_expert,
        val_w_by_expert,
        val_tok_by_expert,
        val_err,
        val_y_full_sq,
    )


# ---------------------------------------------------------------------------
# General In-Memory PyTorch MoE Reconstructor (FUSED_3D + MODULE_LIST)
# ---------------------------------------------------------------------------
@torch.no_grad()
def reconstruct_moe_experts_inmemory(
    model: nn.Module,
    dataloader: Sequence,
    keep_indices: Dict[int, torch.Tensor],
    moe_layers: Optional[List[ResolvedMoELayer]] = None,
    val_fraction: float = 0.2,
    damping_grid: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0),
    min_tokens: int = 32,
    rho_max: float = 0.25,
    show_progress: bool = True,
) -> MoEReconstructResult:
    """Capture MoE inputs on an in-memory PyTorch model and solve Ridge ``w2`` compensation.

    Works for both ``FUSED_3D`` and ``MODULE_LIST`` MoE architectures (including looped
    models). Returns compensated ``w2`` tensors ``[K, D, I]`` per layer that can be
    applied directly after ``prune_moe_model_inplace``.
    """
    if moe_layers is None:
        moe_layers = find_moe_layers(model)

    batches = list(dataloader)
    n_batches = len(batches)
    n_val = max(1, int(round(n_batches * val_fraction))) if n_batches >= 2 else 0
    val_start = n_batches - n_val

    was_training = model.training
    model.eval()

    captured_x: Dict[int, List[torch.Tensor]] = {m.layer_idx: [] for m in moe_layers}
    captured_is_val: Dict[int, List[bool]] = {m.layer_idx: [] for m in moe_layers}
    state = {"is_val": False, "mask": None}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    for m in moe_layers:
        lidx = m.layer_idx

        def _pre_hook(_mod, args, _lidx=lidx):
            x = args[0]
            flat = x.detach().reshape(-1, x.shape[-1])
            fm = state["mask"]
            if fm is not None and fm.numel() == flat.shape[0]:
                flat = flat[fm.to(device=flat.device, dtype=torch.bool)]
            if flat.numel() > 0:
                captured_x[_lidx].append(flat.to(torch.bfloat16).cpu())
                captured_is_val[_lidx].append(bool(state["is_val"]))

        handles.append(m.moe_block.register_forward_pre_hook(_pre_hook))

    try:
        embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        input_device = embed.weight.device if (embed is not None and hasattr(embed, "weight")) else next(model.parameters()).device
        iterator = tqdm(batches, desc="MoE Ridge capture") if show_progress else batches
        for step, batch in enumerate(iterator):
            state["is_val"] = step >= val_start
            input_ids, attention_mask = _extract_batch_tensors(batch)
            input_ids = input_ids.to(input_device)
            kwargs = {"input_ids": input_ids, "use_cache": False}
            if attention_mask is not None:
                attention_mask = attention_mask.to(input_device)
                kwargs["attention_mask"] = attention_mask
                state["mask"] = attention_mask.reshape(-1)
            else:
                state["mask"] = None
            model(**kwargs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    result = MoEReconstructResult()
    calc_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    for m in moe_layers:
        if m.layer_idx not in keep_indices:
            continue
        keep_idx = keep_indices[m.layer_idx].to(torch.long)

        if m.kind == MoEExpertsKind.FUSED_3D:
            gu_attr = "gate_up_proj" if hasattr(m.experts, "gate_up_proj") else "w13_weight"
            dn_attr = "down_proj" if hasattr(m.experts, "down_proj") else "w2_weight"
            gu_full = getattr(m.experts, gu_attr).detach().to(calc_dev)
            dn_full = getattr(m.experts, dn_attr).detach().to(calc_dev)
            act_mod = m.experts
        else:
            # Stack ModuleList experts cleanly into [E, ...] for unified fast solve.
            gu_list, dn_list = [], []
            for exp in m.experts:
                if hasattr(exp, "gate_proj") and hasattr(exp, "up_proj"):
                    gu_list.append(torch.cat([exp.gate_proj.weight.detach(), exp.up_proj.weight.detach()], dim=0))
                    dn_list.append(exp.down_proj.weight.detach())
                elif hasattr(exp, "w1") and hasattr(exp, "w3"):
                    gu_list.append(torch.cat([exp.w1.weight.detach(), exp.w3.weight.detach()], dim=0))
                    dn_list.append(exp.w2.weight.detach())
                else:
                    # Single-gate MLP (e.g. fc1/fc2): pack as gate=fc1, up=1
                    raise NotImplementedError("ModuleList Ridge reconstruction requires SwiGLU/GeGLU experts (gate+up+down).")
            gu_full = torch.stack(gu_list, dim=0).to(calc_dev)
            dn_full = torch.stack(dn_list, dim=0).to(calc_dev)
            act_mod = m.experts[0]

        (
            h_mats,
            g_mats,
            counts,
            val_a,
            val_w,
            val_tok,
            val_err,
            val_y_sq,
        ) = _accumulate_layer_stats_from_inputs(
            layer_idx=m.layer_idx,
            x_chunks=captured_x[m.layer_idx],
            is_val_chunks=captured_is_val[m.layer_idx],
            router=m.router,
            router_bias_attr=m.router_bias_attr,
            gate_up_full=gu_full,
            down_full=dn_full,
            act_module=act_mod,
            keep_idx=keep_idx,
            device=calc_dev,
        )

        orig_w2_kept = dn_full.index_select(0, keep_idx.to(calc_dev)).cpu()
        w2_new, _, rep = solve_moe_layer_ridge(
            layer_idx=m.layer_idx,
            orig_w2=orig_w2_kept,
            h_mats=h_mats,
            g_mats=g_mats,
            train_counts=counts,
            val_a_by_expert=val_a,
            val_w_by_expert=val_w,
            val_tok_by_expert=val_tok,
            val_err=val_err,
            val_y_full_sq=val_y_sq,
            damping_grid=damping_grid,
            min_tokens=min_tokens,
            rho_max=rho_max,
            quant_mode="none",
            device=calc_dev,
        )
        result.w2_bf16_by_layer[m.layer_idx] = w2_new
        result.reports.append(rep)
        captured_x[m.layer_idx].clear()
        del gu_full, dn_full, h_mats, g_mats

    return result


@torch.no_grad()
def apply_reconstructed_w2_inplace(
    model: nn.Module,
    w2_bf16_by_layer: Dict[int, torch.Tensor],
    moe_layers: Optional[List[ResolvedMoELayer]] = None,
) -> None:
    """Copy compensated ``w2`` weights into an already-pruned in-memory PyTorch model."""
    if moe_layers is None:
        moe_layers = find_moe_layers(model)

    for m in moe_layers:
        if m.layer_idx not in w2_bf16_by_layer:
            continue
        w2_new = w2_bf16_by_layer[m.layer_idx]
        if m.kind == MoEExpertsKind.FUSED_3D:
            attr = "down_proj" if hasattr(m.experts, "down_proj") else "w2_weight"
            param = getattr(m.experts, attr)
            param.data.copy_(w2_new.to(device=param.device, dtype=param.dtype))
        else:
            for s, exp in enumerate(m.experts):
                proj = getattr(exp, "down_proj", getattr(exp, "w2"))
                proj.weight.data.copy_(w2_new[s].to(device=proj.weight.device, dtype=proj.weight.dtype))


# ---------------------------------------------------------------------------
# Ultra-Low-RAM Streaming Inkling2Loop Reconstructor (<8 GB RAM, <7 GB VRAM)
# ---------------------------------------------------------------------------
def _load_inkling_text_skeleton(src_dir: str, device: torch.device):
    """Load ONLY the ~1.5 GB non-expert text weights of Inkling2LoopTextModel onto GPU."""
    from transformers import AutoConfig
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.models.inkling2_loop import Inkling2LoopTextModel

    src = Path(src_dir)
    sf_path = src / "model-00001-of-00001.safetensors"
    if not sf_path.exists():
        sf_path = src / "model.safetensors"

    full_cfg = AutoConfig.from_pretrained(str(src))
    text_cfg = getattr(full_cfg, "text_config", full_cfg)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            text_model = Inkling2LoopTextModel(text_cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    # Convert ONLY non-expert text tensors using HF's exact conversion mapping.
    state_in: Dict[str, torch.Tensor] = {}
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        for k in all_keys:
            if not k.startswith("model.llm."):
                continue
            if ".mlp.experts." in k or k == "model.llm.unembed.weight":
                continue
            state_in[k[len("model.llm.") :]] = f.get_tensor(k)

    # Apply HF's Inkling2LoopTextModel checkpoint conversion ops directly to non-expert keys.
    from transformers.core_model_loading import WeightConverter, WeightRenaming

    transforms = get_model_conversion_mapping(text_model)
    renamed: Dict[str, torch.Tensor] = {}
    # First pass: WeightRenaming rules
    renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, WeightConverter)]

    import re

    for orig_k, tensor in state_in.items():
        new_k = orig_k
        for r in renamings:
            new_k, _ = r.rename_source_key(new_k)
        renamed[new_k] = tensor

    # Handle Inkling2LoopMergeMessageQueries & Inkling2IndexOffsetWeightRename & Inkling2UnpadVocab
    # via direct parameter mapping verified against text_model.state_dict().
    final_sd: Dict[str, torch.Tensor] = {}
    used = set()
    for conv in converters:
        # Skip expert converters (handled lazily per layer)
        if any("experts" in p for p in conv.source_patterns):
            continue
        # Group matching keys by prefix
        groups: Dict[str, Dict[str, torch.Tensor]] = {}
        for k, v in renamed.items():
            for sp in conv.source_patterns:
                m = re.search(sp, k)
                if m:
                    prefix = k[: m.start()]
                    groups.setdefault(prefix, {})[sp] = v
                    used.add(k)
        for prefix, inp_dict in groups.items():
            cur = inp_dict
            for op in conv.operations:
                cur = op.convert(
                    cur,
                    source_patterns=conv.source_patterns,
                    target_patterns=conv.target_patterns,
                    model=text_model,
                    full_layer_name=prefix + conv.target_patterns[0],
                    config=text_cfg,
                )
            for tk, tv in cur.items():
                final_sd[prefix + tk] = tv

    for k, v in renamed.items():
        if k not in used:
            final_sd[k] = v

    # Materialize non-expert parameters/buffers on GPU; keep experts on meta (0 bytes).
    param_map = dict(text_model.named_parameters())
    buf_map = dict(text_model.named_buffers())
    loaded = 0
    for name, param in param_map.items():
        if ".mlp.experts." in name:
            continue
        if name not in final_sd:
            raise KeyError(f"Missing non-expert parameter '{name}' after conversion (have {len(final_sd)} keys)")
        t = final_sd[name].to(device=device, dtype=param.dtype)
        parent_name, _, attr = name.rpartition(".")
        parent = text_model.get_submodule(parent_name) if parent_name else text_model
        setattr(parent, attr, nn.Parameter(t, requires_grad=False))
        loaded += 1

    for name, buf in buf_map.items():
        if name in final_sd:
            t = final_sd[name].to(device=device, dtype=buf.dtype)
            parent_name, _, attr = name.rpartition(".")
            parent = text_model.get_submodule(parent_name) if parent_name else text_model
            parent.register_buffer(attr, t)
            loaded += 1

    text_model.eval()
    return text_model, str(sf_path), text_cfg


def _load_inkling_layer_experts_gpu(
    sf_path: str,
    layer_idx: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, str, Dict[str, torch.Tensor]]:
    """Load and dequantize ONLY physical layer ``layer_idx``'s 128 experts onto GPU (~1.9 GB)."""
    prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
    with safe_open(sf_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        is_nvfp4 = f"{prefix}.w2_weight_amax" in keys

        w13_raw = f.get_tensor(f"{prefix}.w13_weight").to(device)
        w13_s = f.get_tensor(f"{prefix}.w13_weight_scale").to(device)
        w2_raw = f.get_tensor(f"{prefix}.w2_weight").to(device)
        w2_s = f.get_tensor(f"{prefix}.w2_weight_scale").to(device)

        if is_nvfp4:
            w13_a = f.get_tensor(f"{prefix}.w13_weight_amax").to(device)
            w13_d = f.get_tensor(f"{prefix}.w13_weight_outer_scale_denominator").to(device)
            w2_a = f.get_tensor(f"{prefix}.w2_weight_amax").to(device)
            w2_d = f.get_tensor(f"{prefix}.w2_weight_outer_scale_denominator").to(device)
            gate_up = deinterleave_dim1(dequant_nvfp4(w13_raw, w13_s, w13_a, w13_d, dtype=torch.bfloat16))
            down = dequant_nvfp4(w2_raw, w2_s, w2_a, w2_d, dtype=torch.bfloat16)
            quant_mode = "nvfp4"
            raw_w2 = {
                "weight": w2_raw.cpu(),
                "scale": w2_s.cpu(),
                "amax": w2_a.cpu(),
                "denominator": w2_d.cpu(),
            }
            del w13_a, w13_d, w2_a, w2_d
        else:
            gate_up = deinterleave_dim1(dequant_mxfp8(w13_raw, w13_s, dtype=torch.bfloat16))
            down = dequant_mxfp8(w2_raw, w2_s, dtype=torch.bfloat16)
            quant_mode = "mxfp8"
            raw_w2 = {
                "weight": w2_raw.cpu(),
                "scale": w2_s.cpu(),
            }
        del w13_raw, w13_s, w2_raw, w2_s

    return gate_up, down, quant_mode, raw_w2


@torch.no_grad()
def reconstruct_inkling_streaming(
    src_dir: str,
    batches: Sequence[Dict[str, torch.Tensor]],
    keep_indices: Dict[int, torch.Tensor],
    val_fraction: float = 0.2,
    damping_grid: Sequence[float] = (0.03, 0.1, 0.3, 1.0, 3.0),
    min_tokens: int = 32,
    rho_max: float = 0.25,
    micro_batch_seqs: int = 4,
    show_progress: bool = True,
) -> MoEReconstructResult:
    """Layer-streaming closed-form MoE Ridge reconstruction for Inkling2Loop checkpoints.

    Streams ONE physical layer's experts (~1.9 GB) at a time on GPU while stepping
    calibration hidden states through all 48 logical layers (including 3x looped
    middle core ``L6..17``). Peak memory stays under ~7 GB host RAM and ~6 GB VRAM.

    Returns ``MoEReconstructResult`` whose ``tensor_overrides`` map exact safetensors
    keys (e.g. ``model.llm.layers.{l}.mlp.experts.w2_weight[_scale|_amax]``) ready
    for ``slice_moe_safetensors_checkpoint(..., tensor_overrides=...)``.
    """
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_model, sf_path, text_cfg = _load_inkling_text_skeleton(src_dir, dev)

    # Pad all calibration sequences to uniform length for clean micro-batching.
    pad_len = max(int(b["input_ids"].shape[-1]) for b in batches)
    n_seq = len(batches)
    n_val = max(1, int(round(n_seq * val_fraction))) if n_seq >= 2 else 0
    val_start = n_seq - n_val

    all_ids = torch.zeros((n_seq, pad_len), dtype=torch.long)
    all_mask = torch.zeros((n_seq, pad_len), dtype=torch.long)
    for i, b in enumerate(batches):
        ids, mask = _extract_batch_tensors(b)
        L = ids.shape[-1]
        all_ids[i, :L] = ids[0]
        all_mask[i, :L] = mask[0] if mask is not None else 1

    # Embed all sequences onto CPU BF16 ([N_seq, pad_len, D])
    h_list = []
    for s0 in range(0, n_seq, micro_batch_seqs):
        ids_b = all_ids[s0 : s0 + micro_batch_seqs].to(dev)
        h_list.append(text_model.embed_tokens(ids_b).to(torch.bfloat16).cpu())
    hidden_all = torch.cat(h_list, dim=0)  # [N_seq, pad_len, D]
    block_all = torch.zeros((n_seq, pad_len, 0, text_cfg.hidden_size), dtype=torch.bfloat16)

    loop_start = int(text_cfg.loop_layer_index_start)
    loop_end = int(text_cfg.loop_layer_index_end)
    num_passes = int(text_cfg.loop_num_passes)
    num_layers = int(text_cfg.num_hidden_layers)

    # Prebuild position_ids once for microbatch slicing
    pos_ids_1 = torch.arange(pad_len, device=dev).unsqueeze(0)

    def _run_layer_and_capture(
        layer_idx: int,
        cur_hidden: torch.Tensor,
        cur_blocks: torch.Tensor,
        prev_blocks: Optional[torch.Tensor] = None,
        prev_hidden: Optional[torch.Tensor] = None,
        loop_layer_offset: Optional[int] = None,
        gate_up: Optional[torch.Tensor] = None,
        down: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[bool]]:
        layer = text_model.layers[layer_idx]
        layer.mlp.experts.gate_up_proj = nn.Parameter(gate_up, requires_grad=False)
        layer.mlp.experts.down_proj = nn.Parameter(down, requires_grad=False)

        x_mlp_chunks: List[torch.Tensor] = []
        is_val_chunks: List[bool] = []
        new_h_chunks: List[torch.Tensor] = []
        new_b_chunks: List[torch.Tensor] = []

        def _cap_hook(_mod, args):
            x_in = args[0].detach()
            cur_m = cur_mask_holder[0]
            flat = x_in.reshape(-1, x_in.shape[-1])[cur_m]
            if flat.numel() > 0:
                x_mlp_chunks.append(flat.to(torch.bfloat16).cpu())
                is_val_chunks.append(bool(cur_val_holder[0]))

        cur_mask_holder = [None]
        cur_val_holder = [False]
        h_hook = layer.mlp.register_forward_pre_hook(_cap_hook)

        try:
            for s0 in range(0, n_seq, micro_batch_seqs):
                s1 = min(n_seq, s0 + micro_batch_seqs)
                # Ensure train & val never mix inside the same microbatch!
                if s0 < val_start < s1:
                    sub_ranges = [(s0, val_start), (val_start, s1)]
                else:
                    sub_ranges = [(s0, s1)]

                for a, b in sub_ranges:
                    hb = cur_hidden[a:b].to(dev)
                    bb = cur_blocks[a:b].to(dev)
                    am = all_mask[a:b].to(dev)
                    cur_mask_holder[0] = am.reshape(-1).to(torch.bool)
                    cur_val_holder[0] = (a >= val_start)

                    mask_kwargs = {
                        "config": text_cfg,
                        "inputs_embeds": hb,
                        "attention_mask": am,
                        "cache": None,
                        "position_ids": pos_ids_1,
                    }
                    if layer.attention_type == "full_attention":
                        attn_mask = create_causal_mask(**mask_kwargs)
                        rel_dist = get_relative_distance(hb, None, is_sliding=False)
                    else:
                        attn_mask = create_sliding_window_causal_mask(**mask_kwargs)
                        rel_dist = get_relative_distance(hb, None, is_sliding=True)
                    conv_mask = create_recurrent_attention_mask(**mask_kwargs)

                    if prev_blocks is not None and prev_hidden is not None and loop_layer_offset is not None:
                        pb = prev_blocks[a:b].to(dev)
                        ph = prev_hidden[a:b].to(dev)
                        msgs = text_model.message_input(pb, ph, loop_layer_offset)
                        nh = layer(
                            hb, bb, msgs,
                            attention_mask=attn_mask,
                            relative_distance=rel_dist,
                            conv_mask=conv_mask,
                            cache=None,
                            position_ids=pos_ids_1,
                        )
                        del pb, ph, msgs
                    else:
                        nh = layer(
                            hb, bb,
                            attention_mask=attn_mask,
                            relative_distance=rel_dist,
                            conv_mask=conv_mask,
                            cache=None,
                            position_ids=pos_ids_1,
                        )

                    if layer.is_block_boundary:
                        bb = torch.cat([bb, hb.unsqueeze(-2)], dim=-2)
                    new_h_chunks.append(nh.to(torch.bfloat16).cpu())
                    new_b_chunks.append(bb.to(torch.bfloat16).cpu())
                    del hb, bb, nh, attn_mask, rel_dist, conv_mask
        finally:
            h_hook.remove()
            # Release GPU expert references immediately
            layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            layer.mlp.experts.down_proj = nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)

        return torch.cat(new_h_chunks, dim=0), torch.cat(new_b_chunks, dim=0), x_mlp_chunks, is_val_chunks

    result = MoEReconstructResult()

    def _solve_and_record(
        layer_idx: int,
        x_chunks: List[torch.Tensor],
        is_val_chunks: List[bool],
        gate_up: torch.Tensor,
        down: torch.Tensor,
        quant_mode: str,
        raw_w2: Dict[str, torch.Tensor],
    ):
        keep_idx = keep_indices[layer_idx].to(torch.long)
        layer = text_model.layers[layer_idx]
        (
            h_mats, g_mats, counts, val_a, val_w, val_tok, val_err, val_y_sq
        ) = _accumulate_layer_stats_from_inputs(
            layer_idx=layer_idx,
            x_chunks=x_chunks,
            is_val_chunks=is_val_chunks,
            router=layer.mlp.gate,
            router_bias_attr="e_score_correction_bias",
            gate_up_full=gate_up,
            down_full=down,
            act_module=layer.mlp.experts,
            keep_idx=keep_idx,
            device=dev,
        )
        orig_w2_kept = down.index_select(0, keep_idx.to(dev)).cpu()
        sliced_raw = {
            "weight": raw_w2["weight"].index_select(0, keep_idx).contiguous(),
            "scale": raw_w2["scale"].index_select(0, keep_idx).contiguous(),
        }
        if "amax" in raw_w2:
            sliced_raw["amax"] = raw_w2["amax"].index_select(0, keep_idx).contiguous()
            sliced_raw["denominator"] = raw_w2["denominator"]

        w2_new, packed_out, rep = solve_moe_layer_ridge(
            layer_idx=layer_idx,
            orig_w2=orig_w2_kept,
            h_mats=h_mats,
            g_mats=g_mats,
            train_counts=counts,
            val_a_by_expert=val_a,
            val_w_by_expert=val_w,
            val_tok_by_expert=val_tok,
            val_err=val_err,
            val_y_full_sq=val_y_sq,
            damping_grid=damping_grid,
            min_tokens=min_tokens,
            rho_max=rho_max,
            quant_mode=quant_mode,
            orig_packed_w2=sliced_raw,
            device=dev,
        )
        result.w2_bf16_by_layer[layer_idx] = w2_new
        result.reports.append(rep)
        if packed_out:
            prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
            result.tensor_overrides[f"{prefix}.w2_weight"] = packed_out["weight"]
            result.tensor_overrides[f"{prefix}.w2_weight_scale"] = packed_out["scale"]
            if "amax" in packed_out:
                result.tensor_overrides[f"{prefix}.w2_weight_amax"] = packed_out["amax"]

        if show_progress:
            print(
                f"  [MoE-Ridge L{layer_idx:02d} {quant_mode:5s}] "
                f"acc={rep.accepted_experts:2d}/{rep.kept_experts} | "
                f"damp={rep.best_damping:4.2f} alpha={rep.best_alpha:4.2f} | "
                f"rel_err {rep.val_rel_err_before:.4f} -> {rep.val_rel_err_after:.4f} "
                f"(MSE -{rep.mse_reduction_pct:5.2f}%, bf16_mse={rep.val_mse_bf16:.5f}, "
                f"quant_mse={rep.val_mse_after:.5f}, |dW|={100*rep.mean_rel_dw:.2f}%)"
            )
        del h_mats, g_mats

    # --- 1. Pre-loop layers (0..loop_start-1): stream + solve immediately ---
    for l_idx in range(0, loop_start):
        gu, dn, qm, rw2 = _load_inkling_layer_experts_gpu(sf_path, l_idx, dev)
        hidden_all, block_all, x_c, v_c = _run_layer_and_capture(
            l_idx, hidden_all, block_all, gate_up=gu, down=dn
        )
        _solve_and_record(l_idx, x_c, v_c, gu, dn, qm, rw2)
        del gu, dn, rw2, x_c, v_c
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # --- 2. Looped middle core (loop_start..loop_end-1 across num_passes) ---
    # Collect x_mlp across all 3 passes, then solve each physical layer jointly!
    pre_loop_hidden = hidden_all.clone()
    pre_loop_blocks = block_all.clone()
    num_pre_loop_blocks = int(pre_loop_blocks.shape[-2])

    loop_x_chunks: Dict[int, List[torch.Tensor]] = {l: [] for l in range(loop_start, loop_end)}
    loop_v_chunks: Dict[int, List[bool]] = {l: [] for l in range(loop_start, loop_end)}

    # Pass 0
    for l_idx in range(loop_start, loop_end):
        gu, dn, _, _ = _load_inkling_layer_experts_gpu(sf_path, l_idx, dev)
        hidden_all, block_all, x_c, v_c = _run_layer_and_capture(
            l_idx, hidden_all, block_all, gate_up=gu, down=dn
        )
        loop_x_chunks[l_idx].extend(x_c)
        loop_v_chunks[l_idx].extend(v_c)
        del gu, dn
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Passes 1..num_passes-1
    for pass_idx in range(1, num_passes):
        prev_blocks = block_all[..., num_pre_loop_blocks + 1 :, :].clone()
        prev_hidden = hidden_all.clone()
        hidden_all = pre_loop_hidden.clone()
        block_all = pre_loop_blocks.clone()

        for offset, l_idx in enumerate(range(loop_start, loop_end)):
            gu, dn, qm, rw2 = _load_inkling_layer_experts_gpu(sf_path, l_idx, dev)
            hidden_all, block_all, x_c, v_c = _run_layer_and_capture(
                l_idx,
                hidden_all,
                block_all,
                prev_blocks=prev_blocks,
                prev_hidden=prev_hidden,
                loop_layer_offset=offset,
                gate_up=gu,
                down=dn,
            )
            loop_x_chunks[l_idx].extend(x_c)
            loop_v_chunks[l_idx].extend(v_c)

            # On final pass, solve layer l_idx immediately while its experts are already on GPU!
            if pass_idx == num_passes - 1:
                _solve_and_record(l_idx, loop_x_chunks[l_idx], loop_v_chunks[l_idx], gu, dn, qm, rw2)
                loop_x_chunks[l_idx].clear()
                loop_v_chunks[l_idx].clear()

            del gu, dn, rw2
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del prev_blocks, prev_hidden

    del pre_loop_hidden, pre_loop_blocks

    # --- 3. Post-loop layers (loop_end..num_layers-1): stream + solve immediately ---
    for l_idx in range(loop_end, num_layers):
        gu, dn, qm, rw2 = _load_inkling_layer_experts_gpu(sf_path, l_idx, dev)
        hidden_all, block_all, x_c, v_c = _run_layer_and_capture(
            l_idx, hidden_all, block_all, gate_up=gu, down=dn
        )
        _solve_and_record(l_idx, x_c, v_c, gu, dn, qm, rw2)
        del gu, dn, rw2, x_c, v_c
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    result.reports.sort(key=lambda r: r.layer_idx)
    del text_model, hidden_all, block_all
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return result
