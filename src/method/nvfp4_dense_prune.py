"""Streaming Layer-by-Layer Dense OBS/SwiGLU Width Pruning + Closed-Form Ridge Reconstruction
for NVIDIA ModelOpt NVFP4 checkpoints (e.g. meta-models/Muse-Glimmer-1.5-30B-NVFP4).

Key capabilities:
  * Ultra-low memory (<5 GB host RAM, <6 GB VRAM): streams ONE decoder layer (~0.95 GB BF16)
    at a time directly from sharded ModelOpt NVFP4 safetensors — never materializing the full
    60 GB BF16 model in RAM.
  * Byte-exact lossless NVFP4 row-slicing for ``gate_proj`` & ``up_proj`` (zero requantization).
  * Exact dense Gram matrix G = Z^T Z + closed-form Ridge compensation for ``down_proj``
    validated AFTER NVFP4 repacking on held-out sequences (strictly monotonic MSE gate).
  * Sequential error-feedback: advances hidden states through the actual pruned + NVFP4-packed
    layer so downstream layers adapt to the pruned residual stream.
  * Clean ModelOpt ``config.json`` + ``model.safetensors.index.json`` export (with optional
    vision-tower stripping) directly servable in vLLM Marlin W4A16_NVFP4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.method.reconstruct import (
    _damped_cholesky,
    compute_block_obs_importance,
    compute_obs_importance,
)


E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_VISION_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.", "vision_")


# ---------------------------------------------------------------------------
# 1. Exact 2D ModelOpt NVFP4 Codec (matches vLLM Marlin W4A16_NVFP4)
# ---------------------------------------------------------------------------
@torch.no_grad()
def dequant_modelopt_nvfp4(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | float,
    dtype: torch.dtype = torch.bfloat16,
    rows_per_chunk: int = 2048,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 2D tensor [R, C//2] uint8 -> [R, C] bf16/fp32."""
    r, half_c = weight.shape
    c = half_c * 2
    dev = weight.device
    s2 = float(weight_scale_2.item()) if torch.is_tensor(weight_scale_2) else float(weight_scale_2)

    e2m1 = torch.tensor(E2M1_VALUES, device=dev, dtype=torch.float32)
    lut = torch.arange(256, device=dev)
    b2v = torch.stack((e2m1[lut & 0xF], e2m1[lut >> 4]), dim=-1)  # [256, 2]

    out = torch.empty((r, c), dtype=dtype, device=dev)
    for r0 in range(0, r, rows_per_chunk):
        r1 = min(r, r0 + rows_per_chunk)
        vals = b2v[weight[r0:r1].to(torch.uint8).long()].view(r1 - r0, c // 16, 16)
        sc = weight_scale[r0:r1].float()[..., None] * s2
        out[r0:r1] = (vals * sc).reshape(r1 - r0, c).to(dtype)
        del vals, sc
    return out


@torch.no_grad()
def pack_modelopt_nvfp4(
    w_bf16: torch.Tensor,
    rows_per_chunk: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack 2D [R, C] weight into ModelOpt NVFP4 (uint8 [R, C//2], FP8 [R, C//16], FP32 scale_2)."""
    r, c = w_bf16.shape
    if c % 16 != 0:
        raise ValueError(f"NVFP4 requires in_features ({c}) divisible by 16")
    dev = w_bf16.device
    pos = torch.tensor(E2M1_POS, device=dev, dtype=torch.float32)

    amax = float(w_bf16.float().abs().max().clamp(min=1e-12).item())
    s2 = amax / 2688.0  # 6.0 (E2M1 max) * 448.0 (E4M3 max) = 2688.0

    packed = torch.empty((r, c // 2), dtype=torch.uint8, device=dev)
    s_fp8 = torch.empty((r, c // 16), dtype=torch.float8_e4m3fn, device=dev)

    for r0 in range(0, r, rows_per_chunk):
        r1 = min(r, r0 + rows_per_chunk)
        wf = w_bf16[r0:r1].float().view(r1 - r0, c // 16, 16)
        bmax = wf.abs().amax(dim=-1)
        sc = (bmax / (6.0 * s2)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
        s_fp8[r0:r1] = sc
        eff_s = (sc.float() * s2).clamp(min=1e-12)[..., None]
        q = wf / eff_s
        neg = q < 0
        idx = (q.abs()[..., None] - pos).abs().argmin(dim=-1).to(torch.uint8)
        codes = (idx | (neg.to(torch.uint8) << 3)).reshape(r1 - r0, c // 2, 2)
        packed[r0:r1] = codes[..., 0] | (codes[..., 1] << 4)
        del wf, bmax, sc, eff_s, q, neg, idx, codes

    return (
        packed.contiguous(),
        s_fp8.contiguous(),
        torch.tensor(s2, dtype=torch.float32, device=dev),
    )


def slice_modelopt_nvfp4_rows(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    keep_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless byte-exact row slicing of ModelOpt NVFP4 gate_proj / up_proj along dim 0."""
    idx = keep_idx.to(device=weight.device, dtype=torch.long)
    return weight.index_select(0, idx).contiguous(), weight_scale.index_select(0, idx).contiguous()


# ---------------------------------------------------------------------------
# 2. Per-Layer Dense OBS/SwiGLU Width Pruner + Quant-Aware Ridge Gate
# ---------------------------------------------------------------------------
@dataclass
class DenseLayerPruneReport:
    layer_idx: int
    orig_inter: int
    kept_inter: int
    best_damping: float
    used_ridge: bool
    val_mse_naive: float
    val_mse_final: float
    val_rel_err_naive: float
    val_rel_err_final: float
    mean_rel_dw: float
    selected_method: str = "swiglu_output"

    @property
    def mse_reduction_pct(self) -> float:
        if self.val_mse_naive <= 1e-18:
            return 0.0
        return 100.0 * (1.0 - self.val_mse_final / self.val_mse_naive)


@torch.no_grad()
def prune_dense_mlp_layer_ridge_nvfp4(
    layer_idx: int,
    down_weight_bf16: torch.Tensor,
    gram_train: torch.Tensor,
    z_val: torch.Tensor,
    target_inter: int,
    damping_grid: Sequence[float] = (0.05, 0.2, 0.5, 1.5, 4.0),
    quantize_nvfp4: bool = True,
    device: Optional[torch.device] = None,
    method: str = "auto",
    post_ffn_norm_weight: Optional[torch.Tensor] = None,
    block_obs_steps: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], DenseLayerPruneReport]:
    """Select top-``target_inter`` neurons via ``swiglu_output``, ``obs``, ``block_obs``, or ``auto``
    (per-layer validation tournament between ``swiglu_output`` and ``block_obs``) and solve closed-form
    Ridge compensation for ``down_proj``, validated AFTER NVFP4 repacking on held-out ``z_val``.

    Returns ``(keep_idx_sorted, w_down_final_bf16, packed_nvfp4_or_none, report)``.
    """
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    d_out, orig_inter = down_weight_bf16.shape

    w_full = down_weight_bf16.to(device=dev, dtype=torch.float32)
    g = gram_train.to(device=dev, dtype=torch.float32)
    post_scale = None
    if post_ffn_norm_weight is not None:
        post_scale = 1.0 + post_ffn_norm_weight.to(device=dev, dtype=torch.float32)
        w_for_score = post_scale.unsqueeze(1) * w_full
    else:
        w_for_score = w_full

    z_l2 = torch.sqrt(g.diagonal().clamp(min=0.0))
    sal_swiglu = z_l2 * w_for_score.norm(p=2, dim=0)
    keep_swiglu = torch.sort(torch.topk(sal_swiglu, k=target_inter, largest=True, sorted=False).indices).values

    candidates: List[Tuple[str, torch.Tensor]] = []
    if method == "swiglu_output":
        candidates.append(("swiglu_output", keep_swiglu))
    elif method == "obs":
        sal_obs = compute_obs_importance(w_for_score, g, damping=1e-2)
        candidates.append(("obs", torch.sort(torch.topk(sal_obs, k=target_inter, largest=True, sorted=False).indices).values))
    elif method == "block_obs":
        sal_bobs = compute_block_obs_importance(
            w_full, g, target_inter=target_inter, n_steps=block_obs_steps, damping=5e-2, post_norm_scale=post_scale
        )
        candidates.append(("block_obs", torch.sort(torch.topk(sal_bobs, k=target_inter, largest=True, sorted=False).indices).values))
    elif method == "auto":
        candidates.append(("swiglu_output", keep_swiglu))
        sal_bobs = compute_block_obs_importance(
            w_full, g, target_inter=target_inter, n_steps=block_obs_steps, damping=5e-2, post_norm_scale=post_scale
        )
        keep_bobs = torch.sort(torch.topk(sal_bobs, k=target_inter, largest=True, sorted=False).indices).values
        if not torch.equal(keep_swiglu, keep_bobs):
            candidates.append(("block_obs", keep_bobs))
    else:
        raise ValueError(f"Unsupported NVFP4 dense pruning method '{method}'")

    zv = z_val.to(device=dev, dtype=torch.float32)
    y_ref = F.linear(zv, w_full)
    y_ref_sq = float(y_ref.pow(2).sum().item()) + 1e-18

    # Naive baseline is uncompensated swiglu_output slice
    w_k_base = w_full.index_select(1, keep_swiglu)
    if quantize_nvfp4:
        p_base = pack_modelopt_nvfp4(w_k_base.to(torch.bfloat16))
        w_k_base_eff = dequant_modelopt_nvfp4(p_base[0], p_base[1], p_base[2], dtype=torch.float32)
    else:
        p_base = None
        w_k_base_eff = w_k_base
    naive_se = float((y_ref - F.linear(zv.index_select(1, keep_swiglu), w_k_base_eff)).pow(2).sum().item())
    naive_mse = naive_se / max(y_ref.numel(), 1)
    naive_rel = (naive_se / y_ref_sq) ** 0.5

    best_se = float("inf")
    best_w_eff = w_k_base_eff
    best_packed = p_base
    best_damp = 0.0
    used_ridge = False
    best_rel_dw = 0.0
    best_keep_idx = keep_swiglu
    best_method_name = candidates[0][0]

    for cand_name, keep_idx in candidates:
        keep_mask = torch.zeros(orig_inter, dtype=torch.bool, device=dev)
        keep_mask[keep_idx] = True
        rem_idx = (~keep_mask).nonzero().squeeze(-1)
        zv_k = zv.index_select(1, keep_idx)

        w_k_naive = w_full.index_select(1, keep_idx)
        if quantize_nvfp4:
            p_naive = pack_modelopt_nvfp4(w_k_naive.to(torch.bfloat16))
            w_k_naive_eff = dequant_modelopt_nvfp4(p_naive[0], p_naive[1], p_naive[2], dtype=torch.float32)
        else:
            p_naive = None
            w_k_naive_eff = w_k_naive

        cand_naive_se = float((y_ref - F.linear(zv_k, w_k_naive_eff)).pow(2).sum().item())
        if cand_naive_se < best_se:
            best_se = cand_naive_se
            best_w_eff = w_k_naive_eff
            best_packed = p_naive
            best_damp = 0.0
            used_ridge = False
            best_rel_dw = 0.0
            best_keep_idx = keep_idx
            best_method_name = cand_name

        if rem_idx.numel() > 0:
            g_kk = g.index_select(0, keep_idx).index_select(1, keep_idx)
            g_kr = g.index_select(0, keep_idx).index_select(1, rem_idx)
            w_r = w_full.index_select(1, rem_idx)
            rhs = g_kr @ w_r.t()
            del g_kr, w_r

            w_k_norm = float(w_k_naive.norm().item()) + 1e-12
            for damp in damping_grid:
                if float(damp) <= 0.0:
                    continue
                chol = _damped_cholesky(g_kk, base_damping=float(damp))
                dw_t = torch.cholesky_solve(rhs, chol)
                w_cand = w_k_naive + dw_t.t()
                if quantize_nvfp4:
                    p_cand = pack_modelopt_nvfp4(w_cand.to(torch.bfloat16))
                    w_eff = dequant_modelopt_nvfp4(p_cand[0], p_cand[1], p_cand[2], dtype=torch.float32)
                else:
                    p_cand = None
                    w_eff = w_cand

                se = float((y_ref - F.linear(zv_k, w_eff)).pow(2).sum().item())
                if se < best_se:
                    best_se = se
                    best_w_eff = w_eff
                    best_packed = p_cand
                    best_damp = float(damp)
                    used_ridge = True
                    best_rel_dw = float(dw_t.norm().item()) / w_k_norm
                    best_keep_idx = keep_idx
                    best_method_name = cand_name
                del chol, dw_t, w_cand
            del g_kk, rhs

    final_mse = best_se / max(y_ref.numel(), 1)
    final_rel = (best_se / y_ref_sq) ** 0.5

    packed_cpu = None
    if best_packed is not None:
        packed_cpu = (best_packed[0].cpu(), best_packed[1].cpu(), best_packed[2].cpu())

    rep = DenseLayerPruneReport(
        layer_idx=layer_idx,
        orig_inter=orig_inter,
        kept_inter=target_inter,
        best_damping=best_damp,
        used_ridge=used_ridge,
        val_mse_naive=naive_mse,
        val_mse_final=final_mse,
        val_rel_err_naive=naive_rel,
        val_rel_err_final=final_rel,
        mean_rel_dw=best_rel_dw,
        selected_method=best_method_name,
    )
    return best_keep_idx.cpu(), best_w_eff.to(torch.bfloat16).cpu(), packed_cpu, rep


# ---------------------------------------------------------------------------
# 3. Sharded Safetensors Helper & Streaming Muse-Glimmer-1.5 NVFP4 Pruner
# ---------------------------------------------------------------------------
class _ShardedReader:
    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        idx_path = src_dir / "model.safetensors.index.json"
        if idx_path.exists():
            self.index = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: Dict[str, str] = self.index["weight_map"]
        else:
            self.index = None
            sf = src_dir / "model.safetensors"
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                self.weight_map = {k: sf.name for k in f.keys()}
        self._handles = {}

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                str(self.src_dir / shard_name), framework="pt", device="cpu"
            )
        return self._handles[shard_name]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        return self._get_handle(self.weight_map[key]).get_tensor(key)

    def get_nvfp4_dequant(self, prefix: str, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        w = self.get(f"{prefix}.weight").to(device)
        if self.has(f"{prefix}.weight_scale"):
            s = self.get(f"{prefix}.weight_scale").to(device)
            s2 = self.get(f"{prefix}.weight_scale_2").to(device)
            out = dequant_modelopt_nvfp4(w, s, s2, dtype=dtype)
            del w, s, s2
            return out
        return w.to(dtype)


def _load_muse_layer_gpu(
    reader: _ShardedReader,
    layer: nn.Module,
    layer_idx: int,
    device: torch.device,
) -> None:
    """Populate one MuseGlimmerTextDecoderLayer on GPU (~0.95 GB BF16)."""
    p = f"model.language_model.layers.{layer_idx}"
    # Norms (BF16 / FP32)
    for n_attr in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        mod = getattr(layer, n_attr)
        mod.weight = nn.Parameter(reader.get(f"{p}.{n_attr}.weight").to(device=device, dtype=torch.bfloat16), requires_grad=False)

    # Attention linears
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
        mod = getattr(layer.self_attn, proj, None)
        if mod is not None and reader.has(f"{p}.self_attn.{proj}.weight"):
            w = reader.get_nvfp4_dequant(f"{p}.self_attn.{proj}", device, dtype=torch.bfloat16)
            mod.weight = nn.Parameter(w, requires_grad=False)

    # MLP linears
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(layer.mlp, proj)
        w = reader.get_nvfp4_dequant(f"{p}.mlp.{proj}", device, dtype=torch.bfloat16)
        mod.weight = nn.Parameter(w, requires_grad=False)


def _release_muse_layer_gpu(layer: nn.Module) -> None:
    for name, _ in list(layer.named_parameters()):
        parent_name, _, attr = name.rpartition(".")
        parent = layer.get_submodule(parent_name) if parent_name else layer
        setattr(parent, attr, nn.Parameter(torch.empty(0, device="meta"), requires_grad=False))


@torch.no_grad()
def prune_muse_glimmer_nvfp4_streaming(
    src_dir: str,
    dst_dir: str,
    batches: Sequence[Dict[str, torch.Tensor]],
    target_intermediate_size: int,
    method: str = "auto",
    val_fraction: float = 0.2,
    damping_grid: Sequence[float] = (0.05, 0.2, 0.5, 1.5, 4.0),
    strip_vision: bool = True,
    dequant_embed_bf16: bool = True,
    micro_batch_seqs: int = 4,
    show_progress: bool = True,
) -> Dict:
    """Stream-prune a ModelOpt NVFP4 Muse-Glimmer-1.5 checkpoint along MLP width with Ridge reconstruction.

    Peak memory: <5 GB host RAM, <6 GB GPU VRAM.
    """
    from transformers import AutoConfig
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerTextDecoderLayer,
        MuseGlimmerTextNormedEmbedding,
        MuseGlimmerTextRotaryEmbedding,
    )

    if target_intermediate_size % 128 != 0:
        raise ValueError(f"target_intermediate_size ({target_intermediate_size}) must be a multiple of 128 for Marlin NVFP4")

    t0 = time.time()
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    full_cfg = AutoConfig.from_pretrained(str(src))
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg._attn_implementation = "sdpa"
    num_layers = int(text_cfg.num_hidden_layers)
    hidden_size = int(text_cfg.hidden_size)
    orig_inter = int(text_cfg.intermediate_size)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    reader = _ShardedReader(src)

    # Pad calibration batches cleanly
    n_seq = len(batches)
    pad_len = max(int(b["input_ids"].shape[-1]) for b in batches)
    n_val = max(1, int(round(n_seq * val_fraction))) if n_seq >= 2 else 0
    val_start = n_seq - n_val

    all_ids = torch.zeros((n_seq, pad_len), dtype=torch.long)
    all_mask = torch.zeros((n_seq, pad_len), dtype=torch.long)
    for i, b in enumerate(batches):
        ids = b["input_ids"]
        if ids.ndim == 2:
            ids = ids[0]
        mask = b.get("attention_mask", None)
        if mask is not None and mask.ndim == 2:
            mask = mask[0]
        L = ids.shape[0]
        all_ids[i, :L] = ids
        all_mask[i, :L] = mask if mask is not None else 1

    # Embed once on GPU using exact ModelOpt NVFP4 embed_tokens -> CPU BF16 [N_seq, pad_len, D]
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            embed = MuseGlimmerTextNormedEmbedding(
                text_cfg.vocab_size, hidden_size, text_cfg.pad_token_id, text_cfg.rms_norm_eps
            )
        embed.weight = nn.Parameter(
            reader.get_nvfp4_dequant("model.language_model.embed_tokens", dev, dtype=torch.bfloat16),
            requires_grad=False,
        )
        embed.embed_norm.to_empty(device=dev)
        rotary_emb = MuseGlimmerTextRotaryEmbedding(text_cfg).to(dev)
    finally:
        torch.set_default_dtype(prev_dt)

    h_chunks = []
    for s0 in range(0, n_seq, micro_batch_seqs):
        ids_b = all_ids[s0 : s0 + micro_batch_seqs].to(dev)
        h_chunks.append(embed(ids_b).to(torch.bfloat16).cpu())
    hidden_all = torch.cat(h_chunks, dim=0)
    del embed, h_chunks
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    pos_ids_1 = torch.arange(pad_len, device=dev).unsqueeze(0)
    pos_emb_full = rotary_emb(hidden_all[:1].to(dev), pos_ids_1)

    keep_indices_by_layer: Dict[int, torch.Tensor] = {}
    down_packed_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    reports: List[DenseLayerPruneReport] = []

    # Stream through all 52 layers sequentially (1 layer on GPU at a time!)
    for l_idx in range(num_layers):
        prev_dt = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                layer = MuseGlimmerTextDecoderLayer(text_cfg, l_idx)
        finally:
            torch.set_default_dtype(prev_dt)
        _load_muse_layer_gpu(reader, layer, l_idx, dev)
        layer.eval()

        # Pass 1: Run attention on all sequences -> store post-attn residual `h_mid` + accumulate FFN Gram G_train & z_val
        gram_train = torch.zeros((orig_inter, orig_inter), dtype=torch.float32, device=dev)
        z_val_chunks: List[torch.Tensor] = []
        h_mid_chunks: List[torch.Tensor] = []
        use_rope = bool(text_cfg.layer_rope_theta[l_idx])
        is_full = (text_cfg.layer_types[l_idx] == "full_attention")

        for s0 in range(0, n_seq, micro_batch_seqs):
            s1 = min(n_seq, s0 + micro_batch_seqs)
            sub_ranges = [(s0, val_start), (val_start, s1)] if (s0 < val_start < s1) else [(s0, s1)]
            for a, b in sub_ranges:
                hb = hidden_all[a:b].to(dev)
                am = all_mask[a:b].to(dev)
                mask_kwargs = {
                    "config": text_cfg,
                    "inputs_embeds": hb,
                    "attention_mask": am,
                    "cache": None,
                    "position_ids": pos_ids_1,
                }
                attn_mask = create_causal_mask(**mask_kwargs) if is_full else create_sliding_window_causal_mask(**mask_kwargs)
                res = hb
                h_norm = layer.input_layernorm(hb)
                attn_out, _ = layer.self_attn(
                    hidden_states=h_norm,
                    position_embeddings=pos_emb_full if use_rope else None,
                    attention_mask=attn_mask,
                    position_ids=pos_ids_1,
                    cache=None,
                )
                h_mid = res + layer.post_attention_layernorm(attn_out)
                h_mid_chunks.append(h_mid.to(torch.bfloat16).cpu())

                # Compute activated SwiGLU intermediate Z on valid non-pad tokens
                mlp_in = layer.pre_feedforward_layernorm(h_mid)
                valid = am.reshape(-1).to(torch.bool)
                x_v = mlp_in.reshape(-1, hidden_size)[valid]
                z = layer.mlp.act_fn(layer.mlp.gate_proj(x_v)) * layer.mlp.up_proj(x_v)  # [T_v, I]
                if a >= val_start:
                    z_val_chunks.append(z.to(torch.bfloat16).cpu())
                else:
                    zf = z.float()
                    gram_train.addmm_(zf.t(), zf)
                    del zf
                del hb, am, attn_mask, res, h_norm, attn_out, h_mid, mlp_in, x_v, z

        h_mid_all = torch.cat(h_mid_chunks, dim=0)
        z_val_all = torch.cat(z_val_chunks, dim=0)
        del h_mid_chunks, z_val_chunks

        # Solve neuron selection (swiglu_output / obs / block_obs / auto) + Closed-Form Ridge on down_proj
        post_ffn_w = getattr(getattr(layer, "post_feedforward_layernorm", None), "weight", None)
        keep_idx, w_down_new_bf16, packed_down, rep = prune_dense_mlp_layer_ridge_nvfp4(
            layer_idx=l_idx,
            down_weight_bf16=layer.mlp.down_proj.weight.data,
            gram_train=gram_train,
            z_val=z_val_all,
            target_inter=target_intermediate_size,
            damping_grid=damping_grid,
            quantize_nvfp4=True,
            device=dev,
            method=method,
            post_ffn_norm_weight=post_ffn_w.data if post_ffn_w is not None else None,
        )
        del gram_train, z_val_all
        keep_indices_by_layer[l_idx] = keep_idx
        assert packed_down is not None
        down_packed_by_layer[l_idx] = packed_down
        reports.append(rep)

        if show_progress:
            print(
                f"  [Dense-NVFP4 L{l_idx:02d}] {orig_inter}->{target_intermediate_size} | "
                f"method={rep.selected_method} ridge={int(rep.used_ridge)} damp={rep.best_damping:4.2f} | "
                f"rel_err {rep.val_rel_err_naive:.4f} -> {rep.val_rel_err_final:.4f} "
                f"(MSE -{rep.mse_reduction_pct:5.2f}%, |dW|={100*rep.mean_rel_dw:.2f}%)"
            )

        # Sequential Error-Feedback: advance hidden_all through ACTUAL PRUNED + NVFP4-PACKED MLP!
        k_dev = keep_idx.to(dev)
        w_gate_k = layer.mlp.gate_proj.weight.data.index_select(0, k_dev)
        w_up_k = layer.mlp.up_proj.weight.data.index_select(0, k_dev)
        w_down_k = w_down_new_bf16.to(dev)

        next_h_chunks = []
        for s0 in range(0, n_seq, micro_batch_seqs):
            hm = h_mid_all[s0 : s0 + micro_batch_seqs].to(dev)
            mlp_in = layer.pre_feedforward_layernorm(hm)
            zk = layer.mlp.act_fn(F.linear(mlp_in, w_gate_k)) * F.linear(mlp_in, w_up_k)
            ffn_out = F.linear(zk, w_down_k)
            h_next = hm + layer.post_feedforward_layernorm(ffn_out)
            next_h_chunks.append(h_next.to(torch.bfloat16).cpu())
            del hm, mlp_in, zk, ffn_out, h_next
        hidden_all = torch.cat(next_h_chunks, dim=0)
        del h_mid_all, next_h_chunks, w_gate_k, w_up_k, w_down_k, w_down_new_bf16
        _release_muse_layer_gpu(layer)
        del layer
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Write lossless sliced + Ridge-compensated sharded safetensors checkpoint
    skip_files = {"config.json", "model.safetensors.index.json"}
    for entry in src.iterdir():
        if entry.name.startswith(".") or entry.suffix == ".safetensors" or entry.name in skip_files:
            continue
        target = dst / entry.name
        if entry.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target)

    shards = sorted(set(reader.weight_map.values()))
    new_weight_map: Dict[str, str] = {}
    orig_bytes = 0
    new_bytes = 0
    dropped_keys = set()

    for shard_name in shards:
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(src / shard_name), framework="pt", device="cpu") as f:
            meta = f.metadata()
            for key in f.keys():
                t = f.get_tensor(key)
                orig_bytes += t.numel() * t.element_size()

                if strip_vision and any(key.startswith(pref) for pref in _VISION_PREFIXES):
                    dropped_keys.add(key)
                    continue

                # Optionally dequantize embed_tokens to BF16 for vLLM 0.35.0 VocabParallelEmbedding compatibility
                if dequant_embed_bf16 and key.startswith("model.language_model.embed_tokens."):
                    if key == "model.language_model.embed_tokens.weight":
                        t = reader.get_nvfp4_dequant(
                            "model.language_model.embed_tokens",
                            device=dev,
                            dtype=torch.bfloat16,
                        ).cpu()
                    else:
                        dropped_keys.add(key)
                        continue

                # Check if key belongs to layer MLP gate/up/down
                matched_mlp = False
                if key.startswith("model.language_model.layers.") and ".mlp." in key:
                    parts = key.split(".")
                    l_idx = int(parts[3])
                    proj = parts[5]
                    suf = parts[6]
                    k_idx = keep_indices_by_layer[l_idx]
                    if proj in ("gate_proj", "up_proj") and suf in ("weight", "weight_scale"):
                        t = t.index_select(0, k_idx).contiguous()
                        matched_mlp = True
                    elif proj == "down_proj" and suf in ("weight", "weight_scale", "weight_scale_2"):
                        pw, ps, ps2 = down_packed_by_layer[l_idx]
                        t = pw if suf == "weight" else (ps if suf == "weight_scale" else ps2)
                        matched_mlp = True

                new_bytes += t.numel() * t.element_size()
                out_tensors[key] = t
                new_weight_map[key] = shard_name

        if out_tensors:
            save_file(out_tensors, str(dst / shard_name), metadata=meta)
        del out_tensors

    # Update config.json (intermediate_size + remove dropped vision entries from quantized_layers)
    cfg_raw = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if isinstance(cfg_raw.get("text_config"), dict):
        cfg_raw["text_config"]["intermediate_size"] = target_intermediate_size
    elif "intermediate_size" in cfg_raw:
        cfg_raw["intermediate_size"] = target_intermediate_size

    qcfg = cfg_raw.get("quantization_config")
    if isinstance(qcfg, dict) and isinstance(qcfg.get("quantized_layers"), dict):
        ql = qcfg["quantized_layers"]
        if strip_vision:
            ql = {
                k: v for k, v in ql.items()
                if not any(k.startswith(pref) for pref in _VISION_PREFIXES)
            }
        if dequant_embed_bf16:
            ql.pop("model.language_model.embed_tokens", None)
        qcfg["quantized_layers"] = ql
    (dst / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n", encoding="utf-8")

    # Write updated model.safetensors.index.json
    new_index = {
        "metadata": {"total_size": new_bytes},
        "weight_map": new_weight_map,
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2) + "\n", encoding="utf-8")

    mean_mse_red = sum(r.mse_reduction_pct for r in reports) / max(len(reports), 1)
    summary = {
        "src_dir": str(src),
        "dst_dir": str(dst),
        "orig_intermediate_size": orig_inter,
        "kept_intermediate_size": target_intermediate_size,
        "strip_vision": strip_vision,
        "orig_gb": round(orig_bytes / 1e9, 3),
        "new_gb": round(new_bytes / 1e9, 3),
        "saved_gb": round((orig_bytes - new_bytes) / 1e9, 3),
        "mean_mse_reduction_pct": round(mean_mse_red, 2),
        "layers_used_ridge": sum(1 for r in reports if r.used_ridge),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (dst / "dense_prune_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Streaming Dense NVFP4 Prune DONE -> {dst}: {summary['orig_gb']} GB -> {summary['new_gb']} GB "
        f"(saved {summary['saved_gb']} GB, Ridge mean MSE -{summary['mean_mse_reduction_pct']:.2f}% across "
        f"{summary['layers_used_ridge']}/{num_layers} layers) in {summary['elapsed_s']}s"
    )
    return summary


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Streaming Dense ModelOpt NVFP4 OBS/Block-OBS/SwiGLU Pruner (<5 GB RAM)")
    p.add_argument("--model", required=True, help="Local path or HF snapshot directory of ModelOpt NVFP4 checkpoint")
    p.add_argument("--output_dir", required=True, help="Output directory for pruned NVFP4 checkpoint")
    p.add_argument("--target_inter", type=int, required=True, help="Target MLP intermediate_size (multiple of 128)")
    p.add_argument("--method", choices=["auto", "block_obs", "obs", "swiglu_output"], default="auto")
    p.add_argument("--num_cal", type=int, default=120, help="Total calibration sequences")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--use_chat_template", action="store_true", default=True, help="Apply native tokenizer chat_template")
    p.add_argument("--strip_vision", action="store_true", help="Drop vision tower weights & config entries")
    p.add_argument("--dequant_embed_bf16", action="store_true", help="Convert embed_tokens to BF16 for vLLM compatibility")
    args = p.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k", split="train")
    batches = []
    for row in ds:
        msgs = row.get("messages") or row.get("conversations")
        if args.use_chat_template and isinstance(msgs, list) and msgs and getattr(tok, "chat_template", None):
            try:
                t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                t = "\n".join(str(m.get("content") or m.get("value") or "") for m in msgs)
        elif isinstance(msgs, list) and msgs:
            t = "\n".join(str(m.get("content") or m.get("value") or "") for m in msgs)
        else:
            t = str(row.get("text") or row.get("prompt") or "")
        if len(t) > 120:
            ids = torch.tensor(tok.encode(t, add_special_tokens=False)[: args.max_length], dtype=torch.long)
            if ids.numel() >= 32:
                batches.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
        if len(batches) >= args.num_cal:
            break
    prune_muse_glimmer_nvfp4_streaming(
        src_dir=args.model,
        dst_dir=args.output_dir,
        batches=batches,
        target_intermediate_size=args.target_inter,
        method=args.method,
        strip_vision=args.strip_vision,
        dequant_embed_bf16=args.dequant_embed_bf16,
    )


if __name__ == "__main__":
    main()

