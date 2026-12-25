import json
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.method.moe_locate import MoEExpertsKind, find_moe_layers
from src.method.moe_prune import (
    collect_moe_expert_stats,
    prune_moe_model_inplace,
    select_experts_to_keep,
)
from src.method.moe_reconstruct import (
    apply_reconstructed_w2_inplace,
    dequant_mxfp8,
    dequant_nvfp4,
    pack_mxfp8,
    pack_nvfp4,
    reconstruct_moe_experts_inmemory,
    solve_moe_layer_ridge,
)
from src.method.moe_safetensors import slice_moe_safetensors_checkpoint


class TinyRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.1)
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts))

    def forward(self, x: torch.Tensor):
        logits = F.linear(x.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights, indices


class TinyFused3DExperts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, intermediate: int):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate, hidden) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, intermediate) * 0.1)
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hits = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hits:
            idx = int(e[0].item())
            if idx == self.num_experts:
                continue
            pos, tok = torch.where(mask[idx])
            gu = F.linear(hidden_states[tok], self.gate_up_proj[idx])
            g, u = gu.chunk(2, dim=-1)
            out = F.linear(self.act_fn(g) * u, self.down_proj[idx])
            final.index_add_(0, tok, (out * top_k_weights[tok, pos, None]).float())
        return final.to(hidden_states.dtype)


class TinySparseMoE(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_experts: int, top_k: int):
        super().__init__()
        self.gate = TinyRouter(hidden, num_experts, top_k)
        self.experts = TinyFused3DExperts(num_experts, hidden, intermediate)

    def forward(self, x: torch.Tensor):
        b, s, h = x.shape
        flat = x.reshape(-1, h)
        _, w, idx = self.gate(flat)
        out = self.experts(flat, idx, w)
        return out.reshape(b, s, h)


class TinyLoopedMoELM(nn.Module):
    """Synthetic looped MoE (layer 1 runs 3x) with a dense vision tower to test discovery."""

    def __init__(self, vocab: int = 32, hidden: int = 16, inter: int = 8, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(n_routed_experts=num_experts, num_experts_per_tok=top_k)
        )
        self.embed = nn.Embedding(vocab, hidden)
        # Dense vision dummy that MUST NOT be selected over MoE layers.
        self.visual = nn.Module()
        self.visual.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, inter), nn.Linear(inter, hidden)) for _ in range(4)
        ])
        self.model = nn.Module()
        self.model.layers = nn.ModuleList()
        for _ in range(3):
            layer = nn.Module()
            layer.mlp = TinySparseMoE(hidden, inter, num_experts, top_k)
            self.model.layers.append(layer)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        # Layer 0 once, Layer 1 three times (looped!), Layer 2 once.
        h = h + self.model.layers[0].mlp(h)
        for _ in range(3):
            h = h + self.model.layers[1].mlp(h)
        h = h + self.model.layers[2].mlp(h)
        return SimpleNamespace(logits=self.lm_head(h))


class TestMoEPruning(unittest.TestCase):
    def test_discovery_skips_vision_and_looped_reap_beats_freq(self):
        torch.manual_seed(0)
        model = TinyLoopedMoELM(num_experts=8, top_k=2)

        moe_layers = find_moe_layers(model)
        self.assertEqual(len(moe_layers), 3)
        self.assertTrue(all(m.kind == MoEExpertsKind.FUSED_3D for m in moe_layers))

        # Make expert 0 in layer 0 a "frequent sink" (high routing bias, ZERO output weights),
        # and experts 4,5 high-energy experts.
        l0_mlp = model.model.layers[0].mlp
        with torch.no_grad():
            l0_mlp.gate.e_score_correction_bias.zero_()
            l0_mlp.gate.e_score_correction_bias[0] = 5.0  # always routed
            l0_mlp.gate.e_score_correction_bias[4] = 3.0
            l0_mlp.gate.e_score_correction_bias[5] = 2.5
            l0_mlp.experts.down_proj[0].zero_()  # zero contribution!
            l0_mlp.experts.down_proj[4].mul_(10.0)
            l0_mlp.experts.down_proj[5].mul_(10.0)

        batches = [
            {
                "input_ids": torch.randint(0, 32, (2, 6)),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]]),
            }
            for _ in range(3)
        ]

        stats = collect_moe_expert_stats(model, batches, moe_layers, show_progress=False)

        # Layer 0 called 3 times (once/batch), Layer 1 called 9 times (3 loops/batch!).
        self.assertEqual(stats[0].calls, 3)
        self.assertEqual(stats[1].calls, 9)
        # Pad tokens excluded: 7 valid tokens per batch * 3 batches = 21 tokens.
        self.assertEqual(stats[0].tokens_seen, 21)
        self.assertEqual(stats[1].tokens_seen, 63)

        # Expert 0 has highest frequency, but REAP score == 0.0 -> pruned by REAP!
        self.assertGreater(stats[0].freq[0].item(), 0.0)
        self.assertAlmostEqual(stats[0].reap[0].item(), 0.0, places=6)

        keep_reap = select_experts_to_keep(stats, kept_experts=4, metric="reap", top_k=2)
        self.assertNotIn(0, keep_reap[0].tolist())
        self.assertIn(4, keep_reap[0].tolist())

        # In-place pruning slices tensors cleanly and updates config.
        new_count = prune_moe_model_inplace(model, keep_reap, moe_layers)
        self.assertEqual(new_count, 4)
        self.assertEqual(model.config.text_config.n_routed_experts, 4)
        self.assertEqual(model.model.layers[0].mlp.experts.gate_up_proj.shape[0], 4)
        self.assertEqual(model.model.layers[0].mlp.gate.weight.shape[0], 4)
        self.assertEqual(model.model.layers[0].mlp.gate.e_score_correction_bias.shape[0], 4)

        out = model(batches[0]["input_ids"])
        self.assertEqual(tuple(out.logits.shape), (2, 6, 32))

    def test_lossless_safetensors_slicing_preserves_nvfp4_mxfp8_and_strips_vision(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            src.mkdir()

            orig_e = 8
            kept_idx = {0: torch.tensor([1, 3, 5, 7]), 1: torch.tensor([0, 2, 4, 6])}

            # Synthetic packed NVFP4 (uint8) on layer 0 + MXFP8 (float8_e4m3fn) on layer 1 + vision.
            tensors = {
                "model.llm.embed.weight": torch.randn(16, 8, dtype=torch.bfloat16),
                "model.llm.layers.0.mlp.experts.w13_weight": torch.randint(0, 255, (orig_e, 16, 4), dtype=torch.uint8),
                "model.llm.layers.0.mlp.experts.w13_weight_scale": torch.randint(1, 120, (orig_e, 16, 1), dtype=torch.uint8),
                "model.llm.layers.0.mlp.experts.w13_weight_amax": torch.arange(orig_e, dtype=torch.float32),
                "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": torch.tensor(448.0, dtype=torch.float32),
                "model.llm.layers.0.mlp.gate.weight": torch.arange(orig_e * 8, dtype=torch.bfloat16).reshape(orig_e, 8),
                "model.llm.layers.0.mlp.gate.bias": torch.arange(orig_e, dtype=torch.float32),
                "model.llm.layers.1.mlp.experts.w2_weight": torch.randn(orig_e, 8, 8).to(torch.float8_e4m3fn),
                "model.llm.layers.1.mlp.gate.weight": torch.arange(orig_e * 8, dtype=torch.bfloat16).reshape(orig_e, 8),
                "model.visual.backbone.layers.0.mlp.c_fc.weight": torch.randn(16, 8, dtype=torch.bfloat16),
            }
            save_file(tensors, str(src / "model-00001-of-00001.safetensors"))

            (src / "model.safetensors.index.json").write_text(
                json.dumps({
                    "metadata": {"total_size": 1234},
                    "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
                })
            )
            (src / "config.json").write_text(
                json.dumps({
                    "model_type": "inkling2_loop",
                    "text_config": {"n_routed_experts": orig_e, "num_experts_per_tok": 2},
                    "vision_config": {"hidden_size": 16},
                })
            )
            (src / "hf_quant_config.json").write_text(
                json.dumps({
                    "quant_method": "inkling2",
                    "model": {
                        "parameter_groups": [
                            {"tensors": ["model.visual.backbone.layers.0.mlp.c_fc.weight", "model.llm.embed.weight"]},
                            {"tensors": ["model.llm.layers.0.mlp.experts.w13_weight"]},
                        ]
                    },
                })
            )

            report = slice_moe_safetensors_checkpoint(
                src_dir=str(src),
                dst_dir=str(dst),
                keep_indices=kept_idx,
                orig_num_experts=orig_e,
                strip_vision=True,
                strip_vision_config=False,
            )

            self.assertEqual(report.kept_num_experts, 4)
            self.assertEqual(report.tensors_dropped, 1)
            self.assertEqual(report.tensors_sliced, 7)
            self.assertLess(report.new_bytes, report.orig_bytes)

            with safe_open(str(dst / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                self.assertNotIn("model.visual.backbone.layers.0.mlp.c_fc.weight", keys)
                w13 = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight")
                self.assertEqual(w13.dtype, torch.uint8)
                self.assertEqual(tuple(w13.shape), (4, 16, 4))
                self.assertTrue(torch.equal(w13, tensors["model.llm.layers.0.mlp.experts.w13_weight"][kept_idx[0]]))

                # Scalar outer_scale_denominator must remain untouched.
                denom = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator")
                self.assertEqual(denom.ndim, 0)
                self.assertEqual(float(denom.item()), 448.0)

                w2 = f.get_tensor("model.llm.layers.1.mlp.experts.w2_weight")
                self.assertEqual(w2.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(w2.shape), (4, 8, 8))

                gb = f.get_tensor("model.llm.layers.0.mlp.gate.bias")
                self.assertEqual(gb.tolist(), [1.0, 3.0, 5.0, 7.0])

            out_cfg = json.loads((dst / "config.json").read_text())
            self.assertEqual(out_cfg["text_config"]["n_routed_experts"], 4)
            self.assertIn("vision_config", out_cfg)

            out_qcfg = json.loads((dst / "hf_quant_config.json").read_text())
            self.assertEqual(
                out_qcfg["model"]["parameter_groups"][0]["tensors"],
                ["model.llm.embed.weight"],
            )

    def test_module_list_moe_discovery_reap_and_inplace_prune(self):
        torch.manual_seed(7)

        class SingleExpert(nn.Module):
            def __init__(self, h, i):
                super().__init__()
                self.fc1 = nn.Linear(h, i, bias=False)
                self.fc2 = nn.Linear(i, h, bias=False)

            def forward(self, x):
                return self.fc2(F.silu(self.fc1(x)))

        class ModuleListMoE(nn.Module):
            def __init__(self, h=12, i=6, e=6, top_k=2):
                super().__init__()
                self.gate = TinyRouter(h, e, top_k)
                self.experts = nn.ModuleList([SingleExpert(h, i) for _ in range(e)])
                self.num_experts = e

            def forward(self, x):
                b, s, h = x.shape
                flat = x.reshape(-1, h)
                _, w, idx = self.gate(flat)
                out = torch.zeros_like(flat)
                for e_idx, exp in enumerate(self.experts):
                    match = idx == e_idx
                    tok, pos = torch.where(match)
                    if tok.numel() == 0:
                        continue
                    out.index_add_(0, tok, exp(flat[tok]) * w[tok, pos, None])
                return out.reshape(b, s, h)

        class TinyModuleListLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(num_local_experts=6, num_experts_per_tok=2)
                self.embed = nn.Embedding(24, 12)
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Module()])
                self.model.layers[0].block_sparse_moe = ModuleListMoE()
                self.lm_head = nn.Linear(12, 24, bias=False)

            def get_input_embeddings(self):
                return self.embed

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                h = self.embed(input_ids)
                h = h + self.model.layers[0].block_sparse_moe(h)
                return SimpleNamespace(logits=self.lm_head(h))

        model = TinyModuleListLM()
        with torch.no_grad():
            model.model.layers[0].block_sparse_moe.experts[0].fc2.weight.zero_()
            model.model.layers[0].block_sparse_moe.experts[1].fc2.weight.zero_()
            model.model.layers[0].block_sparse_moe.gate.e_score_correction_bias[0] = 4.0

        moe_layers = find_moe_layers(model)
        self.assertEqual(len(moe_layers), 1)
        self.assertEqual(moe_layers[0].kind, MoEExpertsKind.MODULE_LIST)

        batches = [{"input_ids": torch.randint(0, 24, (2, 5))} for _ in range(3)]
        stats = collect_moe_expert_stats(model, batches, moe_layers, show_progress=False)
        self.assertAlmostEqual(stats[0].reap[0].item(), 0.0, places=6)
        self.assertAlmostEqual(stats[0].reap[1].item(), 0.0, places=6)

        keep = select_experts_to_keep(stats, kept_experts=4, metric="reap", top_k=2)
        self.assertEqual(keep[0].tolist(), [2, 3, 4, 5])

        prune_moe_model_inplace(model, keep, moe_layers)
        self.assertEqual(model.config.num_local_experts, 4)
        self.assertEqual(len(model.model.layers[0].block_sparse_moe.experts), 4)
        out = model(batches[0]["input_ids"])
        self.assertEqual(tuple(out.logits.shape), (2, 5, 24))

    def test_moe_ridge_reconstruction_reduces_pruning_error_inmemory(self):
        import copy

        torch.manual_seed(123)
        model = TinyLoopedMoELM(vocab=32, hidden=16, inter=8, num_experts=8, top_k=2)
        # Create correlated experts so surviving experts can absorb pruned experts' signal.
        with torch.no_grad():
            for layer in model.model.layers:
                base_gu = torch.randn(2 * 8, 16) * 0.2
                base_dn = torch.randn(16, 8) * 0.2
                for e in range(8):
                    layer.mlp.experts.gate_up_proj[e].copy_(base_gu + 0.08 * torch.randn_like(base_gu))
                    layer.mlp.experts.down_proj[e].copy_(base_dn + 0.08 * torch.randn_like(base_dn))

        batches = [{"input_ids": torch.randint(0, 32, (4, 16))} for _ in range(15)]
        eval_ids = torch.randint(0, 32, (4, 16))
        with torch.no_grad():
            ref_logits = model(eval_ids).logits

        moe_layers = find_moe_layers(model)
        stats = collect_moe_expert_stats(model, batches, moe_layers, show_progress=False)
        keep = select_experts_to_keep(stats, kept_experts=4, metric="reap", top_k=2)

        # Clone 1: naive REAP pruning
        m_naive = copy.deepcopy(model)
        prune_moe_model_inplace(m_naive, keep)
        with torch.no_grad():
            naive_err = (m_naive(eval_ids).logits - ref_logits).pow(2).mean().item()

        # Clone 2: REAP + Closed-form MoE Ridge reconstruction
        m_ridge = copy.deepcopy(model)
        res = reconstruct_moe_experts_inmemory(
            m_ridge, batches, keep, min_tokens=8, rho_max=0.5, show_progress=False
        )
        prune_moe_model_inplace(m_ridge, keep)
        apply_reconstructed_w2_inplace(m_ridge, res.w2_bf16_by_layer)
        with torch.no_grad():
            ridge_err = (m_ridge(eval_ids).logits - ref_logits).pow(2).mean().item()

        self.assertEqual(len(res.reports), 3)
        self.assertTrue(all(r.val_mse_after <= r.val_mse_before for r in res.reports))
        self.assertLess(ridge_err, naive_err)

    def test_quant_aware_nvfp4_and_mxfp8_gate_is_monotonic(self):
        torch.manual_seed(42)
        k, d_out, d_in = 4, 32, 32
        orig_w2 = torch.randn(k, d_out, d_in, dtype=torch.bfloat16) * 0.1
        true_dw = torch.randn(k, d_out, d_in, dtype=torch.float32) * 0.05

        # Synthetic train & val activations
        t_val = 64
        h_mats = torch.zeros(k, d_in, d_in)
        g_mats = torch.zeros(k, d_in, d_out)
        counts = torch.full((k,), 128, dtype=torch.long)
        val_a, val_w, val_tok = [], [], []
        val_err = torch.zeros(t_val, d_out)

        for s in range(k):
            a_tr = torch.randn(128, d_in)
            w_tr = torch.full((128,), 0.5)
            err_tr = (a_tr @ true_dw[s].t()) * w_tr[:, None]
            h_mats[s] = (a_tr * w_tr[:, None]).t() @ (a_tr * w_tr[:, None])
            g_mats[s] = (a_tr * w_tr[:, None]).t() @ err_tr

            a_v = torch.randn(t_val, d_in, dtype=torch.bfloat16)
            w_v = torch.full((t_val,), 0.5)
            tok_v = torch.arange(t_val, dtype=torch.long)
            val_err += (a_v.float() @ true_dw[s].t()) * w_v[:, None]
            val_a.append(a_v)
            val_w.append(w_v)
            val_tok.append(tok_v)

        # Test MXFP8 exact round-trip + gate
        p_w8, p_s8 = pack_mxfp8(orig_w2)
        orig_mxfp8_deq = dequant_mxfp8(p_w8, p_s8, dtype=torch.bfloat16)
        _, packed8, rep8 = solve_moe_layer_ridge(
            layer_idx=20,
            orig_w2=orig_mxfp8_deq,
            h_mats=h_mats,
            g_mats=g_mats,
            train_counts=counts,
            val_a_by_expert=val_a,
            val_w_by_expert=val_w,
            val_tok_by_expert=val_tok,
            val_err=val_err.to(torch.bfloat16),
            val_y_full_sq=float(val_err.pow(2).sum().item()) * 4.0,
            min_tokens=16,
            rho_max=1.0,
            quant_mode="mxfp8",
            orig_packed_w2={"weight": p_w8, "scale": p_s8},
            device=torch.device("cpu"),
        )
        self.assertGreater(rep8.accepted_experts, 0)
        self.assertLess(rep8.val_mse_after, rep8.val_mse_before)
        self.assertIn("weight", packed8)

        # Test NVFP4 gate monotonicity
        denom = torch.tensor([2688.0], dtype=torch.float32)
        p_w4, p_s4, p_a4 = pack_nvfp4(orig_w2, denominator=denom)
        orig_nvfp4_deq = dequant_nvfp4(p_w4, p_s4, p_a4, denominator=denom, dtype=torch.bfloat16)
        _, packed4, rep4 = solve_moe_layer_ridge(
            layer_idx=0,
            orig_w2=orig_nvfp4_deq,
            h_mats=h_mats,
            g_mats=g_mats,
            train_counts=counts,
            val_a_by_expert=val_a,
            val_w_by_expert=val_w,
            val_tok_by_expert=val_tok,
            val_err=val_err.to(torch.bfloat16),
            val_y_full_sq=float(val_err.pow(2).sum().item()) * 4.0,
            min_tokens=16,
            rho_max=1.0,
            quant_mode="nvfp4",
            orig_packed_w2={"weight": p_w4, "scale": p_s4, "amax": p_a4, "denominator": denom},
            device=torch.device("cpu"),
        )
        self.assertLessEqual(rep4.val_mse_after, rep4.val_mse_before)
        self.assertGreater(rep4.accepted_experts, 0)
        self.assertEqual(packed4["weight"].dtype, torch.uint8)


if __name__ == "__main__":
    unittest.main()
