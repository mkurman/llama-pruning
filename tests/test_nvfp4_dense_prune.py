import unittest
import torch

from src.method.nvfp4_dense_prune import (
    dequant_modelopt_nvfp4,
    pack_modelopt_nvfp4,
    prune_dense_mlp_layer_ridge_nvfp4,
    slice_modelopt_nvfp4_rows,
)
from src.method.reconstruct import compute_block_obs_importance, compute_obs_importance
from src.method.scorers import get_scorer


class TestNVFP4DensePrune(unittest.TestCase):
    def test_modelopt_nvfp4_roundtrip_and_row_slice(self):
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.1
        p_w, p_s, p_s2 = pack_modelopt_nvfp4(w)
        self.assertEqual(p_w.dtype, torch.uint8)
        self.assertEqual(tuple(p_w.shape), (64, 64))
        self.assertEqual(p_s.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(p_s.shape), (64, 8))

        w_deq = dequant_modelopt_nvfp4(p_w, p_s, p_s2, dtype=torch.bfloat16)
        rel_err = (w_deq.float() - w.float()).norm() / w.float().norm()
        self.assertLess(rel_err.item(), 0.12)

        # Idempotent round-trip on already-quantized weights must be near-exact
        p_w2, p_s_2, p_s2_2 = pack_modelopt_nvfp4(w_deq)
        w_deq2 = dequant_modelopt_nvfp4(p_w2, p_s_2, p_s2_2, dtype=torch.bfloat16)
        rt_err = (w_deq2.float() - w_deq.float()).norm() / w_deq.float().norm()
        self.assertLess(rt_err.item(), 0.01)

        keep = torch.tensor([0, 5, 10, 15, 20, 30, 40, 63])
        sw, ss = slice_modelopt_nvfp4_rows(p_w, p_s, keep)
        w_slice_deq = dequant_modelopt_nvfp4(sw, ss, p_s2, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(w_slice_deq, w_deq[keep]))

    def test_dense_ridge_nvfp4_beats_naive_on_correlated_ffn(self):
        torch.manual_seed(7)
        d_out, orig_i, kept_i = 64, 128, 96
        w_down = torch.randn(d_out, orig_i, dtype=torch.bfloat16) * 0.1
        # Correlated intermediate activations so Ridge can absorb pruned columns cleanly
        latent_tr = torch.randn(512, 48)
        proj = torch.randn(48, orig_i) * 0.3
        z_tr = latent_tr @ proj + 0.05 * torch.randn(512, orig_i)
        latent_val = torch.randn(128, 48)
        z_val = (latent_val @ proj + 0.05 * torch.randn(128, orig_i)).to(torch.bfloat16)

        g_tr = z_tr.t() @ z_tr
        keep_idx, w_new, packed, rep = prune_dense_mlp_layer_ridge_nvfp4(
            layer_idx=0,
            down_weight_bf16=w_down,
            gram_train=g_tr,
            z_val=z_val,
            target_inter=kept_i,
            quantize_nvfp4=True,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(keep_idx), kept_i)
        self.assertEqual(tuple(w_new.shape), (d_out, kept_i))
        self.assertIsNotNone(packed)
        self.assertTrue(rep.used_ridge)
        self.assertLess(rep.val_mse_final, rep.val_mse_naive)
        self.assertGreater(rep.mse_reduction_pct, 25.0)

    def test_block_obs_preserves_collinear_twins_and_scorer_registry(self):
        spec = get_scorer("block_obs")
        self.assertIsNotNone(spec)
        self.assertTrue(spec.needs_gram)

        torch.manual_seed(11)
        d_out, orig_i, kept_i = 32, 32, 16
        # Three strong collinear twin pairs (0,1), (2,3), (4,5): single-shot OBS penalizes
        # all 6 simultaneously and drops entire feature pairs, whereas 8-step Block-OBS
        # drops the weaker twin first and rescues its surviving partner in the next step!
        z_ind = torch.randn(512, orig_i)
        for a, b in ((0, 1), (2, 3), (4, 5)):
            z_ind[:, b] = z_ind[:, a] + 0.01 * torch.randn(512)
        g_tr = z_ind.t() @ z_ind

        w_down = torch.randn(d_out, orig_i) * 0.40
        for idx, (a, b) in enumerate(((0, 1), (2, 3), (4, 5))):
            w_down[:, a] = torch.randn(d_out) * (0.65 + 0.02 * idx)
            w_down[:, b] = 0.75 * w_down[:, a]

        obs_scores = compute_obs_importance(w_down, g_tr, damping=1e-2)
        obs_top = set(torch.topk(obs_scores, k=kept_i).indices.tolist())
        obs_pairs_kept = sum(1 for a, b in ((0, 1), (2, 3), (4, 5)) if len(obs_top.intersection({a, b})) >= 1)
        self.assertEqual(obs_pairs_kept, 0)

        scores_8 = compute_block_obs_importance(w_down, g_tr, target_inter=kept_i, n_steps=8, damping=1e-2)
        top_8 = set(torch.topk(scores_8, k=kept_i).indices.tolist())
        bobs8_pairs_kept = sum(1 for a, b in ((0, 1), (2, 3), (4, 5)) if len(top_8.intersection({a, b})) == 1)
        self.assertGreaterEqual(bobs8_pairs_kept, 2)

        scores_full = compute_block_obs_importance(w_down, g_tr, target_inter=kept_i, n_steps=16, damping=1e-2)
        top_full = set(torch.topk(scores_full, k=kept_i).indices.tolist())
        for a, b in ((0, 1), (2, 3), (4, 5)):
            self.assertEqual(len(top_full.intersection({a, b})), 1)

        z_val = z_ind[:128].to(torch.bfloat16)
        post_w = torch.linspace(-0.2, 0.4, d_out, dtype=torch.bfloat16)
        keep_idx, _, _, rep = prune_dense_mlp_layer_ridge_nvfp4(
            layer_idx=1,
            down_weight_bf16=w_down.to(torch.bfloat16),
            gram_train=g_tr,
            z_val=z_val,
            target_inter=kept_i,
            quantize_nvfp4=False,
            device=torch.device("cpu"),
            method="auto",
            post_ffn_norm_weight=post_w,
        )
        self.assertEqual(len(keep_idx), kept_i)
        self.assertIn(rep.selected_method, ("swiglu_output", "block_obs"))
        self.assertLessEqual(rep.val_mse_final, rep.val_mse_naive)


if __name__ == "__main__":
    unittest.main()
