import unittest
import torch

from src.method.nvfp4_dense_prune import (
    dequant_modelopt_nvfp4,
    pack_modelopt_nvfp4,
    prune_dense_mlp_layer_ridge_nvfp4,
    slice_modelopt_nvfp4_rows,
)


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


if __name__ == "__main__":
    unittest.main()
