#!/usr/bin/env python3
"""Unit tests for Techniques 2 & 3 (mixed-precision hybrid GPTQ recipe + LoRA merge-fidelity gate)."""

from __future__ import annotations

import json
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fuse_lora_into_gguf as fuse_mod  # noqa: E402
import quantize_hybrid_mixed_gptq as quant_mod  # noqa: E402
import verify_lora_merge_fidelity as verify_mod  # noqa: E402


def _write_synthetic_peft_dir(root: Path, *, delta_scale: float, rank: int = 4, dim: int = 64) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank * 2,
        "target_modules": ["q_proj", "out_proj"],
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = random.Random(42)
    tensors = {}
    for layer in (0, 1):
        for name in (
            f"base_model.model.model.layers.{layer}.self_attn.q_proj",
            f"base_model.model.model.layers.{layer}.linear_attn.out_proj",
        ):
            a_vals = [rng.gauss(0.0, delta_scale) for _ in range(rank * dim)]
            b_vals = [rng.gauss(0.0, delta_scale) for _ in range(dim * rank)]
            tensors[f"{name}.lora_A.weight"] = ([rank, dim], a_vals)
            tensors[f"{name}.lora_B.weight"] = ([dim, rank], b_vals)

    header = {}
    blobs = []
    offset = 0
    for k, (shape, vals) in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        header[k] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header).encode("utf-8")
    with (root / "adapter_model.safetensors").open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)
    return root


class TestHybridMixedPrecisionQuantization(unittest.TestCase):
    def test_qwen35_and_qwen4_recipes_pin_ssm_and_boundary_layers(self) -> None:
        r35 = quant_mod.build_llmcompressor_recipe_dict(num_layers=32, boundary_layers=2)
        ignores35 = r35["default_stage"]["default_modifiers"]["GPTQModifier"]["ignore"]
        self.assertIn(r"re:^lm_head$", ignores35)
        self.assertTrue(any(r"layers\.0\..*" in p for p in ignores35))
        self.assertTrue(any(r"layers\.31\..*" in p for p in ignores35))
        self.assertTrue(any(r"layers\.2\.linear_attn\.in_proj_qkv$" in p for p in ignores35))
        # Layer 3 is full_attention (interval=4), should not get linear_attn ignore
        self.assertFalse(any(r"layers\.3\.linear_attn\." in p for p in ignores35))
        yaml_text = quant_mod.render_recipe_yaml(r35)
        self.assertIn("scheme: W4A16", yaml_text)
        self.assertIn("block_size: 128", yaml_text)

        llama_args = quant_mod.build_llama_quantize_tensor_type_args(
            num_layers=40, boundary_layers=2, keep_shared_expert=True
        )
        joined = " ".join(llama_args)
        self.assertIn("ssm_(?:in|out|a|dt|ba|conv1d)", joined)
        self.assertIn("blk\\.(?:0|1|38|39)", joined)
        self.assertIn("ffn_(?:gate|up|down)_shexp", joined)

    def test_long_trajectory_calibration_rejects_short_rows_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "calib.jsonl"
            short_row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
            long_body = ("tool_call step output " * 900).strip()
            long_row_1 = {"messages": [{"role": "user", "content": long_body + " A"}]}
            long_row_2 = {"messages": [{"role": "user", "content": long_body + " B"}]}
            src.write_text(
                "\n".join([
                    json.dumps(short_row),
                    json.dumps(long_row_1),
                    json.dumps(long_row_1),  # duplicate
                    json.dumps(long_row_2),
                ]) + "\n",
                encoding="utf-8",
            )

            fail_res = quant_mod.filter_long_trajectories(src, min_tokens=4096, num_samples=4, allow_partial=False)
            self.assertFalse(fail_res["ok"])
            self.assertEqual(fail_res["stats"]["rejected_short"], 1)
            self.assertEqual(fail_res["stats"]["rejected_duplicate"], 1)

            ok_res = quant_mod.filter_long_trajectories(src, min_tokens=4096, num_samples=2, allow_partial=False)
            self.assertTrue(ok_res["ok"])
            self.assertEqual(ok_res["stats"]["selected_rows"], 2)
            self.assertGreaterEqual(ok_res["stats"]["token_min"], 4096)


class TestLoraMergeFidelityGate(unittest.TestCase):
    def test_tiny_rl_delta_flagged_keep_unmerged_and_large_sft_delta_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tiny_dir = _write_synthetic_peft_dir(Path(td) / "tiny_grpo", delta_scale=0.0012)
            big_dir = _write_synthetic_peft_dir(Path(td) / "strong_sft", delta_scale=0.06)

            tiny_report = verify_mod.audit_lora_adapter_weights(tiny_dir, weight_rms=0.02, max_rows_per_tensor=32)
            self.assertEqual(tiny_report["verdict"], "KEEP_UNMERGED_LORA")
            self.assertGreater(tiny_report["summary"]["mean_bf16_zeroed_ratio"], 0.35)
            self.assertIn("linear_attn", tiny_report["by_family"])
            self.assertIn("self_attn", tiny_report["by_family"])

            big_report = verify_mod.audit_lora_adapter_weights(big_dir, weight_rms=0.02, max_rows_per_tensor=32)
            self.assertIn(big_report["verdict"], ("MERGE_SAFE", "MERGE_WARN_BF16_LOSS"))
            self.assertGreater(big_report["summary"]["mean_bf16_cosine"], 0.99)
            self.assertLess(big_report["summary"]["mean_bf16_zeroed_ratio"], 0.05)

            # Verify optional --base-weights safetensors loading uses real base weight tensor
            base_st = Path(td) / "base.safetensors"
            w_vals = [0.02] * (64 * 64)
            raw_w = struct.pack(f"<{len(w_vals)}f", *w_vals)
            hdr = json.dumps({
                "model.layers.0.self_attn.q_proj.weight": {
                    "dtype": "F32",
                    "shape": [64, 64],
                    "data_offsets": [0, len(raw_w)],
                }
            }).encode("utf-8")
            with base_st.open("wb") as fh:
                fh.write(struct.pack("<Q", len(hdr)))
                fh.write(hdr)
                fh.write(raw_w)
            with_base = verify_mod.audit_lora_adapter_weights(
                tiny_dir, base_weights=base_st, max_rows_per_tensor=32
            )
            self.assertTrue(any(t["used_real_base_weights"] for t in with_base["worst_tensors"]))

    def test_live_ab_gate_flags_regression_and_approves_equivalent_merge(self) -> None:
        prompts = [
            {"id": "p1", "prompt": "Return $1", "expected_regex": r"\$1"},
            {"id": "p2", "prompt": "Return 4", "expected_regex": r"\b4\b"},
        ]

        def mock_ok(**kwargs):
            txt = "SELECT * FROM u WHERE email = $1" if "$1" in kwargs["prompt"] else "4"
            return {"content": txt, "first_token_dist": {"SELECT": 0.95, "WITH": 0.05}, "latency_ms": 20.0}

        res_ok = verify_mod.run_live_ab_gate(
            unmerged_url="http://127.0.0.1:8001",
            unmerged_model="u",
            merged_url="http://127.0.0.1:8002",
            merged_model="m",
            prompts=prompts,
            query_fn=mock_ok,
        )
        self.assertEqual(res_ok["verdict"], "SHIP_MERGED")
        self.assertEqual(res_ok["summary"]["mean_first_token_kl"], 0.0)

        def mock_regressed(**kwargs):
            is_merged = kwargs["model"] == "m"
            txt = "broken output" if is_merged else ("SELECT $1" if "$1" in kwargs["prompt"] else "4")
            dist = {"broken": 0.95, "SELECT": 0.05} if is_merged else {"SELECT": 0.95, "broken": 0.05}
            return {"content": txt, "first_token_dist": dist, "latency_ms": 15.0}

        res_bad = verify_mod.run_live_ab_gate(
            unmerged_url="http://127.0.0.1:8001",
            unmerged_model="u",
            merged_url="http://127.0.0.1:8002",
            merged_model="m",
            prompts=prompts,
            query_fn=mock_regressed,
        )
        self.assertEqual(res_bad["verdict"], "SHIP_UNMERGED_ADAPTER")
        self.assertLess(res_bad["summary"]["pass_rate_delta"], 0.0)

    def test_fuse_lora_retention_helper(self) -> None:
        m_exact = fuse_mod.compute_delta_retention_metrics([1.0, -2.0], [1.1, -1.9], [0.1, 0.1])
        self.assertAlmostEqual(m_exact["cosine_retention"], 1.0, places=5)
        self.assertEqual(m_exact["zeroed_ratio"], 0.0)

        m_wiped = fuse_mod.compute_delta_retention_metrics([1.0, -2.0], [1.0, -2.0], [1e-5, -1e-5])
        self.assertEqual(m_wiped["cosine_retention"], 0.0)
        self.assertEqual(m_wiped["zeroed_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
