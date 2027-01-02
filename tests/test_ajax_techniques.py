#!/usr/bin/env python3
"""Unit tests for Techniques 2 & 3 (mixed-precision hybrid GPTQ recipe + LoRA merge-fidelity gate)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fuse_lora_into_gguf as fuse_mod  # noqa: E402
import quantize_hybrid_mixed_gptq as quant_mod  # noqa: E402
import verify_lora_merge_fidelity as verify_mod  # noqa: E402


def _write_safetensors_file(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    header = {}
    blobs = []
    offset = 0
    for k, (dtype, shape, raw) in tensors.items():
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)
    return path


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(
    path: Path,
    *,
    kvs: dict[str, tuple[int, Any]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> Path:
    kv_items = kvs or {}
    kv_buf = bytearray()
    for k, (vtype, val) in kv_items.items():
        kv_buf += _gguf_str(k)
        kv_buf += struct.pack("<I", vtype)
        if vtype == 4:
            kv_buf += struct.pack("<I", int(val))
        elif vtype == 6:
            kv_buf += struct.pack("<f", float(val))
        elif vtype == 8:
            kv_buf += _gguf_str(str(val))
        else:
            raise ValueError(f"Unsupported test KV type {vtype}")

    # Lay out tensor data with alignment
    data_chunks = bytearray()
    desc_buf = bytearray()
    for name, dims, ttype, raw in tensors:
        pad = (alignment - (len(data_chunks) % alignment)) % alignment
        data_chunks += b"\x00" * pad
        rel_offset = len(data_chunks)
        data_chunks += raw
        desc_buf += _gguf_str(name)
        desc_buf += struct.pack("<I", len(dims))
        for d in dims:
            desc_buf += struct.pack("<Q", int(d))
        desc_buf += struct.pack("<IQ", int(ttype), rel_offset)

    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_items))
    pre_data = hdr + bytes(kv_buf) + bytes(desc_buf)
    pad = (alignment - (len(pre_data) % alignment)) % alignment
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pre_data + (b"\x00" * pad) + bytes(data_chunks))
    return path


def _f32_list_to_bf16_bytes(vals: list[float]) -> bytes:
    out = bytearray()
    for v in vals:
        u = struct.unpack("<I", struct.pack("<f", v))[0]
        lsb = (u >> 16) & 1
        rounded = (u + 0x7FFF + lsb) >> 16
        out += struct.pack("<H", rounded & 0xFFFF)
    return bytes(out)


def _compile_f32_only_fuse_so(tmp_dir: Path):
    """Compile fuse_lora_into_gguf.C_KERNEL_SOURCE with lightweight stubs for non-F32 ggml symbols."""
    stubs = r"""
#include <stdint.h>
void ggml_fp16_to_fp32_row(const void * x, float * y, int64_t n) { (void)x; (void)y; (void)n; }
void ggml_fp32_to_fp16_row(const float * x, void * y, int64_t n) { (void)x; (void)y; (void)n; }
void ggml_bf16_to_fp32_row(const void * x, float * y, int64_t n) { (void)x; (void)y; (void)n; }
void ggml_fp32_to_bf16_row(const float * x, void * y, int64_t n) { (void)x; (void)y; (void)n; }
void dequantize_row_q4_0(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q4_0_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_q4_1(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q4_1_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_q5_0(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q5_0_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_q8_0(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q8_0_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_q4_K(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q4_K_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_q5_K(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q5_K_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_q6_K(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_q6_K_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
void dequantize_row_mxfp4(const void * vx, float * y, int64_t k) { (void)vx; (void)y; (void)k; }
void quantize_row_mxfp4_ref(const float * x, void * vy, int64_t k) { (void)x; (void)vy; (void)k; }
"""
    import ctypes

    c_file = tmp_dir / "test_fuse_kernel.c"
    so_file = tmp_dir / "test_fuse_kernel.so"
    c_file.write_text(stubs + "\n" + fuse_mod.C_KERNEL_SOURCE, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O2", "-fopenmp", "-shared", "-fPIC", str(c_file), "-o", str(so_file)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_file))
    lib.fuse_lora_tensor.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fuse_lora_tensor.restype = None
    lib.fuse_lora_tensor_with_metrics.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fuse_lora_tensor_with_metrics.restype = None
    return lib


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
        self.assertIn("ssm_(?:in|out|a|dt|ba|alpha|beta|beta_alpha)", joined)
        self.assertNotIn("ssm_conv1d\\.weight$=", joined)
        self.assertIn("attn_(?:qkv|gate)\\.weight$=", joined)
        self.assertIn("blk\\.(?:0|1|38|39)", joined)
        self.assertIn("ffn_(?:gate|up|down)_shexp", joined)

    def test_llama_quantize_regexes_exclude_norms_and_conv1d_and_match_ssm_mtp(self) -> None:
        llama_args = quant_mod.build_llama_quantize_tensor_type_args(
            num_layers=40, boundary_layers=2, keep_shared_expert=True
        )
        patterns = [
            re.compile(llama_args[i + 1].rsplit("=", 1)[0])
            for i in range(0, len(llama_args), 2)
        ]

        def matches_any(name: str) -> bool:
            return any(p.search(name) for p in patterns)

        for should_match in (
            "token_embd.weight",
            "output.weight",
            "blk.5.ssm_beta_alpha.weight",
            "blk.5.ssm_alpha.weight",
            "blk.5.ssm_beta.weight",
            "blk.5.attn_qkv.weight",
            "blk.5.attn_gate.weight",
            "mtp.fc.weight",
            "blk.0.mtp.proj.weight",
            "blk.0.attn_q.weight",
            "blk.39.ffn_down_exps.weight",
            "blk.10.ffn_gate_shexp.weight",
        ):
            self.assertTrue(matches_any(should_match), f"Expected match for {should_match}")

        for should_not_match in (
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.39.post_attention_norm.weight",
            "blk.0.ssm_conv1d.weight",
            "blk.5.ssm_conv1d.weight",
            "mtp.0.attn_norm.weight",
            "blk.10.ffn_gate.weight",
        ):
            self.assertFalse(matches_any(should_not_match), f"Must NOT override 1D/non-sensitive {should_not_match}")

    def test_gptq_ignores_group_size_config_groups_and_execute_wiring(self) -> None:
        ignores = quant_mod.build_gptq_ignore_patterns(num_layers=12, boundary_layers=2, keep_shared_expert=True)
        regexes = [re.compile(p[3:]) for p in ignores if p.startswith("re:")]

        def is_ignored(name: str) -> bool:
            return any(r.fullmatch(name) or r.match(name) for r in regexes)

        for name in (
            "visual.patch_embed.proj",
            "model.visual.blocks.0.attn.qkv",
            "mtp.fc",
            "model.mtp.layers.0.fc",
            "model.layers.5.mlp.shared_expert_gate",
            "model.layers.5.mlp.gate",
            "model.layers.5.mlp.shared_expert.gate_proj",
        ):
            self.assertTrue(is_ignored(name), f"Expected ignore match for {name}")
        self.assertFalse(is_ignored("model.layers.5.mlp.gate_proj"))

        # Custom group_size != 128 keeps Hessian block_size separate and emits explicit config_groups
        r_g64 = quant_mod.build_llmcompressor_recipe_dict(
            num_layers=8, boundary_layers=1, group_size=64, hessian_block_size=256
        )
        mod_cfg = r_g64["default_stage"]["default_modifiers"]["GPTQModifier"]
        self.assertNotIn("scheme", mod_cfg)
        self.assertEqual(mod_cfg["block_size"], 256)
        self.assertEqual(mod_cfg["config_groups"]["group_0"]["weights"]["group_size"], 64)
        yaml_g64 = quant_mod.render_recipe_yaml(r_g64)
        self.assertIn("config_groups:", yaml_g64)
        self.assertIn("group_size: 64", yaml_g64)
        self.assertIn("block_size: 256", yaml_g64)

        # Verify --execute forwards config_groups, bypass_divisibility_checks, batched_quantization, and capped samples
        captured: dict[str, Any] = {}

        class FakeGPTQModifier:
            def __init__(self, **kwargs):
                captured["modifier_kwargs"] = kwargs

        def fake_oneshot(**kwargs):
            captured["oneshot_kwargs"] = kwargs

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, *a, **kw):
                return cls()

            def save_pretrained(self, out_dir):
                captured["saved_tokenizer"] = out_dir

        class FakeModel:
            @classmethod
            def from_pretrained(cls, *a, **kw):
                return cls()

        fake_datasets = types.SimpleNamespace(load_dataset=lambda *a, **kw: [{"text": "row1"}, {"text": "row2"}])
        fake_llmcomp = types.SimpleNamespace(oneshot=fake_oneshot)
        fake_llmcomp_mods = types.SimpleNamespace(GPTQModifier=FakeGPTQModifier)
        fake_transformers = types.SimpleNamespace(AutoModelForCausalLM=FakeModel, AutoTokenizer=FakeTokenizer)

        with tempfile.TemporaryDirectory() as td:
            calib_out = Path(td) / "calib.jsonl"
            calib_out.write_text('{"text": "a"}\n{"text": "b"}\n', encoding="utf-8")
            out_dir = Path(td) / "quant_out"
            with mock.patch.dict(
                sys.modules,
                {
                    "datasets": fake_datasets,
                    "llmcompressor": fake_llmcomp,
                    "llmcompressor.modifiers": types.SimpleNamespace(quantization=fake_llmcomp_mods),
                    "llmcompressor.modifiers.quantization": fake_llmcomp_mods,
                    "transformers": fake_transformers,
                },
            ):
                rc = quant_mod.main([
                    "--preset", "qwen3.5-9b",
                    "--num-layers", "8",
                    "--boundary-layers", "1",
                    "--group-size", "64",
                    "--hessian-block-size", "256",
                    "--num-samples", "256",
                    "--calib-out", str(calib_out),
                    "--output-dir", str(out_dir),
                    "--execute",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["modifier_kwargs"]["block_size"], 256)
            self.assertEqual(captured["modifier_kwargs"]["config_groups"]["group_0"]["weights"]["group_size"], 64)
            self.assertEqual(captured["modifier_kwargs"]["bypass_divisibility_checks"], False)
            self.assertEqual(captured["modifier_kwargs"]["batched_quantization"], "auto")
            self.assertEqual(captured["oneshot_kwargs"]["num_calibration_samples"], 2)

    def test_truncation_dedup_seq_len_validation_and_none_content_flattening(self) -> None:
        # 1. flatten_calibration_record with content=None and {"type":"text","text":None}
        rec_none = {
            "messages": [
                {"role": "assistant", "content": None, "tool_calls": [{"name": "ping"}]},
                {"role": "user", "content": [{"type": "text", "text": None}, {"type": "text", "text": "hello"}]},
            ]
        }
        flat = quant_mod.flatten_calibration_record(rec_none)
        self.assertNotIn("null", flat)
        self.assertIn("ping", flat)
        self.assertIn("hello", flat)

        # 2. Truncate to max_tokens BEFORE hashing & deduplicating
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "dup_prefix.jsonl"
            shared_prefix = "token " * 1000  # ~6000 chars (~1579 tokens)
            row_a = {"text": shared_prefix + "TAIL_ALPHA " * 200}
            row_b = {"text": shared_prefix + "TAIL_BETA " * 200}
            src.write_text(json.dumps(row_a) + "\n" + json.dumps(row_b) + "\n", encoding="utf-8")
            res = quant_mod.filter_long_trajectories(
                src, min_tokens=500, max_tokens=1000, num_samples=1, allow_partial=True
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["stats"]["selected_rows"], 1)
            self.assertEqual(res["stats"]["rejected_duplicate"], 1)
            sample = res["samples"][0]
            self.assertEqual(sample["sha256"], hashlib.sha256(sample["text"].encode("utf-8")).hexdigest())

        # 3. max_seq_len < min_tokens fails upfront with exit code 2
        rc = quant_mod.main(["--dry-run", "--min-tokens", "4096", "--max-seq-len", "2048"])
        self.assertEqual(rc, 2)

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

        # Finding 5: zero-delta tensor yields cosine=1.0 if eff==0 else 0.0
        m_zero_clean = fuse_mod.compute_delta_retention_metrics([1.0, -2.0], [1.0, -2.0], [0.0, 0.0])
        self.assertEqual(m_zero_clean["cosine_retention"], 1.0)
        self.assertEqual(m_zero_clean["raw_cosine_retention"], 1.0)
        m_zero_drifted = fuse_mod.compute_delta_retention_metrics([1.0, -2.0], [1.01, -2.0], [0.0, 0.0])
        self.assertEqual(m_zero_drifted["cosine_retention"], 0.0)

    def test_gguf_lora_rejects_3d_and_mismatched_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 3D LoRA tensor must raise ValueError instead of silently dropping slices
            bad_3d = _write_synthetic_gguf(
                Path(td) / "bad_3d.gguf",
                kvs={"adapter.lora.alpha": (6, 8.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (8, 4, 2), 0, struct.pack("<64f", *([0.01] * 64))),
                    ("blk.0.attn_q.weight.lora_b", (4, 8), 0, struct.pack("<32f", *([0.01] * 32))),
                ],
            )
            with self.assertRaises(ValueError):
                verify_mod.load_gguf_lora_pairs(bad_3d)

            # Rank mismatch between lora_a (ne1=4) and lora_b (ne0=2)
            bad_rank = _write_synthetic_gguf(
                Path(td) / "bad_rank.gguf",
                kvs={"adapter.lora.alpha": (6, 8.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (8, 4), 0, struct.pack("<32f", *([0.01] * 32))),
                    ("blk.0.attn_q.weight.lora_b", (2, 8), 0, struct.pack("<16f", *([0.01] * 16))),
                ],
            )
            with self.assertRaises(ValueError):
                verify_mod.load_gguf_lora_pairs(bad_rank)

    def test_base_grid_snapping_and_zero_delta_handling(self) -> None:
        # Base W has FP32 fractional noise near BF16 half-ULP at 0.02 (~6.1e-5).
        # Adding tiny delta=1e-5 AFTER snapping W to BF16 grid must be 100% zeroed (no FP32 dithering artifact).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "peft_grid"
            root.mkdir()
            (root / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 2}), encoding="utf-8"
            )
            dim = 16
            a_raw = struct.pack(f"<{2 * dim}f", *([0.01] * (2 * dim)))
            b_tiny_raw = struct.pack(f"<{dim * 2}f", *([5e-4] * (dim * 2)))  # delta = 1.0 * 2 * 5e-4 * 0.01 = 1e-5
            b_zero_raw = struct.pack(f"<{dim * 2}f", *([0.0] * (dim * 2)))
            _write_safetensors_file(
                root / "adapter_model.safetensors",
                {
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", [2, dim], a_raw),
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [dim, 2], b_tiny_raw),
                    "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight": ("F32", [2, dim], a_raw),
                    "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": ("F32", [dim, 2], b_zero_raw),
                },
            )
            # Construct FP32 base weights sitting just below a BF16 midpoint (0.02001953125 + 6e-5)
            base_vals = [0.02001953125 + 5.8e-5] * (dim * dim)
            base_raw = struct.pack(f"<{len(base_vals)}f", *base_vals)
            base_st = _write_safetensors_file(
                Path(td) / "base.safetensors",
                {
                    "model.layers.0.self_attn.q_proj.weight": ("F32", [dim, dim], base_raw),
                    "model.layers.0.self_attn.k_proj.weight": ("F32", [dim, dim], base_raw),
                },
            )
            report = verify_mod.audit_lora_adapter_weights(root, base_weights=base_st, max_rows_per_tensor=16)
            self.assertEqual(report["real_base_weights_matched"], 2)
            self.assertEqual(report["summary"]["zero_delta_tensor_count"], 1)
            by_name = {t["name"]: t for t in report["worst_tensors"]}
            q_rep = by_name["base_model.model.model.layers.0.self_attn.q_proj"]
            k_rep = by_name["base_model.model.model.layers.0.self_attn.k_proj"]
            self.assertEqual(q_rep["bf16_zeroed_ratio"], 1.0)
            self.assertEqual(q_rep["bf16_cosine_retention"], 0.0)
            self.assertEqual(k_rep["bf16_cosine_retention"], 1.0)
            self.assertEqual(k_rep["fp16_cosine_retention"], 1.0)
            self.assertEqual(k_rep["int4_g128_cosine_retention"], 1.0)

    def test_peft_rslora_and_alpha_pattern_boundary_matching(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "peft_rslora"
            root.mkdir()
            cfg = {
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 16,
                "use_rslora": True,
                "rank_pattern": {"layers.1": 99},  # must NEVER corrupt shape-derived mod_r!
                "alpha_pattern": {
                    "q_proj": 8,
                    r"layers\.1\.self_attn\.q_proj": 32,
                    "layers.1": 64,  # must NOT substring-match layers.10!
                },
            }
            (root / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            a_raw = struct.pack("<32f", *([0.1] * 32))  # shape (4, 8)
            b_raw = struct.pack("<32f", *([0.1] * 32))  # shape (8, 4)
            _write_safetensors_file(
                root / "adapter_model.safetensors",
                {
                    "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": ("F32", [4, 8], a_raw),
                    "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight": ("F32", [8, 4], b_raw),
                    "base_model.model.model.layers.10.self_attn.q_proj.lora_A.weight": ("F32", [4, 8], a_raw),
                    "base_model.model.model.layers.10.self_attn.q_proj.lora_B.weight": ("F32", [8, 4], b_raw),
                    "base_model.model.model.layers.10.self_attn.k_proj.lora_A.weight": ("F32", [4, 8], a_raw),
                    "base_model.model.model.layers.10.self_attn.k_proj.lora_B.weight": ("F32", [8, 4], b_raw),
                },
            )
            _, _, pairs = verify_mod.load_peft_lora_pairs(root)
            by_name = {p["name"]: p for p in pairs}
            p_l1_q = by_name["base_model.model.model.layers.1.self_attn.q_proj"]
            p_l10_q = by_name["base_model.model.model.layers.10.self_attn.q_proj"]
            p_l10_k = by_name["base_model.model.model.layers.10.self_attn.k_proj"]

            # rank stays 4 (sqrt(4)=2 under rsLoRA), longest pattern wins on layer 1 q_proj
            self.assertEqual(p_l1_q["rank"], 4)
            self.assertEqual(p_l1_q["alpha"], 32.0)
            self.assertAlmostEqual(p_l1_q["scale"], 32.0 / math.sqrt(4), places=6)
            # layer 10 q_proj matches "q_proj" (alpha=8), NEVER "layers.1" (alpha=64)
            self.assertEqual(p_l10_q["rank"], 4)
            self.assertEqual(p_l10_q["alpha"], 8.0)
            self.assertAlmostEqual(p_l10_q["scale"], 8.0 / math.sqrt(4), places=6)
            # layer 10 k_proj gets default alpha=16
            self.assertEqual(p_l10_k["alpha"], 16.0)
            self.assertAlmostEqual(p_l10_k["scale"], 16.0 / math.sqrt(4), places=6)

    def test_base_weights_validation_unindexed_shards_and_gguf_hf_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            peft_dir = _write_synthetic_peft_dir(root / "peft", delta_scale=0.05, rank=2, dim=16)

            # 1. Nonexistent --base-weights raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                verify_mod.audit_lora_adapter_weights(peft_dir, base_weights=root / "does_not_exist.safetensors")

            # 2. Explicit --base-weights matching 0 tensors raises ValueError
            wrong_st = _write_safetensors_file(
                root / "wrong.safetensors",
                {"unrelated.weight": ("F32", [16, 16], struct.pack("<256f", *([0.02] * 256)))},
            )
            with self.assertRaises(ValueError):
                verify_mod.audit_lora_adapter_weights(peft_dir, base_weights=wrong_st)

            # 3. Unindexed multi-shard dir (>8 shards, testing shard 10!) + GGUF->HF tensor name mapping
            shards_dir = root / "hf_shards"
            w_raw = struct.pack("<256f", *([0.02] * 256))
            for i in range(10):
                tdict = {f"dummy_{i}.weight": ("F32", [4, 4], struct.pack("<16f", *([0.0] * 16)))}
                if i == 9:
                    tdict["model.language_model.layers.0.self_attn.q_proj.weight"] = ("F32", [16, 16], w_raw)
                    tdict["model.layers.0.linear_attn.out_proj.weight"] = ("F32", [16, 16], w_raw)
                    tdict["model.layers.0.mlp.shared_expert.gate_proj.weight"] = ("F32", [16, 16], w_raw)
                _write_safetensors_file(shards_dir / f"model-000{i:02d}-of-00010.safetensors", tdict)

            a_raw = struct.pack("<32f", *([0.05] * 32))
            b_raw = struct.pack("<32f", *([0.05] * 32))
            gguf_lora = _write_synthetic_gguf(
                root / "adapter.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (16, 2), 0, a_raw),
                    ("blk.0.attn_q.weight.lora_b", (2, 16), 0, b_raw),
                    ("blk.0.ssm_out.weight.lora_a", (16, 2), 0, a_raw),
                    ("blk.0.ssm_out.weight.lora_b", (2, 16), 0, b_raw),
                    ("blk.0.ffn_gate_shexp.weight.lora_a", (16, 2), 0, a_raw),
                    ("blk.0.ffn_gate_shexp.weight.lora_b", (2, 16), 0, b_raw),
                ],
            )
            rep = verify_mod.audit_lora_adapter_weights(gguf_lora, base_weights=shards_dir, max_rows_per_tensor=16)
            self.assertEqual(rep["audited_tensor_pairs"], 3)
            self.assertEqual(rep["real_base_weights_matched"], 3)

    def test_live_ab_hardening_url_empty_logprobs_mixed_and_fp_boundary(self) -> None:
        # 1. URL joining for /v1 suffix
        self.assertEqual(
            verify_mod._resolve_chat_completions_url("http://127.0.0.1:8001/v1"),
            "http://127.0.0.1:8001/v1/chat/completions",
        )
        self.assertEqual(
            verify_mod._resolve_chat_completions_url("http://127.0.0.1:8001/v1/"),
            "http://127.0.0.1:8001/v1/chat/completions",
        )
        self.assertEqual(
            verify_mod._resolve_chat_completions_url("http://127.0.0.1:8001"),
            "http://127.0.0.1:8001/v1/chat/completions",
        )
        self.assertEqual(
            verify_mod._resolve_chat_completions_url("http://127.0.0.1:8001/v1/chat/completions"),
            "http://127.0.0.1:8001/v1/chat/completions",
        )

        # 2. _query_chat rejects missing choices and empty content
        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with mock.patch("urllib.request.urlopen", return_value=FakeResp(b'{"choices": []}')):
            r_no_choices = verify_mod._query_chat(
                base_url="http://127.0.0.1:8001/v1", model="m", system="s", prompt="p",
                max_tokens=16, temperature=0.0, request_logprobs=False, timeout_sec=5.0,
            )
            self.assertFalse(r_no_choices["valid_response"])

        # 3. Empty/broken responses fail gate even when both endpoints return empty strings
        res_empty = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=[{"id": "p1", "prompt": "hi"}],
            request_logprobs=False,
            query_fn=lambda **kw: {"content": "   ", "first_token_dist": {}, "latency_ms": 5.0},
        )
        self.assertEqual(res_empty["verdict"], "SHIP_UNMERGED_ADAPTER")
        self.assertEqual(res_empty["summary"]["empty_response_count"], 2)

        # 4. Missing logprobs fails closed when request_logprobs=True, passes when False
        res_no_lp = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=[{"id": "p1", "prompt": "hi"}],
            request_logprobs=True,
            query_fn=lambda **kw: {"content": "hello", "first_token_dist": {}, "latency_ms": 5.0},
        )
        self.assertEqual(res_no_lp["verdict"], "SHIP_UNMERGED_ADAPTER")
        self.assertEqual(res_no_lp["summary"]["missing_logprob_pairs"], 1)

        # 5. _check_prompt_pass treats null/empty rule fields as ungraded (None), not auto-PASS
        self.assertIsNone(
            verify_mod._check_prompt_pass(
                "anything", {"expected_contains": None, "expected_regex": "", "forbidden_regex": None}
            )
        )

        # 6. Mixed graded + ungraded enforces ungraded_agreement even when graded passes 100%
        mixed_prompts = [
            {"id": "g1", "prompt": "graded", "expected_contains": "OK"},
            {"id": "u1", "prompt": "free1", "expected_regex": ""},
            {"id": "u2", "prompt": "free2"},
        ]

        def mock_mixed(**kw):
            if kw["prompt"] == "graded":
                return {"content": "OK", "first_token_dist": {"OK": 1.0}, "latency_ms": 5.0}
            txt = "unmerged answer" if kw["model"] == "u" else "completely different merged answer"
            return {"content": txt, "first_token_dist": {"a": 1.0}, "latency_ms": 5.0}

        res_mixed = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=mixed_prompts,
            query_fn=mock_mixed,
        )
        self.assertEqual(res_mixed["verdict"], "SHIP_UNMERGED_ADAPTER")
        self.assertEqual(res_mixed["summary"]["graded_count"], 1)
        self.assertEqual(res_mixed["summary"]["ungraded_count"], 2)
        self.assertEqual(res_mixed["summary"]["ungraded_agreement"], 0.0)

        # 7. Floating-point pass-rate boundary: 49/50 - 50/50 passes max_pass_drop=0.02
        fifty_prompts = [{"id": f"p{i}", "prompt": f"q{i}", "expected_contains": "PASS"} for i in range(50)]

        def mock_49_of_50(**kw):
            if kw["model"] == "m" and kw["prompt"] == "q0":
                return {"content": "FAIL", "first_token_dist": {"A": 1.0}, "latency_ms": 5.0}
            return {"content": "PASS", "first_token_dist": {"A": 1.0}, "latency_ms": 5.0}

        res_fp = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=fifty_prompts,
            max_pass_drop=0.02,
            query_fn=mock_49_of_50,
        )
        self.assertEqual(res_fp["verdict"], "SHIP_MERGED")


class TestFuseLoraIntoGgufHardening(unittest.TestCase):
    def test_decode_f16_bf16_validation_and_c_kernel_fp32_cancellation(self) -> None:
        # 1. F16 and BF16 decode into contiguous FP32 bytes
        vals = [1.5, -0.25, 0.0, 2.0]
        f16_raw = struct.pack("<4e", *vals)
        bf16_raw = _f32_list_to_bf16_bytes(vals)
        self.assertEqual(
            struct.unpack("<4f", fuse_mod.decode_lora_tensor_to_f32_bytes(f16_raw, fuse_mod.GGML_TYPE_F16, 4, "a")),
            tuple(vals),
        )
        self.assertEqual(
            struct.unpack("<4f", fuse_mod.decode_lora_tensor_to_f32_bytes(bf16_raw, fuse_mod.GGML_TYPE_BF16, 4, "b")),
            tuple(vals),
        )
        with self.assertRaises(ValueError):
            fuse_mod.decode_lora_tensor_to_f32_bytes(b"\x00" * 16, fuse_mod.GGML_TYPE_Q4_K, 4, "bad")

        # 2. Compile real C kernel (F32 path) and verify:
        #    (a) F16/BF16 LoRA adapters fuse exact values into F32 base GGUF
        #    (b) FP32 cancellation washout (base=10000.0, delta=1e-5) is accurately reported as zeroed_ratio=1.0
        #    (c) Failed in-place --min-cosine NEVER mutates base_gguf and cleans up sibling tmp file
        #    (d) Unrounded raw_cosine_retention (0.8999996) fails min_cosine=0.9
        #    (e) report_json path collision is rejected upfront
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = _compile_f32_only_fuse_so(root)

            # (a) F16 A + BF16 B -> exact F32 fusion (2x4 base, rank 2, alpha=2 -> scale=1.0)
            base_vals = [1.0] * 8
            base_f = _write_synthetic_gguf(
                root / "base.gguf",
                tensors=[("blk.0.attn_q.weight", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *base_vals))],
            )
            a_f16 = struct.pack("<8e", *([0.5] * 8))
            b_bf16 = _f32_list_to_bf16_bytes([1.0, 0.0, 0.0, 2.0])
            adapter_f = _write_synthetic_gguf(
                root / "adapter_mixed.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F16, a_f16),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_BF16, b_bf16),
                ],
            )
            out_f = root / "fused.gguf"
            report_f = root / "report.json"

            with mock.patch.object(fuse_mod, "compile_helper_so", return_value=lib):
                # Test report_json path collision against base, adapter, output, and staging tmp
                for bad_rep in (
                    base_f,
                    adapter_f,
                    out_f,
                    out_f.with_name(f".{out_f.name}.tmp.{os.getpid()}"),
                ):
                    with self.assertRaises(ValueError):
                        fuse_mod.fuse_lora_into_gguf(base_f, adapter_f, out_f, report_json=bad_rep)

                # Test invalid min_cosine bounds
                for bad_mc in (float("nan"), float("inf"), -1.5, 1.5, True):
                    with self.assertRaises(ValueError):
                        fuse_mod.fuse_lora_into_gguf(base_f, adapter_f, out_f, min_cosine=bad_mc)

                # Successful F16/BF16 fusion with audit + report
                summary = fuse_mod.fuse_lora_into_gguf(
                    base_f, adapter_f, out_f, audit_retention=True, min_cosine=0.99, report_json=report_f
                )
                self.assertEqual(summary["mean_cosine_retention"], 1.0)
                self.assertTrue(report_f.is_file())
                # Verify fused F32 weights: row 0 = 1.0 + 1.0*0.5 = 1.5, row 1 = 1.0 + 2.0*0.5 = 2.0
                _, out_tensors, out_data_start = fuse_mod.parse_gguf_index(out_f)
                blob = out_f.read_bytes()
                off = out_data_start + out_tensors["blk.0.attn_q.weight"]["offset"]
                fused_vals = struct.unpack("<8f", blob[off : off + 32])
                self.assertEqual(fused_vals, (1.5, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0))

                # Also test fuse_lora_tensor (no metrics) preserving C ABI (C-L2-04)
                out_abi = root / "fused_abi.gguf"
                fuse_mod.fuse_lora_into_gguf(base_f, adapter_f, out_abi, audit_retention=False)
                blob_abi = out_abi.read_bytes()
                self.assertEqual(struct.unpack("<8f", blob_abi[off : off + 32]), fused_vals)

                # (b) & (c) FP32 cancellation + failed IN-PLACE min_cosine MUST NOT mutate base_gguf!
                cancel_base = _write_synthetic_gguf(
                    root / "inplace.gguf",
                    tensors=[("blk.0.attn_q.weight", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([10000.0] * 8)))],
                )
                cancel_orig_bytes = cancel_base.read_bytes()
                tiny_adapter = _write_synthetic_gguf(
                    root / "tiny_adapter.gguf",
                    kvs={"adapter.lora.alpha": (6, 2.0)},
                    tensors=[
                        ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([1e-3] * 8))),
                        ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([5e-3] * 4))),
                    ],
                )
                cancel_report = root / "cancel_report.json"
                with self.assertRaises(RuntimeError):
                    fuse_mod.fuse_lora_into_gguf(
                        cancel_base, tiny_adapter, cancel_base, min_cosine=0.5, report_json=cancel_report
                    )
                # Base GGUF is byte-for-byte untouched and sibling tmp file was cleaned up
                self.assertEqual(cancel_base.read_bytes(), cancel_orig_bytes)
                tmp_sibling = cancel_base.with_name(f".{cancel_base.name}.tmp.{os.getpid()}")
                self.assertFalse(tmp_sibling.exists())
                # Report proves FP32 cancellation was caught (zeroed_ratio=1.0, cosine=0.0)
                cancel_data = json.loads(cancel_report.read_text(encoding="utf-8"))
                self.assertEqual(cancel_data["summary"]["mean_zeroed_ratio"], 1.0)
                self.assertEqual(cancel_data["summary"]["mean_cosine_retention"], 0.0)

                # (d) Unrounded raw_cosine_retention gate check: 0.8999996 fails min_cosine=0.9
                class MockCloseLib:
                    @staticmethod
                    def fuse_lora_tensor_with_metrics(q, t, ne0, ne1, r, sc, a, b, out_m):
                        out_m[0] = 0.8999996  # dot
                        out_m[1] = 1.0        # delta_sq
                        out_m[2] = 1.0        # eff_sq
                        out_m[3] = 0.01       # err_sq
                        out_m[4] = 0.0
                        out_m[5] = 8.0

                with mock.patch.object(fuse_mod, "compile_helper_so", return_value=MockCloseLib()):
                    with self.assertRaises(RuntimeError):
                        fuse_mod.fuse_lora_into_gguf(base_f, adapter_f, root / "rounded_fail.gguf", min_cosine=0.9)
                    self.assertFalse((root / "rounded_fail.gguf").exists())

            # Empty adapter & bad dimensions/unsupported dtype rejected upfront
            empty_adapter = _write_synthetic_gguf(root / "empty.gguf", kvs={"adapter.lora.alpha": (6, 4.0)}, tensors=[])
            with self.assertRaisesRegex(ValueError, "No complete LoRA A/B tensor pairs"):
                fuse_mod.fuse_lora_into_gguf(base_f, empty_adapter, root / "o1.gguf")

            bad_dims_adapter = _write_synthetic_gguf(
                root / "bad_dims.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2, 1), 0, struct.pack("<8f", *([0.1] * 8))),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), 0, struct.pack("<4f", *([0.1] * 4))),
                ],
            )
            with self.assertRaises(ValueError):
                fuse_mod.fuse_lora_into_gguf(base_f, bad_dims_adapter, root / "o2.gguf")

            bad_dtype_adapter = _write_synthetic_gguf(
                root / "bad_dtype.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_Q8_0, b"\x00" * 68),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.1] * 4))),
                ],
            )
            with self.assertRaises(ValueError):
                fuse_mod.fuse_lora_into_gguf(base_f, bad_dtype_adapter, root / "o3.gguf")


if __name__ == "__main__":
    unittest.main()
