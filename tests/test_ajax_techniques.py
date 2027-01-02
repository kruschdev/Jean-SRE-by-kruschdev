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


def _write_synthetic_gguf_explicit_offsets(
    path: Path,
    *,
    kvs: dict[str, tuple[int, Any]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, int]],
    data_payload: bytes,
    alignment: int = 32,
) -> Path:
    """Write a synthetic GGUF v3 file with explicit per-tensor relative offsets and raw data payload."""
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

    desc_buf = bytearray()
    for name, dims, ttype, rel_offset in tensors:
        desc_buf += _gguf_str(name)
        desc_buf += struct.pack("<I", len(dims))
        for d in dims:
            desc_buf += struct.pack("<Q", int(d))
        desc_buf += struct.pack("<IQ", int(ttype), int(rel_offset))

    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_items))
    pre_data = hdr + bytes(kv_buf) + bytes(desc_buf)
    pad = (alignment - (len(pre_data) % alignment)) % alignment
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pre_data + (b"\x00" * pad) + data_payload)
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
    lib.fuse_lora_tensor_checked.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.fuse_lora_tensor_checked.restype = ctypes.c_int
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
            "blk.2.attn_qkv.weight",
            "blk.5.attn_qkv.weight",
            "blk.5.attn_gate.weight",
            "mtp.fc.weight",
            "blk.0.mtp.proj.weight",
            "blk.5.mtp.proj.weight",
            "blk.0.attn_q.weight",
            "blk.39.ffn_down_exps.weight",
            "blk.10.ffn_gate_shexp.weight",
        ):
            self.assertTrue(matches_any(should_match), f"Expected match for {should_match}")

        for should_not_match in (
            "blk.0.norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.39.post_attention_norm.weight",
            "blk.0.ssm_conv1d.weight",
            "blk.5.ssm_conv1d.weight",
            "mtp.norm.weight",
            "blk.0.mtp.norm.weight",
            "blk.5.mtp.norm.weight",
            "mtp.0.norm.weight",
            "mtp.0.attn_norm.weight",
            "mtp.0.ssm_conv1d.weight",
            "mtp.ssm_conv1d.weight",
            "blk.0.mtp.0.ssm_conv1d.weight",
            # Full-attention layers (interval=4 -> 3, 7, 11, ..., 35) must NOT get SSM attn_qkv/gate or ssm_* overrides
            "blk.3.attn_qkv.weight",
            "blk.7.attn_gate.weight",
            "blk.11.attn_qkv.weight",
            "blk.35.attn_gate.weight",
            "blk.3.ssm_in.weight",
            "blk.3.ssm_out.weight",
            "blk.3.ssm_beta_alpha.weight",
            "blk.7.ssm_in.weight",
            "blk.10.ffn_gate.weight",
        ):
            self.assertFalse(matches_any(should_not_match), f"Must NOT override 1D/non-sensitive {should_not_match}")

        # Verify custom full_attention_interval=2 and interval=1 (all full-attention -> no SSM overrides at all)
        args_int2 = quant_mod.build_llama_quantize_tensor_type_args(
            num_layers=6, full_attention_interval=2, boundary_layers=0
        )
        pats_int2 = [re.compile(args_int2[i + 1].rsplit("=", 1)[0]) for i in range(0, len(args_int2), 2)]
        self.assertTrue(any(p.search("blk.0.attn_qkv.weight") for p in pats_int2))
        self.assertTrue(any(p.search("blk.2.attn_gate.weight") for p in pats_int2))
        self.assertTrue(any(p.search("blk.0.ssm_in.weight") for p in pats_int2))
        self.assertFalse(any(p.search("blk.1.attn_qkv.weight") for p in pats_int2))
        self.assertFalse(any(p.search("blk.3.attn_gate.weight") for p in pats_int2))
        self.assertFalse(any(p.search("blk.1.ssm_in.weight") for p in pats_int2))
        self.assertFalse(any(p.search("blk.3.ssm_out.weight") for p in pats_int2))

        args_int1 = quant_mod.build_llama_quantize_tensor_type_args(
            num_layers=4, full_attention_interval=1, boundary_layers=0
        )
        joined_int1 = " ".join(args_int1)
        self.assertNotIn("attn_(?:qkv|gate)", joined_int1)
        self.assertNotIn("ssm_(?:in|out", joined_int1)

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
                    r"layers\.1\.self_attn\.q_proj": 32,
                    "q_proj": 8,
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

            # rank stays 4 (sqrt(4)=2 under rsLoRA), first matching pattern wins in insertion order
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

            # Insertion order (first match wins, matching PEFT get_pattern_key), NOT longest match
            ordered_first = verify_mod._match_alpha_pattern(
                "base_model.model.model.layers.1.self_attn.q_proj",
                {"q_proj": 8, r"layers\.1\.self_attn\.q_proj": 32},
            )
            self.assertEqual(ordered_first, 8.0)

            # Grouped regex alternation {"q_proj|k_proj": 8} matches BOTH q_proj and k_proj, not v_proj
            alt_pat = {"q_proj|k_proj": 8}
            self.assertEqual(
                verify_mod._match_alpha_pattern("base_model.model.model.layers.10.self_attn.q_proj", alt_pat),
                8.0,
            )
            self.assertEqual(
                verify_mod._match_alpha_pattern("base_model.model.model.layers.10.self_attn.k_proj", alt_pat),
                8.0,
            )
            self.assertIsNone(
                verify_mod._match_alpha_pattern("base_model.model.model.layers.10.self_attn.v_proj", alt_pat)
            )
            self.assertIsNone(
                verify_mod._match_alpha_pattern("base_model.model.model.layers.10.self_attn.q_proj_extra", alt_pat)
            )

    def test_gguf_lora_rejects_overlapping_spans_and_orphan_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Partial overlapping tensor spans in GGUF LoRA
            overlap_partial = _write_synthetic_gguf_explicit_offsets(
                root / "overlap_partial.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), 0, 0),   # 32B -> [0, 32)
                    ("blk.0.attn_q.weight.lora_b", (2, 4), 0, 16),  # overlaps at 16!
                ],
                data_payload=b"\x00" * 64,
            )
            with self.assertRaisesRegex(ValueError, "Overlapping GGUF"):
                verify_mod.load_gguf_lora_pairs(overlap_partial)

            # 2. Identical offset overlap in GGUF LoRA
            overlap_same = _write_synthetic_gguf_explicit_offsets(
                root / "overlap_same.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), 0, 0),
                    ("blk.0.attn_q.weight.lora_b", (2, 4), 0, 0),
                ],
                data_payload=b"\x00" * 64,
            )
            with self.assertRaisesRegex(ValueError, "Overlapping GGUF"):
                verify_mod.load_gguf_lora_pairs(overlap_same)

            # 3. Orphan .lora_a (missing .lora_b)
            a_raw = struct.pack("<8f", *([0.1] * 8))
            b_raw = struct.pack("<8f", *([0.1] * 8))
            orphan_a = _write_synthetic_gguf(
                root / "orphan_a.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), 0, a_raw),
                    ("blk.0.attn_q.weight.lora_b", (2, 4), 0, b_raw),
                    ("blk.0.attn_k.weight.lora_a", (4, 2), 0, a_raw),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Orphan GGUF LoRA"):
                verify_mod.load_gguf_lora_pairs(orphan_a)

            # 4. Orphan .lora_b (missing .lora_a)
            orphan_b = _write_synthetic_gguf(
                root / "orphan_b.gguf",
                kvs={"adapter.lora.alpha": (6, 4.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), 0, a_raw),
                    ("blk.0.attn_q.weight.lora_b", (2, 4), 0, b_raw),
                    ("blk.0.attn_k.weight.lora_b", (2, 4), 0, b_raw),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Orphan GGUF LoRA"):
                verify_mod.load_gguf_lora_pairs(orphan_b)

            # 5. Orphan .lora_B.weight in PEFT safetensors
            peft_orphan = root / "peft_orphan"
            peft_orphan.mkdir()
            (peft_orphan / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4}), encoding="utf-8"
            )
            _write_safetensors_file(
                peft_orphan / "adapter_model.safetensors",
                {
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", [2, 4], a_raw),
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [4, 2], b_raw),
                    "base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight": ("F32", [4, 2], b_raw),
                },
            )
            with self.assertRaisesRegex(ValueError, "Orphan PEFT LoRA"):
                verify_mod.load_peft_lora_pairs(peft_orphan)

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

    def test_live_ab_structured_content_and_canonical_tool_calls(self) -> None:
        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1. Structured empty content=[] or textless list MUST be treated as empty (never "[]")
        for payload in (
            {"choices": [{"message": {"role": "assistant", "content": []}}]},
            {"choices": [{"message": {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}}]},
        ):
            with mock.patch("urllib.request.urlopen", return_value=FakeResp(json.dumps(payload).encode("utf-8"))):
                r = verify_mod._query_chat(
                    base_url="http://127.0.0.1:8001/v1", model="m", system="s", prompt="p",
                    max_tokens=16, temperature=0.0, request_logprobs=False, timeout_sec=5.0,
                )
                self.assertEqual(r["content"], "")
                self.assertFalse(r["valid_response"])

        # 2. Structured text content blocks extract cleanly
        blocks_payload = {
            "choices": [{"message": {"role": "assistant", "content": [{"type": "text", "text": "SELECT $1"}]}}]
        }
        with mock.patch("urllib.request.urlopen", return_value=FakeResp(json.dumps(blocks_payload).encode("utf-8"))):
            r_blk = verify_mod._query_chat(
                base_url="http://127.0.0.1:8001/v1", model="m", system="s", prompt="p",
                max_tokens=16, temperature=0.0, request_logprobs=False, timeout_sec=5.0,
            )
            self.assertTrue(r_blk["valid_response"])
            self.assertEqual(r_blk["content"], "SELECT $1")

        # 3. Empty content=[] fails run_live_ab_gate closed
        res_empty_list = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=[{"id": "p1", "prompt": "hi"}],
            request_logprobs=False,
            query_fn=lambda **kw: {"content": [], "tool_calls": [], "first_token_dist": {}, "latency_ms": 5.0},
        )
        self.assertEqual(res_empty_list["verdict"], "SHIP_UNMERGED_ADAPTER")
        self.assertEqual(res_empty_list["summary"]["empty_response_count"], 2)

        # 4. Identical tool calls with DIFFERENT ephemeral ids and DIFFERENT JSON key order MATCH
        def mock_same_tools(**kw):
            if kw["model"] == "u":
                return {
                    "content": [],
                    "tool_calls": [{
                        "id": "call_aaa",
                        "type": "function",
                        "function": {"name": "run_sql", "arguments": '{"limit": 10, "query": "SELECT 1"}'},
                    }],
                    "first_token_dist": {"{": 1.0},
                    "latency_ms": 10.0,
                }
            return {
                "content": "",
                "tool_calls": [{
                    "id": "call_zzz",
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": '{"query":"SELECT 1","limit":10}'},
                }],
                "first_token_dist": {"{": 1.0},
                "latency_ms": 8.0,
            }

        res_same_tc = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=[{"id": "tc1", "prompt": "run query"}],
            query_fn=mock_same_tools,
        )
        self.assertEqual(res_same_tc["verdict"], "SHIP_MERGED")
        self.assertTrue(res_same_tc["rows"][0]["exact_match"])
        self.assertTrue(res_same_tc["rows"][0]["normalized_match"])

        # 5. Identical text "OK" with DIFFERENT tool calls MUST NOT falsely match!
        def mock_diff_tools_same_text(**kw):
            fn_name = "read_file" if kw["model"] == "u" else "delete_file"
            return {
                "content": "OK",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": '{"path": "/tmp/x"}'},
                }],
                "first_token_dist": {"OK": 1.0},
                "latency_ms": 10.0,
            }

        res_diff_tc = verify_mod.run_live_ab_gate(
            unmerged_url="http://u", unmerged_model="u", merged_url="http://m", merged_model="m",
            prompts=[{"id": "tc2", "prompt": "inspect file"}],
            query_fn=mock_diff_tools_same_text,
        )
        self.assertEqual(res_diff_tc["verdict"], "SHIP_UNMERGED_ADAPTER")
        self.assertFalse(res_diff_tc["rows"][0]["exact_match"])
        self.assertFalse(res_diff_tc["rows"][0]["normalized_match"])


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
                # Test report_json path collision against base, adapter, and output
                for bad_rep in (
                    base_f,
                    adapter_f,
                    out_f,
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
                # Base GGUF is byte-for-byte untouched and no exclusive sibling staging tmp files remain
                self.assertEqual(cancel_base.read_bytes(), cancel_orig_bytes)
                leftover_tmps = list(root.glob(f".{cancel_base.name}.*.tmp"))
                self.assertEqual(leftover_tmps, [])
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

    def test_fuse_r02_staging_hardlinks_c_parity_nonfinite_qkv_spans_and_orphans(self) -> None:
        import ctypes

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib = _compile_f32_only_fuse_so(root)

            # 1. [Finding 3] Bit-for-bit C kernel parity between fuse_lora_tensor (8-arg) and fuse_lora_tensor_with_metrics (9-arg)
            # Use a rank-4 rounding-sensitive vector where sequential FP32 (1.0 + 4e-8 x4 == 1.0) differs from FP64 row_delta!
            ne0, ne1, r = 4, 2, 4
            init_f32 = struct.pack(f"<{ne0 * ne1}f", *([1.0] * (ne0 * ne1)))
            a_vals = [4e-8] * (r * ne0)
            b_vals = [1.0] * (ne1 * r)
            a_arr = (ctypes.c_float * (r * ne0))(*a_vals)
            b_arr = (ctypes.c_float * (ne1 * r))(*b_vals)
            buf_plain = bytearray(init_f32)
            buf_metrics = bytearray(init_f32)
            q_plain = (ctypes.c_uint8 * len(buf_plain)).from_buffer(buf_plain)
            q_metrics = (ctypes.c_uint8 * len(buf_metrics)).from_buffer(buf_metrics)
            metrics_out = (ctypes.c_double * 6)()

            lib.fuse_lora_tensor(
                ctypes.cast(q_plain, ctypes.c_void_p),
                fuse_mod.GGML_TYPE_F32, ne0, ne1, r, 1.0,
                ctypes.cast(a_arr, ctypes.c_void_p), ctypes.cast(b_arr, ctypes.c_void_p),
            )
            lib.fuse_lora_tensor_with_metrics(
                ctypes.cast(q_metrics, ctypes.c_void_p),
                fuse_mod.GGML_TYPE_F32, ne0, ne1, r, 1.0,
                ctypes.cast(a_arr, ctypes.c_void_p), ctypes.cast(b_arr, ctypes.c_void_p),
                metrics_out,
            )
            self.assertEqual(bytes(buf_plain), bytes(buf_metrics))
            fused_unpacked = struct.unpack(f"<{ne0 * ne1}f", bytes(buf_plain))
            # Double-precision accumulation yields 1.0 + 1.6e-7 -> next FP32 above 1.0 (not washed out to 1.0!)
            self.assertTrue(all(v > 1.0 for v in fused_unpacked))

            # 2. [Finding 4] NaN/Inf fail-closed & exact zero-error cosine 1.0
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                nf = fuse_mod.summarize_delta_retention(bad_val, 1.0, 1.0, 0.0, 0.0, 4.0)
                self.assertTrue(nf["non_finite"])
                self.assertEqual(nf["raw_cosine_retention"], 0.0)
                self.assertEqual(nf["cosine_retention"], 0.0)
                self.assertEqual(nf["rel_l2_err"], 1.0)
                self.assertEqual(nf["zeroed_ratio"], 1.0)

            # delta_sq = 0.03 has 0.03 / (sqrt(0.03) * sqrt(0.03)) < 1.0 in IEEE-754 FP64,
            # but err_sq == 0.0 must return exact raw_cosine_retention == 1.0 so min_cosine=1.0 passes!
            exact_m = fuse_mod.summarize_delta_retention(0.03, 0.03, 0.03, 0.0, 0.0, 3.0)
            self.assertFalse(exact_m["non_finite"])
            self.assertEqual(exact_m["raw_cosine_retention"], 1.0)
            self.assertEqual(exact_m["cosine_retention"], 1.0)

            # Real C kernel fusion passing min_cosine=1.0 (exact FP32 merge)
            base_f = _write_synthetic_gguf(
                root / "base.gguf",
                tensors=[("blk.0.attn_q.weight", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([1.0] * 8)))],
            )
            exact_adapter = _write_synthetic_gguf(
                root / "exact_adapter.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([0.5] * 8))),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.25] * 4))),
                ],
            )
            nan_adapter = _write_synthetic_gguf(
                root / "nan_adapter.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", float("nan"), *([0.5] * 7))),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.25] * 4))),
                ],
            )
            inf_adapter = _write_synthetic_gguf(
                root / "inf_adapter.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", float("inf"), *([0.5] * 7))),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.25] * 4))),
                ],
            )

            with mock.patch.object(fuse_mod, "compile_helper_so", return_value=lib):
                # Exact min_cosine=1.0 passes even when dot/(sqrt(d)*sqrt(e)) would otherwise round below 1.0
                class MockZeroErrLib:
                    @staticmethod
                    def fuse_lora_tensor_with_metrics(q, t, ne0, ne1, r, sc, a, b, out_m):
                        out_m[0] = 0.03
                        out_m[1] = 0.03
                        out_m[2] = 0.03
                        out_m[3] = 0.0
                        out_m[4] = 0.0
                        out_m[5] = 8.0

                with mock.patch.object(fuse_mod, "compile_helper_so", return_value=MockZeroErrLib()):
                    out_exact = root / "exact_1_0.gguf"
                    s1 = fuse_mod.fuse_lora_into_gguf(base_f, exact_adapter, out_exact, min_cosine=1.0)
                    self.assertEqual(s1["mean_cosine_retention"], 1.0)
                    self.assertTrue(out_exact.is_file())

                # Real compiled C kernel with NaN and Inf adapters fails closed before os.replace and emits KEEP_UNMERGED_LORA
                for label, bad_ad in (("nan", nan_adapter), ("inf", inf_adapter)):
                    out_nf = root / f"out_{label}.gguf"
                    rep_nf = root / f"rep_{label}.json"
                    with self.assertRaisesRegex(RuntimeError, "non-finite"):
                        fuse_mod.fuse_lora_into_gguf(
                            base_f, bad_ad, out_nf, audit_retention=True, min_cosine=-1.0, report_json=rep_nf
                        )
                    self.assertFalse(out_nf.exists())
                    self.assertEqual(list(root.glob(f".{out_nf.name}.*.tmp")), [])
                    rep_obj = json.loads(rep_nf.read_text(encoding="utf-8"))
                    self.assertEqual(rep_obj["summary"]["recommendation"], "KEEP_UNMERGED_LORA")
                    self.assertEqual(rep_obj["summary"]["non_finite_tensors"], 1)

                # 3. [Finding 1] Base file named .out.gguf.tmp.<pid> is NEVER overwritten or deleted by exclusive staging
                target_out = root / "out.gguf"
                tricky_base = root / f".{target_out.name}.tmp.{os.getpid()}"
                tricky_base.write_bytes(base_f.read_bytes())
                tricky_orig = tricky_base.read_bytes()

                # Failure path (NaN adapter) must NOT delete tricky_base
                with self.assertRaises(RuntimeError):
                    fuse_mod.fuse_lora_into_gguf(tricky_base, nan_adapter, target_out, min_cosine=0.5)
                self.assertTrue(tricky_base.exists())
                self.assertEqual(tricky_base.read_bytes(), tricky_orig)
                self.assertFalse(target_out.exists())
                self.assertEqual(list(root.glob(f".{target_out.name}.*.tmp")), [])

                # Success path preserves tricky_base untouched while writing target_out
                fuse_mod.fuse_lora_into_gguf(tricky_base, exact_adapter, target_out, min_cosine=1.0)
                self.assertTrue(tricky_base.exists())
                self.assertEqual(tricky_base.read_bytes(), tricky_orig)
                self.assertTrue(target_out.is_file())

                # 4. [Finding 2] Hard-link aliases of base_gguf, adapter_gguf, and existing output_gguf are rejected
                base_hl = root / "report_hardlink_base.json"
                adapter_hl = root / "report_hardlink_adapter.json"
                out_hl = root / "report_hardlink_out.json"
                os.link(base_f, base_hl)
                os.link(exact_adapter, adapter_hl)
                os.link(target_out, out_hl)
                base_snap = base_f.read_bytes()
                adapter_snap = exact_adapter.read_bytes()
                out_snap = target_out.read_bytes()

                for hl_path in (base_hl, adapter_hl, out_hl):
                    with self.assertRaisesRegex(ValueError, "hard-link alias"):
                        fuse_mod.fuse_lora_into_gguf(base_f, exact_adapter, target_out, report_json=hl_path)
                self.assertEqual(base_f.read_bytes(), base_snap)
                self.assertEqual(exact_adapter.read_bytes(), adapter_snap)
                self.assertEqual(target_out.read_bytes(), out_snap)

                # 5. [Finding 6a] Packed attn_qkv.weight exact layout validation (reject undersized and oversized)
                qkv_base = _write_synthetic_gguf(
                    root / "qkv_base.gguf",
                    tensors=[("blk.0.attn_qkv.weight", (4, 6), fuse_mod.GGML_TYPE_F32, struct.pack("<24f", *([1.0] * 24)))],
                )
                a_qkv = struct.pack("<8f", *([0.5] * 8))
                # Undersized: 1 + 1 + 1 = 3 != 6
                qkv_under = _write_synthetic_gguf(
                    root / "qkv_under.gguf",
                    kvs={"adapter.lora.alpha": (6, 2.0)},
                    tensors=[
                        ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_q.weight.lora_b", (2, 1), fuse_mod.GGML_TYPE_F32, struct.pack("<2f", 1.0, 0.0)),
                        ("blk.0.attn_k.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_k.weight.lora_b", (2, 1), fuse_mod.GGML_TYPE_F32, struct.pack("<2f", 1.0, 0.0)),
                        ("blk.0.attn_v.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_v.weight.lora_b", (2, 1), fuse_mod.GGML_TYPE_F32, struct.pack("<2f", 1.0, 0.0)),
                    ],
                )
                with self.assertRaisesRegex(ValueError, "must exactly equal"):
                    fuse_mod.fuse_lora_into_gguf(qkv_base, qkv_under, root / "qkv_under_out.gguf")

                # Oversized: 3 + 2 + 2 = 7 != 6
                qkv_over = _write_synthetic_gguf(
                    root / "qkv_over.gguf",
                    kvs={"adapter.lora.alpha": (6, 2.0)},
                    tensors=[
                        ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_q.weight.lora_b", (2, 3), fuse_mod.GGML_TYPE_F32, struct.pack("<6f", *([1.0] * 6))),
                        ("blk.0.attn_k.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_k.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([1.0] * 4))),
                        ("blk.0.attn_v.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_v.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([1.0] * 4))),
                    ],
                )
                with self.assertRaisesRegex(ValueError, "must exactly equal"):
                    fuse_mod.fuse_lora_into_gguf(qkv_base, qkv_over, root / "qkv_over_out.gguf")

                # Exact match: 2 + 2 + 2 = 6 succeeds
                qkv_exact = _write_synthetic_gguf(
                    root / "qkv_exact.gguf",
                    kvs={"adapter.lora.alpha": (6, 2.0)},
                    tensors=[
                        ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.5] * 4))),
                        ("blk.0.attn_k.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_k.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.5] * 4))),
                        ("blk.0.attn_v.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, a_qkv),
                        ("blk.0.attn_v.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.5] * 4))),
                    ],
                )
                qkv_out = root / "qkv_exact_out.gguf"
                fuse_mod.fuse_lora_into_gguf(qkv_base, qkv_exact, qkv_out, min_cosine=1.0)
                self.assertTrue(qkv_out.is_file())

            # 6. [Finding 6b] Truncated base GGUF fails upfront BEFORE compiling or staging copy
            trunc_base = _write_synthetic_gguf_explicit_offsets(
                root / "trunc_base.gguf",
                tensors=[("blk.0.attn_q.weight", (4, 2), fuse_mod.GGML_TYPE_F32, 0)],
                data_payload=b"\x00" * 16,  # needs 32B!
            )
            with mock.patch.object(fuse_mod, "compile_helper_so") as mock_compile:
                with self.assertRaisesRegex(ValueError, "Truncated"):
                    fuse_mod.fuse_lora_into_gguf(trunc_base, exact_adapter, root / "trunc_out.gguf")
                mock_compile.assert_not_called()
            self.assertFalse((root / "trunc_out.gguf").exists())

            # 7. [Finding 7] Overlapping tensor spans in base GGUF and adapter GGUF are rejected
            overlap_base = _write_synthetic_gguf_explicit_offsets(
                root / "overlap_base.gguf",
                tensors=[
                    ("blk.0.attn_q.weight", (4, 2), fuse_mod.GGML_TYPE_F32, 0),   # 32B -> [0, 32)
                    ("blk.0.attn_k.weight", (4, 2), fuse_mod.GGML_TYPE_F32, 16),  # overlaps at 16!
                ],
                data_payload=b"\x00" * 64,
            )
            with self.assertRaisesRegex(ValueError, "Overlapping GGUF"):
                fuse_mod.fuse_lora_into_gguf(overlap_base, exact_adapter, root / "ov_b_out.gguf")

            overlap_adapter = _write_synthetic_gguf_explicit_offsets(
                root / "overlap_adapter.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, 0),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, 0),
                ],
                data_payload=b"\x00" * 64,
            )
            with self.assertRaisesRegex(ValueError, "Overlapping GGUF"):
                fuse_mod.fuse_lora_into_gguf(base_f, overlap_adapter, root / "ov_a_out.gguf")

            # 8. [Finding 8] Orphan .lora_a and orphan .lora_b in adapter GGUF are both rejected
            orphan_a_fuse = _write_synthetic_gguf(
                root / "orphan_a_fuse.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([0.5] * 8))),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.5] * 4))),
                    ("blk.0.attn_k.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([0.5] * 8))),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Orphan LoRA"):
                fuse_mod.fuse_lora_into_gguf(base_f, orphan_a_fuse, root / "orph_a_out.gguf")

            orphan_b_fuse = _write_synthetic_gguf(
                root / "orphan_b_fuse.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<8f", *([0.5] * 8))),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.5] * 4))),
                    ("blk.0.attn_k.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, struct.pack("<4f", *([0.5] * 4))),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Orphan LoRA"):
                fuse_mod.fuse_lora_into_gguf(base_f, orphan_b_fuse, root / "orph_b_out.gguf")

            # 9. [R03 P1-01] Checked C kernel rejects allocation/dimension failures before writing or publishing
            class MockFailingCheckedLib:
                @staticmethod
                def fuse_lora_tensor_checked(q, t, ne0, ne1, r, sc, a, b):
                    return -2

            with mock.patch.object(fuse_mod, "compile_helper_so", return_value=MockFailingCheckedLib()):
                oom_out = root / "oom_out.gguf"
                with self.assertRaisesRegex(RuntimeError, "rc=-2"):
                    fuse_mod.fuse_lora_into_gguf(base_f, exact_adapter, oom_out)
                self.assertFalse(oom_out.exists())
                # Also verify direct compiled fuse_lora_tensor_checked returns -1 on invalid dims
                dummy_buf = (ctypes.c_uint8 * 32)()
                dummy_f = (ctypes.c_float * 4)()
                self.assertEqual(
                    lib.fuse_lora_tensor_checked(
                        ctypes.cast(dummy_buf, ctypes.c_void_p),
                        fuse_mod.GGML_TYPE_F32,
                        0,
                        2,
                        1,
                        1.0,
                        ctypes.cast(dummy_f, ctypes.c_void_p),
                        ctypes.cast(dummy_f, ctypes.c_void_p),
                    ),
                    -1,
                )

            # 10. [R03 P1-02] In-place --audit-retention / --report-json without min_cosine stages before writing
            # so non-finite rejection NEVER corrupts original base_gguf on disk
            with mock.patch.object(fuse_mod, "compile_helper_so", return_value=lib):
                inplace_audit_base = root / "inplace_audit_base.gguf"
                inplace_audit_base.write_bytes(base_f.read_bytes())
                inplace_orig = inplace_audit_base.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    fuse_mod.fuse_lora_into_gguf(
                        inplace_audit_base, nan_adapter, inplace_audit_base, audit_retention=True
                    )
                self.assertEqual(inplace_audit_base.read_bytes(), inplace_orig)

                inplace_rep = root / "inplace_report.json"
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    fuse_mod.fuse_lora_into_gguf(
                        inplace_audit_base, inf_adapter, inplace_audit_base, report_json=inplace_rep
                    )
                self.assertEqual(inplace_audit_base.read_bytes(), inplace_orig)
                rep_data = json.loads(inplace_rep.read_text(encoding="utf-8"))
                self.assertEqual(rep_data["summary"]["recommendation"], "KEEP_UNMERGED_LORA")

            # 11. [R03 P2-01] Unknown GGUF tensor type (e.g. type=999 at EOF) is rejected by BOTH GGUF parsers
            unknown_type_gguf = _write_synthetic_gguf_explicit_offsets(
                root / "unknown_type.gguf",
                kvs={"adapter.lora.alpha": (6, 2.0)},
                tensors=[
                    ("blk.0.attn_q.weight.lora_a", (4, 2), fuse_mod.GGML_TYPE_F32, 0),
                    ("blk.0.attn_q.weight.lora_b", (2, 2), fuse_mod.GGML_TYPE_F32, 32),
                    ("aux.unknown.weight", (1, 1), 999, 64),
                ],
                data_payload=b"\x00" * 64,
            )
            with self.assertRaisesRegex(ValueError, "Unsupported/unknown GGUF tensor type 999"):
                fuse_mod.parse_gguf_index(unknown_type_gguf)
            with self.assertRaisesRegex(ValueError, "Unsupported/unknown GGUF tensor type 999"):
                verify_mod.load_gguf_lora_pairs(unknown_type_gguf)

            # 12. [R03 P2-02] Live-A/B tool-call canonicalizer preserves custom tool payloads and rejects malformed entries
            def fake_custom_mismatch_query(*, model, **kwargs):
                if model == "unmerged":
                    return {
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "status", "arguments": "{}"}},
                            {"id": "c2", "type": "custom", "custom": {"name": "render", "input": "red"}},
                        ],
                        "first_token_dist": None,
                        "latency_ms": 5.0,
                        "completion_tokens": 5,
                    }
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "c9", "type": "function", "function": {"name": "status", "arguments": "{}"}},
                        {"id": "c8", "type": "custom", "custom": {"name": "render", "input": "blue"}},
                    ],
                    "first_token_dist": None,
                    "latency_ms": 5.0,
                    "completion_tokens": 5,
                }

            res_custom_diff = verify_mod.run_live_ab_gate(
                unmerged_url="http://u",
                unmerged_model="unmerged",
                merged_url="http://m",
                merged_model="merged",
                prompts=[{"id": "custom_diff", "prompt": "render"}],
                query_fn=fake_custom_mismatch_query,
            )
            self.assertFalse(res_custom_diff["rows"][0]["exact_match"])
            self.assertFalse(res_custom_diff["rows"][0]["normalized_match"])
            self.assertEqual(res_custom_diff["verdict"], "SHIP_UNMERGED_ADAPTER")

            def fake_malformed_tc_query(*, model, **kwargs):
                if model == "unmerged":
                    return {
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "status", "arguments": "{}"}},
                        ],
                        "first_token_dist": None,
                        "latency_ms": 5.0,
                        "completion_tokens": 5,
                    }
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "status", "arguments": "{}"}},
                        None,
                    ],
                    "first_token_dist": None,
                    "latency_ms": 5.0,
                    "completion_tokens": 5,
                }

            res_malformed_tc = verify_mod.run_live_ab_gate(
                unmerged_url="http://u",
                unmerged_model="unmerged",
                merged_url="http://m",
                merged_model="merged",
                prompts=[{"id": "malformed_tc", "prompt": "status"}],
                query_fn=fake_malformed_tc_query,
            )
            self.assertFalse(res_malformed_tc["rows"][0]["exact_match"])
            self.assertFalse(res_malformed_tc["rows"][0]["normalized_match"])
            self.assertEqual(res_malformed_tc["verdict"], "SHIP_UNMERGED_ADAPTER")


if __name__ == "__main__":
    unittest.main()
