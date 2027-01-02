#!/usr/bin/env python3
"""
Unmerged vs. Merged RL/DPO/GRPO LoRA Fidelity & Rounding-Survival Gate
(`verify_lora_merge_fidelity.py`).

Implements Ajax-9B Stage 7's verification gate so small RL/DPO/GRPO LoRA deltas are never
silently washed out by BF16/FP16/INT4 weight merging:

  1. `weight-audit` (offline CPU, pure stdlib with optional NumPy acceleration):
     Reads a PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`) or
     GGUF v3 LoRA (`adapter.gguf`), reconstructs `delta_W = (alpha / r) * B @ A`, and measures
     exact rounding survival under:
       - BF16 merge (`bf16(bf16(W) + delta_W) - bf16(W)`)
       - FP16 merge (`fp16(fp16(W) + delta_W) - fp16(W)`)
       - Symmetric INT4 group-128 merge (`int4_g128(int4_g128(W) + delta_W) - int4_g128(W)`)
     Emits per-family metrics (`self_attn`, `linear_attn`, `shared_expert`, `mlp`) and a
     verdict (`MERGE_SAFE`, `MERGE_WARN_BF16_LOSS`, or `KEEP_UNMERGED_LORA`).

  2. `live-ab` (paired behavioral + top-logprob A/B gate):
     Compares an unmerged adapter server (`--unmerged-url`) against a merged server
     (`--merged-url`) on a deterministic prompt panel (or built-in smoke panel), measuring
     exact/normalized agreement, top-logprob KL/JS divergence, paired wins/losses/ties, and
     latency speedup to decide `SHIP_MERGED` vs. `SHIP_UNMERGED_ADAPTER`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

DEFAULT_AB_PANEL: list[dict[str, Any]] = [
    {
        "id": "sqli_param",
        "system": "You are a principal security engineer. Answer concisely.",
        "prompt": "Write a 3-line Node.js pg query that fetches a user by email without SQL injection.",
        "expected_regex": r"\$1",
    },
    {
        "id": "json_strict",
        "system": "Return valid JSON only with keys status and count.",
        "prompt": "Count the primes under 10 and emit {\"status\":\"ok\",\"count\":<n>}.",
        "expected_regex": r'"count"\s*:\s*4\b',
    },
    {
        "id": "clamp_fn",
        "system": "Return JavaScript code only.",
        "prompt": "Write function clamp(v, lo, hi) returning lo if v<lo, hi if v>hi, else v.",
        "expected_regex": r"function\s+clamp",
    },
]


def classify_module_family(tensor_name: str) -> str:
    lower = tensor_name.lower()
    if "linear_attn" in lower or ".ssm_" in lower:
        return "linear_attn"
    if "shared_expert" in lower or "_shexp" in lower:
        return "shared_expert"
    if "self_attn" in lower or ".attn_" in lower:
        return "self_attn"
    if ".mlp." in lower or ".ffn_" in lower:
        return "mlp"
    return "other"


# ── Bit-Exact BF16 / FP16 / INT4-g128 Rounding Helpers ──────────────────────

def _f32_to_bf16_round_scalar(val: float) -> float:
    if not math.isfinite(val):
        return val
    u = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (u >> 16) & 1
    rounded = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def _f32_to_fp16_round_scalar(val: float) -> float:
    if not math.isfinite(val):
        return val
    try:
        return struct.unpack("<e", struct.pack("<e", val))[0]
    except OverflowError:
        return math.copysign(65504.0, val)


def _quantize_int4_g128_row_scalar(row: list[float], group_size: int = 128) -> list[float]:
    out = [0.0] * len(row)
    for start in range(0, len(row), group_size):
        end = min(len(row), start + group_size)
        amax = 0.0
        for i in range(start, end):
            a = abs(row[i])
            if a > amax:
                amax = a
        if amax == 0.0:
            continue
        scale = amax / 7.0
        inv = 1.0 / scale
        for i in range(start, end):
            q = int(round(row[i] * inv))
            if q > 7:
                q = 7
            elif q < -7:
                q = -7
            out[i] = q * scale
    return out


def _bf16_round_numpy(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    finite = np.isfinite(a)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    out_u = np.where(finite, rounded, u)
    return out_u.view(np.float32)


def _int4_g128_round_numpy(arr, group_size: int = 128):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    orig_shape = a.shape
    rows = a.reshape(-1, orig_shape[-1])
    cols = rows.shape[1]
    pad = (group_size - (cols % group_size)) % group_size
    if pad:
        padded = np.pad(rows, ((0, 0), (0, pad)), mode="constant")
    else:
        padded = rows
    groups = padded.reshape(rows.shape[0], -1, group_size)
    amax = np.max(np.abs(groups), axis=-1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 7.0, 1.0)
    q = np.clip(np.round(groups / scale), -7.0, 7.0)
    deq = np.where(amax > 0.0, q * scale, 0.0).reshape(rows.shape[0], -1)
    if pad:
        deq = deq[:, :cols]
    return deq.reshape(orig_shape)


# ── Pure-Stdlib Safetensors & GGUF v3 LoRA Loaders ──────────────────────────

def _decode_safetensors_raw(raw: bytes, dtype: str, shape: list[int]):
    count = 1
    for d in shape:
        count *= int(d)
    if HAS_NUMPY:
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4", count=count).reshape(shape).astype(np.float32, copy=False)
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2", count=count).reshape(shape).astype(np.float32)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2", count=count).astype(np.uint32)
            return (u16 << np.uint32(16)).view(np.float32).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype: {dtype}")

    # Pure-stdlib fallback -> list of floats (flat)
    if dtype == "F32":
        return list(struct.unpack(f"<{count}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{count}e", raw))
    if dtype == "BF16":
        u16s = struct.unpack(f"<{count}H", raw)
        out = [0.0] * count
        for i, h in enumerate(u16s):
            out[i] = struct.unpack("<f", struct.pack("<I", h << 16))[0]
        return out
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def _match_alpha_pattern(base: str, alpha_pattern: dict[str, Any]) -> float | None:
    """Match PEFT `alpha_pattern` using grouped boundary/regex matching in insertion order (first match wins)."""
    if not alpha_pattern:
        return None
    stripped = re.sub(r"^base_model\.model\.", "", base)
    targets = (base, stripped) if stripped != base else (base,)
    for raw_pat, val in alpha_pattern.items():
        pat = str(raw_pat).strip()
        if not pat:
            continue
        matched = any(t == pat or t.endswith(f".{pat}") for t in targets)
        if not matched:
            try:
                matched = any(
                    re.fullmatch(pat, t) is not None
                    or re.fullmatch(rf"(?:.*\.)?(?:{pat})", t) is not None
                    for t in targets
                )
            except re.error:
                matched = False
        if matched:
            return float(val)
    return None


def load_peft_lora_pairs(peft_dir: Path) -> tuple[float, int, list[dict[str, Any]]]:
    cfg_path = peft_dir / "adapter_config.json"
    st_path = peft_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {peft_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", 32.0))
    rank = int(cfg.get("r", 16))
    use_rslora = bool(cfg.get("use_rslora", False))
    alpha_pattern = cfg.get("alpha_pattern") or {}

    with st_path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len

        grouped: dict[str, dict[str, Any]] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            if k.endswith(".lora_A.weight"):
                base = k[: -len(".lora_A.weight")]
                grouped.setdefault(base, {})["A"] = meta
            elif k.endswith(".lora_B.weight"):
                base = k[: -len(".lora_B.weight")]
                grouped.setdefault(base, {})["B"] = meta

        pairs: list[dict[str, Any]] = []
        for base in sorted(grouped.keys()):
            entry = grouped[base]
            if "A" not in entry or "B" not in entry:
                missing_side = "lora_A" if "A" not in entry else "lora_B"
                raise ValueError(f"Orphan PEFT LoRA tensor for {base} in {st_path} (missing {missing_side})")
            a_meta, b_meta = entry["A"], entry["B"]
            a_shape = [int(d) for d in a_meta.get("shape", [])]
            b_shape = [int(d) for d in b_meta.get("shape", [])]
            if len(a_shape) != 2 or len(b_shape) != 2:
                raise ValueError(
                    f"Unsupported PEFT LoRA tensor rank for {base}: A={a_shape}, B={b_shape} (expected 2D tensors)"
                )
            mod_r, in_dim = a_shape[0], a_shape[1]
            out_dim, b_r = b_shape[0], b_shape[1]
            if mod_r <= 0 or in_dim <= 0 or out_dim <= 0:
                raise ValueError(f"Invalid non-positive PEFT LoRA dims for {base}: A={a_shape}, B={b_shape}")
            if b_r != mod_r:
                raise ValueError(f"Mismatched PEFT LoRA rank for {base}: A shape {a_shape} vs B shape {b_shape}")

            a_start, a_end = a_meta["data_offsets"]
            b_start, b_end = b_meta["data_offsets"]
            fh.seek(data_offset + a_start)
            a_raw = fh.read(a_end - a_start)
            fh.seek(data_offset + b_start)
            b_raw = fh.read(b_end - b_start)

            matched_alpha = _match_alpha_pattern(base, alpha_pattern)
            mod_alpha = matched_alpha if matched_alpha is not None else float(alpha)
            denom = math.sqrt(mod_r) if use_rslora else float(mod_r)
            pairs.append({
                "name": base,
                "family": classify_module_family(base),
                "rank": mod_r,
                "alpha": mod_alpha,
                "scale": mod_alpha / denom,
                "a_shape": a_shape,  # (r, in_dim)
                "b_shape": b_shape,  # (out_dim, r)
                "A": _decode_safetensors_raw(a_raw, a_meta["dtype"], a_shape),
                "B": _decode_safetensors_raw(b_raw, b_meta["dtype"], b_shape),
            })

    return alpha, rank, pairs


_GGML_TYPE_BLOCK_SPECS: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
}


def _ggml_tensor_byte_size_strict(dims: tuple[int, ...], ttype: int, tname: str = "") -> int:
    spec = _GGML_TYPE_BLOCK_SPECS.get(int(ttype))
    if spec is None:
        label = f" for tensor {tname}" if tname else ""
        raise ValueError(f"Unsupported/unknown GGUF tensor type {ttype}{label}")
    if not dims:
        raise ValueError("GGUF tensor has empty dimensions")
    block_elems, block_bytes = spec
    ne0 = int(dims[0])
    if ne0 <= 0:
        raise ValueError(f"Invalid non-positive GGUF ne0={ne0}")
    if ne0 % block_elems != 0:
        raise ValueError(f"GGUF ne0={ne0} not divisible by block size {block_elems} for ggml type {ttype}")
    rows = 1
    for d in dims[1:]:
        di = int(d)
        if di <= 0:
            raise ValueError(f"Invalid non-positive GGUF dimension {di} in dims={dims}")
        rows *= di
    return (ne0 // block_elems) * block_bytes * rows


def _validate_gguf_tensor_spans(
    tensors: dict[str, dict[str, Any]],
    data_start: int,
    file_size: int,
    path: Path,
) -> None:
    spans: list[tuple[int, str, int]] = []
    for tname, info in tensors.items():
        offset = int(info["offset"])
        if offset < 0:
            raise ValueError(f"Negative GGUF tensor offset {offset} for {tname} in {path}")
        if data_start + offset > file_size:
            raise ValueError(
                f"Truncated GGUF tensor {tname} in {path}: offset {data_start + offset}B > file size {file_size}B"
            )
        byte_size = _ggml_tensor_byte_size_strict(info["dims"], int(info["type"]), tname)
        if data_start + offset + byte_size > file_size:
            raise ValueError(
                f"Truncated GGUF tensor {tname} in {path}: end offset {data_start + offset + byte_size}B > file size {file_size}B"
            )
        spans.append((offset, tname, byte_size))

    spans.sort(key=lambda item: (item[0], item[1]))
    for idx in range(len(spans) - 1):
        offset, tname, byte_size = spans[idx]
        next_offset, next_name, _ = spans[idx + 1]
        if offset == next_offset:
            raise ValueError(f"Overlapping GGUF tensors in {path}: {tname} and {next_name} share offset {offset}")
        if offset + byte_size > next_offset:
            raise ValueError(
                f"Overlapping GGUF tensor spans in {path}: {tname} [{offset}, {offset + byte_size}) overlaps {next_name} at offset {next_offset}"
            )


def load_gguf_lora_pairs(gguf_path: Path) -> tuple[float, int, list[dict[str, Any]]]:
    with gguf_path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version not in (2, 3):
            raise ValueError(f"Invalid GGUF v2/v3 file: {gguf_path}")

        def read_str() -> str:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", errors="replace")

        sizes = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def read_val(vt: int):
            if vt in sizes:
                fmt = sizes[vt]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vt == 8:
                return read_str()
            if vt == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype in sizes:
                    f.seek(struct.calcsize(sizes[atype]) * alen, 1)
                else:
                    for _ in range(alen):
                        read_val(atype)
                return None
            raise ValueError(f"Unknown GGUF KV type {vt}")

        kvs: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            v = read_val(vt)
            if v is not None:
                kvs[k] = v

        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            tname = read_str()
            if tname in tensors:
                raise ValueError(f"Duplicate GGUF tensor name {tname} in {gguf_path}")
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack("<Q", f.read(8))[0] for _ in range(ndims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[tname] = {"dims": dims, "type": ttype, "offset": offset}

        alignment = int(kvs.get("general.alignment", 32))
        if alignment <= 0:
            raise ValueError(f"Invalid GGUF alignment {alignment} in {gguf_path}")
        pos = f.tell()
        data_start = pos + ((alignment - (pos % alignment)) % alignment)
        file_size = os.fstat(f.fileno()).st_size
        _validate_gguf_tensor_spans(tensors, data_start, file_size, gguf_path)
        alpha = float(kvs.get("adapter.lora.alpha", 32.0))

        a_bases = {tname[: -len(".lora_a")] for tname in tensors if tname.endswith(".lora_a")}
        b_bases = {tname[: -len(".lora_b")] for tname in tensors if tname.endswith(".lora_b")}
        if a_bases != b_bases:
            orphan_a = sorted(a_bases - b_bases)
            orphan_b = sorted(b_bases - a_bases)
            parts = []
            if orphan_a:
                parts.append(f"unmatched .lora_a: {', '.join(orphan_a)}")
            if orphan_b:
                parts.append(f"unmatched .lora_b: {', '.join(orphan_b)}")
            raise ValueError(f"Orphan GGUF LoRA tensors in {gguf_path} ({'; '.join(parts)})")

        dtype_map = {0: ("F32", 4), 1: ("F16", 2), 30: ("BF16", 2)}
        pairs: list[dict[str, Any]] = []
        inferred_rank = 0
        for base in sorted(a_bases):
            tname = f"{base}.lora_a"
            b_name = f"{base}.lora_b"
            at, bt = tensors[tname], tensors[b_name]
            if at["type"] not in dtype_map or bt["type"] not in dtype_map:
                raise ValueError(f"Unsupported GGUF LoRA tensor type in {tname}")
            if len(at["dims"]) != 2 or len(bt["dims"]) != 2:
                raise ValueError(
                    f"Unsupported GGUF LoRA tensor rank for {base}: "
                    f"lora_a dims={at['dims']}, lora_b dims={bt['dims']} (expected 2D tensors)"
                )
            a_dtype, a_bps = dtype_map[at["type"]]
            b_dtype, b_bps = dtype_map[bt["type"]]
            # GGUF dims are (ne0, ne1) = (cols, rows): lora_a is (in_dim, r) stored row-major as (r, in_dim)
            in_dim, rank = int(at["dims"][0]), int(at["dims"][1])
            b_rank, out_dim = int(bt["dims"][0]), int(bt["dims"][1])
            if in_dim <= 0 or rank <= 0 or out_dim <= 0:
                raise ValueError(
                    f"Invalid non-positive GGUF LoRA dims for {base}: "
                    f"in_dim={in_dim}, rank={rank}, out_dim={out_dim}"
                )
            if b_rank != rank:
                raise ValueError(
                    f"Mismatched GGUF LoRA rank for {base}: lora_a rank={rank} != lora_b rank={b_rank}"
                )
            inferred_rank = inferred_rank or rank
            a_expected_bytes = in_dim * rank * a_bps
            b_expected_bytes = rank * out_dim * b_bps
            f.seek(data_start + at["offset"])
            a_raw = f.read(a_expected_bytes)
            if len(a_raw) != a_expected_bytes:
                raise ValueError(f"Truncated GGUF LoRA tensor {tname}: expected {a_expected_bytes}B, got {len(a_raw)}B")
            f.seek(data_start + bt["offset"])
            b_raw = f.read(b_expected_bytes)
            if len(b_raw) != b_expected_bytes:
                raise ValueError(f"Truncated GGUF LoRA tensor {b_name}: expected {b_expected_bytes}B, got {len(b_raw)}B")
            pairs.append({
                "name": base,
                "family": classify_module_family(base),
                "rank": rank,
                "alpha": alpha,
                "scale": alpha / float(rank),
                "a_shape": [rank, in_dim],
                "b_shape": [out_dim, rank],
                "A": _decode_safetensors_raw(a_raw, a_dtype, [rank, in_dim]),
                "B": _decode_safetensors_raw(b_raw, b_dtype, [out_dim, rank]),
            })

    return alpha, inferred_rank, pairs


# ── Retention Metric Engine ─────────────────────────────────────────────────

_GGUF_LAYER_SUFFIX_TO_HF: dict[str, tuple[str, ...]] = {
    "attn_q": ("self_attn.q_proj.weight",),
    "attn_k": ("self_attn.k_proj.weight",),
    "attn_v": ("self_attn.v_proj.weight",),
    "attn_output": ("self_attn.o_proj.weight",),
    "attn_qkv": ("linear_attn.in_proj_qkv.weight", "self_attn.qkv_proj.weight"),
    "attn_gate": ("linear_attn.in_proj_z.weight",),
    "ssm_in": ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj.weight"),
    "ssm_out": ("linear_attn.out_proj.weight",),
    "ssm_ba": ("linear_attn.in_proj_ba.weight",),
    "ssm_beta_alpha": ("linear_attn.in_proj_ba.weight",),
    "ssm_a": ("linear_attn.in_proj_a.weight",),
    "ssm_alpha": ("linear_attn.in_proj_a.weight",),
    "ssm_b": ("linear_attn.in_proj_b.weight",),
    "ssm_beta": ("linear_attn.in_proj_b.weight",),
    "ssm_dt": ("linear_attn.dt_proj.weight",),
    "ffn_gate": ("mlp.gate_proj.weight",),
    "ffn_up": ("mlp.up_proj.weight",),
    "ffn_down": ("mlp.down_proj.weight",),
    "ffn_gate_shexp": ("mlp.shared_expert.gate_proj.weight", "mlp.shared_experts.gate_proj.weight"),
    "ffn_up_shexp": ("mlp.shared_expert.up_proj.weight", "mlp.shared_experts.up_proj.weight"),
    "ffn_down_shexp": ("mlp.shared_expert.down_proj.weight", "mlp.shared_experts.down_proj.weight"),
    "ffn_gate_inp_shexp": ("mlp.shared_expert_gate.weight",),
    "ffn_gate_inp": ("mlp.gate.weight",),
}


def _candidate_base_weight_keys(lora_base_name: str) -> list[str]:
    """Generate candidate HF/safetensors weight keys from PEFT or GGUF LoRA base tensor names."""
    stripped = re.sub(r"^base_model\.model\.", "", lora_base_name)
    raw_candidates: list[str] = []
    if stripped.endswith(".weight"):
        raw_candidates.extend([stripped, lora_base_name])
    else:
        raw_candidates.extend([f"{stripped}.weight", f"{lora_base_name}.weight", stripped])

    # Toggle between model.layers.{L} and model.language_model.layers.{L}
    if stripped.startswith("model.layers."):
        alt = "model.language_model." + stripped[len("model.") :]
        raw_candidates.append(alt if alt.endswith(".weight") else f"{alt}.weight")
    elif stripped.startswith("model.language_model.layers."):
        alt = "model." + stripped[len("model.language_model.") :]
        raw_candidates.append(alt if alt.endswith(".weight") else f"{alt}.weight")

    # Map GGUF llama.cpp tensor names (e.g. blk.0.attn_q.weight) to HF names
    m = re.match(r"^blk\.(\d+)\.(.+?)(?:\.weight)?$", stripped)
    if m:
        layer_idx, suffix = m.group(1), m.group(2)
        hf_suffixes = list(_GGUF_LAYER_SUFFIX_TO_HF.get(suffix, ()))
        exp_m = re.match(r"^ffn_(gate|up|down)\.(\d+)$", suffix)
        if exp_m:
            hf_suffixes.append(f"mlp.experts.{exp_m.group(2)}.{exp_m.group(1)}_proj.weight")
        for hf_suf in hf_suffixes:
            raw_candidates.append(f"model.layers.{layer_idx}.{hf_suf}")
            raw_candidates.append(f"model.language_model.layers.{layer_idx}.{hf_suf}")
            raw_candidates.append(f"layers.{layer_idx}.{hf_suf}")
    elif stripped in ("token_embd", "token_embd.weight"):
        raw_candidates.extend(["model.embed_tokens.weight", "model.language_model.embed_tokens.weight"])
    elif stripped in ("output", "output.weight"):
        raw_candidates.append("lm_head.weight")

    deduped: list[str] = []
    seen: set[str] = set()
    for k in raw_candidates:
        if k not in seen:
            seen.add(k)
            deduped.append(k)
    return deduped


class _BaseWeightStore:
    """Cached safetensors header & shard index lookup across multi-shard checkpoints (no shard cap)."""

    def __init__(self, base_weights_path: Path):
        if not base_weights_path.exists():
            raise FileNotFoundError(f"Base weights path not found: {base_weights_path}")
        self.root = base_weights_path
        self.weight_map: dict[str, Path] = {}
        self.shards: list[Path] = []
        self._header_cache: dict[Path, tuple[int, dict[str, Any]]] = {}
        self._key_to_shard: dict[str, Path] = {}
        self._all_shards_indexed = False

        if base_weights_path.is_file():
            if base_weights_path.suffix.lower() != ".safetensors":
                raise ValueError(f"Base weights file must be .safetensors, got: {base_weights_path}")
            self.shards = [base_weights_path]
        elif base_weights_path.is_dir():
            index_path = base_weights_path / "model.safetensors.index.json"
            if index_path.is_file():
                idx = json.loads(index_path.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map") or {}
                for k, rel in wmap.items():
                    self.weight_map[str(k)] = base_weights_path / str(rel)
            self.shards = sorted(base_weights_path.glob("*.safetensors"))
            if not self.shards and not self.weight_map:
                raise FileNotFoundError(f"No .safetensors files found in base weights directory: {base_weights_path}")
        else:
            raise FileNotFoundError(f"Base weights path not found: {base_weights_path}")

    def _get_header(self, st_file: Path) -> tuple[int, dict[str, Any]]:
        cached = self._header_cache.get(st_file)
        if cached is not None:
            return cached
        with st_file.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(hdr_len).decode("utf-8"))
        entry = (8 + hdr_len, header)
        self._header_cache[st_file] = entry
        for k in header:
            if k != "__metadata__" and k not in self._key_to_shard:
                self._key_to_shard[k] = st_file
        return entry

    def _ensure_all_shards_indexed(self) -> None:
        if self._all_shards_indexed:
            return
        for st_file in self.shards:
            if st_file.is_file():
                self._get_header(st_file)
        self._all_shards_indexed = True

    def _read_from_shard(self, st_file: Path, key: str, expected_shape: tuple[int, int]):
        data_offset, header = self._get_header(st_file)
        meta = header.get(key)
        if not meta or tuple(int(x) for x in meta.get("shape", [])) != expected_shape:
            return None
        s, e = meta["data_offsets"]
        with st_file.open("rb") as fh:
            fh.seek(data_offset + s)
            raw = fh.read(e - s)
        return _decode_safetensors_raw(raw, meta["dtype"], meta["shape"])

    def load_tensor(self, lora_base_name: str, expected_shape: tuple[int, int]):
        key_variants = _candidate_base_weight_keys(lora_base_name)
        for kv in key_variants:
            shard = self.weight_map.get(kv)
            if shard is not None and shard.is_file():
                val = self._read_from_shard(shard, kv, expected_shape)
                if val is not None:
                    return val
        for kv in key_variants:
            shard = self._key_to_shard.get(kv)
            if shard is not None and shard.is_file():
                val = self._read_from_shard(shard, kv, expected_shape)
                if val is not None:
                    return val
        self._ensure_all_shards_indexed()
        for kv in key_variants:
            shard = self._key_to_shard.get(kv)
            if shard is not None and shard.is_file():
                val = self._read_from_shard(shard, kv, expected_shape)
                if val is not None:
                    return val
        return None


def _load_base_weight_tensor(
    base_weights_path: Path | None,
    lora_base_name: str,
    expected_shape: tuple[int, int],
    *,
    store: _BaseWeightStore | None = None,
):
    """Optionally load a matching 2D base weight tensor from a safetensors file or sharded directory."""
    if store is not None:
        return store.load_tensor(lora_base_name, expected_shape)
    if base_weights_path is None:
        return None
    return _BaseWeightStore(base_weights_path).load_tensor(lora_base_name, expected_shape)


def _evaluate_pair_numpy(
    pair: dict[str, Any],
    *,
    weight_rms: float,
    seed: int,
    max_rows: int = 0,
    base_weight_override=None,
) -> dict[str, Any]:
    A = pair["A"]  # (r, in_dim)
    B = pair["B"]  # (out_dim, r)
    out_dim, r = B.shape
    in_dim = A.shape[1]
    scale = float(pair["scale"])

    if max_rows > 0 and out_dim > max_rows:
        step = max(1, out_dim // max_rows)
        row_idx = np.arange(0, out_dim, step)[:max_rows]
        B_use = B[row_idx]
        W_use = base_weight_override[row_idx] if base_weight_override is not None else None
    else:
        B_use = B
        W_use = base_weight_override

    delta = (scale * (B_use @ A)).astype(np.float32)
    if W_use is not None:
        W = np.ascontiguousarray(W_use, dtype=np.float32)
        actual_weight_rms = float(math.sqrt(float(np.mean(W * W, dtype=np.float64))))
    else:
        rng = np.random.default_rng(seed)
        W = rng.normal(0.0, weight_rms, size=delta.shape).astype(np.float32)
        actual_weight_rms = weight_rms

    delta_norm_sq = float(np.sum(delta * delta, dtype=np.float64))
    delta_norm = math.sqrt(delta_norm_sq)
    delta_rms = math.sqrt(delta_norm_sq / max(1, delta.size))
    nz_mask = np.abs(delta) > 1e-12
    nz_count = int(np.sum(nz_mask))

    def _measure(rounded_merged, rounded_base):
        eff = rounded_merged - rounded_base
        eff_norm_sq = float(np.sum(eff * eff, dtype=np.float64))
        eff_norm = math.sqrt(eff_norm_sq)
        dot = float(np.sum(eff * delta, dtype=np.float64))
        diff = eff - delta
        err_norm = math.sqrt(float(np.sum(diff * diff, dtype=np.float64)))
        if delta_norm == 0.0:
            cos = 1.0 if eff_norm == 0.0 else 0.0
        elif eff_norm > 0.0:
            cos = dot / (delta_norm * eff_norm)
        else:
            cos = 0.0
        rel_l2 = err_norm / delta_norm if delta_norm > 0.0 else 0.0
        zeroed = int(np.sum(nz_mask & (eff == 0.0)))
        zeroed_ratio = zeroed / nz_count if nz_count > 0 else 0.0
        return cos, rel_l2, zeroed_ratio

    w_bf16 = _bf16_round_numpy(W)
    bf16_cos, bf16_err, bf16_zero = _measure(_bf16_round_numpy(w_bf16 + delta), w_bf16)

    w_fp16 = W.astype(np.float16).astype(np.float32)
    fp16_cos, fp16_err, fp16_zero = _measure(
        (w_fp16 + delta).astype(np.float16).astype(np.float32),
        w_fp16,
    )

    w_i4 = _int4_g128_round_numpy(W)
    i4_cos, i4_err, i4_zero = _measure(_int4_g128_round_numpy(w_i4 + delta), w_i4)

    return {
        "name": pair["name"],
        "family": pair["family"],
        "shape": [out_dim, in_dim],
        "sampled_rows": int(B_use.shape[0]),
        "rank": r,
        "scale": round(scale, 4),
        "delta_rms": round(delta_rms, 8),
        "is_zero_delta": delta_norm == 0.0,
        "snr_vs_base_rms": round(delta_rms / max(actual_weight_rms, 1e-12), 6),
        "used_real_base_weights": W_use is not None,
        "bf16_cosine_retention": round(bf16_cos, 6),
        "bf16_rel_l2_err": round(bf16_err, 6),
        "bf16_zeroed_ratio": round(bf16_zero, 6),
        "fp16_cosine_retention": round(fp16_cos, 6),
        "fp16_zeroed_ratio": round(fp16_zero, 6),
        "int4_g128_cosine_retention": round(i4_cos, 6),
        "int4_g128_rel_l2_err": round(i4_err, 6),
        "int4_g128_zeroed_ratio": round(i4_zero, 6),
    }


def _evaluate_pair_stdlib(
    pair: dict[str, Any],
    *,
    weight_rms: float,
    seed: int,
    max_rows: int = 16,
    base_weight_override: list[float] | None = None,
) -> dict[str, Any]:
    r, in_dim = pair["a_shape"]
    out_dim, _ = pair["b_shape"]
    A_flat: list[float] = pair["A"]
    B_flat: list[float] = pair["B"]
    scale = float(pair["scale"])

    sample_rows = out_dim if (max_rows <= 0 or out_dim <= max_rows) else max_rows
    step = max(1, out_dim // sample_rows)
    row_indices = [i * step for i in range(sample_rows) if i * step < out_dim]

    rng = random.Random(seed)
    delta_norm_sq = 0.0
    w_norm_sq = 0.0
    nz_count = 0

    acc = {
        "bf16": [0.0, 0.0, 0.0, 0],  # dot, eff_sq, err_sq, zeroed
        "fp16": [0.0, 0.0, 0.0, 0],
        "i4": [0.0, 0.0, 0.0, 0],
    }

    for row in row_indices:
        b_off = row * r
        delta_row = [0.0] * in_dim
        for k in range(r):
            s = scale * B_flat[b_off + k]
            if s == 0.0:
                continue
            a_off = k * in_dim
            for col in range(in_dim):
                delta_row[col] += s * A_flat[a_off + col]

        if base_weight_override is not None:
            w_off = row * in_dim
            w_row = base_weight_override[w_off : w_off + in_dim]
        else:
            w_row = [rng.gauss(0.0, weight_rms) for _ in range(in_dim)]
        for v in w_row:
            w_norm_sq += v * v

        w_bf16_row = [_f32_to_bf16_round_scalar(v) for v in w_row]
        w_fp16_row = [_f32_to_fp16_round_scalar(v) for v in w_row]
        w_i4_row = _quantize_int4_g128_row_scalar(w_row)
        i4_sum = _quantize_int4_g128_row_scalar([w_i4_row[c] + delta_row[c] for c in range(in_dim)])

        for c in range(in_dim):
            d = delta_row[c]
            delta_norm_sq += d * d
            is_nz = abs(d) > 1e-12
            if is_nz:
                nz_count += 1

            w_bf16 = w_bf16_row[c]
            w_fp16 = w_fp16_row[c]
            for key, eff in (
                ("bf16", _f32_to_bf16_round_scalar(w_bf16 + d) - w_bf16),
                ("fp16", _f32_to_fp16_round_scalar(w_fp16 + d) - w_fp16),
                ("i4", i4_sum[c] - w_i4_row[c]),
            ):
                slot = acc[key]
                slot[0] += eff * d
                slot[1] += eff * eff
                diff = eff - d
                slot[2] += diff * diff
                if is_nz and eff == 0.0:
                    slot[3] += 1

    delta_norm = math.sqrt(delta_norm_sq)
    total_elems = max(1, len(row_indices) * in_dim)
    delta_rms = math.sqrt(delta_norm_sq / total_elems)
    actual_weight_rms = math.sqrt(w_norm_sq / total_elems) if base_weight_override is not None else weight_rms

    def _finish(key: str):
        dot, eff_sq, err_sq, zeroed = acc[key]
        eff_norm = math.sqrt(eff_sq)
        if delta_norm == 0.0:
            cos = 1.0 if eff_norm == 0.0 else 0.0
        elif eff_norm > 0.0:
            cos = dot / (delta_norm * eff_norm)
        else:
            cos = 0.0
        rel = math.sqrt(err_sq) / delta_norm if delta_norm > 0.0 else 0.0
        zr = zeroed / nz_count if nz_count > 0 else 0.0
        return cos, rel, zr

    bf16_cos, bf16_err, bf16_zero = _finish("bf16")
    fp16_cos, _, fp16_zero = _finish("fp16")
    i4_cos, i4_err, i4_zero = _finish("i4")

    return {
        "name": pair["name"],
        "family": pair["family"],
        "shape": [out_dim, in_dim],
        "sampled_rows": len(row_indices),
        "rank": r,
        "scale": round(scale, 4),
        "delta_rms": round(delta_rms, 8),
        "is_zero_delta": delta_norm == 0.0,
        "snr_vs_base_rms": round(delta_rms / max(actual_weight_rms, 1e-12), 6),
        "used_real_base_weights": base_weight_override is not None,
        "bf16_cosine_retention": round(bf16_cos, 6),
        "bf16_rel_l2_err": round(bf16_err, 6),
        "bf16_zeroed_ratio": round(bf16_zero, 6),
        "fp16_cosine_retention": round(fp16_cos, 6),
        "fp16_zeroed_ratio": round(fp16_zero, 6),
        "int4_g128_cosine_retention": round(i4_cos, 6),
        "int4_g128_rel_l2_err": round(i4_err, 6),
        "int4_g128_zeroed_ratio": round(i4_zero, 6),
    }


def classify_merge_verdict(
    *,
    mean_bf16_cosine: float,
    p10_bf16_cosine: float,
    mean_bf16_zeroed_ratio: float,
    mean_int4_cosine: float,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if mean_bf16_cosine < 0.90:
        reasons.append(f"mean BF16 cosine retention {mean_bf16_cosine:.4f} < 0.90")
    if p10_bf16_cosine < 0.80:
        reasons.append(f"p10 BF16 cosine retention {p10_bf16_cosine:.4f} < 0.80")
    if mean_bf16_zeroed_ratio > 0.35:
        reasons.append(f"BF16 ULP zeroed {mean_bf16_zeroed_ratio * 100:.1f}% of nonzero delta entries (> 35%)")
    if reasons:
        return "KEEP_UNMERGED_LORA", reasons

    warn_reasons: list[str] = []
    if mean_bf16_cosine < 0.97:
        warn_reasons.append(f"mean BF16 cosine retention {mean_bf16_cosine:.4f} < 0.97")
    if mean_bf16_zeroed_ratio > 0.15:
        warn_reasons.append(f"BF16 ULP zeroed {mean_bf16_zeroed_ratio * 100:.1f}% of nonzero delta entries (> 15%)")
    if mean_int4_cosine < 0.50:
        warn_reasons.append(
            f"direct INT4-g128 fuse retention is low ({mean_int4_cosine:.4f} < 0.50); prefer unmerged runtime LoRA or Q8_0/F16 sensitive layers"
        )
    if warn_reasons:
        return "MERGE_WARN_BF16_LOSS", warn_reasons

    return "MERGE_SAFE", ["BF16 and quantized merge retention exceed safety thresholds"]


def audit_lora_adapter_weights(
    adapter_path: Path,
    *,
    weight_rms: float = 0.02,
    base_weights: Path | None = None,
    max_tensors: int = 0,
    max_rows_per_tensor: int = 0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    base_store = _BaseWeightStore(base_weights) if base_weights is not None else None

    if adapter_path.is_dir():
        alpha, rank, pairs = load_peft_lora_pairs(adapter_path)
        source_format = "peft_safetensors"
    elif adapter_path.is_file() and adapter_path.suffix.lower() == ".gguf":
        alpha, rank, pairs = load_gguf_lora_pairs(adapter_path)
        source_format = "gguf_lora"
    else:
        raise FileNotFoundError(f"Adapter path must be a PEFT directory or .gguf LoRA file: {adapter_path}")

    if not pairs:
        raise ValueError(f"No LoRA A/B tensor pairs found in {adapter_path}")

    if max_tensors > 0 and len(pairs) > max_tensors:
        step = len(pairs) / float(max_tensors)
        selected_pairs = [pairs[int(i * step)] for i in range(max_tensors)]
    else:
        selected_pairs = pairs

    effective_max_rows = max_rows_per_tensor if max_rows_per_tensor > 0 else (0 if HAS_NUMPY else 16)
    tensor_reports: list[dict[str, Any]] = []
    for pair in selected_pairs:
        seed = int(hashlib.sha256(pair["name"].encode("utf-8")).hexdigest()[:8], 16)
        out_dim, in_dim = int(pair["b_shape"][0]), int(pair["a_shape"][1])
        base_override = _load_base_weight_tensor(base_weights, pair["name"], (out_dim, in_dim), store=base_store)
        if HAS_NUMPY:
            rep = _evaluate_pair_numpy(
                pair,
                weight_rms=weight_rms,
                seed=seed,
                max_rows=effective_max_rows,
                base_weight_override=base_override,
            )
        else:
            rep = _evaluate_pair_stdlib(
                pair,
                weight_rms=weight_rms,
                seed=seed,
                max_rows=effective_max_rows,
                base_weight_override=base_override,
            )
        tensor_reports.append(rep)

    real_base_weights_matched = sum(1 for r in tensor_reports if r["used_real_base_weights"])
    if base_weights is not None and real_base_weights_matched == 0:
        raise ValueError(
            f"--base-weights ({base_weights}) matched 0 of {len(tensor_reports)} audited LoRA tensor pairs"
        )

    bf16_cos_vals = sorted(r["bf16_cosine_retention"] for r in tensor_reports)
    fp16_cos_vals = [r["fp16_cosine_retention"] for r in tensor_reports]
    i4_cos_vals = [r["int4_g128_cosine_retention"] for r in tensor_reports]
    bf16_zero_vals = [r["bf16_zeroed_ratio"] for r in tensor_reports]
    delta_rms_vals = [r["delta_rms"] for r in tensor_reports]
    zero_delta_tensor_count = sum(1 for r in tensor_reports if r.get("is_zero_delta"))

    mean_bf16_cos = statistics.mean(bf16_cos_vals)
    p10_idx = max(0, int(math.floor(0.10 * (len(bf16_cos_vals) - 1))))
    p10_bf16_cos = bf16_cos_vals[p10_idx]
    mean_bf16_zero = statistics.mean(bf16_zero_vals)
    mean_fp16_cos = statistics.mean(fp16_cos_vals)
    mean_i4_cos = statistics.mean(i4_cos_vals)

    by_family_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in tensor_reports:
        by_family_raw[r["family"]].append(r)

    by_family: dict[str, dict[str, Any]] = {}
    for fam, rows in sorted(by_family_raw.items()):
        by_family[fam] = {
            "count": len(rows),
            "mean_delta_rms": round(statistics.mean(r["delta_rms"] for r in rows), 8),
            "mean_bf16_cosine": round(statistics.mean(r["bf16_cosine_retention"] for r in rows), 6),
            "mean_bf16_zeroed_ratio": round(statistics.mean(r["bf16_zeroed_ratio"] for r in rows), 6),
            "mean_fp16_cosine": round(statistics.mean(r["fp16_cosine_retention"] for r in rows), 6),
            "mean_int4_g128_cosine": round(statistics.mean(r["int4_g128_cosine_retention"] for r in rows), 6),
        }

    verdict, reasons = classify_merge_verdict(
        mean_bf16_cosine=mean_bf16_cos,
        p10_bf16_cosine=p10_bf16_cos,
        mean_bf16_zeroed_ratio=mean_bf16_zero,
        mean_int4_cosine=mean_i4_cos,
    )

    worst_tensors = sorted(tensor_reports, key=lambda r: (r["bf16_cosine_retention"], -r["bf16_zeroed_ratio"]))[:5]
    return {
        "ok": True,
        "mode": "weight-audit",
        "backend": "numpy" if HAS_NUMPY else "stdlib",
        "adapter_path": str(adapter_path),
        "source_format": source_format,
        "lora_alpha": alpha,
        "lora_rank": rank,
        "weight_rms_probe": weight_rms,
        "total_tensor_pairs": len(pairs),
        "audited_tensor_pairs": len(tensor_reports),
        "real_base_weights_matched": real_base_weights_matched,
        "max_rows_per_tensor": effective_max_rows,
        "verdict": verdict,
        "reasons": reasons,
        "summary": {
            "mean_delta_rms": round(statistics.mean(delta_rms_vals), 8),
            "mean_bf16_cosine": round(mean_bf16_cos, 6),
            "p10_bf16_cosine": round(p10_bf16_cos, 6),
            "min_bf16_cosine": round(bf16_cos_vals[0], 6),
            "mean_bf16_zeroed_ratio": round(mean_bf16_zero, 6),
            "mean_fp16_cosine": round(mean_fp16_cos, 6),
            "mean_int4_g128_cosine": round(mean_i4_cos, 6),
            "zero_delta_tensor_count": zero_delta_tensor_count,
        },
        "by_family": by_family,
        "worst_tensors": worst_tensors,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


# ── Live Paired Unmerged vs. Merged Behavioral & Logprob A/B Gate ───────────

def _extract_first_token_dist(choice: dict[str, Any]) -> dict[str, float]:
    lp = choice.get("logprobs") or {}
    content = lp.get("content")
    top = None
    if isinstance(content, list) and content:
        top = content[0].get("top_logprobs")
    elif isinstance(lp.get("top_logprobs"), list) and lp["top_logprobs"]:
        top = lp["top_logprobs"][0]
    if not top:
        return {}
    raw: dict[str, float] = {}
    if isinstance(top, list):
        for entry in top:
            if isinstance(entry, dict) and "token" in entry and isinstance(entry.get("logprob"), (int, float)):
                raw[str(entry["token"])] = float(entry["logprob"])
    elif isinstance(top, dict):
        for tok, val in top.items():
            if isinstance(val, (int, float)):
                raw[str(tok)] = float(val)
    if not raw:
        return {}
    m = max(raw.values())
    exps = {k: math.exp(v - m) for k, v in raw.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()} if total > 0 else {}


def compute_kl_js(p: dict[str, float], q: dict[str, float], eps: float = 1e-6) -> tuple[float, float]:
    keys = set(p.keys()) | set(q.keys())
    if not keys:
        return 0.0, 0.0
    p_norm = {k: p.get(k, 0.0) + eps for k in keys}
    q_norm = {k: q.get(k, 0.0) + eps for k in keys}
    ps = sum(p_norm.values())
    qs = sum(q_norm.values())
    p_norm = {k: v / ps for k, v in p_norm.items()}
    q_norm = {k: v / qs for k, v in q_norm.items()}

    kl = sum(p_norm[k] * math.log(p_norm[k] / q_norm[k]) for k in keys)
    m_dist = {k: 0.5 * (p_norm[k] + q_norm[k]) for k in keys}
    js = 0.5 * sum(p_norm[k] * math.log(p_norm[k] / m_dist[k]) for k in keys) + 0.5 * sum(
        q_norm[k] * math.log(q_norm[k] / m_dist[k]) for k in keys
    )
    return max(0.0, kl), max(0.0, js)


def _normalize_reply(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _check_prompt_pass(reply: str, item: dict[str, Any]) -> bool | None:
    has_rule = any(bool(item.get(k)) for k in ("expected_contains", "expected_regex", "forbidden_regex"))
    if not has_rule:
        return None
    if item.get("expected_contains") and str(item["expected_contains"]) not in reply:
        return False
    if item.get("expected_regex") and not re.search(str(item["expected_regex"]), reply, re.MULTILINE):
        return False
    if item.get("forbidden_regex") and re.search(str(item["forbidden_regex"]), reply, re.MULTILINE):
        return False
    return True


def _resolve_chat_completions_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/v1/chat/completions"):
        return url
    elif url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _extract_message_text(raw_content: Any) -> str:
    """Extract plain text from OpenAI-compatible message.content (str or structured content-block list)."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype in (None, "text", "output_text", "input_text"):
                    txt = block.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
                    elif isinstance(txt, dict) and isinstance(txt.get("value"), str):
                        parts.append(txt["value"])
        return "\n".join(parts)
    if isinstance(raw_content, dict):
        txt = raw_content.get("text")
        if isinstance(txt, str):
            return txt
        return ""
    return str(raw_content)


def _canonicalize_json_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(val[k]) for k in sorted(val.keys(), key=str)}
    if isinstance(val, list):
        return [_canonicalize_json_value(item) for item in val]
    return val


def _canonicalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    """Canonicalize OpenAI/Ollama/custom tool_calls losslessly, ignoring only ephemeral ids/index and JSON key order."""
    if tool_calls is None:
        return []
    if not isinstance(tool_calls, list):
        return [{"__malformed__": True, "value": _canonicalize_json_value(tool_calls)}]
    out: list[dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            out.append({"__malformed__": True, "value": _canonicalize_json_value(call)})
            continue

        call_type = call.get("type")
        fn = call.get("function")
        custom = call.get("custom")

        if isinstance(fn, dict) and call_type in (None, "function"):
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                stripped = raw_args.strip()
                if stripped:
                    try:
                        parsed_args: Any = json.loads(stripped)
                    except json.JSONDecodeError:
                        parsed_args = stripped
                else:
                    parsed_args = ""
            else:
                parsed_args = raw_args
            entry: dict[str, Any] = {
                "name": fn_name,
                "arguments": _canonicalize_json_value(parsed_args),
            }
            extra_fn = {k: _canonicalize_json_value(v) for k, v in fn.items() if k not in ("name", "arguments")}
            if extra_fn:
                entry["function_extra"] = extra_fn
            extra_top = {
                k: _canonicalize_json_value(v)
                for k, v in call.items()
                if k not in ("id", "index", "type", "function")
            }
            if extra_top:
                entry["extra"] = extra_top
            out.append(entry)
        elif isinstance(custom, dict) and call_type in (None, "custom"):
            entry = {
                "type": "custom",
                "name": str(custom.get("name") or ""),
                "custom": _canonicalize_json_value({k: v for k, v in custom.items() if k != "name"}),
            }
            extra_top = {
                k: _canonicalize_json_value(v)
                for k, v in call.items()
                if k not in ("id", "index", "type", "custom")
            }
            if extra_top:
                entry["extra"] = extra_top
            out.append(entry)
        elif "name" in call and call_type in (None, "function") and fn is None and custom is None:
            fn_name = str(call.get("name") or "")
            raw_args = call.get("arguments")
            if isinstance(raw_args, str):
                stripped = raw_args.strip()
                if stripped:
                    try:
                        parsed_args = json.loads(stripped)
                    except json.JSONDecodeError:
                        parsed_args = stripped
                else:
                    parsed_args = ""
            else:
                parsed_args = raw_args
            entry = {
                "name": fn_name,
                "arguments": _canonicalize_json_value(parsed_args),
            }
            extra_top = {
                k: _canonicalize_json_value(v)
                for k, v in call.items()
                if k not in ("id", "index", "type", "name", "arguments")
            }
            if extra_top:
                entry["extra"] = extra_top
            out.append(entry)
        else:
            raw_preserved = _canonicalize_json_value(
                {k: v for k, v in call.items() if k not in ("id", "index")}
            )
            out.append({"__malformed__": True, "raw": raw_preserved})
    return out


def _is_usable_chat_response(res: dict[str, Any]) -> bool:
    if not isinstance(res, dict):
        return False
    if res.get("valid_response") is False:
        return False
    content = _extract_message_text(res.get("content"))
    canon_tc = _canonicalize_tool_calls(res.get("tool_calls"))
    if any(bool(tc.get("__malformed__")) for tc in canon_tc):
        return False
    has_tool_calls = any(bool(tc.get("name")) for tc in canon_tc)
    return bool(content.strip()) or has_tool_calls


def _query_chat(
    *,
    base_url: str,
    model: str,
    system: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    request_logprobs: bool,
    timeout_sec: float,
) -> dict[str, Any]:
    url = _resolve_chat_completions_url(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if request_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 8

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    usage_tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return {
            "content": "",
            "tool_calls": [],
            "valid_response": False,
            "invalid_reason": "missing or empty choices in response",
            "first_token_dist": {},
            "latency_ms": round(elapsed_ms, 2),
            "completion_tokens": usage_tokens,
        }
    choice = choices[0]
    msg = choice.get("message")
    if not isinstance(msg, dict):
        return {
            "content": "",
            "tool_calls": [],
            "valid_response": False,
            "invalid_reason": "missing message object in choice[0]",
            "first_token_dist": _extract_first_token_dist(choice),
            "latency_ms": round(elapsed_ms, 2),
            "completion_tokens": usage_tokens,
        }
    content = _extract_message_text(msg.get("content"))
    raw_tool_calls = msg.get("tool_calls")
    canon_tc = _canonicalize_tool_calls(raw_tool_calls)
    has_malformed_tc = any(bool(tc.get("__malformed__")) for tc in canon_tc)
    usable = (not has_malformed_tc) and (bool(content.strip()) or any(bool(tc.get("name")) for tc in canon_tc))
    return {
        "content": content,
        "tool_calls": raw_tool_calls if raw_tool_calls is not None else [],
        "valid_response": usable,
        "invalid_reason": (
            "malformed tool_calls entry"
            if has_malformed_tc
            else (None if usable else "empty completion content and no tool_calls")
        ),
        "first_token_dist": _extract_first_token_dist(choice),
        "latency_ms": round(elapsed_ms, 2),
        "completion_tokens": usage_tokens,
    }


def run_live_ab_gate(
    *,
    unmerged_url: str,
    unmerged_model: str,
    merged_url: str,
    merged_model: str,
    prompts: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    request_logprobs: bool = True,
    timeout_sec: float = 60.0,
    min_agreement: float = 0.85,
    max_kl: float = 0.08,
    max_pass_drop: float = 0.02,
    query_fn=_query_chat,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    exact_matches = 0
    norm_matches = 0
    kl_vals: list[float] = []
    js_vals: list[float] = []
    unmerged_passes = 0
    merged_passes = 0
    graded_count = 0
    ungraded_count = 0
    ungraded_norm_matches = 0
    empty_response_count = 0
    missing_logprob_pairs = 0
    wins_merged = 0
    wins_unmerged = 0
    ties = 0

    for idx, item in enumerate(prompts):
        pid = str(item.get("id") or f"p_{idx}")
        sys_p = str(item.get("system") or "You are a helpful, concise assistant.")
        usr_p = str(item.get("prompt") or "")
        u_res = query_fn(
            base_url=unmerged_url,
            model=unmerged_model,
            system=sys_p,
            prompt=usr_p,
            max_tokens=max_tokens,
            temperature=temperature,
            request_logprobs=request_logprobs,
            timeout_sec=timeout_sec,
        )
        m_res = query_fn(
            base_url=merged_url,
            model=merged_model,
            system=sys_p,
            prompt=usr_p,
            max_tokens=max_tokens,
            temperature=temperature,
            request_logprobs=request_logprobs,
            timeout_sec=timeout_sec,
        )
        u_usable = _is_usable_chat_response(u_res)
        m_usable = _is_usable_chat_response(m_res)
        if not u_usable:
            empty_response_count += 1
        if not m_usable:
            empty_response_count += 1

        u_content = _extract_message_text(u_res.get("content")) if isinstance(u_res, dict) else ""
        m_content = _extract_message_text(m_res.get("content")) if isinstance(m_res, dict) else ""
        u_tool_calls = _canonicalize_tool_calls(u_res.get("tool_calls") if isinstance(u_res, dict) else None)
        m_tool_calls = _canonicalize_tool_calls(m_res.get("tool_calls") if isinstance(m_res, dict) else None)
        u_tc_json = json.dumps(u_tool_calls, sort_keys=True, separators=(",", ":"))
        m_tc_json = json.dumps(m_tool_calls, sort_keys=True, separators=(",", ":"))
        tool_calls_match = u_tc_json == m_tc_json

        exact = u_usable and m_usable and (u_content.strip() == m_content.strip()) and tool_calls_match
        norm = u_usable and m_usable and (_normalize_reply(u_content) == _normalize_reply(m_content)) and tool_calls_match
        if exact:
            exact_matches += 1
        if norm:
            norm_matches += 1

        kl, js = None, None
        u_dist = u_res.get("first_token_dist") if isinstance(u_res, dict) else None
        m_dist = m_res.get("first_token_dist") if isinstance(m_res, dict) else None
        if u_dist and m_dist:
            kl, js = compute_kl_js(u_dist, m_dist)
            kl_vals.append(kl)
            js_vals.append(js)
        elif request_logprobs:
            missing_logprob_pairs += 1

        u_pass = _check_prompt_pass(u_content, item)
        m_pass = _check_prompt_pass(m_content, item)
        if u_pass is not None and m_pass is not None:
            graded_count += 1
            if not u_usable:
                u_pass = False
            if not m_usable:
                m_pass = False
            if u_pass:
                unmerged_passes += 1
            if m_pass:
                merged_passes += 1
            if m_pass and not u_pass:
                wins_merged += 1
            elif u_pass and not m_pass:
                wins_unmerged += 1
            else:
                ties += 1
        else:
            ungraded_count += 1
            if norm:
                ungraded_norm_matches += 1

        rows.append({
            "id": pid,
            "exact_match": exact,
            "normalized_match": norm,
            "unmerged_usable": u_usable,
            "merged_usable": m_usable,
            "kl": round(kl, 6) if kl is not None else None,
            "js": round(js, 6) if js is not None else None,
            "unmerged_pass": u_pass,
            "merged_pass": m_pass,
            "unmerged_latency_ms": float((u_res or {}).get("latency_ms") or 0.0),
            "merged_latency_ms": float((m_res or {}).get("latency_ms") or 0.0),
        })

    n = max(1, len(rows))
    norm_agree = norm_matches / n
    ungraded_agreement = (ungraded_norm_matches / ungraded_count) if ungraded_count > 0 else None
    mean_kl = statistics.mean(kl_vals) if kl_vals else None
    mean_js = statistics.mean(js_vals) if js_vals else None
    pass_rate_u = (unmerged_passes / graded_count) if graded_count > 0 else None
    pass_rate_m = (merged_passes / graded_count) if graded_count > 0 else None
    pass_delta = (pass_rate_m - pass_rate_u) if (pass_rate_m is not None and pass_rate_u is not None) else None
    lat_u = statistics.mean(r["unmerged_latency_ms"] for r in rows) if rows else 0.0
    lat_m = statistics.mean(r["merged_latency_ms"] for r in rows) if rows else 0.0

    fail_reasons: list[str] = []
    if not rows:
        fail_reasons.append("prompt panel is empty")
    if empty_response_count > 0:
        fail_reasons.append(f"{empty_response_count} empty or malformed completion response(s) observed across endpoints")
    if request_logprobs and missing_logprob_pairs > 0:
        fail_reasons.append(
            f"missing paired first-token logprobs on {missing_logprob_pairs}/{len(rows)} prompt(s) (pass --no-logprobs to disable)"
        )
    if pass_delta is not None and pass_delta + 1e-9 < -abs(max_pass_drop):
        fail_reasons.append(f"merged pass-rate regressed by {pass_delta * 100:.2f} pp (limit -{abs(max_pass_drop) * 100:.2f} pp)")
    if mean_kl is not None and mean_kl > max_kl:
        fail_reasons.append(f"mean first-token KL {mean_kl:.4f} > {max_kl:.4f}")
    if ungraded_count > 0 and ungraded_agreement is not None and ungraded_agreement + 1e-9 < min_agreement:
        fail_reasons.append(
            f"ungraded normalized output agreement {ungraded_agreement:.4f} < {min_agreement:.4f} ({ungraded_norm_matches}/{ungraded_count})"
        )

    verdict = "SHIP_UNMERGED_ADAPTER" if fail_reasons else "SHIP_MERGED"
    return {
        "ok": True,
        "mode": "live-ab",
        "verdict": verdict,
        "reasons": fail_reasons or ["Merged model preserved fidelity within gate bounds"],
        "summary": {
            "prompt_count": len(rows),
            "exact_agreement": round(exact_matches / n, 4),
            "normalized_agreement": round(norm_agree, 4),
            "ungraded_count": ungraded_count,
            "ungraded_agreement": round(ungraded_agreement, 4) if ungraded_agreement is not None else None,
            "empty_response_count": empty_response_count,
            "missing_logprob_pairs": missing_logprob_pairs,
            "mean_first_token_kl": round(mean_kl, 6) if mean_kl is not None else None,
            "mean_first_token_js": round(mean_js, 6) if mean_js is not None else None,
            "graded_count": graded_count,
            "unmerged_pass_rate": round(pass_rate_u, 4) if pass_rate_u is not None else None,
            "merged_pass_rate": round(pass_rate_m, 4) if pass_rate_m is not None else None,
            "pass_rate_delta": round(pass_delta, 4) if pass_delta is not None else None,
            "paired_wins_merged": wins_merged,
            "paired_wins_unmerged": wins_unmerged,
            "paired_ties": ties,
            "mean_latency_ms_unmerged": round(lat_u, 2),
            "mean_latency_ms_merged": round(lat_m, 2),
            "latency_speedup_ratio": round(lat_u / lat_m, 3) if lat_m > 0 else None,
        },
        "rows": rows,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify unmerged vs. merged RL/DPO/GRPO LoRA fidelity (offline weight audit + live paired A/B)."
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    wa = sub.add_parser("weight-audit", help="Audit BF16/FP16/INT4-g128 rounding survival of a PEFT or GGUF LoRA")
    wa.add_argument("--adapter", required=True, help="Path to PEFT adapter directory or adapter.gguf")
    wa.add_argument("--base-weights", default="", help="Optional base safetensors file or checkpoint directory")
    wa.add_argument("--weight-rms", type=float, default=0.02, help="Base weight RMS probe scale when --base-weights is absent (default: 0.02)")
    wa.add_argument("--max-tensors", type=int, default=0, help="Cap audited tensor pairs (0 = all)")
    wa.add_argument("--max-rows-per-tensor", type=int, default=0, help="Cap sampled rows per tensor (0 = full in NumPy, 16 in stdlib)")
    wa.add_argument("--out-json", default="", help="Optional JSON report path")
    wa.add_argument("--no-fail-exit", action="store_true", help="Always exit 0 even on KEEP_UNMERGED_LORA")

    ab = sub.add_parser("live-ab", help="Run paired behavioral + logprob A/B gate between unmerged and merged endpoints")
    ab.add_argument("--unmerged-url", required=True)
    ab.add_argument("--unmerged-model", required=True)
    ab.add_argument("--merged-url", required=True)
    ab.add_argument("--merged-model", required=True)
    ab.add_argument("--prompts-jsonl", default="", help="Optional prompt panel JSONL (defaults to built-in 3-prompt smoke panel)")
    ab.add_argument("--max-tokens", type=int, default=256)
    ab.add_argument("--temperature", type=float, default=0.0)
    ab.add_argument("--no-logprobs", action="store_true")
    ab.add_argument("--timeout-sec", type=float, default=60.0)
    ab.add_argument("--min-agreement", type=float, default=0.85)
    ab.add_argument("--max-kl", type=float, default=0.08)
    ab.add_argument("--max-pass-drop", type=float, default=0.02)
    ab.add_argument("--out-json", default="")
    ab.add_argument("--no-fail-exit", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "weight-audit":
        report = audit_lora_adapter_weights(
            Path(args.adapter),
            weight_rms=args.weight_rms,
            base_weights=Path(args.base_weights) if args.base_weights else None,
            max_tensors=args.max_tensors,
            max_rows_per_tensor=args.max_rows_per_tensor,
        )
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if report["verdict"] == "KEEP_UNMERGED_LORA" and not args.no_fail_exit:
            return 2
        return 0

    prompts = DEFAULT_AB_PANEL
    if args.prompts_jsonl:
        prompts = [
            json.loads(line)
            for line in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    report = run_live_ab_gate(
        unmerged_url=args.unmerged_url,
        unmerged_model=args.unmerged_model,
        merged_url=args.merged_url,
        merged_model=args.merged_model,
        prompts=prompts,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        request_logprobs=not args.no_logprobs,
        timeout_sec=args.timeout_sec,
        min_agreement=args.min_agreement,
        max_kl=args.max_kl,
        max_pass_drop=args.max_pass_drop,
    )
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["verdict"] == "SHIP_UNMERGED_ADAPTER" and not args.no_fail_exit:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
