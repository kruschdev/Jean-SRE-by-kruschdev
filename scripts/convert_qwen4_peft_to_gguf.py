#!/usr/bin/env python3
"""
Lossless PEFT safetensors -> llama.cpp GGUF v3 LoRA converter for Qwen4-35B-A3B (`qwen4exp`).

Maps the 190 un-fused `qwen4exp` target modules (380 lora_A / lora_B F32 tensors) directly into
a llama.cpp-compatible GGUF v3 adapter (`general.architecture = "qwen4exp"`).

Usage:
  uv run --with gguf --with safetensors --with numpy python3 scripts/convert_qwen4_peft_to_gguf.py \
    --peft out/qwen4-pascal-architect-lora/peft \
    --out out/qwen4-pascal-architect-lora/qwen4-35b-a3b-pascal-architect.gguf
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gguf
import numpy as np
import safetensors.numpy

MODULE_MAP: dict[str, str] = {
    "linear_attn.out_proj": "ssm_out",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
}

KEY_RE = re.compile(
    r"^base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_(A|B)\.weight$"
)


def convert(peft_dir: Path, out_gguf: Path) -> dict[str, object]:
    cfg_path = peft_dir / "adapter_config.json"
    st_path = peft_dir / "adapter_model.safetensors"
    if not cfg_path.exists() or not st_path.exists():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {peft_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", 64.0))
    rank = int(cfg.get("r", 32))
    tensors = safetensors.numpy.load_file(str(st_path))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_gguf), arch="qwen4exp")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", alpha)

    converted = 0
    for key in sorted(tensors.keys()):
        m = KEY_RE.match(key)
        if not m:
            raise ValueError(f"Unexpected PEFT LoRA key: {key}")
        layer_idx, mod_name, ab = m.group(1), m.group(2), m.group(3).lower()
        gguf_mod = MODULE_MAP.get(mod_name)
        if gguf_mod is None:
            raise ValueError(f"Unmapped qwen4exp module: {mod_name} (key={key})")
        gguf_name = f"blk.{layer_idx}.{gguf_mod}.weight.lora_{ab}"
        arr = np.ascontiguousarray(tensors[key], dtype=np.float32)
        writer.add_tensor(gguf_name, arr)
        converted += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return {
        "ok": True,
        "peft_dir": str(peft_dir),
        "out_gguf": str(out_gguf),
        "architecture": "qwen4exp",
        "rank": rank,
        "lora_alpha": alpha,
        "tensor_count": converted,
        "size_bytes": out_gguf.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B PEFT LoRA to GGUF v3.")
    parser.add_argument("--peft", required=True, help="Path to PEFT adapter directory")
    parser.add_argument("--out", required=True, help="Output .gguf path")
    args = parser.parse_args()
    summary = convert(Path(args.peft), Path(args.out))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
