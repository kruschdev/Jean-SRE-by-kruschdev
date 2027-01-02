#!/usr/bin/env python3
"""
Long-Trajectory Mixed-Precision Quantization Recipe Builder & Runner
for Hybrid GatedDeltaNet / Qwen3.5 / Qwen4 Models (`quantize_hybrid_mixed_gptq.py`).

Implements the Ajax-9B mixed-precision GPTQ & long-context calibration lessons:
  1. Keeps sensitive GatedDeltaNet linear-attention projections (`in_proj_qkv`, `in_proj_z`,
     `in_proj_a`, `in_proj_b`, `in_proj_ba`, and optionally `out_proj` / MoE `shared_expert`),
     boundary decoder layers (`0, 1, N-2, N-1`), embeddings, `lm_head`, vision tower, and MTP
     heads in BF16 (`W4A16` g128 `actorder=static` on remaining linear layers).
  2. Enforces long-trajectory calibration sampling (`4,096–16,384` tokens, default `256` rows)
     instead of short-context text snippets that cause multi-turn agent degradation.
  3. Emits matching `llama-quantize --tensor-type` mixed-precision overrides for GGUF builds.
  4. Optionally runs `llmcompressor.oneshot(...)` when `--execute` is passed on a GPU host.

Zero third-party dependencies for `--dry-run`, `--write-recipe`, `--emit-llama-quantize-args`,
and `--filter-calib`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-9b": {
        "model_id": "Qwen/Qwen3.5-9B",
        "num_layers": 32,
        "full_attention_interval": 4,
        "boundary_layers": 2,
        "keep_linear_attn_families": ["in_proj_qkv", "in_proj_z"],
        "keep_shared_expert": False,
        "gguf_sensitive_dtype": "q8_0",
    },
    "qwen4-35b-a3b": {
        "model_id": "Qwen/Qwen4-35B-A3B",
        "num_layers": 40,
        "full_attention_interval": 4,
        "boundary_layers": 2,
        "keep_linear_attn_families": ["in_proj_qkv", "in_proj_z", "out_proj"],
        "keep_shared_expert": True,
        "gguf_sensitive_dtype": "q8_0",
    },
}


def estimate_token_count(text: str) -> int:
    """Fast, deterministic token count estimator (~3.8 chars/token for mixed code + prose)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.8)))


def flatten_calibration_record(record: dict[str, Any]) -> str:
    """Normalize a JSONL trajectory row (`messages`, `text`, or `prompt`/`response`) to text."""
    if isinstance(record.get("text"), str) and record["text"].strip():
        return record["text"].strip()
    msgs = record.get("messages")
    if isinstance(msgs, list) and msgs:
        chunks: list[str] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user")
            content = m.get("content", "")
            if content is None:
                content = ""
            elif isinstance(content, list):
                parts: list[str] = []
                for c in content:
                    if c is None:
                        continue
                    if isinstance(c, dict):
                        txt = c.get("text")
                        if txt is not None:
                            parts.append(str(txt))
                    else:
                        parts.append(str(c))
                content = "\n".join(parts)
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            extra = ""
            if m.get("thinking"):
                extra = f"<think>\n{m['thinking']}\n</think>\n"
            tc = m.get("tool_calls")
            if isinstance(tc, list) and tc:
                extra_tc = "\n".join(json.dumps(call, ensure_ascii=False) for call in tc)
                content = f"{content}\n{extra_tc}".strip()
            chunks.append(f"<|im_start|>{role}\n{extra}{content}<|im_end|>")
        return "\n".join(chunks).strip()
    prompt = str(record.get("prompt") or "").strip()
    response = str(record.get("response") or record.get("completion") or "").strip()
    if prompt or response:
        return f"{prompt}\n{response}".strip()
    return ""


def build_gptq_ignore_patterns(
    *,
    num_layers: int,
    full_attention_interval: int = 4,
    boundary_layers: int = 2,
    keep_linear_attn_families: list[str] | tuple[str, ...] = ("in_proj_qkv", "in_proj_z"),
    keep_shared_expert: bool = False,
) -> list[str]:
    """Build exact `llmcompressor` regex ignore rules preserving sensitive layers in BF16."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if boundary_layers < 0 or boundary_layers * 2 > num_layers:
        raise ValueError(f"Invalid boundary_layers={boundary_layers} for num_layers={num_layers}")

    ignores: list[str] = [
        r"re:^lm_head$",
        r"re:(?:^|.*\.)visual\..*",
        r"re:.*\.embed_tokens.*",
        r"re:.*\.in_proj_a$",
        r"re:.*\.in_proj_b$",
        r"re:.*\.in_proj_ba$",
        r"re:(?:^|.*\.)mtp\..*",
    ]

    prefix = r"^model\.(?:language_model\.)?layers"
    boundary_set = set(range(boundary_layers)) | set(range(num_layers - boundary_layers, num_layers))

    for idx in sorted(boundary_set):
        ignores.append(f"re:{prefix}\\.{idx}\\..*")

    clean_families = [f.strip() for f in keep_linear_attn_families if f and f.strip()]
    for idx in range(num_layers):
        if idx in boundary_set:
            continue
        is_full_attn = full_attention_interval > 0 and ((idx + 1) % full_attention_interval == 0)
        if not is_full_attn:
            for fam in clean_families:
                ignores.append(f"re:{prefix}\\.{idx}\\.linear_attn\\.{fam}$")

    if keep_shared_expert:
        ignores.append(r"re:.*\.mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)$")
        ignores.append(r"re:.*\.mlp\.shared_expert_gate$")
        ignores.append(r"re:.*\.mlp\.gate$")

    return ignores


def build_llmcompressor_recipe_dict(
    *,
    num_layers: int,
    full_attention_interval: int = 4,
    boundary_layers: int = 2,
    keep_linear_attn_families: list[str] | tuple[str, ...] = ("in_proj_qkv", "in_proj_z"),
    keep_shared_expert: bool = False,
    group_size: int = 128,
    hessian_block_size: int = 128,
    dampening_frac: float = 0.01,
    actorder: str = "static",
) -> dict[str, Any]:
    """Return a structured `llmcompressor` W4A16 GPTQModifier recipe dictionary."""
    if int(group_size) < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if int(hessian_block_size) < 1:
        raise ValueError(f"hessian_block_size must be >= 1, got {hessian_block_size}")
    ignores = build_gptq_ignore_patterns(
        num_layers=num_layers,
        full_attention_interval=full_attention_interval,
        boundary_layers=boundary_layers,
        keep_linear_attn_families=keep_linear_attn_families,
        keep_shared_expert=keep_shared_expert,
    )
    modifier: dict[str, Any] = {
        "ignore": ignores,
    }
    if int(group_size) == 128:
        modifier["targets"] = ["Linear"]
        modifier["scheme"] = "W4A16"
    else:
        modifier["config_groups"] = {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": int(group_size),
                },
            }
        }
    modifier.update({
        "bypass_divisibility_checks": False,
        "requires_calibration_data": True,
        "block_size": int(hessian_block_size),
        "dampening_frac": float(dampening_frac),
        "actorder": str(actorder),
        "batched_quantization": "auto",
    })
    return {
        "default_stage": {
            "default_modifiers": {
                "GPTQModifier": modifier
            }
        }
    }


def render_recipe_yaml(recipe: dict[str, Any]) -> str:
    """Serialize the GPTQ recipe deterministically as YAML without requiring PyYAML."""
    mod = recipe["default_stage"]["default_modifiers"]["GPTQModifier"]
    lines = [
        "default_stage:",
        "  default_modifiers:",
        "    GPTQModifier:",
    ]
    if "targets" in mod:
        lines.append(f"      targets: [{', '.join(mod['targets'])}]")
    lines.append("      ignore:")
    for pat in mod["ignore"]:
        escaped = pat.replace("'", "''")
        lines.append(f"        - '{escaped}'")
    if "scheme" in mod:
        lines.append(f"      scheme: {mod['scheme']}")
    if "config_groups" in mod:
        lines.append("      config_groups:")
        for grp_name, grp in mod["config_groups"].items():
            lines.append(f"        {grp_name}:")
            lines.append(f"          targets: [{', '.join(grp['targets'])}]")
            w = grp["weights"]
            lines.append("          weights:")
            lines.append(f"            num_bits: {w['num_bits']}")
            lines.append(f"            type: {w['type']}")
            lines.append(f"            symmetric: {'true' if w['symmetric'] else 'false'}")
            lines.append(f"            strategy: {w['strategy']}")
            lines.append(f"            group_size: {w['group_size']}")
    lines.extend([
        f"      bypass_divisibility_checks: {'true' if mod['bypass_divisibility_checks'] else 'false'}",
        f"      requires_calibration_data: {'true' if mod['requires_calibration_data'] else 'false'}",
        f"      block_size: {mod['block_size']}",
        f"      dampening_frac: {mod['dampening_frac']}",
        f"      actorder: {mod['actorder']}",
        f"      batched_quantization: {mod['batched_quantization']}",
    ])
    return "\n".join(lines) + "\n"


def build_llama_quantize_tensor_type_args(
    *,
    num_layers: int,
    full_attention_interval: int = 4,
    boundary_layers: int = 2,
    sensitive_dtype: str = "q8_0",
    ssm_dtype: str = "q8_0",
    keep_shared_expert: bool = False,
) -> list[str]:
    """Build `--tensor-type` CLI flags for mixed-precision `llama-quantize` GGUF builds."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if full_attention_interval < 0:
        raise ValueError(f"full_attention_interval must be >= 0, got {full_attention_interval}")
    if boundary_layers < 0 or boundary_layers * 2 > num_layers:
        raise ValueError(f"Invalid boundary_layers={boundary_layers} for num_layers={num_layers}")

    exclude_1d_lookahead = r"(?!.*(?:(?:^|\.|_)norm|ssm_conv1d)\.weight$)"
    rules: list[str] = [
        f"^token_embd\\.weight$={sensitive_dtype}",
        f"^output\\.weight$={sensitive_dtype}",
    ]
    ssm_indices = [
        idx
        for idx in range(num_layers)
        if not (full_attention_interval > 0 and ((idx + 1) % full_attention_interval == 0))
    ]
    if ssm_indices:
        ssm_group = "|".join(str(i) for i in ssm_indices)
        rules.append(
            f"^blk\\.(?:{ssm_group})\\.ssm_(?:in|out|a|dt|ba|alpha|beta|beta_alpha)\\.weight$={ssm_dtype}"
        )
        rules.append(f"^blk\\.(?:{ssm_group})\\.attn_(?:qkv|gate)\\.weight$={ssm_dtype}")

    rules.append(f"(?:^|\\.)mtp{exclude_1d_lookahead}\\..+\\.weight$={sensitive_dtype}")
    if boundary_layers > 0:
        b_indices = sorted(set(range(boundary_layers)) | set(range(num_layers - boundary_layers, num_layers)))
        idx_group = "|".join(str(i) for i in b_indices)
        rules.append(
            f"^blk\\.(?:{idx_group}){exclude_1d_lookahead}\\..+\\.weight$={sensitive_dtype}"
        )
    if keep_shared_expert:
        rules.append(f"\\.ffn_(?:gate|up|down)_shexp\\.weight$={sensitive_dtype}")

    args: list[str] = []
    for r in rules:
        args.extend(["--tensor-type", r])
    return args


def filter_long_trajectories(
    input_jsonl: Path,
    *,
    min_tokens: int = 4096,
    max_tokens: int = 16384,
    num_samples: int = 256,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Filter calibration trajectories strictly to long multi-turn runs (`>= min_tokens`)."""
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Calibration input JSONL not found: {input_jsonl}")
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError(f"Invalid token bounds: min_tokens={min_tokens}, max_tokens={max_tokens}")
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []
    rejected_short = 0
    rejected_empty = 0
    rejected_dup = 0
    truncated_long = 0
    total_rows = 0

    with input_jsonl.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            total_rows += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {input_jsonl}:{line_no}: {exc}") from exc
            if not isinstance(rec, dict):
                rejected_empty += 1
                continue
            text = flatten_calibration_record(rec)
            if not text:
                rejected_empty += 1
                continue
            est_tokens = estimate_token_count(text)
            if est_tokens < min_tokens:
                rejected_short += 1
                continue
            was_truncated = False
            if est_tokens > max_tokens:
                max_chars = int(max_tokens * 3.8)
                text = text[:max_chars]
                est_tokens = min(max_tokens, estimate_token_count(text))
                was_truncated = True
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                rejected_dup += 1
                continue
            seen_hashes.add(digest)
            if was_truncated:
                truncated_long += 1
            kept.append({
                "text": text,
                "estimated_tokens": est_tokens,
                "sha256": digest,
            })

    # Prefer representative diversity across long lengths: sort by length descending, then stride-sample if oversized
    kept.sort(key=lambda item: (-item["estimated_tokens"], item["sha256"]))
    if len(kept) > num_samples:
        step = len(kept) / float(num_samples)
        selected = [kept[int(i * step)] for i in range(num_samples)]
    else:
        selected = kept

    token_counts = [row["estimated_tokens"] for row in selected]
    stats = {
        "total_rows": total_rows,
        "eligible_long_rows": len(kept),
        "selected_rows": len(selected),
        "target_samples": num_samples,
        "min_tokens_floor": min_tokens,
        "max_tokens_cap": max_tokens,
        "rejected_short": rejected_short,
        "rejected_empty": rejected_empty,
        "rejected_duplicate": rejected_dup,
        "truncated_long": truncated_long,
        "token_min": min(token_counts) if token_counts else 0,
        "token_median": int(statistics.median(token_counts)) if token_counts else 0,
        "token_mean": round(statistics.mean(token_counts), 1) if token_counts else 0.0,
        "token_max": max(token_counts) if token_counts else 0,
    }

    if len(selected) < num_samples and not allow_partial:
        return {
            "ok": False,
            "error": (
                f"Insufficient long-trajectory calibration rows: found {len(selected)} "
                f"eligible rows >= {min_tokens} tokens (need {num_samples}; pass --allow-partial to override)"
            ),
            "stats": stats,
            "samples": selected,
        }

    return {"ok": True, "stats": stats, "samples": selected}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build and run long-trajectory mixed-precision GPTQ/GGUF recipes for hybrid Qwen3.5/Qwen4 models."
    )
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default="qwen4-35b-a3b")
    p.add_argument("--model", default="", help="Override HF model ID or local checkpoint path")
    p.add_argument("--num-layers", type=int, default=0, help="Override decoder layer count")
    p.add_argument("--boundary-layers", type=int, default=-1, help="Boundary layers kept in BF16 at each end")
    p.add_argument("--keep-shared-expert", action="store_true", help="Force MoE shared_expert projections to BF16")
    p.add_argument("--group-size", type=int, default=128, help="Weight quantization group size (default: 128)")
    p.add_argument("--hessian-block-size", type=int, default=128, help="GPTQ Hessian column block_size (default: 128)")
    p.add_argument("--write-recipe", default="", help="Write llmcompressor GPTQ recipe.yaml to path")
    p.add_argument("--filter-calib", default="", help="Input JSONL trajectory file to filter for long calibration")
    p.add_argument("--calib-out", default="", help="Output JSONL path for filtered long calibration rows")
    p.add_argument("--min-tokens", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--emit-llama-quantize-args", action="store_true")
    p.add_argument("--execute", action="store_true", help="Run llmcompressor.oneshot on GPU host")
    p.add_argument("--output-dir", default="", help="Quantized model output directory (required with --execute)")
    p.add_argument("--dry-run", action="store_true", help="Print JSON summary without running quantization")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_seq_len < args.min_tokens:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"Invalid sequence length bounds: --max-seq-len ({args.max_seq_len}) "
                        f"must be >= --min-tokens ({args.min_tokens})"
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    preset = PRESETS[args.preset]
    model_id = args.model or preset["model_id"]
    num_layers = args.num_layers if args.num_layers > 0 else preset["num_layers"]
    boundary_layers = args.boundary_layers if args.boundary_layers >= 0 else preset["boundary_layers"]
    keep_shared = bool(args.keep_shared_expert or preset["keep_shared_expert"])
    keep_fams = list(preset["keep_linear_attn_families"])

    recipe = build_llmcompressor_recipe_dict(
        num_layers=num_layers,
        full_attention_interval=preset["full_attention_interval"],
        boundary_layers=boundary_layers,
        keep_linear_attn_families=keep_fams,
        keep_shared_expert=keep_shared,
        group_size=args.group_size,
        hessian_block_size=args.hessian_block_size,
    )
    recipe_yaml = render_recipe_yaml(recipe)
    llama_args = build_llama_quantize_tensor_type_args(
        num_layers=num_layers,
        full_attention_interval=preset["full_attention_interval"],
        boundary_layers=boundary_layers,
        sensitive_dtype=preset["gguf_sensitive_dtype"],
        ssm_dtype=preset["gguf_sensitive_dtype"],
        keep_shared_expert=keep_shared,
    )

    if args.write_recipe:
        out_path = Path(args.write_recipe)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(recipe_yaml, encoding="utf-8")

    calib_report: dict[str, Any] | None = None
    if args.filter_calib:
        calib_res = filter_long_trajectories(
            Path(args.filter_calib),
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            num_samples=args.num_samples,
            allow_partial=args.allow_partial,
        )
        calib_report = {k: v for k, v in calib_res.items() if k != "samples"}
        if not calib_res["ok"]:
            print(json.dumps({"ok": False, "calibration": calib_report}, indent=2), file=sys.stderr)
            return 2
        if args.calib_out:
            c_out = Path(args.calib_out)
            c_out.parent.mkdir(parents=True, exist_ok=True)
            with c_out.open("w", encoding="utf-8") as fh:
                for row in calib_res["samples"]:
                    fh.write(json.dumps({"text": row["text"], "estimated_tokens": row["estimated_tokens"]}) + "\n")

    if args.execute and not args.dry_run:
        if not args.output_dir:
            print("[ERROR] --output-dir is required with --execute", file=sys.stderr)
            return 1
        if not args.calib_out:
            print("[ERROR] --calib-out (pointing to filtered long-trajectory JSONL) is required with --execute", file=sys.stderr)
            return 1
        try:
            from datasets import load_dataset
            from llmcompressor import oneshot
            from llmcompressor.modifiers.quantization import GPTQModifier
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            print(f"[ERROR] --execute requires llmcompressor, datasets, and transformers on a GPU host: {exc}", file=sys.stderr)
            return 1

        mod_cfg = recipe["default_stage"]["default_modifiers"]["GPTQModifier"]
        ds = load_dataset("json", data_files=args.calib_out, split="train")
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
        modifier_kwargs: dict[str, Any] = {
            "ignore": mod_cfg["ignore"],
            "block_size": mod_cfg["block_size"],
            "dampening_frac": mod_cfg["dampening_frac"],
            "actorder": mod_cfg["actorder"],
            "bypass_divisibility_checks": mod_cfg["bypass_divisibility_checks"],
            "batched_quantization": mod_cfg["batched_quantization"],
        }
        if "config_groups" in mod_cfg:
            modifier_kwargs["config_groups"] = mod_cfg["config_groups"]
        else:
            modifier_kwargs["targets"] = mod_cfg["targets"]
            modifier_kwargs["scheme"] = mod_cfg["scheme"]
        modifier = GPTQModifier(**modifier_kwargs)
        oneshot(
            model=model,
            dataset=ds,
            recipe=modifier,
            max_seq_length=args.max_seq_len,
            num_calibration_samples=min(args.num_samples, len(ds)),
            output_dir=args.output_dir,
        )
        tokenizer.save_pretrained(args.output_dir)

    summary = {
        "ok": True,
        "preset": args.preset,
        "model": model_id,
        "num_layers": num_layers,
        "boundary_layers_bf16": boundary_layers,
        "keep_shared_expert_bf16": keep_shared,
        "ignore_pattern_count": len(recipe["default_stage"]["default_modifiers"]["GPTQModifier"]["ignore"]),
        "written_recipe": args.write_recipe or None,
        "calibration": calib_report,
        **({"llama_quantize_args": llama_args} if (args.emit_llama_quantize_args or args.dry_run) else {}),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
