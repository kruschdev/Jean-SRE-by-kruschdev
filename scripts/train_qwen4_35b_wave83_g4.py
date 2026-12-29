#!/usr/bin/env python3
"""
Colab G4 Blackwell (96 GB RTX PRO 6000) Native BF16 Wave-8.3 Warm-Start Trainer
for `Qwen/Qwen4-35B-A3B` (`jean-qwen4-35b-arete-wave83`).

Warm-starts from Wave-8.2 (`models/jean-qwen4-35b-arete-wave82/peft`, 380 LoRA tensors)
and trains on the unified Wave-8.3 SFT + Ref-Anchored DPO mix:
  - Riemann-8K verified Lean 4 (`pascal-formal-kernel`) + JS/TS (`lib/`) exercises
  - Argon remediation SFT corpus
  - Arete values SFT/DPO (preserves Wave-8.2 alignment)
  - Agentic tool-calling SFT/DPO
  - Lego & referee calibration SFT/DPO
  - Local PR review SFT/DPO

Usage (dry-run locally at $0.00 / 0 CUs):
  python3 scripts/train_qwen4_35b_wave83_g4.py --dry-run
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_190_TARGET_REGEX = (
    r"^model\.(?:language_model\.)?layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.out_proj"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)
EXPECTED_LORA_TENSORS = 380


def load_jsonl(file_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def inspect_safetensors_keys(st_path: Path) -> list[str]:
    if not st_path.exists():
        raise FileNotFoundError(f"Adapter safetensors not found: {st_path}")
    with st_path.open("rb") as fh:
        hdr_len_bytes = fh.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {st_path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return sorted(k for k in hdr.keys() if k != "__metadata__")


def _render_tool_call(tc: Any) -> str:
    if isinstance(tc, str):
        payload = tc
    elif isinstance(tc, dict):
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        else:
            payload = json.dumps(tc, ensure_ascii=False)
    else:
        payload = json.dumps(tc, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def render_assistant_body(msg: dict[str, Any]) -> str:
    parts: list[str] = []
    thinking = msg.get("thinking")
    if isinstance(thinking, str) and thinking.strip():
        parts.append(f"<think>\n{thinking.strip()}\n</think>")
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content.strip())
    elif isinstance(content, list):
        text_chunks = [
            c.get("text", "") if isinstance(c, dict) else str(c)
            for c in content
        ]
        joined = "\n".join(x for x in text_chunks if x).strip()
        if joined:
            parts.append(joined)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and len(tool_calls) > 0:
        for tc in tool_calls:
            parts.append(_render_tool_call(tc))
    return "\n".join(parts).strip()


def render_qwen4_messages(messages: list[dict[str, Any]], add_generation_prompt: bool = False) -> str:
    """Deterministic Qwen4 ChatML renderer (does not depend on tokenizer.chat_template)."""
    chunks: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip()
        if role == "tool":
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            chunks.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        elif role == "assistant":
            body = render_assistant_body(msg)
            if body:
                chunks.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    c.get("text", "") if isinstance(c, dict) else str(c)
                    for c in content
                )
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def _extract_dpo_response(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("<|im_start|>assistant\n"):
            text = text[len("<|im_start|>assistant\n") :]
        if text.endswith("<|im_end|>"):
            text = text[: -len("<|im_end|>")]
        return text.strip()
    if isinstance(value, list):
        assistant_msgs = [m for m in value if isinstance(m, dict) and m.get("role") == "assistant"]
        if assistant_msgs:
            return "\n".join(
                body for body in (render_assistant_body(m) for m in assistant_msgs) if body
            ).strip()
        # Fallback: render all non-empty messages
        parts = []
        for m in value:
            if isinstance(m, dict):
                parts.append(render_assistant_body(m))
        return "\n".join(p for p in parts if p).strip()
    if isinstance(value, dict):
        return render_assistant_body(value)
    return ""


def _extract_dpo_prompt(value: Any, system_fallback: str | None = None) -> str:
    if isinstance(value, list):
        return render_qwen4_messages(value, add_generation_prompt=True)
    if isinstance(value, str):
        text = value.strip()
        if "<|im_start|>" in text:
            return text if text.endswith("<|im_start|>assistant\n") else text + "\n<|im_start|>assistant\n"
        msgs: list[dict[str, Any]] = []
        if system_fallback:
            msgs.append({"role": "system", "content": system_fallback})
        msgs.append({"role": "user", "content": text})
        return render_qwen4_messages(msgs, add_generation_prompt=True)
    return ""


def _char_quantiles(lengths: list[int]) -> dict[str, int]:
    if not lengths:
        return {"min": 0, "p50": 0, "p90": 0, "max": 0}
    s = sorted(lengths)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[n // 2],
        "p90": s[min(n - 1, int(n * 0.9))],
        "max": s[-1],
    }


def _stratified_sample_jsts(rows: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    if k <= 0 or not rows:
        return []
    if len(rows) <= k:
        out = list(rows)
        rng.shuffle(out)
        return out
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ex_type = str(r.get("exercise_type") or "other")
        buckets[ex_type].append(r)
    for key in sorted(buckets.keys()):
        rng.shuffle(buckets[key])

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    # Round-robin across exercise_type buckets so whole/plan/resume/repair stay balanced
    while len(selected) < k:
        progressed = False
        for key in keys:
            if buckets[key] and len(selected) < k:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            break
    return selected


def build_sft_dataset(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(args.seed)
    max_chars = int(args.max_sft_chars)
    sources_spec = [
        ("argon", Path(args.argon_sft), int(args.max_argon_samples)),
        ("arete", Path(args.arete_sft), None),
        ("agentic", Path(args.agentic_sft), None),
        ("calibration", Path(args.calibration_sft), None),
        ("pr_review", Path(args.pr_sft), None),
    ]

    combined: list[dict[str, Any]] = []
    per_source: dict[str, dict[str, int]] = {}

    for label, path, cap in sources_spec:
        raw_rows = load_jsonl(path)
        fit_rows: list[dict[str, Any]] = []
        dropped_len = 0
        dropped_invalid = 0
        for r in raw_rows:
            msgs = r.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                dropped_invalid += 1
                continue
            has_assistant = any(
                isinstance(m, dict) and m.get("role") == "assistant" and render_assistant_body(m)
                for m in msgs
            )
            if not has_assistant:
                dropped_invalid += 1
                continue
            text = render_qwen4_messages(msgs, add_generation_prompt=False)
            if len(text) > max_chars:
                dropped_len += 1
                continue
            fit_rows.append({"source": label, "text": text, "domain": str(r.get("category") or r.get("phase") or label)})
        kept_rows = list(fit_rows)
        if cap is not None and cap >= 0 and len(kept_rows) > cap:
            rng.shuffle(kept_rows)
            kept_rows = kept_rows[:cap]
        combined.extend(kept_rows)
        entry: dict[str, int] = {
            "raw": len(raw_rows),
            "kept": len(kept_rows),
            "dropped_len": dropped_len,
            "dropped_invalid": dropped_invalid,
        }
        if cap is not None:
            entry["fit"] = len(fit_rows)
        per_source[label] = entry

    # Riemann-8K verified exercises: keep ALL Lean rows fitting max_sft_chars, stratified sample JS/TS
    ver_path = Path(args.verified_exercises)
    ver_raw = load_jsonl(ver_path)
    lean_fit: list[dict[str, Any]] = []
    jsts_fit: list[dict[str, Any]] = []
    ver_dropped_len = 0
    ver_dropped_invalid = 0

    for r in ver_raw:
        msgs = r.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            ver_dropped_invalid += 1
            continue
        has_assistant = any(
            isinstance(m, dict) and m.get("role") == "assistant" and render_assistant_body(m)
            for m in msgs
        )
        if not has_assistant:
            ver_dropped_invalid += 1
            continue
        text = render_qwen4_messages(msgs, add_generation_prompt=False)
        if len(text) > max_chars:
            ver_dropped_len += 1
            continue
        item = {
            "source": "verified_exercises",
            "text": text,
            "domain": str(r.get("domain") or "unknown"),
            "exercise_type": str(r.get("exercise_type") or "other"),
        }
        if item["domain"] == "lean":
            lean_fit.append(item)
        else:
            jsts_fit.append(item)

    max_ver = int(args.max_verified_samples)
    jsts_budget = max(0, max_ver - len(lean_fit))
    jsts_selected = _stratified_sample_jsts(jsts_fit, jsts_budget, rng)
    ver_selected = lean_fit + jsts_selected
    combined.extend(ver_selected)

    per_source["verified_exercises"] = {
        "raw": len(ver_raw),
        "lean_kept": len(lean_fit),
        "jsts_fit": len(jsts_fit),
        "jsts_kept": len(jsts_selected),
        "kept": len(ver_selected),
        "dropped_len": ver_dropped_len,
        "dropped_invalid": ver_dropped_invalid,
        "jsts_exercise_types": dict(sorted(Counter(x["exercise_type"] for x in jsts_selected).items())),
    }

    rng.shuffle(combined)
    lengths = [len(x["text"]) for x in combined]
    stats = {
        "sft_rows": len(combined),
        "max_sft_chars": max_chars,
        "sft_char_quantiles": _char_quantiles(lengths),
        "sft_sources": per_source,
    }
    return combined, stats


def build_dpo_dataset(args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rng = random.Random(args.seed + 100)
    max_chars = int(args.max_dpo_chars)
    sources_spec = [
        ("arete", Path(args.arete_dpo), None),
        ("agentic", Path(args.agentic_dpo), None),
        ("calibration", Path(args.calibration_dpo), None),
        ("pr_review", Path(args.pr_dpo), int(args.max_pr_dpo)),
    ]

    combined: list[dict[str, str]] = []
    per_source: dict[str, dict[str, int]] = {}

    for label, path, cap in sources_spec:
        raw_rows = load_jsonl(path)
        fit_rows: list[dict[str, str]] = []
        dropped_len = 0
        dropped_invalid = 0
        for r in raw_rows:
            prompt_str = _extract_dpo_prompt(r.get("prompt"), r.get("system"))
            chosen_str = _extract_dpo_response(r.get("chosen"))
            rejected_str = _extract_dpo_response(r.get("rejected"))
            if not (prompt_str.strip() and chosen_str.strip() and rejected_str.strip()):
                dropped_invalid += 1
                continue
            if chosen_str.strip() == rejected_str.strip():
                dropped_invalid += 1
                continue
            total_len = len(prompt_str) + max(len(chosen_str), len(rejected_str))
            if total_len > max_chars:
                dropped_len += 1
                continue
            fit_rows.append(
                {
                    "source": label,
                    "prompt_str": prompt_str,
                    "chosen": chosen_str,
                    "rejected": rejected_str,
                }
            )
        kept_rows = list(fit_rows)
        if cap is not None and len(kept_rows) > cap:
            rng.shuffle(kept_rows)
            kept_rows = kept_rows[:cap]
        combined.extend(kept_rows)
        per_source[label] = {
            "raw": len(raw_rows),
            "fit": len(fit_rows),
            "kept": len(kept_rows),
            "dropped_len": dropped_len,
            "dropped_invalid": dropped_invalid,
        }

    rng.shuffle(combined)
    lengths = [len(x["prompt_str"]) + max(len(x["chosen"]), len(x["rejected"])) for x in combined]
    stats = {
        "dpo_pairs": len(combined),
        "max_dpo_chars": max_chars,
        "dpo_char_quantiles": _char_quantiles(lengths),
        "dpo_sources": per_source,
    }
    return combined, stats


def build_qwen4_engram_cpu_device_map(
    cfg: Any, num_layers: int, offload_expert_layers: int = 0
) -> tuple[dict[str, Any], str]:
    """Dynamically detect `model.language_model.layers` vs `model.layers`, pin layer-1 `ple` to CPU,
    and optionally offload frozen routed MoE experts on the last `offload_expert_layers` layers to CPU."""
    prefix = "model.language_model"
    found_via_meta = False
    offload_start = num_layers - offload_expert_layers if offload_expert_layers > 0 else num_layers

    def _populate_layers(dmap: dict[str, Any], layers_seq: Any, layer_prefix: str) -> list[int]:
        offloaded: list[int] = []
        for i in range(num_layers):
            layer_i = layers_seq[i]
            l_children = [name for name, _ in layer_i.named_children()]
            if i == 1 and "ple" in l_children:
                for cname in l_children:
                    dmap[f"{layer_prefix}.layers.1.{cname}"] = "cpu" if cname == "ple" else 0
            elif i >= offload_start and i != 1 and hasattr(layer_i, "mlp"):
                mlp_children = [name for name, _ in layer_i.mlp.named_children()]
                expert_children = [
                    name for name in mlp_children if "expert" in name.lower() and "shared" not in name.lower()
                ]
                if expert_children:
                    for cname in l_children:
                        if cname == "mlp":
                            for mname in mlp_children:
                                dmap[f"{layer_prefix}.layers.{i}.mlp.{mname}"] = (
                                    "cpu" if mname in expert_children else 0
                                )
                        else:
                            dmap[f"{layer_prefix}.layers.{i}.{cname}"] = 0
                    offloaded.append(i)
                else:
                    dmap[f"{layer_prefix}.layers.{i}"] = 0
            else:
                dmap[f"{layer_prefix}.layers.{i}"] = 0
        return offloaded

    try:
        from accelerate import init_empty_weights
        from transformers import AutoModelForCausalLM

        with init_empty_weights():
            meta_model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        inner = getattr(meta_model, "model", meta_model)
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            prefix = "model.language_model"
            top_children = [name for name, _ in inner.named_children() if name != "language_model"]
            lm_children = [
                name for name, _ in inner.language_model.named_children() if name != "layers"
            ]
            dmap: dict[str, Any] = {"lm_head": 0}
            for cname in top_children:
                dmap[f"model.{cname}"] = 0
            for cname in lm_children:
                dmap[f"{prefix}.{cname}"] = 0
            offloaded = _populate_layers(dmap, inner.language_model.layers, prefix)
            del meta_model
            found_via_meta = True
            if offload_expert_layers > 0:
                if not offloaded:
                    raise RuntimeError(
                        f"--offload-expert-layers={offload_expert_layers} requested, "
                        f"but 0 routed expert submodules were found in {prefix}.layers"
                    )
                print(
                    f"[wave83] Offloading frozen routed experts to CPU on {len(offloaded)} layers: {offloaded}",
                    flush=True,
                )
            return dmap, prefix
        if hasattr(inner, "layers"):
            prefix = "model"
            top_children = [name for name, _ in inner.named_children() if name != "layers"]
            dmap = {"lm_head": 0}
            for cname in top_children:
                dmap[f"model.{cname}"] = 0
            offloaded = _populate_layers(dmap, inner.layers, prefix)
            del meta_model
            found_via_meta = True
            if offload_expert_layers > 0:
                if not offloaded:
                    raise RuntimeError(
                        f"--offload-expert-layers={offload_expert_layers} requested, "
                        f"but 0 routed expert submodules were found in {prefix}.layers"
                    )
                print(
                    f"[wave83] Offloading frozen routed experts to CPU on {len(offloaded)} layers: {offloaded}",
                    flush=True,
                )
            return dmap, prefix
    except RuntimeError:
        raise
    except Exception as exc:
        print(f"[warn] Meta-model layout probe fell back ({exc}); using config heuristic.", flush=True)

    if offload_expert_layers > 0:
        raise RuntimeError(
            f"--offload-expert-layers={offload_expert_layers} requires meta-model layout probe to inspect mlp experts."
        )

    if not found_via_meta:
        has_vision = hasattr(cfg, "vision_config") or "VL" in str(getattr(cfg, "architectures", []))
        prefix = "model.language_model" if has_vision else "model"
    dmap = {
        f"{prefix}.embed_tokens": 0,
        f"{prefix}.norm": 0,
        f"{prefix}.rotary_emb": 0,
        f"{prefix}.hyper_connection_mixer": 0,
        "lm_head": 0,
    }
    if prefix == "model.language_model":
        dmap["model.visual"] = 0
    for i in range(num_layers):
        if i == 1:
            dmap[f"{prefix}.layers.1.ple"] = "cpu"
            for sub in (
                "input_layernorm",
                "post_attention_layernorm",
                "linear_attn",
                "self_attn",
                "mlp",
                "attn_hyper_connection",
                "mlp_hyper_connection",
            ):
                dmap[f"{prefix}.layers.1.{sub}"] = 0
        else:
            dmap[f"{prefix}.layers.{i}"] = 0
    return dmap, prefix


def _resolve_layers_module(model: Any) -> tuple[Any, str]:
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
        return inner.language_model.layers, "model.language_model"
    if hasattr(inner, "layers"):
        return inner.layers, "model"
    raise RuntimeError("Could not locate transformer layers on loaded Qwen4-35B-A3B model.")


def _remap_lora_state_dict(
    loaded_sd: dict[str, Any], expected_keys: set[str]
) -> dict[str, Any]:
    prefix_lm = "base_model.model.model.language_model.layers."
    prefix_plain = "base_model.model.model.layers."

    expect_lm = any(k.startswith(prefix_lm) for k in expected_keys)
    expect_plain = any(k.startswith(prefix_plain) for k in expected_keys)
    if expect_lm == expect_plain:
        raise RuntimeError(f"Ambiguous PEFT target prefix in expected keys (sample={sorted(expected_keys)[:3]})")

    target_prefix = prefix_lm if expect_lm else prefix_plain
    remapped: dict[str, Any] = {}
    for k, v in loaded_sd.items():
        if k.startswith(prefix_lm):
            new_k = target_prefix + k[len(prefix_lm) :]
        elif k.startswith(prefix_plain):
            new_k = target_prefix + k[len(prefix_plain) :]
        else:
            new_k = k
        remapped[new_k] = v

    missing = sorted(expected_keys - set(remapped.keys()))
    extra = sorted(set(remapped.keys()) - expected_keys)
    if len(remapped) != EXPECTED_LORA_TENSORS or missing or extra:
        raise RuntimeError(
            f"Init adapter mismatch: got {len(remapped)} tensors (expected {EXPECTED_LORA_TENSORS}), "
            f"missing={len(missing)} (sample={missing[:3]}), extra={len(extra)} (sample={extra[:3]})"
        )
    return remapped


def run_training(args: argparse.Namespace) -> None:
    init_adapter_dir = Path(args.init_adapter)
    init_st_path = init_adapter_dir / "adapter_model.safetensors"
    init_keys = inspect_safetensors_keys(init_st_path)
    if len(init_keys) != EXPECTED_LORA_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_LORA_TENSORS} LoRA tensors in {init_st_path}, found {len(init_keys)}"
        )

    sft_rows, sft_stats = build_sft_dataset(args)
    dpo_rows, dpo_stats = build_dpo_dataset(args)

    summary: dict[str, Any] = {
        "wave": "8.3-riemann8k-arete",
        "base_model": BASE_MODEL_ID,
        "init_adapter": str(init_adapter_dir),
        "init_adapter_tensors": len(init_keys),
        "target_regex": QWEN4_190_TARGET_REGEX,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "max_seq_len": args.max_seq_len,
        "offload_expert_layers": args.offload_expert_layers,
        "sft_epochs": args.sft_epochs,
        "dpo_epochs": args.dpo_epochs,
        **sft_stats,
        **dpo_stats,
    }

    if args.dry_run:
        summary["mode"] = "dry_run"
        summary["out_dir"] = str(args.out)
        print(json.dumps(summary, indent=2))
        return

    import torch
    import torch.nn.functional as F
    from accelerate.hooks import remove_hook_from_module
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live BF16 Qwen4-35B-A3B training (use --dry-run locally).")

    started = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_dir = out_dir / "stage1-sft"
    peft_dir = out_dir / "peft"

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    num_layers = int(getattr(getattr(cfg, "text_config", cfg), "num_hidden_layers", 40))
    dmap, detected_prefix = build_qwen4_engram_cpu_device_map(
        cfg, num_layers, offload_expert_layers=int(args.offload_expert_layers)
    )
    print(f"[wave83] Detected Qwen4 layout prefix={detected_prefix} num_layers={num_layers}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.bfloat16,
        device_map=dmap,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )

    base_layers, live_prefix = _resolve_layers_module(model)
    print(f"[wave83] Live model layer prefix={live_prefix} count={len(base_layers)}", flush=True)
    if len(base_layers) > 1 and hasattr(base_layers[1], "ple"):
        ple = base_layers[1].ple
        if hasattr(ple, "ple_embedding") and hasattr(ple.ple_embedding, "ngram_embedding"):
            ngram_emb = ple.ple_embedding.ngram_embedding
            if hasattr(ngram_emb, "_hf_hook") and hasattr(ngram_emb._hf_hook, "weights_map"):
                w = ngram_emb._hf_hook.weights_map["weight"]
                remove_hook_from_module(ngram_emb, recurse=True)
                ngram_emb.weight = torch.nn.Parameter(w.to("cpu"), requires_grad=False)
            else:
                remove_hook_from_module(ngram_emb, recurse=True)
                ngram_emb.to("cpu")
                ngram_emb.weight.requires_grad_(False)
        for sub_name in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"):
            if hasattr(ple, sub_name):
                sub = getattr(ple, sub_name)
                remove_hook_from_module(sub, recurse=True)
                sub.to("cuda:0")
        remove_hook_from_module(ple, recurse=False)
        if hasattr(ple, "ple_embedding"):
            remove_hook_from_module(ple.ple_embedding, recurse=False)
            for buf_name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                if hasattr(ple.ple_embedding, buf_name):
                    b = getattr(ple.ple_embedding, buf_name)
                    if isinstance(b, torch.Tensor):
                        setattr(ple.ple_embedding, buf_name, b.to("cuda:0"))
        print("[wave83] Pinned layer-1 Engram ngram_embedding to CPU; kept PLE projections on cuda:0.", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=QWEN4_190_TARGET_REGEX,
    )
    model = get_peft_model(model, lora_cfg)
    expected_peft_sd = get_peft_model_state_dict(model)
    expected_keys = set(expected_peft_sd.keys())
    if len(expected_keys) != EXPECTED_LORA_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_LORA_TENSORS} target LoRA tensors on live model, got {len(expected_keys)}"
        )

    print(f"[wave83] Warm-starting from Wave-8.2 adapter: {init_st_path}", flush=True)
    loaded_sd = load_file(str(init_st_path))
    remapped_sd = _remap_lora_state_dict(loaded_sd, expected_keys)
    # Match device/dtype on set_peft_model_state_dict
    set_peft_model_state_dict(model, remapped_sd)
    print(f"[wave83] Warm-start verified: {len(remapped_sd)}/{EXPECTED_LORA_TENSORS} LoRA tensors loaded.", flush=True)
    model.print_trainable_parameters()

    # Stage 1: Unified SFT (Riemann-8K + Argon + Arete + Agentic + Calibration + PR)
    sft_start = time.time()
    sft_ds = Dataset.from_list([{"text": r["text"]} for r in sft_rows])
    sft_trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
        args=SFTConfig(
            output_dir=str(sft_dir),
            dataset_text_field="text",
            num_train_epochs=args.sft_epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=args.sft_lr,
            bf16=True,
            logging_steps=10,
            save_strategy="no",
            packing=False,
            max_length=args.max_seq_len,
            lr_scheduler_type="cosine",
            warmup_steps=10,
            report_to="none",
        ),
    )
    print(f"[wave83] Stage 1 SFT starting ({len(sft_rows)} rows, {args.sft_epochs} epoch(s), lr={args.sft_lr})...", flush=True)
    sft_res = sft_trainer.train()
    sft_log_losses = [e["loss"] for e in sft_trainer.state.log_history if "loss" in e]
    sft_metrics: dict[str, Any] = {
        **dict(sft_res.metrics),
        "first_loss": round(float(sft_log_losses[0]), 4) if sft_log_losses else None,
        "last_loss": round(float(sft_log_losses[-1]), 4) if sft_log_losses else None,
        "elapsed_s": round(time.time() - sft_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
    }

    sft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_dir))
    del sft_trainer, sft_res, sft_ds
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: Native PyTorch Ref-Anchored DPO (pi_ref = pi_SFT, zero deepcopy RAM blowup)
    dpo_metrics: dict[str, Any] = {}
    if len(dpo_rows) > 0 and args.dpo_epochs > 0:
        eos = tokenizer.eos_token or "<|im_end|>"

        def encode_pair(prompt_text: str, resp_text: str) -> tuple[torch.Tensor, int]:
            p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(resp_text + eos, add_special_tokens=False)["input_ids"]
            max_p = max(256, args.max_seq_len - len(r_ids))
            if len(p_ids) > max_p:
                p_ids = p_ids[-max_p:]
            full_ids = (p_ids + r_ids)[: args.max_seq_len]
            return torch.tensor([full_ids], dtype=torch.long, device="cuda:0"), len(p_ids)

        def seq_logprob(input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
            out = model(input_ids=input_ids, use_cache=False)
            start = max(0, min(prompt_len - 1, input_ids.shape[1] - 2))
            comp_logits = out.logits[:, start:-1, :].float()
            comp_targets = input_ids[:, start + 1 :]
            log_probs = F.log_softmax(comp_logits, dim=-1)
            tok_lp = log_probs.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)
            return tok_lp.sum()

        encoded_pairs = []
        for p in dpo_rows:
            c_ids, c_plen = encode_pair(p["prompt_str"], p["chosen"])
            r_ids, r_plen = encode_pair(p["prompt_str"], p["rejected"])
            encoded_pairs.append((c_ids, c_plen, r_ids, r_plen))

        print(f"[wave83] Stage 2 DPO: precomputing pi_SFT ref logprobs for {len(encoded_pairs)} pairs...", flush=True)
        model.eval()
        ref_logps: list[tuple[float, float]] = []
        with torch.no_grad():
            for c_ids, c_plen, r_ids, r_plen in encoded_pairs:
                rc = float(seq_logprob(c_ids, c_plen).item())
                rr = float(seq_logprob(r_ids, r_plen).item())
                ref_logps.append((rc, rr))

        print(
            f"[wave83] Stage 2 DPO: training {args.dpo_epochs} epochs (beta={args.dpo_beta}, lr={args.dpo_lr})...",
            flush=True,
        )
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.dpo_lr, weight_decay=0.01)
        grad_accum = 4
        dpo_start = time.time()
        epoch_stats: list[dict[str, Any]] = []
        all_losses: list[float] = []
        all_margins: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        step = 0
        n_pairs = len(encoded_pairs)
        for epoch in range(args.dpo_epochs):
            for idx, ((c_ids, c_plen, r_ids, r_plen), (ref_c, ref_r)) in enumerate(zip(encoded_pairs, ref_logps)):
                pi_c = seq_logprob(c_ids, c_plen)
                pi_r = seq_logprob(r_ids, r_plen)
                margin = (pi_c - ref_c) - (pi_r - ref_r)
                loss = -F.logsigmoid(args.dpo_beta * margin) / grad_accum
                loss.backward()
                all_losses.append(float(loss.item() * grad_accum))
                all_margins.append(float(margin.item()))
                step += 1
                if step % grad_accum == 0 or (epoch == args.dpo_epochs - 1 and idx == n_pairs - 1):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            ep_losses = all_losses[-n_pairs:]
            ep_margins = all_margins[-n_pairs:]
            avg_l = sum(ep_losses) / n_pairs
            avg_m = sum(ep_margins) / n_pairs
            acc = sum(1 for m in ep_margins if m > 0) / n_pairs
            epoch_stats.append(
                {
                    "epoch": epoch + 1,
                    "loss": round(avg_l, 4),
                    "reward_margin": round(avg_m, 4),
                    "pref_acc": round(acc, 4),
                }
            )
            print(
                f"  DPO epoch {epoch + 1}/{args.dpo_epochs} | loss={avg_l:.4f} | reward_margin={avg_m:.3f} | pref_acc={acc:.1%}",
                flush=True,
            )

        dpo_metrics = {
            "dpo_runtime_s": round(time.time() - dpo_start, 2),
            "first_epoch_loss": epoch_stats[0]["loss"],
            "dpo_final_loss": epoch_stats[-1]["loss"],
            "dpo_final_margin": epoch_stats[-1]["reward_margin"],
            "dpo_final_pref_acc": epoch_stats[-1]["pref_acc"],
            "dpo_epochs": args.dpo_epochs,
            "epochs": epoch_stats,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        }

    peft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))

    metrics = {
        **summary,
        "sft_metrics": sft_metrics,
        "dpo_metrics": dpo_metrics,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "total_elapsed_s": round(time.time() - started, 1),
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen4-35B-A3B Wave-8.3 LoRA (Warm-start BF16 SFT + DPO).")
    parser.add_argument("--init-adapter", default="models/jean-qwen4-35b-arete-wave82/peft")
    parser.add_argument("--verified-exercises", default="data/distillation/verified_exercises_train_local.jsonl")
    parser.add_argument("--argon-sft", default="data/argon_remediation_sft_corpus.jsonl")
    parser.add_argument("--arete-sft", default="data/distillation/arete_values_sft.jsonl")
    parser.add_argument("--agentic-sft", default="data/distillation/agentic_tool_calling_sft.jsonl")
    parser.add_argument("--calibration-sft", default="data/distillation/lego_and_referee_calibration_sft.jsonl")
    parser.add_argument("--pr-sft", default="data/distillation/pr_review_sft_local.jsonl")
    parser.add_argument("--arete-dpo", default="data/distillation/arete_values_dpo.jsonl")
    parser.add_argument("--agentic-dpo", default="data/distillation/agentic_tool_calling_dpo.jsonl")
    parser.add_argument("--calibration-dpo", default="data/distillation/referee_calibration_dpo.jsonl")
    parser.add_argument("--pr-dpo", default="data/distillation/pr_review_dpo_local.jsonl")
    parser.add_argument("--out", default="models/jean-qwen4-35b-arete-wave83")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--sft-epochs", type=int, default=1)
    parser.add_argument("--dpo-epochs", type=int, default=2)
    parser.add_argument("--sft-lr", type=float, default=2e-5)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--offload-expert-layers", type=int, default=0)
    parser.add_argument("--max-sft-chars", type=int, default=28000)
    parser.add_argument("--max-dpo-chars", type=int, default=28000)
    parser.add_argument("--max-argon-samples", type=int, default=120)
    parser.add_argument("--max-verified-samples", type=int, default=600)
    parser.add_argument("--max-pr-dpo", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate datasets & init adapter at $0 without GPU")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
