#!/usr/bin/env python3
"""
In-place QLoRA -> GGUF Attention Weight Fusion Tool (fuse_lora_into_gguf.py)

Fuses a GGUF v3 LoRA adapter (adapter.gguf) directly into the quantized attention
tensors (Q4_K type 12 / Q6_K type 14) of a GGUF v3 base model using Ollama's
native libggml-base.so reference dequantize/quantize routines and OpenMP multi-threading.

Why this exists:
- Ollama >= 0.40 deprecated the Modelfile `ADAPTER` directive ("Error: LoRA adapters are no longer supported").
- Fusing the rank-16 delta (W_merged = W_base + (alpha / r) * B @ A) directly into the
  192 attention matrices leaves 97.2% of the 30B MoE GGUF file (all 128 routed experts,
  embeddings, norms, metadata, and tokenizer) untouched, preserves the exact VRAM
  footprint (100% GPU across Dual RTX 2080 Ti NVLink), and eliminates runtime LoRA GEMV overhead.
"""

import argparse
from array import array
import ctypes
import glob
import json
import math
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

GGUF_DEFAULT_ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39

QK_K = 256
BLOCK_Q4_0_BYTES = 18    # 32 elements -> 18 bytes
BLOCK_Q4_1_BYTES = 20    # 32 elements -> 20 bytes
BLOCK_Q5_0_BYTES = 22    # 32 elements -> 22 bytes
BLOCK_Q8_0_BYTES = 34    # 32 elements -> 34 bytes
BLOCK_Q4_K_BYTES = 144   # 256 elements -> 144 bytes
BLOCK_Q5_K_BYTES = 176   # 256 elements -> 176 bytes
BLOCK_Q6_K_BYTES = 210   # 256 elements -> 210 bytes
BLOCK_MXFP4_BYTES = 17   # 32 elements -> 17 bytes

C_KERNEL_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

extern void ggml_fp16_to_fp32_row(const void * x, float * y, int64_t n);
extern void ggml_fp32_to_fp16_row(const float * x, void * y, int64_t n);
extern void ggml_bf16_to_fp32_row(const void * x, float * y, int64_t n);
extern void ggml_fp32_to_bf16_row(const float * x, void * y, int64_t n);
extern void dequantize_row_q4_0(const void * vx, float * y, int64_t k);
extern void quantize_row_q4_0_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_q4_1(const void * vx, float * y, int64_t k);
extern void quantize_row_q4_1_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_q5_0(const void * vx, float * y, int64_t k);
extern void quantize_row_q5_0_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_q8_0(const void * vx, float * y, int64_t k);
extern void quantize_row_q8_0_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_q4_K(const void * vx, float * y, int64_t k);
extern void quantize_row_q4_K_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_q5_K(const void * vx, float * y, int64_t k);
extern void quantize_row_q5_K_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_q6_K(const void * vx, float * y, int64_t k);
extern void quantize_row_q6_K_ref(const float * x, void * vy, int64_t k);
extern void dequantize_row_mxfp4(const void * vx, float * y, int64_t k);
extern void quantize_row_mxfp4_ref(const float * x, void * vy, int64_t k);

static inline int64_t get_row_bytes(int ttype, int64_t ne0) {
    switch (ttype) {
        case 0:  return ne0 * 4;
        case 1:  return ne0 * 2;
        case 2:  return (ne0 / 32) * 18;
        case 3:  return (ne0 / 32) * 20;
        case 6:  return (ne0 / 32) * 22;
        case 8:  return (ne0 / 32) * 34;
        case 12: return (ne0 / 256) * 144;
        case 13: return (ne0 / 256) * 176;
        case 14: return (ne0 / 256) * 210;
        case 30: return ne0 * 2;
        case 39: return (ne0 / 32) * 17;
        default: return 0;
    }
}

static void dequantize_row_dispatch(int ttype, const uint8_t * qrow, float * dst, int64_t ne0) {
    if (ttype == 0) {
        memcpy(dst, qrow, sizeof(float) * (size_t)ne0);
    } else if (ttype == 1) {
        ggml_fp16_to_fp32_row(qrow, dst, ne0);
    } else if (ttype == 2) {
        dequantize_row_q4_0(qrow, dst, ne0);
    } else if (ttype == 3) {
        dequantize_row_q4_1(qrow, dst, ne0);
    } else if (ttype == 6) {
        dequantize_row_q5_0(qrow, dst, ne0);
    } else if (ttype == 8) {
        dequantize_row_q8_0(qrow, dst, ne0);
    } else if (ttype == 12) {
        dequantize_row_q4_K(qrow, dst, ne0);
    } else if (ttype == 13) {
        dequantize_row_q5_K(qrow, dst, ne0);
    } else if (ttype == 14) {
        dequantize_row_q6_K(qrow, dst, ne0);
    } else if (ttype == 30) {
        ggml_bf16_to_fp32_row(qrow, dst, ne0);
    } else if (ttype == 39) {
        dequantize_row_mxfp4(qrow, dst, ne0);
    }
}

static void quantize_row_dispatch(int ttype, const float * src, uint8_t * qrow, int64_t ne0) {
    if (ttype == 0) {
        memcpy(qrow, src, sizeof(float) * (size_t)ne0);
    } else if (ttype == 1) {
        ggml_fp32_to_fp16_row(src, qrow, ne0);
    } else if (ttype == 2) {
        quantize_row_q4_0_ref(src, qrow, ne0);
    } else if (ttype == 3) {
        quantize_row_q4_1_ref(src, qrow, ne0);
    } else if (ttype == 6) {
        quantize_row_q5_0_ref(src, qrow, ne0);
    } else if (ttype == 8) {
        quantize_row_q8_0_ref(src, qrow, ne0);
    } else if (ttype == 12) {
        quantize_row_q4_K_ref(src, qrow, ne0);
    } else if (ttype == 13) {
        quantize_row_q5_K_ref(src, qrow, ne0);
    } else if (ttype == 14) {
        quantize_row_q6_K_ref(src, qrow, ne0);
    } else if (ttype == 30) {
        ggml_fp32_to_bf16_row(src, qrow, ne0);
    } else if (ttype == 39) {
        quantize_row_mxfp4_ref(src, qrow, ne0);
    }
}

static int fuse_lora_tensor_impl(
    uint8_t * qdata,
    int ttype,
    int64_t ne0,
    int64_t ne1,
    int64_t r,
    float scale,
    const float * lora_a,
    const float * lora_b,
    double * out_metrics
) {
    const int64_t row_bytes = get_row_bytes(ttype, ne0);
    if (row_bytes <= 0 || ne0 <= 0 || ne1 <= 0 || r <= 0) {
        if (out_metrics) {
            out_metrics[0] = NAN;
            out_metrics[1] = NAN;
            out_metrics[2] = NAN;
            out_metrics[3] = NAN;
            out_metrics[4] = NAN;
            out_metrics[5] = NAN;
        }
        return -1;
    }

    const int want_metrics = (out_metrics != NULL);
    double dot = 0.0;
    double delta_sq = 0.0;
    double eff_sq = 0.0;
    double err_sq = 0.0;
    double zeroed_cnt = 0.0;
    double nonzero_cnt = 0.0;
    int alloc_failed = 0;

    #pragma omp parallel reduction(+:dot, delta_sq, eff_sq, err_sq, zeroed_cnt, nonzero_cnt) reduction(|:alloc_failed)
    {
        float * row_before = (float *)malloc(sizeof(float) * (size_t)ne0);
        double * row_delta = (double *)malloc(sizeof(double) * (size_t)ne0);
        float * row_f32 = (float *)malloc(sizeof(float) * (size_t)ne0);
        float * row_after = want_metrics ? (float *)malloc(sizeof(float) * (size_t)ne0) : NULL;
        const int alloc_ok = (row_before != NULL && row_delta != NULL && row_f32 != NULL && (!want_metrics || row_after != NULL));

        #pragma omp for schedule(static)
        for (int64_t row = 0; row < ne1; ++row) {
            if (!alloc_ok) {
                alloc_failed = 1;
                if (want_metrics) {
                    dot = NAN;
                }
                continue;
            }
            uint8_t * qrow = qdata + row * row_bytes;
            dequantize_row_dispatch(ttype, qrow, row_before, ne0);
            memset(row_delta, 0, sizeof(double) * (size_t)ne0);

            const float * b_row = lora_b + row * r;
            for (int64_t k = 0; k < r; ++k) {
                const double s = (double)scale * (double)b_row[k];
                const float * a_row = lora_a + k * ne0;
                for (int64_t col = 0; col < ne0; ++col) {
                    row_delta[col] += s * (double)a_row[col];
                }
            }
            for (int64_t col = 0; col < ne0; ++col) {
                row_f32[col] = (float)((double)row_before[col] + row_delta[col]);
            }

            quantize_row_dispatch(ttype, row_f32, qrow, ne0);

            if (want_metrics) {
                dequantize_row_dispatch(ttype, qrow, row_after, ne0);
                for (int64_t col = 0; col < ne0; ++col) {
                    const double delta = row_delta[col];
                    const double eff = (double)row_after[col] - (double)row_before[col];
                    const double diff = eff - delta;
                    dot += eff * delta;
                    delta_sq += delta * delta;
                    eff_sq += eff * eff;
                    err_sq += diff * diff;
                    if (fabs(delta) > 1e-12) {
                        nonzero_cnt += 1.0;
                        if (eff == 0.0) {
                            zeroed_cnt += 1.0;
                        }
                    }
                }
            }
        }
        free(row_before);
        free(row_delta);
        free(row_f32);
        free(row_after);
    }

    if (out_metrics) {
        if (alloc_failed) {
            out_metrics[0] = NAN;
            out_metrics[1] = NAN;
            out_metrics[2] = NAN;
            out_metrics[3] = NAN;
            out_metrics[4] = NAN;
            out_metrics[5] = NAN;
        } else {
            out_metrics[0] = dot;
            out_metrics[1] = delta_sq;
            out_metrics[2] = eff_sq;
            out_metrics[3] = err_sq;
            out_metrics[4] = zeroed_cnt;
            out_metrics[5] = nonzero_cnt;
        }
    }
    return alloc_failed ? -2 : 0;
}

void fuse_lora_tensor(
    uint8_t * qdata,
    int ttype,
    int64_t ne0,
    int64_t ne1,
    int64_t r,
    float scale,
    const float * lora_a,
    const float * lora_b
) {
    (void)fuse_lora_tensor_impl(qdata, ttype, ne0, ne1, r, scale, lora_a, lora_b, NULL);
}

int fuse_lora_tensor_checked(
    uint8_t * qdata,
    int ttype,
    int64_t ne0,
    int64_t ne1,
    int64_t r,
    float scale,
    const float * lora_a,
    const float * lora_b
) {
    return fuse_lora_tensor_impl(qdata, ttype, ne0, ne1, r, scale, lora_a, lora_b, NULL);
}

void fuse_lora_tensor_with_metrics(
    uint8_t * qdata,
    int ttype,
    int64_t ne0,
    int64_t ne1,
    int64_t r,
    float scale,
    const float * lora_a,
    const float * lora_b,
    double * out_metrics
) {
    (void)fuse_lora_tensor_impl(qdata, ttype, ne0, ne1, r, scale, lora_a, lora_b, out_metrics);
}
"""


def _resolve_ggml_base(ggml_lib_dir: str) -> tuple[Path, str]:
    for candidate_name in ("libggml-base.so.0", "libggml-base.so", "libggml-base.so.0.0.0"):
        cand = Path(ggml_lib_dir) / candidate_name
        if cand.exists():
            return cand, str(cand.parent)
    search_globs = [
        "/usr/local/lib/ollama/**/libggml-base.so*",
        "/usr/lib/ollama/**/libggml-base.so*",
    ]
    for pattern in search_globs:
        matches = sorted(glob.glob(pattern, recursive=True))
        if matches:
            found = Path(matches[0])
            return found, str(found.parent)
    raise FileNotFoundError(f"Could not locate libggml-base.so under {ggml_lib_dir} or standard Ollama paths")


def compile_helper_so(ggml_lib_dir: str = "/usr/local/lib/ollama") -> ctypes.CDLL:
    so_path = Path("/tmp/libgguf_lora_fuse.so")
    c_path = Path("/tmp/libgguf_lora_fuse.c")
    c_path.write_text(C_KERNEL_SOURCE, encoding="utf-8")

    ggml_base, resolved_dir = _resolve_ggml_base(ggml_lib_dir)

    cmd = [
        "gcc",
        "-O3",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        str(c_path),
        str(ggml_base),
        f"-Wl,-rpath,{resolved_dir}",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    ctypes.CDLL(str(ggml_base), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(str(so_path))
    lib.fuse_lora_tensor.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fuse_lora_tensor.restype = None
    lib.fuse_lora_tensor_checked.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.fuse_lora_tensor_checked.restype = ctypes.c_int
    lib.fuse_lora_tensor_with_metrics.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fuse_lora_tensor_with_metrics.restype = None
    return lib


def summarize_delta_retention(
    dot: float,
    delta_sq: float,
    eff_sq: float,
    err_sq: float,
    zeroed_count: float,
    nonzero_count: float,
) -> dict[str, Any]:
    """Convert raw FP32 delta survival accumulators into cosine retention, rel L2 error, and zeroed ratio."""
    def _non_finite_metrics() -> dict[str, Any]:
        return {
            "cosine_retention": 0.0,
            "raw_cosine_retention": 0.0,
            "rel_l2_err": 1.0,
            "zeroed_ratio": 1.0,
            "raw_zeroed_ratio": 1.0,
            "delta_l2_norm": 0.0,
            "effective_l2_norm": 0.0,
            "non_finite": True,
        }

    if not all(math.isfinite(x) for x in (dot, delta_sq, eff_sq, err_sq, zeroed_count, nonzero_count)):
        return _non_finite_metrics()

    delta_norm = math.sqrt(max(0.0, delta_sq))
    eff_norm = math.sqrt(max(0.0, eff_sq))
    if delta_sq > 0.0 and err_sq == 0.0:
        cosine = 1.0
    elif delta_norm == 0.0:
        cosine = 1.0 if eff_norm == 0.0 else 0.0
    elif eff_norm > 0.0:
        denom = delta_norm * eff_norm
        if not math.isfinite(denom) or denom == 0.0:
            return _non_finite_metrics()
        cosine = dot / denom
    else:
        cosine = 0.0

    rel_l2_err = math.sqrt(max(0.0, err_sq)) / delta_norm if delta_norm > 0.0 else (0.0 if err_sq == 0.0 else 1.0)
    zeroed_ratio = (zeroed_count / nonzero_count) if nonzero_count > 0.0 else 0.0
    if not all(math.isfinite(x) for x in (cosine, rel_l2_err, zeroed_ratio, delta_norm, eff_norm)):
        return _non_finite_metrics()

    cosine = max(-1.0, min(1.0, cosine))
    return {
        "cosine_retention": round(cosine, 6),
        "raw_cosine_retention": cosine,
        "rel_l2_err": round(rel_l2_err, 6),
        "zeroed_ratio": round(zeroed_ratio, 6),
        "raw_zeroed_ratio": zeroed_ratio,
        "delta_l2_norm": round(delta_norm, 6),
        "effective_l2_norm": round(eff_norm, 6),
        "non_finite": False,
    }


GGML_TYPE_BLOCK_SPECS: dict[int, tuple[int, int]] = {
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


def _ggml_tensor_byte_size_strict(dims, ttype: int, tname: str = "") -> int:
    spec = GGML_TYPE_BLOCK_SPECS.get(int(ttype))
    if spec is None:
        label = f" for tensor {tname}" if tname else ""
        raise ValueError(f"Unsupported/unknown GGUF tensor type {ttype}{label}")
    if not dims:
        raise ValueError("Tensor has empty dimensions")
    block_elems, block_bytes = spec
    ne0 = int(dims[0])
    if ne0 <= 0:
        raise ValueError(f"Invalid non-positive ne0={ne0}")
    if ne0 % block_elems != 0:
        raise ValueError(f"ne0={ne0} not divisible by block size {block_elems} for tensor type {ttype}")
    rows = 1
    for d in dims[1:]:
        di = int(d)
        if di <= 0:
            raise ValueError(f"Invalid non-positive tensor dimension {di} in dims={dims}")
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


def compute_delta_retention_metrics(
    before_vals: list[float],
    after_vals: list[float],
    delta_vals: list[float],
) -> dict[str, float]:
    """Pure-Python retention calculator for unit testing and offline post-fuse verification."""
    if not (len(before_vals) == len(after_vals) == len(delta_vals)):
        raise ValueError("before_vals, after_vals, and delta_vals must have identical lengths")
    dot = delta_sq = eff_sq = err_sq = zeroed = nonzero = 0.0
    for b, a, d in zip(before_vals, after_vals, delta_vals):
        eff = float(a) - float(b)
        df = float(d)
        diff = eff - df
        dot += eff * df
        delta_sq += df * df
        eff_sq += eff * eff
        err_sq += diff * diff
        if abs(df) > 1e-12:
            nonzero += 1.0
            if eff == 0.0:
                zeroed += 1.0
    return summarize_delta_retention(dot, delta_sq, eff_sq, err_sq, zeroed, nonzero)


def parse_gguf_index(path: Path):
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a valid GGUF file (magic={magic})")

        def read_str():
            length = struct.unpack("<Q", f.read(8))[0]
            return f.read(length).decode("utf-8", errors="replace")

        def read_val(vtype):
            sizes = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if vtype in sizes:
                fmt = sizes[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            elif vtype == 8:
                return read_str()
            elif vtype == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype in sizes:
                    f.seek(struct.calcsize(sizes[atype]) * alen, 1)
                else:
                    for _ in range(alen):
                        read_val(atype)
                return None
            else:
                raise ValueError(f"Unknown GGUF KV type {vtype}")

        kvs = {}
        for _ in range(n_kv):
            k = read_str()
            vtype = struct.unpack("<I", f.read(4))[0]
            v = read_val(vtype)
            if v is not None:
                kvs[k] = v

        tensors = {}
        for _ in range(n_tensors):
            tname = read_str()
            if tname in tensors:
                raise ValueError(f"Duplicate GGUF tensor name {tname} in {path}")
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack("<Q", f.read(8))[0] for _ in range(ndims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[tname] = {"dims": dims, "type": ttype, "offset": offset}

        alignment = int(kvs.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0:
            raise ValueError(f"Invalid GGUF alignment {alignment} in {path}")
        pos = f.tell()
        pad = (alignment - (pos % alignment)) % alignment
        data_start = pos + pad
        file_size = os.fstat(f.fileno()).st_size

    _validate_gguf_tensor_spans(tensors, data_start, file_size, path)
    return kvs, tensors, data_start


SUPPORTED_LORA_TYPES = (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16)


def decode_lora_tensor_to_f32_bytes(
    raw: bytes,
    ttype: int,
    elem_count: int,
    tensor_name: str = "",
) -> bytes:
    """Decode F32 (0), F16 (1), or BF16 (30) LoRA bytes into contiguous little-endian FP32 bytes."""
    if elem_count <= 0:
        raise ValueError(f"Invalid non-positive element count {elem_count} for LoRA tensor {tensor_name}")
    if ttype not in SUPPORTED_LORA_TYPES:
        raise ValueError(
            f"Unsupported LoRA tensor dtype {ttype} for {tensor_name} (supported: F32=0, F16=1, BF16=30)"
        )

    expected_in = elem_count * (4 if ttype == GGML_TYPE_F32 else 2)
    if len(raw) != expected_in:
        raise ValueError(
            f"LoRA tensor {tensor_name} byte length mismatch: expected {expected_in}B for {elem_count} elems (type={ttype}), got {len(raw)}B"
        )

    if ttype == GGML_TYPE_F32:
        out = bytes(raw)
    elif ttype == GGML_TYPE_F16:
        vals = struct.unpack(f"<{elem_count}e", raw)
        arr = array("f", vals)
        if sys.byteorder != "little":
            arr.byteswap()
        out = arr.tobytes()
    else:  # GGML_TYPE_BF16
        u16 = array("H")
        u16.frombytes(raw)
        if sys.byteorder != "little":
            u16.byteswap()
        if array("I").itemsize == 4:
            u32 = array("I", (h << 16 for h in u16))
            if sys.byteorder != "little":
                u32.byteswap()
            out = u32.tobytes()
        else:
            out = struct.pack(f"<{elem_count}I", *(h << 16 for h in u16))

    expected_out = elem_count * 4
    if len(out) != expected_out:
        raise ValueError(
            f"Decoded FP32 LoRA buffer mismatch for {tensor_name}: expected {expected_out}B, got {len(out)}B"
        )
    return out


def row_byte_size(ne0: int, ttype: int) -> int:
    if ne0 <= 0:
        raise ValueError(f"Invalid non-positive ne0={ne0}")
    if ttype == GGML_TYPE_F32:
        return ne0 * 4
    elif ttype == GGML_TYPE_F16 or ttype == GGML_TYPE_BF16:
        return ne0 * 2
    elif ttype in (GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4):
        if ne0 % 32 != 0:
            raise ValueError(f"ne0={ne0} not divisible by 32 for tensor type {ttype}")
        bytes_per_block = {
            GGML_TYPE_Q4_0: BLOCK_Q4_0_BYTES,
            GGML_TYPE_Q4_1: BLOCK_Q4_1_BYTES,
            GGML_TYPE_Q5_0: BLOCK_Q5_0_BYTES,
            GGML_TYPE_Q8_0: BLOCK_Q8_0_BYTES,
            GGML_TYPE_MXFP4: BLOCK_MXFP4_BYTES,
        }[ttype]
        return (ne0 // 32) * bytes_per_block
    elif ttype in (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K):
        if ne0 % QK_K != 0:
            raise ValueError(f"ne0={ne0} not divisible by {QK_K} for tensor type {ttype}")
        bytes_per_block = {
            GGML_TYPE_Q4_K: BLOCK_Q4_K_BYTES,
            GGML_TYPE_Q5_K: BLOCK_Q5_K_BYTES,
            GGML_TYPE_Q6_K: BLOCK_Q6_K_BYTES,
        }[ttype]
        return (ne0 // QK_K) * bytes_per_block
    raise ValueError(f"Unsupported tensor type {ttype}")


def tensor_byte_size(dims, ttype: int) -> int:
    if not dims:
        raise ValueError("Tensor has empty dimensions")
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    return row_byte_size(ne0, ttype) * rows


def resolve_base_tensor_slice(base_name: str, base_tensors: dict, lora_tensors: dict):
    """Return (tensor_dict, row_start, ne1_slice, resolved_label) for split or concatenated attn_qkv."""
    if base_name in base_tensors:
        bt = base_tensors[base_name]
        if len(bt["dims"]) != 2:
            raise ValueError(f"Base tensor {base_name} must be 2D, got dims={bt['dims']}")
        return bt, 0, bt["dims"][1], base_name

    # Fallback for architectures (e.g. gpt-oss) that pack Q+K+V into blk.{L}.attn_qkv.weight
    for part in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
        if base_name.endswith("." + part):
            prefix = base_name[: -len(part)]  # e.g. "blk.0."
            qkv_name = prefix + "attn_qkv.weight"
            if qkv_name in base_tensors:
                bt_qkv = base_tensors[qkv_name]
                if len(bt_qkv["dims"]) != 2:
                    raise ValueError(f"Base tensor {qkv_name} must be 2D, got dims={bt_qkv['dims']}")
                q_key = prefix + "attn_q.weight.lora_b"
                k_key = prefix + "attn_k.weight.lora_b"
                v_key = prefix + "attn_v.weight.lora_b"
                missing = [k for k in (q_key, k_key, v_key) if k not in lora_tensors]
                if missing:
                    raise ValueError(
                        f"Packed QKV base tensor {qkv_name} requires all three LoRA B tensors (missing: {', '.join(missing)})"
                    )
                q_t = lora_tensors[q_key]
                k_t = lora_tensors[k_key]
                v_t = lora_tensors[v_key]
                if len(q_t["dims"]) != 2 or len(k_t["dims"]) != 2 or len(v_t["dims"]) != 2:
                    raise ValueError(f"Packed QKV LoRA B tensors under {prefix} must be 2D")
                q_b = int(q_t["dims"][1])
                k_b = int(k_t["dims"][1])
                v_b = int(v_t["dims"][1])
                if q_b <= 0 or k_b <= 0 or v_b <= 0:
                    raise ValueError(f"Packed QKV LoRA B row counts under {prefix} must be positive: ({q_b}, {k_b}, {v_b})")
                if q_b + k_b + v_b != int(bt_qkv["dims"][1]):
                    raise ValueError(
                        f"Packed QKV LoRA rows ({q_b}+{k_b}+{v_b}={q_b + k_b + v_b}) must exactly equal base tensor {qkv_name} ne1={int(bt_qkv['dims'][1])}"
                    )
                if part == "attn_q.weight":
                    return bt_qkv, 0, q_b, f"{qkv_name}[0:{q_b}]"
                elif part == "attn_k.weight":
                    return bt_qkv, q_b, k_b, f"{qkv_name}[{q_b}:{q_b + k_b}]"
                else:
                    return bt_qkv, q_b + k_b, v_b, f"{qkv_name}[{q_b + k_b}:{q_b + k_b + v_b}]"

    raise KeyError(f"Base tensor {base_name} (or attn_qkv.weight) not found in base GGUF")


def _check_report_path_collisions(report_json: Path | None, protected_paths: list[tuple[str, Path]]) -> None:
    if report_json is None:
        return
    report_resolved = report_json.resolve()
    report_exists = report_resolved.exists()
    for label, protected in protected_paths:
        protected_resolved = protected.resolve()
        if report_resolved == protected_resolved:
            raise ValueError(f"report_json ({report_json}) collides with {label} ({protected_resolved})")
        if report_exists and protected_resolved.exists():
            try:
                if os.path.samefile(report_resolved, protected_resolved):
                    raise ValueError(
                        f"report_json ({report_json}) is a hard-link alias of {label} ({protected_resolved})"
                    )
            except OSError:
                pass


def fuse_lora_into_gguf(
    base_gguf: Path,
    adapter_gguf: Path,
    output_gguf: Path,
    *,
    audit_retention: bool = False,
    min_cosine: float | None = None,
    report_json: Path | None = None,
):
    t0 = time.monotonic()
    base_gguf = Path(base_gguf)
    adapter_gguf = Path(adapter_gguf)
    output_gguf = Path(output_gguf)
    report_json = Path(report_json) if report_json is not None else None

    if min_cosine is not None:
        if isinstance(min_cosine, bool) or not math.isfinite(float(min_cosine)) or not (-1.0 <= float(min_cosine) <= 1.0):
            raise ValueError(f"min_cosine must be a finite float in [-1.0, 1.0], got {min_cosine!r}")
        min_cosine = float(min_cosine)

    base_resolved = base_gguf.resolve()
    output_resolved = output_gguf.resolve()
    collect_metrics = bool(audit_retention or (min_cosine is not None) or (report_json is not None))
    use_staging = collect_metrics or (base_resolved != output_resolved)

    _check_report_path_collisions(
        report_json,
        [
            ("base_gguf", base_gguf),
            ("adapter_gguf", adapter_gguf),
            ("output_gguf", output_gguf),
        ],
    )

    print(f"[fuse] Parsing LoRA adapter index: {adapter_gguf}")
    lora_kvs, lora_tensors, lora_data_start = parse_gguf_index(adapter_gguf)
    lora_alpha = float(lora_kvs.get("adapter.lora.alpha", 32.0))

    print(f"[fuse] Parsing base GGUF index: {base_gguf}")
    _, base_tensors, base_data_start = parse_gguf_index(base_gguf)
    base_file_size = base_gguf.stat().st_size

    a_bases = {tname[: -len(".lora_a")] for tname in lora_tensors if tname.endswith(".lora_a")}
    b_bases = {tname[: -len(".lora_b")] for tname in lora_tensors if tname.endswith(".lora_b")}
    if a_bases != b_bases:
        orphan_a = sorted(a_bases - b_bases)
        orphan_b = sorted(b_bases - a_bases)
        parts = []
        if orphan_a:
            parts.append(f"unmatched .lora_a: {', '.join(orphan_a)}")
        if orphan_b:
            parts.append(f"unmatched .lora_b: {', '.join(orphan_b)}")
        raise ValueError(f"Orphan LoRA tensors in {adapter_gguf} ({'; '.join(parts)})")

    lora_pairs = [(base_name, f"{base_name}.lora_a", f"{base_name}.lora_b") for base_name in sorted(a_bases)]
    if not lora_pairs:
        raise ValueError("No complete LoRA A/B tensor pairs found in adapter")

    with open(adapter_gguf, "rb") as f_lora:
        lora_blob = f_lora.read()
    lora_blob_len = len(lora_blob)

    # Upfront validation of dtypes, 2D shapes, dimensions, and raw byte bounds before copying or C dispatch
    validated_plan = []
    for base_name, a_name, b_name in lora_pairs:
        bt, row_start, ne1, resolved_label = resolve_base_tensor_slice(base_name, base_tensors, lora_tensors)
        at = lora_tensors[a_name]
        bt_lora = lora_tensors[b_name]

        if at["type"] not in SUPPORTED_LORA_TYPES:
            raise ValueError(
                f"Unsupported LoRA A tensor dtype {at['type']} for {a_name} (supported: F32=0, F16=1, BF16=30)"
            )
        if bt_lora["type"] not in SUPPORTED_LORA_TYPES:
            raise ValueError(
                f"Unsupported LoRA B tensor dtype {bt_lora['type']} for {b_name} (supported: F32=0, F16=1, BF16=30)"
            )
        if len(at["dims"]) != 2 or len(bt_lora["dims"]) != 2:
            raise ValueError(
                f"LoRA tensors for {base_name} must be 2D: {a_name} dims={at['dims']}, {b_name} dims={bt_lora['dims']}"
            )

        ne0 = int(bt["dims"][0])
        ne1 = int(ne1)
        a_ne0, r = int(at["dims"][0]), int(at["dims"][1])
        b_ne0, b_ne1 = int(bt_lora["dims"][0]), int(bt_lora["dims"][1])
        if ne0 <= 0 or ne1 <= 0 or r <= 0:
            raise ValueError(f"Invalid non-positive dims for {base_name}: ne0={ne0}, ne1={ne1}, r={r}")
        if a_ne0 != ne0:
            raise ValueError(f"LoRA A ne0 mismatch for {a_name}: got {a_ne0}, expected base ne0={ne0}")
        if b_ne0 != r:
            raise ValueError(f"LoRA rank mismatch for {base_name}: A rank={r} != B ne0={b_ne0}")
        if b_ne1 != ne1:
            raise ValueError(f"LoRA B ne1 mismatch for {b_name}: got {b_ne1}, expected base ne1={ne1}")

        ttype = int(bt["type"])
        r_bytes = row_byte_size(ne0, ttype)
        q_bytes_len = r_bytes * ne1
        base_abs_offset = base_data_start + int(bt["offset"]) + (row_start * r_bytes)
        if base_abs_offset + q_bytes_len > base_file_size:
            raise ValueError(
                f"Truncated base tensor {resolved_label} in {base_gguf}: "
                f"requires end offset {base_abs_offset + q_bytes_len}B > file size {base_file_size}B"
            )
        a_bytes_len = tensor_byte_size(at["dims"], at["type"])
        b_bytes_len = tensor_byte_size(bt_lora["dims"], bt_lora["type"])

        a_start = lora_data_start + int(at["offset"])
        b_start = lora_data_start + int(bt_lora["offset"])
        if a_start + a_bytes_len > lora_blob_len:
            raise ValueError(f"Truncated LoRA A tensor {a_name} in {adapter_gguf}")
        if b_start + b_bytes_len > lora_blob_len:
            raise ValueError(f"Truncated LoRA B tensor {b_name} in {adapter_gguf}")

        validated_plan.append(
            (base_name, a_name, b_name, bt, row_start, ne0, ne1, r, ttype, r_bytes, q_bytes_len, at, bt_lora, a_start, a_bytes_len, b_start, b_bytes_len, resolved_label)
        )

    lib = compile_helper_so()
    retention_rows = []
    retention_summary = None
    t_fuse_start = time.monotonic()

    tmp_out = output_gguf
    staged_owned = False
    try:
        if use_staging:
            output_gguf.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=output_gguf.parent,
                prefix=f".{output_gguf.name}.",
                suffix=".tmp",
                delete=False,
            ) as tf:
                tmp_out = Path(tf.name)
            staged_owned = True
            _check_report_path_collisions(report_json, [("staging_tmp", tmp_out)])
            print(f"[fuse] Staging base GGUF ({os.path.getsize(base_gguf) / (1024**3):.2f} GB) -> {tmp_out} ...")
            shutil.copyfile(base_gguf, tmp_out)

        print(
            f"[fuse] Fusing {len(validated_plan)} LoRA tensor pairs (alpha={lora_alpha}, audit_retention={collect_metrics}) using OpenMP..."
        )
        t_fuse_start = time.monotonic()

        with open(tmp_out, "r+b") as f_out:
            for idx, (
                base_name, a_name, b_name, bt, row_start, ne0, ne1, r, ttype,
                r_bytes, q_bytes_len, at, bt_lora, a_start, a_bytes_len, b_start, b_bytes_len, resolved_label
            ) in enumerate(validated_plan, 1):
                scale = lora_alpha / float(r)
                abs_offset = base_data_start + int(bt["offset"]) + (row_start * r_bytes)
                f_out.seek(abs_offset)
                q_raw = f_out.read(q_bytes_len)
                if len(q_raw) != q_bytes_len:
                    raise ValueError(
                        f"Truncated base tensor {resolved_label}: expected {q_bytes_len}B at offset {abs_offset}, got {len(q_raw)}B"
                    )
                q_buf = bytearray(q_raw)

                a_raw = lora_blob[a_start : a_start + a_bytes_len]
                b_raw = lora_blob[b_start : b_start + b_bytes_len]
                a_f32 = decode_lora_tensor_to_f32_bytes(a_raw, int(at["type"]), r * ne0, a_name)
                b_f32 = decode_lora_tensor_to_f32_bytes(b_raw, int(bt_lora["type"]), ne1 * r, b_name)
                if len(a_f32) != r * ne0 * 4 or len(b_f32) != ne1 * r * 4:
                    raise ValueError(
                        f"Decoded FP32 LoRA buffer length mismatch for {base_name}: "
                        f"A={len(a_f32)}B (expected {r * ne0 * 4}B), B={len(b_f32)}B (expected {ne1 * r * 4}B)"
                    )

                q_ptr = (ctypes.c_uint8 * q_bytes_len).from_buffer(q_buf)
                a_arr = (ctypes.c_float * (r * ne0)).from_buffer_copy(a_f32)
                b_arr = (ctypes.c_float * (ne1 * r)).from_buffer_copy(b_f32)
                a_ptr = ctypes.cast(a_arr, ctypes.c_void_p)
                b_ptr = ctypes.cast(b_arr, ctypes.c_void_p)

                if collect_metrics:
                    metrics_arr = (ctypes.c_double * 6)()
                    lib.fuse_lora_tensor_with_metrics(
                        ctypes.cast(q_ptr, ctypes.c_void_p),
                        int(ttype),
                        int(ne0),
                        int(ne1),
                        int(r),
                        float(scale),
                        a_ptr,
                        b_ptr,
                        metrics_arr,
                    )
                    row_m = summarize_delta_retention(
                        metrics_arr[0], metrics_arr[1], metrics_arr[2],
                        metrics_arr[3], metrics_arr[4], metrics_arr[5],
                    )
                    retention_rows.append({"tensor": resolved_label, "type": ttype, "shape": [ne0, ne1], **row_m})
                else:
                    checked_fn = getattr(lib, "fuse_lora_tensor_checked", None)
                    if checked_fn is not None:
                        rc = int(
                            checked_fn(
                                ctypes.cast(q_ptr, ctypes.c_void_p),
                                int(ttype),
                                int(ne0),
                                int(ne1),
                                int(r),
                                float(scale),
                                a_ptr,
                                b_ptr,
                            )
                        )
                        if rc != 0:
                            raise RuntimeError(
                                f"LoRA C kernel fusion failed for {resolved_label} (rc={rc}; allocation or dimension error)"
                            )
                    else:
                        lib.fuse_lora_tensor(
                            ctypes.cast(q_ptr, ctypes.c_void_p),
                            int(ttype),
                            int(ne0),
                            int(ne1),
                            int(r),
                            float(scale),
                            a_ptr,
                            b_ptr,
                        )

                f_out.seek(abs_offset)
                f_out.write(q_buf)

                if idx % 32 == 0 or idx == len(validated_plan):
                    print(
                        f"[fuse]   {idx}/{len(validated_plan)} tensors fused ({resolved_label}, type={ttype}, shape={ne0}x{ne1}, r={r})"
                    )

        if collect_metrics and retention_rows:
            any_non_finite = any(bool(r.get("non_finite")) for r in retention_rows)
            raw_cos_vals = sorted(r["raw_cosine_retention"] for r in retention_rows)
            mean_cos = statistics.mean(raw_cos_vals)
            min_cos = raw_cos_vals[0]
            mean_zero = statistics.mean(r["raw_zeroed_ratio"] for r in retention_rows)
            if any_non_finite or not math.isfinite(mean_cos):
                recommendation = "KEEP_UNMERGED_LORA"
            elif mean_cos < 0.85:
                recommendation = "KEEP_UNMERGED_LORA"
            elif mean_cos < 0.95:
                recommendation = "MERGE_WARN_LOSS"
            else:
                recommendation = "MERGE_SAFE"

            def _public_row(row: dict) -> dict:
                return {k: v for k, v in row.items() if not k.startswith("raw_")}

            public_rows = [_public_row(r) for r in retention_rows]
            worst_rows = [
                _public_row(r)
                for r in sorted(retention_rows, key=lambda r: (0 if r.get("non_finite") else 1, r["raw_cosine_retention"]))[:5]
            ]
            retention_summary = {
                "tensors_measured": len(retention_rows),
                "mean_cosine_retention": round(mean_cos, 6) if math.isfinite(mean_cos) else 0.0,
                "min_cosine_retention": round(min_cos, 6) if math.isfinite(min_cos) else 0.0,
                "mean_zeroed_ratio": round(mean_zero, 6) if math.isfinite(mean_zero) else 1.0,
                "non_finite_tensors": sum(1 for r in retention_rows if r.get("non_finite")),
                "recommendation": recommendation,
                "worst_tensors": worst_rows,
            }
            print(
                f"[fuse:audit] mean_cosine={retention_summary['mean_cosine_retention']} "
                f"min_cosine={retention_summary['min_cosine_retention']} "
                f"zeroed={retention_summary['mean_zeroed_ratio'] * 100:.1f}% "
                f"verdict={retention_summary['recommendation']}"
            )
            if report_json is not None:
                report_json.parent.mkdir(parents=True, exist_ok=True)
                report_json.write_text(
                    json.dumps({"summary": retention_summary, "tensors": public_rows}, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            if any_non_finite or not math.isfinite(mean_cos):
                raise RuntimeError(
                    f"LoRA fuse retention gate failed: non-finite (NaN/Inf) accumulator detected in "
                    f"{retention_summary['non_finite_tensors']} tensor(s); keep adapter unmerged"
                )
            if min_cosine is not None and mean_cos < float(min_cosine):
                raise RuntimeError(
                    f"LoRA fuse retention gate failed: mean cosine {mean_cos:.6f} < --min-cosine {min_cosine:.6f}; keep adapter unmerged"
                )

        if use_staging:
            os.replace(tmp_out, output_gguf)
            staged_owned = False
    except BaseException:
        if staged_owned and tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise

    dt_fuse = time.monotonic() - t_fuse_start
    dt_total = time.monotonic() - t0
    print(f"[fuse] Done! Fused {len(validated_plan)} tensors in {dt_fuse:.2f}s (total {dt_total:.2f}s) -> {output_gguf}")
    return retention_summary


def main():
    parser = argparse.ArgumentParser(description="Fuse GGUF v3 LoRA adapter into quantized GGUF v3 base model in-place")
    parser.add_argument("--base-gguf", required=True, help="Path to base GGUF file")
    parser.add_argument("--adapter-gguf", required=True, help="Path to GGUF LoRA adapter (adapter.gguf)")
    parser.add_argument("--output-gguf", required=True, help="Path to output fused GGUF file")
    parser.add_argument("--audit-retention", action="store_true", help="Compute exact post-fuse LoRA delta cosine survival")
    parser.add_argument("--min-cosine", type=float, default=None, help="Fail closed if mean post-fuse cosine retention falls below threshold")
    parser.add_argument("--report-json", default="", help="Optional path to write per-tensor retention report JSON")
    args = parser.parse_args()

    fuse_lora_into_gguf(
        Path(args.base_gguf),
        Path(args.adapter_gguf),
        Path(args.output_gguf),
        audit_retention=bool(args.audit_retention),
        min_cosine=args.min_cosine,
        report_json=Path(args.report_json) if args.report_json else None,
    )


if __name__ == "__main__":
    main()
