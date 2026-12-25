"""Microarchitectural CUDA kernel profiling runner for vLLM quantization breakpoints.

Supports targeted short captures comparing:
- Warm 8k c=64: CT-INT4/8 kv=auto vs kv=fp8 (isolating the SM80 Warm RAG -68.6% regression)
- Cold 8k c=64: BF16 vs CT-INT4/8 (isolating the SM80 compute-bound +26.5% BF16 Roofline win)

Supports TWO profiling backends (individually or together via `--backend auto`):
1. Nsight Systems CUPTI-only mode (container-safe, no Linux perf privileges required):
   `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=true`
   exporting `cuda_gpu_kern_sum` CSV.
2. vLLM built-in PyTorch profiler fallback/complement:
   `VLLM_TORCH_PROFILER_DIR` + `POST /start_profile` and `POST /stop_profile` HTTP endpoints,
   parsing Chrome trace JSON/JSON.GZ files for top CUDA kernels by self-CUDA time.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import io
import json
import os
import shutil
import signal
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from bench.dataset import generate_bucket_prompts
from bench.schemas import ContextBucket, ExperimentMode, KvCacheDtype, QuantFormat, utc_now_iso
from bench.worker_cell import (
    GracefulCancellation,
    WorkerConfig,
    _probe_vllm_supported_flags,
    _terminate_process,
    _wait_for_vllm_health,
    atomic_write_json,
    build_chat_payload,
    build_vllm_serve_command,
    capture_environment_manifest,
    configure_local_scratch_hf_home,
    verify_hf_cache_snapshot,
)

ProfileBackend = Literal["auto", "nsys", "torch_profiler", "both"]

KERNEL_CATEGORIES: tuple[str, ...] = (
    "bf16_gemm_tensorcore",
    "marlin_dequant_gemm",
    "fp8_kv_cache_dequant_attn",
    "attention_kv_auto",
    "mamba_linear_attn",
    "elementwise_norm_rope",
    "other_cuda",
)


@dataclass(frozen=True)
class ProfileTarget:
    profile_id: str
    label: str
    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    quant_format: QuantFormat
    kv_cache_dtype: KvCacheDtype
    mode: ExperimentMode
    context_bucket: ContextBucket
    concurrency: int
    n_requests: int = 16
    max_tokens: int = 64
    hf_commit_sha: str | None = None


def default_profile_targets(model_shas: dict[str, str | None] | None = None) -> list[ProfileTarget]:
    """Return the 4 canonical V3 microarchitectural profiling targets."""
    shas = model_shas or {}
    return [
        ProfileTarget(
            profile_id="warm_8k_c64_ct48_kv_auto",
            label="Warm 8k c=64 CT-INT4/8 kv=auto",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="warm_8k_c64_ct48_kv_fp8",
            label="Warm 8k c=64 CT-INT4/8 kv=fp8",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="cold_8k_c64_bf16_kv_auto",
            label="Cold 8k c=64 BF16 kv=auto",
            model_repo="Qwen/Qwen3.8-27B",
            model_family="qwen3_8",
            quant_format="bf16",
            kv_cache_dtype="auto",
            mode="cold_prefill",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B"),
        ),
        ProfileTarget(
            profile_id="cold_8k_c64_ct48_kv_auto",
            label="Cold 8k c=64 CT-INT4/8 kv=auto",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="cold_prefill",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
    ]


def stage2_a100_profile_targets(model_shas: dict[str, str | None] | None = None) -> list[ProfileTarget]:
    """Return Stage 2 A100-80GB sustained (n>=64) worker-level CUDA profiling targets (P0.5)."""
    shas = model_shas or {}
    return [
        ProfileTarget(
            profile_id="s2_warm_8k_c16_ct48_kv_auto",
            label="Stage2 Warm 8k c=16 CT-INT4/8 kv=auto (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_warm_8k_c16_ct48_kv_fp8",
            label="Stage2 Warm 8k c=16 CT-INT4/8 kv=fp8 (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_warm_8k_c64_ct48_kv_auto",
            label="Stage2 Warm 8k c=64 CT-INT4/8 kv=auto (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_warm_8k_c64_ct48_kv_fp8",
            label="Stage2 Warm 8k c=64 CT-INT4/8 kv=fp8 (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_warm_8k_c64_fp8marlin_kv_auto",
            label="Stage2 Warm 8k c=64 SM80-FP8-Marlin kv=auto (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_warm_8k_c64_fp8marlin_kv_fp8",
            label="Stage2 Warm 8k c=64 SM80-FP8-Marlin kv=fp8 (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
    ]


def stage2_h100_profile_targets(model_shas: dict[str, str | None] | None = None) -> list[ProfileTarget]:
    """Return Stage 2 H100 Hopper (80 GB, SM 9.0, native FP8) sustained (n=64) profiling targets."""
    shas = model_shas or {}
    return [
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c16_ct48_kv_auto",
            label="Stage2 H100 Warm 8k c=16 CT-INT4/8 kv=auto (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c16_ct48_kv_fp8",
            label="Stage2 H100 Warm 8k c=16 CT-INT4/8 kv=fp8 (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c64_ct48_kv_auto",
            label="Stage2 H100 Warm 8k c=64 CT-INT4/8 kv=auto (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c64_ct48_kv_fp8",
            label="Stage2 H100 Warm 8k c=64 CT-INT4/8 kv=fp8 (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c16_fp8_kv_auto",
            label="Stage2 H100 Warm 8k c=16 FP8-W8A8 kv=auto (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c16_fp8_kv_fp8",
            label="Stage2 H100 Warm 8k c=16 FP8-W8A8 kv=fp8 (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c64_fp8_kv_auto",
            label="Stage2 H100 Warm 8k c=64 FP8-W8A8 kv=auto (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_h100_warm_8k_c64_fp8_kv_fp8",
            label="Stage2 H100 Warm 8k c=64 FP8-W8A8 kv=fp8 (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
    ]


def stage2_g4_profile_targets(model_shas: dict[str, str | None] | None = None) -> list[ProfileTarget]:
    """Return Stage 2 G4 Blackwell (96 GB, SM 12.0, native FP8) sustained (n=64) profiling targets."""
    shas = model_shas or {}
    return [
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c16_ct48_kv_auto",
            label="Stage2 G4 Warm 8k c=16 CT-INT4/8 kv=auto (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c16_ct48_kv_fp8",
            label="Stage2 G4 Warm 8k c=16 CT-INT4/8 kv=fp8 (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c64_ct48_kv_auto",
            label="Stage2 G4 Warm 8k c=64 CT-INT4/8 kv=auto (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c64_ct48_kv_fp8",
            label="Stage2 G4 Warm 8k c=64 CT-INT4/8 kv=fp8 (n=64)",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c16_fp8_kv_auto",
            label="Stage2 G4 Warm 8k c=16 FP8-W8A8 kv=auto (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c16_fp8_kv_fp8",
            label="Stage2 G4 Warm 8k c=16 FP8-W8A8 kv=fp8 (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=16,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c64_fp8_kv_auto",
            label="Stage2 G4 Warm 8k c=64 FP8-W8A8 kv=auto (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="s2_g4_warm_8k_c64_fp8_kv_fp8",
            label="Stage2 G4 Warm 8k c=64 FP8-W8A8 kv=fp8 (n=64)",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=64,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
    ]


def g4_profile_targets(model_shas: dict[str, str | None] | None = None) -> list[ProfileTarget]:
    """Return G4 Blackwell (96 GB, native FP8) Warm 8k c=64 profiling targets."""
    shas = model_shas or {}
    return [
        ProfileTarget(
            profile_id="g4_warm_8k_c64_ct48_kv_auto",
            label="G4 Warm 8k c=64 CT-INT4/8 kv=auto",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="g4_warm_8k_c64_ct48_kv_fp8",
            label="G4 Warm 8k c=64 CT-INT4/8 kv=fp8",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            model_family="qwen3_8",
            quant_format="awq_compressed_tensors",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
        ),
        ProfileTarget(
            profile_id="g4_warm_8k_c64_fp8_kv_auto",
            label="G4 Warm 8k c=64 FP8-W8A8 kv=auto",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
        ProfileTarget(
            profile_id="g4_warm_8k_c64_fp8_kv_fp8",
            label="G4 Warm 8k c=64 FP8-W8A8 kv=fp8",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            mode="warm_shared_prefix_rag",
            context_bucket="8k",
            concurrency=64,
            n_requests=16,
            max_tokens=64,
            hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
        ),
    ]


def classify_cuda_kernel(kernel_name: str) -> str:
    """Classify a CUDA kernel symbol into a microarchitectural category."""
    low = kernel_name.lower()
    if any(tok in low for tok in ("marlin", "gptq", "awq", "dequant", "repack", "int4", "w4a16", "w8a16")):
        if "fp8" in low and ("kv" in low or "cache" in low or "attn" in low or "flash" in low):
            return "fp8_kv_cache_dequant_attn"
        return "marlin_dequant_gemm"
    if any(tok in low for tok in ("fp8", "e4m3", "e5m2", "convert_fp8", "scaled_fp8")):
        if any(tok in low for tok in ("kv", "cache", "attn", "flash", "paged", "triton", "convert", "quant")):
            return "fp8_kv_cache_dequant_attn"
    if any(
        tok in low
        for tok in (
            "mamba",
            "causal_conv1d",
            "selective_scan",
            "gated_delta",
            "chunk_delta",
            "fused_recurrent",
            "fla_",
            "ssd_",
        )
    ):
        return "mamba_linear_attn"
    if any(
        tok in low
        for tok in (
            "flash_fwd",
            "flash_attn",
            "flashinfer",
            "paged_attention",
            "reshape_and_cache",
            "fmha",
            "triton_attn",
            "batch_prefill",
            "batch_decode",
            "single_decode",
        )
    ):
        return "attention_kv_auto"
    if any(
        tok in low
        for tok in (
            "gemm",
            "nvjet",
            "cutlass",
            "cublas",
            "ampere_bf16",
            "sm80_xmma",
            "sm90_xmma",
            "splitkreduce",
            "matmul",
        )
    ):
        return "bf16_gemm_tensorcore"
    if any(
        tok in low
        for tok in (
            "rmsnorm",
            "rms_norm",
            "layernorm",
            "rotary",
            "rope",
            "silu",
            "swiglu",
            "gelu",
            "softmax",
            "elementwise",
            "vectorized_elementwise",
            "index_",
            "copy_kernel",
            "catarray",
        )
    ):
        return "elementwise_norm_rope"
    return "other_cuda"


def build_nsys_profile_command(
    vllm_cmd: list[str],
    output_prefix: Path,
) -> list[str]:
    """Build container-safe CUPTI-only nsys profile command (no Linux perf privileges needed)."""
    return [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--stats=true",
        "--force-overwrite=true",
        "-o",
        str(output_prefix),
        *vllm_cmd,
    ]


def _parse_float(val: str | None) -> float:
    if not val:
        return 0.0
    cleaned = val.strip().replace(",", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _parse_int(val: str | None) -> int:
    if not val:
        return 0
    cleaned = val.strip().replace(",", "")
    try:
        return int(float(cleaned))
    except ValueError:
        return 0


def parse_nsys_cuda_gpu_kern_sum_csv(csv_text: str, *, top_k: int = 25) -> dict[str, Any]:
    """Parse `nsys stats --report cuda_gpu_kern_sum --format csv` output into structured summary."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.lstrip().startswith("NOTICE:")]
    # Locate the CSV header line containing Time (%) and Name
    header_idx = None
    for idx, ln in enumerate(lines):
        if "Time (%)" in ln and "Name" in ln:
            header_idx = idx
            break
    if header_idx is None:
        return {
            "backend": "nsys",
            "total_cuda_kernel_ms": 0.0,
            "n_unique_kernels": 0,
            "category_breakdown_pct": {c: 0.0 for c in KERNEL_CATEGORIES},
            "category_breakdown_ms": {c: 0.0 for c in KERNEL_CATEGORIES},
            "top_kernels": [],
        }

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    kernels: list[dict[str, Any]] = []
    cat_ms: dict[str, float] = defaultdict(float)
    total_ms = 0.0

    for row in reader:
        name = (row.get("Name") or "").strip()
        if not name:
            continue
        # nsys exports Total Time (ns) by default (or ms/us depending on version)
        tot_ns = _parse_float(row.get("Total Time (ns)"))
        tot_us = _parse_float(row.get("Total Time (us)"))
        tot_ms_col = _parse_float(row.get("Total Time (ms)"))
        if tot_ns > 0:
            k_ms = tot_ns / 1e6
        elif tot_us > 0:
            k_ms = tot_us / 1e3
        else:
            k_ms = tot_ms_col

        avg_ns = _parse_float(row.get("Avg (ns)"))
        avg_us = (avg_ns / 1e3) if avg_ns > 0 else _parse_float(row.get("Avg (us)"))
        instances = _parse_int(row.get("Instances"))
        time_pct = _parse_float(row.get("Time (%)"))
        cat = classify_cuda_kernel(name)
        total_ms += k_ms
        cat_ms[cat] += k_ms
        kernels.append(
            {
                "kernel_name": name,
                "category": cat,
                "time_pct": round(time_pct, 3),
                "total_time_ms": round(k_ms, 4),
                "instances": instances,
                "avg_us": round(avg_us, 3),
            }
        )

    kernels.sort(key=lambda x: x["total_time_ms"], reverse=True)
    # Recompute exact % if total_ms > 0 and CSV rounded/omitted any
    if total_ms > 0:
        for k in kernels:
            if k["time_pct"] == 0.0:
                k["time_pct"] = round((k["total_time_ms"] / total_ms) * 100.0, 3)

    cat_pct = {
        c: round((cat_ms.get(c, 0.0) / total_ms) * 100.0, 2) if total_ms > 0 else 0.0
        for c in KERNEL_CATEGORIES
    }
    cat_ms_out = {c: round(cat_ms.get(c, 0.0), 4) for c in KERNEL_CATEGORIES}
    return {
        "backend": "nsys",
        "total_cuda_kernel_ms": round(total_ms, 4),
        "n_unique_kernels": len(kernels),
        "category_breakdown_pct": cat_pct,
        "category_breakdown_ms": cat_ms_out,
        "top_kernels": kernels[:top_k],
    }


def parse_torch_profiler_trace(trace_path: Path, *, top_k: int = 25) -> dict[str, Any]:
    """Parse a vLLM PyTorch profiler Chrome trace (.json or .json.gz) by self-CUDA kernel time."""
    if trace_path.suffix == ".gz":
        with gzip.open(trace_path, "rt", encoding="utf-8", errors="replace") as f:
            payload = json.load(f)
    else:
        payload = json.loads(trace_path.read_text(encoding="utf-8", errors="replace"))

    events = payload.get("traceEvents", payload) if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        events = []

    agg_us: dict[str, float] = defaultdict(float)
    agg_count: dict[str, int] = defaultdict(int)
    cuda_cats = {"kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel"}

    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat") or "").lower()
        if cat not in cuda_cats:
            continue
        name = str(ev.get("name") or "").strip()
        dur_us = float(ev.get("dur") or 0.0)
        if not name or dur_us <= 0.0:
            continue
        agg_us[name] += dur_us
        agg_count[name] += 1

    total_ms = sum(agg_us.values()) / 1000.0
    cat_ms: dict[str, float] = defaultdict(float)
    kernels: list[dict[str, Any]] = []
    for name, dur_us in sorted(agg_us.items(), key=lambda kv: kv[1], reverse=True):
        k_ms = dur_us / 1000.0
        cnt = agg_count[name]
        cat = classify_cuda_kernel(name)
        cat_ms[cat] += k_ms
        kernels.append(
            {
                "kernel_name": name,
                "category": cat,
                "time_pct": round((k_ms / total_ms) * 100.0, 3) if total_ms > 0 else 0.0,
                "total_time_ms": round(k_ms, 4),
                "instances": cnt,
                "avg_us": round(dur_us / cnt, 3) if cnt > 0 else 0.0,
            }
        )

    cat_pct = {
        c: round((cat_ms.get(c, 0.0) / total_ms) * 100.0, 2) if total_ms > 0 else 0.0
        for c in KERNEL_CATEGORIES
    }
    cat_ms_out = {c: round(cat_ms.get(c, 0.0), 4) for c in KERNEL_CATEGORIES}
    return {
        "backend": "torch_profiler",
        "trace_file": str(trace_path),
        "total_cuda_kernel_ms": round(total_ms, 4),
        "n_unique_kernels": len(kernels),
        "category_breakdown_pct": cat_pct,
        "category_breakdown_ms": cat_ms_out,
        "top_kernels": kernels[:top_k],
    }


def _simulate_dry_run_profile(target: ProfileTarget) -> dict[str, Any]:
    """Deterministic simulated kernel breakdown for CPU-only CI & unit test verification."""
    if target.profile_id == "g4_warm_8k_c64_ct48_kv_fp8":
        synthetic = [
            ("marlin::gptq_marlin_gemm_int4_bf16", 36.2, 134.0, 5120),
            ("flashinfer_fp8_kv_sm120_batch_decode", 24.8, 91.8, 3840),
            ("fla_fused_recurrent_gated_delta_rule_fwd", 22.0, 81.4, 3072),
            ("vllm::rms_norm_kernel", 9.5, 35.2, 4096),
            ("at::native::vectorized_elementwise_kernel", 7.5, 27.8, 2048),
        ]
    elif target.profile_id in ("g4_warm_8k_c64_fp8_kv_auto", "g4_warm_8k_c64_fp8_kv_fp8"):
        synthetic = [
            ("cutlass_sm120_fp8_e4m3_gemm_w8a8", 41.5, 118.2, 4800),
            ("flash_fwd_splitkv_kernel_bf16" if target.kv_cache_dtype == "auto" else "flashinfer_fp8_kv_sm120_batch_decode", 23.0, 65.5, 3840),
            ("fla_fused_recurrent_gated_delta_rule_fwd", 19.5, 55.6, 3072),
            ("vllm::rms_norm_kernel", 9.0, 25.6, 4096),
            ("at::native::vectorized_elementwise_kernel", 7.0, 19.9, 2048),
        ]
    elif target.profile_id == "warm_8k_c64_ct48_kv_fp8":
        synthetic = [
            ("vllm::fp8_kv_dequant_paged_attention_sm80", 48.2, 620.4, 3840),
            ("vllm::convert_fp8_e4m3_kv_cache_kernel", 17.4, 224.0, 3840),
            ("marlin::gptq_marlin_gemm_int4_bf16", 14.1, 181.5, 5120),
            ("fla_fused_recurrent_gated_delta_rule_fwd", 9.8, 126.1, 3072),
            ("vllm::rms_norm_kernel", 6.2, 79.8, 4096),
            ("at::native::vectorized_elementwise_kernel", 4.3, 55.3, 2048),
        ]
    elif target.profile_id == "warm_8k_c64_ct48_kv_auto":
        synthetic = [
            ("marlin::gptq_marlin_gemm_int4_bf16", 39.6, 168.3, 5120),
            ("flash_fwd_splitkv_kernel_bf16", 24.4, 103.7, 3840),
            ("fla_fused_recurrent_gated_delta_rule_fwd", 21.0, 89.2, 3072),
            ("vllm::rms_norm_kernel", 8.5, 36.1, 4096),
            ("at::native::vectorized_elementwise_kernel", 6.5, 27.6, 2048),
        ]
    elif target.profile_id == "cold_8k_c64_bf16_kv_auto":
        synthetic = [
            ("nvjet_tst_256x128_64x4_2x1_v_bz_TNT_bf16_gemm", 63.5, 984.2, 2400),
            ("flash_fwd_kernel_bf16_hdim128", 17.8, 275.9, 1024),
            ("chunk_gated_delta_rule_fwd_kernel", 11.2, 173.6, 1536),
            ("vllm::rms_norm_kernel", 4.5, 69.8, 2048),
            ("at::native::vectorized_elementwise_kernel", 3.0, 46.5, 1024),
        ]
    else:
        synthetic = [
            ("marlin::gptq_marlin_gemm_int4_bf16_prefill", 56.2, 1142.0, 2400),
            ("marlin::int8_sym_marlin_gemm_linear_attn", 14.8, 300.7, 1536),
            ("flash_fwd_kernel_bf16_hdim128", 13.4, 272.3, 1024),
            ("chunk_gated_delta_rule_fwd_kernel", 9.6, 195.1, 1536),
            ("vllm::rms_norm_kernel", 3.6, 73.2, 2048),
            ("at::native::vectorized_elementwise_kernel", 2.4, 48.8, 1024),
        ]

    total_ms = sum(x[2] for x in synthetic)
    cat_ms: dict[str, float] = defaultdict(float)
    top_kernels: list[dict[str, Any]] = []
    for name, pct, ms, inst in synthetic:
        cat = classify_cuda_kernel(name)
        cat_ms[cat] += ms
        top_kernels.append(
            {
                "kernel_name": name,
                "category": cat,
                "time_pct": round(pct, 3),
                "total_time_ms": round(ms, 4),
                "instances": inst,
                "avg_us": round((ms * 1000.0) / inst, 3),
            }
        )
    return {
        "backend": "dry_run_simulated",
        "total_cuda_kernel_ms": round(total_ms, 4),
        "n_unique_kernels": len(top_kernels),
        "category_breakdown_pct": {
            c: round((cat_ms.get(c, 0.0) / total_ms) * 100.0, 2) for c in KERNEL_CATEGORIES
        },
        "category_breakdown_ms": {c: round(cat_ms.get(c, 0.0), 4) for c in KERNEL_CATEGORIES},
        "top_kernels": top_kernels,
    }


async def _fire_profile_workload(
    base_url: str,
    cfg: WorkerConfig,
    target: ProfileTarget,
    use_torch_profiler_endpoints: bool,
) -> dict[str, Any]:
    """Run a short targeted workload burst under active CUDA profiling."""
    if target.mode == "warm_shared_prefix_rag":
        warmup = generate_bucket_prompts(
            mode="warm_shared_prefix_rag",
            context_bucket=target.context_bucket,
            count=1,
            seed=cfg.seed,
            index_offset=0,
            run_index=99,
            id_tag=f"prof_warmup_c{target.concurrency}",
        )[0]
        prompts = generate_bucket_prompts(
            mode="warm_shared_prefix_rag",
            context_bucket=target.context_bucket,
            count=target.n_requests,
            seed=cfg.seed,
            index_offset=1,
            run_index=99,
            id_tag=f"prof_c{target.concurrency}",
        )
    else:
        warmup = None
        prompts = generate_bucket_prompts(
            mode="cold_prefill",
            context_bucket=target.context_bucket,
            count=target.n_requests,
            seed=cfg.seed,
            run_index=99,
        )

    async with httpx.AsyncClient(
        limits=httpx.Limits(max_connections=max(64, target.concurrency + 8)),
        timeout=300.0,
    ) as client:
        # Warmup outside profiling window
        if warmup is not None:
            w_payload = build_chat_payload(cfg, warmup)
            w_payload["stream"] = False
            w_payload.pop("stream_options", None)
            await client.post(f"{base_url}/v1/chat/completions", json=w_payload)

        if use_torch_profiler_endpoints:
            r_start = await client.post(f"{base_url}/start_profile")
            print(f"[profile] POST /start_profile -> HTTP {r_start.status_code}", flush=True)

        t0 = time.perf_counter()
        sem = asyncio.Semaphore(target.concurrency)

        async def _send(p: Any) -> bool:
            async with sem:
                pl = build_chat_payload(cfg, p)
                pl["stream"] = False
                pl.pop("stream_options", None)
                try:
                    resp = await client.post(f"{base_url}/v1/chat/completions", json=pl)
                    return resp.status_code == 200
                except Exception:
                    return False

        results = await asyncio.gather(*[_send(p) for p in prompts])
        wall_sec = round(time.perf_counter() - t0, 3)

        if use_torch_profiler_endpoints:
            r_stop = await client.post(f"{base_url}/stop_profile")
            print(f"[profile] POST /stop_profile -> HTTP {r_stop.status_code}", flush=True)
            await asyncio.sleep(2.0)

    return {
        "n_requests": len(prompts),
        "n_ok": sum(1 for ok in results if ok),
        "wall_sec": wall_sec,
    }


async def run_profile_target_async(
    target: ProfileTarget,
    output_dir: Path,
    *,
    backend: ProfileBackend = "auto",
    hardware_target: str = "A100-80GB",
    port: int = 8000,
    gpu_memory_utilization: float = 0.90,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one targeted CUDA kernel profiling capture."""
    started_at = utc_now_iso()
    cfg = WorkerConfig(
        experiment_id=target.profile_id,
        job_id="v3_kernel_profile",
        model_repo=target.model_repo,
        model_family=target.model_family,
        hardware_target=hardware_target,
        quant_format=target.quant_format,
        kv_cache_dtype=target.kv_cache_dtype,
        output_dir=output_dir,
        hf_commit_sha=target.hf_commit_sha,
        max_tokens=target.max_tokens,
        port=port,
        gpu_memory_utilization=gpu_memory_utilization,
        dry_run=dry_run,
    )

    if dry_run:
        parsed = _simulate_dry_run_profile(target)
        return {
            "profile_id": target.profile_id,
            "label": target.label,
            "model_repo": target.model_repo,
            "hf_commit_sha": target.hf_commit_sha,
            "quant_format": target.quant_format,
            "kv_cache_dtype": target.kv_cache_dtype,
            "mode": target.mode,
            "context_bucket": target.context_bucket,
            "concurrency": target.concurrency,
            "started_at_utc": started_at,
            "finished_at_utc": utc_now_iso(),
            "is_dry_run": True,
            "backend_requested": backend,
            "workload_summary": {"n_requests": target.n_requests, "n_ok": target.n_requests, "wall_sec": 1.25},
            "primary_result": parsed,
            "nsys_result": None,
            "torch_profiler_result": None,
        }

    configure_local_scratch_hf_home()
    has_nsys = shutil.which("nsys") is not None
    use_nsys = backend in ("nsys", "both") or (backend == "auto" and has_nsys)
    use_torch = backend in ("torch_profiler", "both") or (backend == "auto" and not has_nsys)
    # In "auto" mode, also enable VLLM_TORCH_PROFILER_DIR as automatic complement/fallback if nsys fails
    if backend == "auto":
        use_torch = True

    prof_dir = output_dir / "profiles" / target.profile_id
    prof_dir.mkdir(parents=True, exist_ok=True)
    torch_trace_dir = prof_dir / "torch_traces"
    torch_trace_dir.mkdir(parents=True, exist_ok=True)
    nsys_prefix = prof_dir / f"{target.profile_id}"

    help_text = _probe_vllm_supported_flags()
    vllm_cmd = build_vllm_serve_command(
        cfg,
        enable_prefix_caching=(target.mode == "warm_shared_prefix_rag"),
        supported_help_text=help_text,
    )
    launch_cmd = build_nsys_profile_command(vllm_cmd, nsys_prefix) if use_nsys else vllm_cmd

    env = os.environ.copy()
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    if use_torch:
        env["VLLM_TORCH_PROFILER_DIR"] = str(torch_trace_dir)
        env["VLLM_TORCH_PROFILER_WITH_STACK"] = "0"
        env["VLLM_TORCH_PROFILER_RECORD_SHAPES"] = "0"

    log_path = prof_dir / "vllm_profile_server.log"
    cancel = GracefulCancellation()
    cancel.install()
    base_url = f"http://127.0.0.1:{port}"
    workload_summary: dict[str, Any] = {}
    snap_info: dict[str, Any] = {}
    server_error: str | None = None

    proc: subprocess.Popen[Any] | None = None
    log_fh = open(log_path, "w", encoding="utf-8")
    try:
        print(f"[profile] Launching ({target.profile_id}): {' '.join(launch_cmd)}", flush=True)
        proc = subprocess.Popen(launch_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        healthy, err = await _wait_for_vllm_health(proc, log_path, base_url, 600.0, cancel)
        if not healthy:
            server_error = err
        else:
            snap_info = verify_hf_cache_snapshot(target.model_repo, target.hf_commit_sha)
            workload_summary = await _fire_profile_workload(
                base_url, cfg, target, use_torch_profiler_endpoints=use_torch
            )
    finally:
        # Send SIGINT first when profiling with nsys so it flushes .nsys-rep cleanly
        if proc is not None and proc.poll() is None:
            try:
                if use_nsys:
                    proc.send_signal(signal.SIGINT)
                    proc.wait(timeout=45)
                else:
                    proc.terminate()
                    proc.wait(timeout=30)
            except Exception:
                _terminate_process(proc)
        log_fh.close()
        await asyncio.sleep(3.0)

    nsys_result: dict[str, Any] | None = None
    nsys_rep = nsys_prefix.with_suffix(".nsys-rep")
    if use_nsys and nsys_rep.exists():
        csv_prefix = prof_dir / f"{target.profile_id}_stats"
        stat_proc = subprocess.run(
            [
                "nsys",
                "stats",
                "--report",
                "cuda_gpu_kern_sum",
                "--format",
                "csv",
                "--output",
                str(csv_prefix),
                str(nsys_rep),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        csv_files = sorted(prof_dir.glob("*cuda_gpu_kern_sum*.csv"))
        if csv_files:
            nsys_result = parse_nsys_cuda_gpu_kern_sum_csv(
                csv_files[0].read_text(encoding="utf-8", errors="replace")
            )
            nsys_result["nsys_csv"] = str(csv_files[0])
        elif stat_proc.stdout:
            nsys_result = parse_nsys_cuda_gpu_kern_sum_csv(stat_proc.stdout)

    torch_result: dict[str, Any] | None = None
    trace_candidates = sorted(
        [
            p
            for p in (*torch_trace_dir.rglob("*.json"), *torch_trace_dir.rglob("*.json.gz"))
            if p.name != "profile_result.json"
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if trace_candidates:
        torch_result = parse_torch_profiler_trace(trace_candidates[0])

    primary = nsys_result if (nsys_result and nsys_result["total_cuda_kernel_ms"] > 0) else torch_result
    return {
        "profile_id": target.profile_id,
        "label": target.label,
        "model_repo": target.model_repo,
        "hf_commit_sha": target.hf_commit_sha,
        "quant_format": target.quant_format,
        "kv_cache_dtype": target.kv_cache_dtype,
        "mode": target.mode,
        "context_bucket": target.context_bucket,
        "concurrency": target.concurrency,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now_iso(),
        "is_dry_run": False,
        "backend_requested": backend,
        "launch_cmd": launch_cmd,
        "server_error": server_error,
        "snapshot_provenance": snap_info,
        "workload_summary": workload_summary,
        "primary_result": primary,
        "nsys_result": nsys_result,
        "torch_profiler_result": torch_result,
    }


def write_kernel_profile_csv(summary_payload: dict[str, Any], csv_out: Path) -> Path:
    """Write a flat CSV table of top CUDA kernels across all profiled targets."""
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "profile_id",
        "label",
        "backend",
        "rank",
        "category",
        "kernel_name",
        "time_pct",
        "total_time_ms",
        "instances",
        "avg_us",
    ]
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for prof in summary_payload.get("profiles", []):
            primary = prof.get("primary_result") or {}
            backend = primary.get("backend", "none")
            for rank, k in enumerate(primary.get("top_kernels", []), start=1):
                writer.writerow(
                    {
                        "profile_id": prof["profile_id"],
                        "label": prof["label"],
                        "backend": backend,
                        "rank": rank,
                        "category": k["category"],
                        "kernel_name": k["kernel_name"],
                        "time_pct": k["time_pct"],
                        "total_time_ms": k["total_time_ms"],
                        "instances": k["instances"],
                        "avg_us": k["avg_us"],
                    }
                )
    return csv_out


def run_kernel_profiling(
    output_dir: Path,
    summary_out: Path,
    *,
    csv_out: Path | None = None,
    backend: ProfileBackend = "auto",
    profile_suite: Literal["a100", "stage2_a100", "stage2_h100", "stage2_g4", "g4", "all"] = "a100",
    hardware_target: str | None = None,
    target_ids: set[str] | None = None,
    model_registry_path: Path | None = None,
    dry_run: bool = False,
    resume: bool = True,
    on_target_complete: Callable[[str, Path], None] | None = None,
) -> dict[str, Any]:
    """Run all selected CUDA kernel profile captures and write JSON + CSV summaries."""
    shas: dict[str, str | None] = {}
    if model_registry_path and model_registry_path.exists():
        reg = json.loads(model_registry_path.read_text(encoding="utf-8"))
        shas = {m["repo_id"]: m.get("sha") for m in reg.get("models", [])}

    if profile_suite == "g4":
        targets = g4_profile_targets(shas)
        hw = hardware_target or "G4-Blackwell-96GB"
    elif profile_suite == "stage2_g4":
        targets = stage2_g4_profile_targets(shas)
        hw = hardware_target or "G4-Blackwell-96GB"
    elif profile_suite == "stage2_h100":
        targets = stage2_h100_profile_targets(shas)
        hw = hardware_target or "H100-80GB"
    elif profile_suite == "stage2_a100":
        targets = stage2_a100_profile_targets(shas)
        hw = hardware_target or "A100-80GB"
    elif profile_suite == "all":
        targets = [
            *default_profile_targets(shas),
            *stage2_a100_profile_targets(shas),
            *stage2_h100_profile_targets(shas),
            *stage2_g4_profile_targets(shas),
            *g4_profile_targets(shas),
        ]
        hw = hardware_target or "A100-80GB"
    else:
        targets = default_profile_targets(shas)
        hw = hardware_target or "A100-80GB"
    if target_ids:
        targets = [t for t in targets if t.profile_id in target_ids]

    if csv_out is None:
        csv_out = summary_out.with_suffix(".csv")

    env_manifest = capture_environment_manifest(hw, dry_run=dry_run)
    results: list[dict[str, Any]] = []
    for t in targets:
        per_target_json = output_dir / "profiles" / t.profile_id / "profile_result.json"
        if resume and per_target_json.is_file():
            try:
                saved = json.loads(per_target_json.read_text(encoding="utf-8"))
                saved_ms = ((saved.get("primary_result") or {}).get("total_cuda_kernel_ms") or 0.0)
                if bool(saved.get("is_dry_run")) == dry_run and saved_ms > 0:
                    print(f"[profile] SKIP already-completed target {t.profile_id}", flush=True)
                    results.append(saved)
                    continue
            except Exception:
                pass

        res = asyncio.run(
            run_profile_target_async(
                t,
                output_dir=output_dir,
                backend=backend,
                hardware_target=hw,
                dry_run=dry_run,
            )
        )
        atomic_write_json(per_target_json, res)
        results.append(res)

        payload_inc = {
            "generated_at_utc": utc_now_iso(),
            "is_dry_run": dry_run,
            "backend_requested": backend,
            "profile_suite": profile_suite,
            "hardware_target": hw,
            "environment": env_manifest.model_dump(),
            "profiles": results,
        }
        atomic_write_json(summary_out, payload_inc)
        write_kernel_profile_csv(payload_inc, csv_out)
        if on_target_complete is not None:
            on_target_complete(t.profile_id, output_dir)

    payload = {
        "generated_at_utc": utc_now_iso(),
        "is_dry_run": dry_run,
        "backend_requested": backend,
        "profile_suite": profile_suite,
        "hardware_target": hw,
        "environment": env_manifest.model_dump(),
        "profiles": results,
    }
    atomic_write_json(summary_out, payload)
    write_kernel_profile_csv(payload, csv_out)
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run targeted CUDA kernel profiling for vLLM V3 breakpoints.")
    p.add_argument("--output-dir", type=Path, default=Path("data/results_v3"))
    p.add_argument("--summary-out", type=Path, default=Path("reports/kernel_profile_v3.json"))
    p.add_argument("--csv-out", type=Path, default=None)
    p.add_argument("--backend", choices=["auto", "nsys", "torch_profiler", "both"], default="auto")
    p.add_argument("--profile-suite", choices=["a100", "stage2_a100", "stage2_h100", "stage2_g4", "g4", "all"], default="a100")
    p.add_argument("--hardware-target", default=None)
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--model-registry", type=Path, default=Path("reports/model_registry.json"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    out = run_kernel_profiling(
        output_dir=args.output_dir,
        summary_out=args.summary_out,
        csv_out=args.csv_out,
        backend=args.backend,
        profile_suite=args.profile_suite,
        hardware_target=args.hardware_target,
        target_ids=set(args.targets) if args.targets else None,
        model_registry_path=args.model_registry,
        dry_run=args.dry_run,
    )
    print(json.dumps({"n_profiles": len(out["profiles"]), "is_dry_run": out["is_dry_run"], "summary_out": str(args.summary_out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
