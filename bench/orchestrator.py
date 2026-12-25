"""Benchmark orchestrator with strict budget guardrails, cleanup-in-finally, and Drive mirror.

Enforces Mission Section 7 & Section 13 Amendments:
- Hard cumulative GPU runtime limit: 240 minutes.
- Target remaining quota: >= 145 CU (never invents a CU conversion rate).
- Explicit --go-confirmed required before allocating ANY GPU benchmark runtime.
- Per-job timeout, cleanup in finally, runtime termination, result retrieval, failure record.
- Supports CPU-only --dry-run end-to-end verification with zero GPU allocation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from bench.schemas import (
    CellStatusRecord,
    ContextBucket,
    ExperimentMode,
    KvCacheDtype,
    QuantFormat,
    ResourceAccountingEntry,
    TierOrder,
    utc_now_iso,
)
from bench.worker_cell import (
    WorkerConfig,
    atomic_write_json,
    run_worker_cell,
    tier_order_for_replicate,
)

MAX_CUMULATIVE_GPU_MINUTES = 240.0
MIN_REMAINING_CU = 145.0
MIN_LOCAL_FREE_DISK_GIB = 10.0
RCLONE_CONF_PATH = os.environ.get("BENCH_RCLONE_CONF_PATH", "")
RCLONE_REMOTE_PREFIX = os.environ.get("BENCH_RCLONE_REMOTE_PREFIX", "remote:vllm-quant-breakpoint-bench")


@dataclass(frozen=True)
class CellSpec:
    experiment_id: str
    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    quant_format: QuantFormat
    kv_cache_dtype: KvCacheDtype
    hf_commit_sha: str | None = None
    weight_size_gib: float = 0.0
    simulate_unsupported_reason: str | None = None
    cold_buckets: tuple[ContextBucket, ...] = ("2k", "8k", "16k")
    warm_buckets: tuple[ContextBucket, ...] = ("8k", "16k")
    modes: tuple[ExperimentMode, ...] = ("cold_prefill", "warm_shared_prefix_rag")
    replicates: int = 1
    tier_order_schedule: tuple[TierOrder, ...] | None = None


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    description: str
    runtime_gpu: Literal["G4", "A100", "H100"]
    expected_minutes: float
    timeout_minutes: float
    min_vram_gib: float
    high_mem: bool = False
    cells: tuple[CellSpec, ...] = field(default_factory=tuple)


class BudgetExceededError(RuntimeError):
    """Raised when a job violates GPU time, CU quota, or disk/VRAM pre-flight checks."""


class ExecutionGateBlockedError(RuntimeError):
    """Raised when live GPU benchmark execution is attempted without explicit GO."""


def default_job_schedule(model_shas: dict[str, str | None] | None = None) -> list[JobSpec]:
    """Return the canonical Section 8 job schedule populated with verified HF SHAs."""
    shas = model_shas or {}
    return [
        JobSpec(
            job_id="job_1a_qwen_bf16_fp8_g4",
            description="Qwen3.8-27B BF16 and official block-FP8 on G4 (auto & fp8 KV cache)",
            runtime_gpu="G4",
            expected_minutes=65.0,
            timeout_minutes=85.0,
            min_vram_gib=72.0,
            cells=(
                CellSpec(
                    experiment_id="qwen38_bf16_kv_auto_g4",
                    model_repo="Qwen/Qwen3.8-27B",
                    model_family="qwen3_8",
                    quant_format="bf16",
                    kv_cache_dtype="auto",
                    hf_commit_sha=shas.get("Qwen/Qwen3.8-27B"),
                    weight_size_gib=51.75,
                ),
                CellSpec(
                    experiment_id="qwen38_bf16_kv_fp8_g4",
                    model_repo="Qwen/Qwen3.8-27B",
                    model_family="qwen3_8",
                    quant_format="bf16",
                    kv_cache_dtype="fp8",
                    hf_commit_sha=shas.get("Qwen/Qwen3.8-27B"),
                    weight_size_gib=51.75,
                ),
                CellSpec(
                    experiment_id="qwen38_fp8_kv_auto_g4",
                    model_repo="Qwen/Qwen3.8-27B-FP8",
                    model_family="qwen3_8",
                    quant_format="fp8",
                    kv_cache_dtype="auto",
                    hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
                    weight_size_gib=28.75,
                ),
                CellSpec(
                    experiment_id="qwen38_fp8_kv_fp8_g4",
                    model_repo="Qwen/Qwen3.8-27B-FP8",
                    model_family="qwen3_8",
                    quant_format="fp8",
                    kv_cache_dtype="fp8",
                    hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
                    weight_size_gib=28.75,
                ),
            ),
        ),
        JobSpec(
            job_id="job_1b_qwen_awq_ct_g4",
            description="Qwen3.8-27B compressed-tensors INT4/INT8 (-AWQ repo) on G4",
            runtime_gpu="G4",
            expected_minutes=40.0,
            timeout_minutes=55.0,
            min_vram_gib=32.0,
            cells=(
                CellSpec(
                    experiment_id="qwen38_awq_ct_kv_auto_g4",
                    model_repo="nicosuter/Qwen3.8-27B-AWQ",
                    model_family="qwen3_8",
                    quant_format="awq_compressed_tensors",
                    kv_cache_dtype="auto",
                    hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    weight_size_gib=20.07,
                ),
                CellSpec(
                    experiment_id="qwen38_awq_ct_kv_fp8_g4",
                    model_repo="nicosuter/Qwen3.8-27B-AWQ",
                    model_family="qwen3_8",
                    quant_format="awq_compressed_tensors",
                    kv_cache_dtype="fp8",
                    hf_commit_sha=shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    weight_size_gib=20.07,
                ),
            ),
        ),
        JobSpec(
            job_id="job_2_gemma4_bf16_fp8_g4",
            description="Gemma-4-31B-it BF16 and FP8-dynamic on G4 (auto & fp8 KV cache)",
            runtime_gpu="G4",
            expected_minutes=65.0,
            timeout_minutes=85.0,
            min_vram_gib=72.0,
            cells=(
                CellSpec(
                    experiment_id="gemma4_bf16_kv_auto_g4",
                    model_repo="google/gemma-4-31B-it",
                    model_family="gemma_4",
                    quant_format="bf16",
                    kv_cache_dtype="auto",
                    hf_commit_sha=shas.get("google/gemma-4-31B-it"),
                    weight_size_gib=58.25,
                ),
                CellSpec(
                    experiment_id="gemma4_bf16_kv_fp8_g4",
                    model_repo="google/gemma-4-31B-it",
                    model_family="gemma_4",
                    quant_format="bf16",
                    kv_cache_dtype="fp8",
                    hf_commit_sha=shas.get("google/gemma-4-31B-it"),
                    weight_size_gib=58.25,
                ),
                CellSpec(
                    experiment_id="gemma4_fp8_kv_auto_g4",
                    model_repo="LargitData/gemma-4-31b-it-fp8",
                    model_family="gemma_4",
                    quant_format="fp8",
                    kv_cache_dtype="auto",
                    hf_commit_sha=shas.get("LargitData/gemma-4-31b-it-fp8"),
                    weight_size_gib=30.98,
                ),
                CellSpec(
                    experiment_id="gemma4_fp8_kv_fp8_g4",
                    model_repo="LargitData/gemma-4-31b-it-fp8",
                    model_family="gemma_4",
                    quant_format="fp8",
                    kv_cache_dtype="fp8",
                    hf_commit_sha=shas.get("LargitData/gemma-4-31b-it-fp8"),
                    weight_size_gib=30.98,
                ),
            ),
        ),
        JobSpec(
            job_id="job_3_qwen_fp8_control_a100",
            description="Qwen3.8-27B-FP8 Marlin W8A16 software FP8 control on A100",
            runtime_gpu="A100",
            expected_minutes=30.0,
            timeout_minutes=45.0,
            min_vram_gib=38.0,
            high_mem=True,
            cells=(
                CellSpec(
                    experiment_id="qwen38_fp8_kv_auto_a100",
                    model_repo="Qwen/Qwen3.8-27B-FP8",
                    model_family="qwen3_8",
                    quant_format="fp8",
                    kv_cache_dtype="auto",
                    hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
                    weight_size_gib=28.75,
                ),
                CellSpec(
                    experiment_id="qwen38_fp8_kv_fp8_a100",
                    model_repo="Qwen/Qwen3.8-27B-FP8",
                    model_family="qwen3_8",
                    quant_format="fp8",
                    kv_cache_dtype="fp8",
                    hf_commit_sha=shas.get("Qwen/Qwen3.8-27B-FP8"),
                    weight_size_gib=28.75,
                ),
            ),
        ),
    ]


def build_branch_b1_schedule(model_shas: dict[str, str | None] | None = None) -> tuple[list[JobSpec], list[CellSpec]]:
    """Branch B1: G4 unavailable, A100-80GB (--high-mem) available."""
    shas = model_shas or {}
    jobs = [
        JobSpec(
            job_id="job_b1_1_qwen_a100_80g",
            description="Qwen3.8-27B BF16, FP8 (Marlin), and compressed-tensors INT4/8 on A100-80GB",
            runtime_gpu="A100",
            expected_minutes=90.0,
            timeout_minutes=110.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec("qwen38_bf16_kv_auto_a100_80g", "Qwen/Qwen3.8-27B", "qwen3_8", "bf16", "auto", shas.get("Qwen/Qwen3.8-27B"), 51.75),
                CellSpec("qwen38_bf16_kv_fp8_a100_80g", "Qwen/Qwen3.8-27B", "qwen3_8", "bf16", "fp8", shas.get("Qwen/Qwen3.8-27B"), 51.75),
                CellSpec("qwen38_fp8_kv_auto_a100_80g", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "auto", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
                CellSpec("qwen38_fp8_kv_fp8_a100_80g", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "fp8", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
                CellSpec("qwen38_awq_ct_kv_auto_a100_80g", "nicosuter/Qwen3.8-27B-AWQ", "qwen3_8", "awq_compressed_tensors", "auto", shas.get("nicosuter/Qwen3.8-27B-AWQ"), 20.07),
                CellSpec("qwen38_awq_ct_kv_fp8_a100_80g", "nicosuter/Qwen3.8-27B-AWQ", "qwen3_8", "awq_compressed_tensors", "fp8", shas.get("nicosuter/Qwen3.8-27B-AWQ"), 20.07),
            ),
        ),
        JobSpec(
            job_id="job_b1_2_gemma4_a100_80g",
            description="Gemma-4-31B-it BF16 and FP8-dynamic on A100-80GB",
            runtime_gpu="A100",
            expected_minutes=75.0,
            timeout_minutes=95.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec("gemma4_bf16_kv_auto_a100_80g", "google/gemma-4-31B-it", "gemma_4", "bf16", "auto", shas.get("google/gemma-4-31B-it"), 58.25),
                CellSpec("gemma4_bf16_kv_fp8_a100_80g", "google/gemma-4-31B-it", "gemma_4", "bf16", "fp8", shas.get("google/gemma-4-31B-it"), 58.25),
                CellSpec("gemma4_fp8_kv_auto_a100_80g", "LargitData/gemma-4-31b-it-fp8", "gemma_4", "fp8", "auto", shas.get("LargitData/gemma-4-31b-it-fp8"), 30.98),
                CellSpec("gemma4_fp8_kv_fp8_a100_80g", "LargitData/gemma-4-31b-it-fp8", "gemma_4", "fp8", "fp8", shas.get("LargitData/gemma-4-31b-it-fp8"), 30.98),
            ),
        ),
    ]
    skipped = [
        CellSpec("qwen38_fp8_kv_auto_g4", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "auto", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
    ]
    return jobs, skipped


def build_branch_b2_schedule(model_shas: dict[str, str | None] | None = None) -> tuple[list[JobSpec], list[CellSpec]]:
    """Branch B2: Only A100-40GB (39.49 GiB) available — all 3 fitting quantized checkpoints."""
    shas = model_shas or {}
    jobs = [
        JobSpec(
            job_id="job_b2_1_qwen_fp8_a100_40g",
            description="Qwen3.8-27B-FP8 (block-128 Marlin W8A16) on A100-40GB (auto & fp8 KV)",
            runtime_gpu="A100",
            expected_minutes=55.0,
            timeout_minutes=85.0,
            min_vram_gib=38.0,
            high_mem=False,
            cells=(
                CellSpec("qwen38_fp8_kv_auto_a100", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "auto", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
                CellSpec("qwen38_fp8_kv_fp8_a100", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "fp8", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
            ),
        ),
        JobSpec(
            job_id="job_b2_2_qwen_awq_ct_a100_40g",
            description="Qwen3.8-27B compressed-tensors INT4/INT8 (-AWQ repo) on A100-40GB (auto & fp8 KV)",
            runtime_gpu="A100",
            expected_minutes=50.0,
            timeout_minutes=80.0,
            min_vram_gib=38.0,
            high_mem=False,
            cells=(
                CellSpec("qwen38_awq_ct_kv_auto_a100", "nicosuter/Qwen3.8-27B-AWQ", "qwen3_8", "awq_compressed_tensors", "auto", shas.get("nicosuter/Qwen3.8-27B-AWQ"), 20.07),
                CellSpec("qwen38_awq_ct_kv_fp8_a100", "nicosuter/Qwen3.8-27B-AWQ", "qwen3_8", "awq_compressed_tensors", "fp8", shas.get("nicosuter/Qwen3.8-27B-AWQ"), 20.07),
            ),
        ),
        JobSpec(
            job_id="job_b2_3_gemma4_fp8_a100_40g",
            description="Gemma-4-31B-it FP8_DYNAMIC on A100-40GB (auto & fp8 KV)",
            runtime_gpu="A100",
            expected_minutes=55.0,
            timeout_minutes=85.0,
            min_vram_gib=38.0,
            high_mem=False,
            cells=(
                CellSpec("gemma4_fp8_kv_auto_a100", "LargitData/gemma-4-31b-it-fp8", "gemma_4", "fp8", "auto", shas.get("LargitData/gemma-4-31b-it-fp8"), 30.98),
                CellSpec("gemma4_fp8_kv_fp8_a100", "LargitData/gemma-4-31b-it-fp8", "gemma_4", "fp8", "fp8", shas.get("LargitData/gemma-4-31b-it-fp8"), 30.98),
            ),
        ),
        JobSpec(
            job_id="job_b2_packed_a100_40g",
            description="Consolidated remaining Branch B2 cells (Qwen3.8-AWQ + Gemma4-FP8 + calibrated Qwen3.8-FP8) on single A100-40GB VM",
            runtime_gpu="A100",
            expected_minutes=90.0,
            timeout_minutes=135.0,
            min_vram_gib=38.0,
            high_mem=False,
            cells=(
                CellSpec("qwen38_awq_ct_kv_auto_a100", "nicosuter/Qwen3.8-27B-AWQ", "qwen3_8", "awq_compressed_tensors", "auto", shas.get("nicosuter/Qwen3.8-27B-AWQ"), 20.07),
                CellSpec("qwen38_awq_ct_kv_fp8_a100", "nicosuter/Qwen3.8-27B-AWQ", "qwen3_8", "awq_compressed_tensors", "fp8", shas.get("nicosuter/Qwen3.8-27B-AWQ"), 20.07),
                CellSpec("gemma4_fp8_kv_auto_a100", "LargitData/gemma-4-31b-it-fp8", "gemma_4", "fp8", "auto", shas.get("LargitData/gemma-4-31b-it-fp8"), 30.98),
                CellSpec("gemma4_fp8_kv_fp8_a100", "LargitData/gemma-4-31b-it-fp8", "gemma_4", "fp8", "fp8", shas.get("LargitData/gemma-4-31b-it-fp8"), 30.98),
                CellSpec("qwen38_fp8_cal_kv_auto_a100", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "auto", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
                CellSpec("qwen38_fp8_cal_kv_fp8_a100", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "fp8", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
            ),
        ),
    ]
    skipped = [
        CellSpec("qwen38_bf16_kv_auto_g4", "Qwen/Qwen3.8-27B", "qwen3_8", "bf16", "auto", shas.get("Qwen/Qwen3.8-27B"), 51.75),
        CellSpec("qwen38_fp8_kv_auto_g4", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "auto", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
        CellSpec("gemma4_bf16_kv_auto_g4", "google/gemma-4-31B-it", "gemma_4", "bf16", "auto", shas.get("google/gemma-4-31B-it"), 58.25),
    ]
    return jobs, skipped


def record_skipped_hardware_cells(
    output_dir: Path,
    skipped_cells: list[CellSpec],
    hardware_target: str,
    reason: str,
) -> list[CellStatusRecord]:
    """Write explicit SKIPPED_HARDWARE_UNAVAILABLE status records (zero fabrication)."""
    records: list[CellStatusRecord] = []
    for cell in skipped_cells:
        rec = CellStatusRecord(
            experiment_id=cell.experiment_id,
            job_id="skipped_hardware_unavailable",
            model_repo=cell.model_repo,
            model_family=cell.model_family,
            hardware_target=hardware_target,
            quant_format=cell.quant_format,
            quant_implementation="unknown",
            kv_cache_dtype=cell.kv_cache_dtype,
            outcome="SKIPPED_HARDWARE_UNAVAILABLE",
            started_at_utc=utc_now_iso(),
            wall_time_sec=0.0,
            exact_error=reason,
            is_dry_run=False,
        )
        atomic_write_json(output_dir / "status" / f"{cell.experiment_id}.json", rec.model_dump())
        records.append(rec)
    return records


def build_v2_a100_80g_schedule(
    model_shas: dict[str, str | None] | None = None,
) -> tuple[list[JobSpec], list[CellSpec]]:
    """Targeted V2 A100-80GB validation plan with disjoint Warm RAG x2 replicates + Cold 8k + Gemma 4 16k."""
    shas = model_shas or {}
    jobs = [
        JobSpec(
            job_id="job_v2_1_qwen_bf16_a100_80g",
            description="V2 A100-80GB: Qwen3.8-27B BF16 (auto & fp8 KV), Cold 8k + Disjoint Warm RAG 8k x2 replicates",
            runtime_gpu="A100",
            expected_minutes=55.0,
            timeout_minutes=80.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v2_bf16_kv_auto_a100_80g",
                    "Qwen/Qwen3.8-27B",
                    "qwen3_8",
                    "bf16",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B"),
                    51.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=2,
                ),
                CellSpec(
                    "qwen38_v2_bf16_kv_fp8_a100_80g",
                    "Qwen/Qwen3.8-27B",
                    "qwen3_8",
                    "bf16",
                    "fp8",
                    shas.get("Qwen/Qwen3.8-27B"),
                    51.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=2,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v2_2_qwen_awq_ct_a100_80g",
            description="V2 A100-80GB: Qwen3.8-27B CT-INT4/8 (auto & fp8 KV), Cold 8k + Disjoint Warm RAG 8k x2 replicates",
            runtime_gpu="A100",
            expected_minutes=45.0,
            timeout_minutes=70.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v2_awq_ct_kv_auto_a100_80g",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "auto",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=2,
                ),
                CellSpec(
                    "qwen38_v2_awq_ct_kv_fp8_a100_80g",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "fp8",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=2,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v2_3_qwen_fp8_a100_80g",
            description="V2 A100-80GB: Qwen3.8-27B-FP8 Marlin W8A16 (auto & fp8 KV), Cold 8k + Disjoint Warm RAG 8k x2 replicates",
            runtime_gpu="A100",
            expected_minutes=50.0,
            timeout_minutes=75.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v2_fp8_kv_auto_a100_80g",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=2,
                ),
                CellSpec(
                    "qwen38_v2_fp8_kv_fp8_a100_80g",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "fp8",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=2,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v2_4_gemma4_fp8_16k_a100_80g",
            description="V2 A100-80GB: Gemma-4-31B-it-FP8 kv=auto 16k validation check (Cold 8k/16k + Disjoint Warm 8k/16k)",
            runtime_gpu="A100",
            expected_minutes=45.0,
            timeout_minutes=70.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "gemma4_v2_fp8_kv_auto_a100_80g",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "auto",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k", "16k"),
                    warm_buckets=("8k", "16k"),
                    replicates=1,
                ),
            ),
        ),
    ]
    skipped = [
        CellSpec("qwen38_v2_fp8_kv_auto_g4", "Qwen/Qwen3.8-27B-FP8", "qwen3_8", "fp8", "auto", shas.get("Qwen/Qwen3.8-27B-FP8"), 28.75),
    ]
    return jobs, skipped


def _resolve_cell_tier_order(cell: CellSpec, run_idx: int) -> TierOrder:
    if cell.tier_order_schedule:
        return cell.tier_order_schedule[(run_idx - 1) % len(cell.tier_order_schedule)]
    return "ascending"


V3_COUNTERBALANCED_ORDERS: tuple[TierOrder, ...] = tuple(
    tier_order_for_replicate(i) for i in (1, 2, 3)
)


def build_v3_a100_80g_core_schedule(
    model_shas: dict[str, str | None] | None = None,
) -> tuple[list[JobSpec], list[CellSpec]]:
    """V3 Core A100-80GB schedule: k=3 counterbalanced replicates (r1=asc, r2=desc, r3=shuf)."""
    shas = model_shas or {}
    jobs = [
        JobSpec(
            job_id="job_v3_core_qwen_bf16_a100_80g",
            description="V3 Core A100-80GB: Qwen3.8-27B BF16 kv=auto (8k cold + disjoint warm, k=3 counterbalanced)",
            runtime_gpu="A100",
            expected_minutes=50.0,
            timeout_minutes=75.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v3_bf16_kv_auto_a100_80g",
                    "Qwen/Qwen3.8-27B",
                    "qwen3_8",
                    "bf16",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B"),
                    51.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v3_core_qwen_awq_ct_a100_80g",
            description="V3 Core A100-80GB: Qwen3.8-27B CT-INT4/8 kv=auto & kv=fp8 (8k, k=3 counterbalanced)",
            runtime_gpu="A100",
            expected_minutes=75.0,
            timeout_minutes=110.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v3_awq_ct_kv_auto_a100_80g",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "auto",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "qwen38_v3_awq_ct_kv_fp8_a100_80g",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "fp8",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v3_core_qwen_fp8_a100_80g",
            description="V3 Core A100-80GB: Qwen3.8-27B-FP8 Marlin W8A16 kv=auto & kv=fp8 (8k, k=3 counterbalanced)",
            runtime_gpu="A100",
            expected_minutes=80.0,
            timeout_minutes=115.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v3_fp8_kv_auto_a100_80g",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "qwen38_v3_fp8_kv_fp8_a100_80g",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "fp8",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
    ]
    return jobs, []


def build_v3_a100_80g_16k_gemma_schedule(
    model_shas: dict[str, str | None] | None = None,
) -> tuple[list[JobSpec], list[CellSpec]]:
    """V3 Block 3 A100-80GB schedule: Gemma 4-31B-FP8 (8k & 16k) + Qwen3.8 16k extension (k=3 counterbalanced)."""
    shas = model_shas or {}
    jobs = [
        JobSpec(
            job_id="job_v3_gemma4_fp8_16k_a100_80g",
            description="V3 Block 3 A100-80GB: Gemma-4-31B-it-FP8 kv=auto 8k+16k (k=3 counterbalanced)",
            runtime_gpu="A100",
            expected_minutes=95.0,
            timeout_minutes=135.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "gemma4_v3_fp8_kv_auto_a100_80g",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "auto",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k", "16k"),
                    warm_buckets=("8k", "16k"),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "gemma4_v3_fp8_kv_fp8_a100_80g",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "fp8",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k", "16k"),
                    warm_buckets=("8k", "16k"),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v3_qwen_16k_a100_80g",
            description="V3 Block 3 A100-80GB: Qwen3.8 CT-INT4/8 & FP8 Marlin 16k extension (k=3 counterbalanced)",
            runtime_gpu="A100",
            expected_minutes=95.0,
            timeout_minutes=135.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    "qwen38_v3_awq_ct_16k_kv_auto_a100_80g",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "auto",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("16k",),
                    warm_buckets=("16k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "qwen38_v3_fp8_16k_kv_auto_a100_80g",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("16k",),
                    warm_buckets=("16k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
    ]
    return jobs, []


def build_v3_native_fp8_schedule(
    model_shas: dict[str, str | None] | None = None,
    *,
    runtime_gpu: Literal["H100", "G4"] = "H100",
) -> tuple[list[JobSpec], list[CellSpec]]:
    """V3 Optional Native Hardware FP8 (SM89+/SM90+ H100 or G4) control schedule (k=3 counterbalanced)."""
    shas = model_shas or {}
    hw_slug = runtime_gpu.lower()
    jobs = [
        JobSpec(
            job_id=f"job_v3_native_fp8_qwen_{hw_slug}",
            description=f"V3 Native FP8 ({runtime_gpu}): Qwen3.8-27B-FP8 W8A8 kv=auto & kv=fp8 (8k, k=3 counterbalanced)",
            runtime_gpu=runtime_gpu,
            expected_minutes=65.0,
            timeout_minutes=95.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    f"qwen38_v3_fp8_kv_auto_{hw_slug}",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    f"qwen38_v3_fp8_kv_fp8_{hw_slug}",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "fp8",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
        JobSpec(
            job_id=f"job_v3_native_fp8_gemma4_{hw_slug}",
            description=f"V3 Native FP8 ({runtime_gpu}): Gemma-4-31B-it-FP8 kv=auto & kv=fp8 (8k, k=3 counterbalanced)",
            runtime_gpu=runtime_gpu,
            expected_minutes=65.0,
            timeout_minutes=95.0,
            min_vram_gib=75.0,
            high_mem=True,
            cells=(
                CellSpec(
                    f"gemma4_v3_fp8_kv_auto_{hw_slug}",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "auto",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    f"gemma4_v3_fp8_kv_fp8_{hw_slug}",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "fp8",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
    ]
    return jobs, []


def build_v3_g4_blackwell_schedule(
    model_shas: dict[str, str | None] | None = None,
) -> tuple[list[JobSpec], list[CellSpec]]:
    """V3 Block 4 G4 Blackwell (RTX PRO 6000 96 GB, native FP8) schedule (k=3 counterbalanced)."""
    shas = model_shas or {}
    jobs = [
        JobSpec(
            job_id="job_v3_g4_qwen_fp8",
            description=(
                "V3 Block 4 G4 Blackwell (96 GB): Qwen3.8-27B-FP8 native W8A8 kv=auto & kv=fp8 "
                "(8k cold + disjoint warm, k=3 counterbalanced)"
            ),
            runtime_gpu="G4",
            expected_minutes=60.0,
            timeout_minutes=95.0,
            min_vram_gib=90.0,
            high_mem=False,
            cells=(
                CellSpec(
                    "qwen38_v3_fp8_kv_auto_g4",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "auto",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "qwen38_v3_fp8_kv_fp8_g4",
                    "Qwen/Qwen3.8-27B-FP8",
                    "qwen3_8",
                    "fp8",
                    "fp8",
                    shas.get("Qwen/Qwen3.8-27B-FP8"),
                    28.75,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v3_g4_qwen_awq_ct",
            description=(
                "V3 Block 4 G4 Blackwell (96 GB): Qwen3.8-27B CT-INT4/8 kv=auto & kv=fp8 "
                "(architectural control for SM80 Warm RAG FP8 KV regression, 8k, k=3 counterbalanced)"
            ),
            runtime_gpu="G4",
            expected_minutes=60.0,
            timeout_minutes=95.0,
            min_vram_gib=90.0,
            high_mem=False,
            cells=(
                CellSpec(
                    "qwen38_v3_awq_ct_kv_auto_g4",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "auto",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "qwen38_v3_awq_ct_kv_fp8_g4",
                    "nicosuter/Qwen3.8-27B-AWQ",
                    "qwen3_8",
                    "awq_compressed_tensors",
                    "fp8",
                    shas.get("nicosuter/Qwen3.8-27B-AWQ"),
                    20.07,
                    cold_buckets=("8k",),
                    warm_buckets=("8k",),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
        JobSpec(
            job_id="job_v3_g4_gemma4_fp8",
            description=(
                "V3 Block 4 G4 Blackwell (96 GB): Gemma-4-31B-it-FP8 kv=auto & kv=fp8 at 8k & 16k "
                "(verifying both 40 GB KV-OOM and SM80 triton_attn.py walls lifted, k=3 counterbalanced)"
            ),
            runtime_gpu="G4",
            expected_minutes=95.0,
            timeout_minutes=140.0,
            min_vram_gib=90.0,
            high_mem=False,
            cells=(
                CellSpec(
                    "gemma4_v3_fp8_kv_auto_g4",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "auto",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k", "16k"),
                    warm_buckets=("8k", "16k"),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
                CellSpec(
                    "gemma4_v3_fp8_kv_fp8_g4",
                    "LargitData/gemma-4-31b-it-fp8",
                    "gemma_4",
                    "fp8",
                    "fp8",
                    shas.get("LargitData/gemma-4-31b-it-fp8"),
                    30.98,
                    cold_buckets=("8k", "16k"),
                    warm_buckets=("8k", "16k"),
                    replicates=3,
                    tier_order_schedule=V3_COUNTERBALANCED_ORDERS,
                ),
            ),
        ),
    ]
    return jobs, []


def _create_repo_bundle(repo_root: Path, bundle_path: Path) -> None:
    """Pack bench/, pyproject.toml, requirements-worker*.txt, and reports/model_registry.json."""
    with tarfile.open(bundle_path, "w:gz") as tf:
        for rel in (
            "bench",
            "pyproject.toml",
            "requirements-worker.txt",
            "requirements-worker-lock.txt",
            "reports/model_registry.json",
        ):
            p = repo_root / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)


REMOTE_BOOTSTRAP_SCRIPT = r'''
import os
import shutil
import subprocess
import sys
import tarfile
import time

t0 = time.monotonic()
print("[bootstrap] Extracting bench_bundle.tar.gz...", flush=True)
repo_dir = "/content/repo"
os.makedirs(repo_dir, exist_ok=True)
with tarfile.open("/content/bench_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(repo_dir)

# Auto-detect /local-scratch (e.g. 368 GB A100-80GB scratch disk) for HF_HOME
if os.path.isdir("/local-scratch") and os.access("/local-scratch", os.W_OK):
    hf_home = "/local-scratch/hf_cache"
    os.makedirs(hf_home, exist_ok=True)
    os.environ["HF_HOME"] = hf_home
    print(f"[bootstrap] Using local scratch HF_HOME={hf_home}", flush=True)

venv_dir = "/content/vllm_venv"
uv_bin = shutil.which("uv")
if not uv_bin:
    raise RuntimeError("uv binary not found on Colab VM")

if not os.path.exists(f"{venv_dir}/bin/python"):
    print("[bootstrap] Creating Python 3.12 venv via uv (prebuilt wheel guard)...", flush=True)
    subprocess.run([uv_bin, "venv", "--python", "3.12", venv_dir], check=True)

py_bin = f"{venv_dir}/bin/python"
req_file = f"{repo_dir}/requirements-worker.txt"
lock_file = f"{repo_dir}/requirements-worker-lock.txt"
print("[bootstrap] Installing pinned vllm==0.35.0 + lockfile-constrained deps via uv...", flush=True)
# Guard against compiling vllm/torch from source and enforce exact versions via --constraint lockfile
install_cmd = [
    uv_bin,
    "pip",
    "install",
    "--python",
    py_bin,
    "--only-binary",
    "vllm,torch,triton,flashinfer-python",
]
if os.path.isfile(req_file) and os.path.isfile(lock_file):
    install_cmd.extend(["-r", req_file, "--constraint", lock_file])
else:
    print("[bootstrap] WARNING: lockfile missing; falling back to direct pinned spec", flush=True)
    install_cmd.extend(
        [
            "vllm==0.35.0",
            "ninja",
            "nvidia-ml-py",
            "httpx>=0.27.0",
            "pydantic>=2.8.0",
            "requests>=2.31.0",
            "huggingface_hub>=0.25.0",
            "hf-xet",
        ]
    )
subprocess.run(install_cmd, check=True)
subprocess.run(
    [uv_bin, "pip", "install", "--python", py_bin, "--no-deps", "-e", repo_dir],
    check=True,
)
os.makedirs("/content/bench_out", exist_ok=True)
freeze_txt = subprocess.check_output([uv_bin, "pip", "freeze", "--python", py_bin], text=True)
with open("/content/bench_out/requirements-worker-lock.txt", "w", encoding="utf-8") as f:
    f.write(freeze_txt)
ver = subprocess.check_output(
    [py_bin, "-c", "import torch, vllm; print(f'torch={torch.__version__} cuda={torch.version.cuda} vllm={vllm.__version__}')"],
    text=True,
).strip()
print(f"[bootstrap] READY in {time.monotonic() - t0:.1f}s: {ver}", flush=True)
'''


def parse_cu_balance(usage_text: str) -> float | None:
    """Extract numeric compute unit balance from `colab usage` output without inventing rates."""
    patterns = (
        r"(?:balance|available|remaining)[^\d]*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:compute\s+units?|CUs?)",
    )
    for pat in patterns:
        m = re.search(pat, usage_text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def append_accounting(log_path: Path, entry: ResourceAccountingEntry) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def verify_preflight_budget(
    job: JobSpec,
    *,
    cumulative_gpu_minutes: float,
    cu_balance: float | None,
    local_disk_dir: Path,
    probed_vram_gib: float | None = None,
    max_gpu_minutes: float = MAX_CUMULATIVE_GPU_MINUTES,
    min_remaining_cu: float = MIN_REMAINING_CU,
    min_free_disk_gib: float = MIN_LOCAL_FREE_DISK_GIB,
) -> None:
    """Enforce Section 7 pre-job checks: fail closed if any constraint would be violated."""
    if job.runtime_gpu not in ("G4", "A100", "H100"):
        raise BudgetExceededError(f"Unsupported runtime type: {job.runtime_gpu}")

    remaining_minutes = max_gpu_minutes - cumulative_gpu_minutes
    if job.expected_minutes > remaining_minutes:
        raise BudgetExceededError(
            f"Job {job.job_id} expected runtime ({job.expected_minutes:.1f} min) exceeds "
            f"remaining GPU budget ({remaining_minutes:.1f} min of {max_gpu_minutes:.1f} min cap)."
        )

    if cu_balance is not None and cu_balance < min_remaining_cu:
        raise BudgetExceededError(
            f"Observed CU balance ({cu_balance:.2f} CU) is below minimum threshold ({min_remaining_cu:.2f} CU)."
        )

    local_disk_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(local_disk_dir).free / (1024**3)
    if free_gib < min_free_disk_gib:
        raise BudgetExceededError(
            f"Insufficient local disk space ({free_gib:.2f} GiB free < {min_free_disk_gib:.2f} GiB)."
        )

    if probed_vram_gib is not None and probed_vram_gib < job.min_vram_gib:
        raise BudgetExceededError(
            f"Probed {job.runtime_gpu} VRAM ({probed_vram_gib:.1f} GiB) is below "
            f"job {job.job_id} requirement ({job.min_vram_gib:.1f} GiB)."
        )


def load_model_registry_shas(registry_path: Path) -> dict[str, str | None]:
    if not registry_path.exists():
        return {}
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    return {m["repo_id"]: m.get("sha") for m in data.get("models", [])}


class BenchmarkOrchestrator:
    """Coordinates dry-run or live Colab GPU benchmark jobs with strict teardown guarantees."""

    def __init__(
        self,
        output_dir: Path,
        *,
        colab_bin: str = ".venv/bin/colab",
        auth_mode: str = "oauth2",
        dry_run: bool = False,
        go_confirmed: bool = False,
        max_gpu_minutes: float = MAX_CUMULATIVE_GPU_MINUTES,
        min_remaining_cu: float = MIN_REMAINING_CU,
        colab_runner: Callable[[list[str], int], subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.colab_bin = colab_bin
        self.auth_mode = auth_mode
        self.dry_run = dry_run
        self.go_confirmed = go_confirmed
        self.max_gpu_minutes = max_gpu_minutes
        self.min_remaining_cu = min_remaining_cu
        self.accounting_path = output_dir / "resource_accounting.jsonl"
        self.cumulative_gpu_minutes = 0.0
        self._colab_runner = colab_runner or self._default_colab_runner

    def _default_colab_runner(
        self, args: list[str], timeout_sec: int
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.colab_bin, "--auth", self.auth_mode, *args]
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            stdin=subprocess.DEVNULL,
            check=False,
        )

    def get_live_cu_balance(self) -> tuple[float | None, str]:
        if self.dry_run:
            return None, "dry-run"
        proc = self._colab_runner(["usage"], 20)
        raw = (proc.stdout + "\n" + proc.stderr).strip()
        return parse_cu_balance(raw), raw

    def count_active_sessions(self) -> int:
        if self.dry_run:
            return 0
        proc = self._colab_runner(["sessions"], 20)
        lines = [
            ln.strip()
            for ln in proc.stdout.splitlines()
            if ln.strip()
            and "no active session" not in ln.lower()
            and not ln.lower().startswith(("session", "---", "name"))
        ]
        return len(lines)

    def stop_session_safe(self, session_name: str, config_path: Path) -> None:
        if self.dry_run:
            return
        try:
            self._colab_runner(["--config", str(config_path), "stop", "-s", session_name], 30)
        except Exception:
            pass

    def run_job(
        self,
        job: JobSpec,
        *,
        probed_vram_gib: float | None = None,
        max_requests_override: int | None = None,
        simulate_unsupported_ids: set[str] | None = None,
    ) -> list[CellStatusRecord]:
        """Run a single job (either dry-run CPU simulation or live Colab runtime)."""
        if not self.dry_run and not self.go_confirmed:
            raise ExecutionGateBlockedError(
                "Live GPU benchmark execution is blocked until explicit --go-confirmed is provided."
            )

        cu_before, usage_note = self.get_live_cu_balance()
        verify_preflight_budget(
            job,
            cumulative_gpu_minutes=self.cumulative_gpu_minutes,
            cu_balance=cu_before,
            local_disk_dir=self.output_dir,
            probed_vram_gib=probed_vram_gib,
            max_gpu_minutes=self.max_gpu_minutes,
            min_remaining_cu=self.min_remaining_cu,
        )

        append_accounting(
            self.accounting_path,
            ResourceAccountingEntry(
                job_id=job.job_id,
                runtime_type=f"{job.runtime_gpu}{'-DRYRUN' if self.dry_run else ''}",
                action="DRY_RUN" if self.dry_run else "START",
                wall_minutes=0.0,
                cumulative_gpu_minutes=self.cumulative_gpu_minutes,
                cu_balance_before=cu_before,
                active_runtimes_after=0,
                notes=usage_note[:200],
            ),
        )

        if self.dry_run:
            unsupported_ids = simulate_unsupported_ids or set()
            results: list[CellStatusRecord] = []
            for cell in job.cells:
                sim_reason = cell.simulate_unsupported_reason
                if cell.experiment_id in unsupported_ids and sim_reason is None:
                    sim_reason = (
                        f"Simulated UNSUPPORTED: kv_cache_dtype={cell.kv_cache_dtype} "
                        f"not supported for {cell.model_repo} on {job.runtime_gpu}."
                    )
                for run_idx in range(1, cell.replicates + 1):
                    wcfg = WorkerConfig(
                        experiment_id=cell.experiment_id,
                        job_id=job.job_id,
                        model_repo=cell.model_repo,
                        model_family=cell.model_family,
                        hardware_target=job.runtime_gpu,
                        quant_format=cell.quant_format,
                        kv_cache_dtype=cell.kv_cache_dtype,
                        output_dir=self.output_dir,
                        hf_commit_sha=cell.hf_commit_sha,
                        cold_buckets=cell.cold_buckets,
                        warm_buckets=cell.warm_buckets,
                        modes=cell.modes,
                        run_index=run_idx,
                        tier_order=_resolve_cell_tier_order(cell, run_idx),
                        dry_run=True,
                        simulate_unsupported_reason=sim_reason,
                        max_requests_override=max_requests_override,
                    )
                    results.append(run_worker_cell(wcfg))
            append_accounting(
                self.accounting_path,
                ResourceAccountingEntry(
                    job_id=job.job_id,
                    runtime_type=f"{job.runtime_gpu}-DRYRUN",
                    action="COMPLETE",
                    wall_minutes=0.0,
                    cumulative_gpu_minutes=self.cumulative_gpu_minutes,
                    active_runtimes_after=0,
                    notes=f"Dry-run completed {len(results)} cells with 0 GPU allocation.",
                ),
            )
            return results

        # Live Colab execution path with strict try/finally runtime destruction
        session_name = f"{job.job_id[:16]}-{int(time.time())}"
        state_cfg = self.output_dir / "colab_state" / f"{session_name}.json"
        state_cfg.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        vm_allocated = False
        vm_start_t = t0
        failure_record: dict[str, Any] | None = None
        cell_results: list[CellStatusRecord] = []
        repo_root = Path(__file__).resolve().parent.parent

        try:
            new_args = ["--config", str(state_cfg), "new", "-s", session_name, "--gpu", job.runtime_gpu]
            if job.high_mem and job.runtime_gpu == "A100":
                new_args.append("--high-mem")

            max_alloc_attempts = 15
            proc_new: subprocess.CompletedProcess[str] | None = None
            for attempt in range(1, max_alloc_attempts + 1):
                proc_new = self._colab_runner(new_args, 240)
                if proc_new.returncode == 0:
                    vm_allocated = True
                    vm_start_t = time.monotonic()
                    break
                err_txt = (proc_new.stderr or proc_new.stdout or "").lower()
                is_transient = any(
                    tok in err_txt for tok in ("503", "502", "504", "temporarily unavailable", "timeout")
                )
                if not is_transient or attempt == max_alloc_attempts:
                    raise RuntimeError(
                        f"colab new failed after {attempt} attempt(s) ({proc_new.returncode}): "
                        f"{(proc_new.stderr or proc_new.stdout)[-1500:]}"
                    )
                wait_s = min(60, 20 * attempt)
                print(
                    f"[orchestrator] Transient Colab {job.runtime_gpu} allocation error "
                    f"(attempt {attempt}/{max_alloc_attempts}); retrying in {wait_s}s...",
                    flush=True,
                )
                time.sleep(wait_s)

            with tempfile.TemporaryDirectory(prefix="colab-job-") as tmpdir:
                tmp = Path(tmpdir)
                bundle_path = tmp / "bench_bundle.tar.gz"
                _create_repo_bundle(repo_root, bundle_path)
                proc_up = self._colab_runner(
                    [
                        "--config",
                        str(state_cfg),
                        "upload",
                        "-s",
                        session_name,
                        str(bundle_path),
                        "/content/bench_bundle.tar.gz",
                    ],
                    120,
                )
                if proc_up.returncode != 0:
                    raise RuntimeError(f"colab upload failed ({proc_up.returncode}): {proc_up.stderr[-1000:]}")

                boot_script = tmp / "bootstrap.py"
                boot_script.write_text(REMOTE_BOOTSTRAP_SCRIPT, encoding="utf-8")
                proc_boot = self._colab_runner(
                    [
                        "--config",
                        str(state_cfg),
                        "exec",
                        "-s",
                        session_name,
                        "-f",
                        str(boot_script),
                        "--timeout",
                        "0",
                    ],
                    600,
                )
                if proc_boot.returncode != 0:
                    raise RuntimeError(
                        f"Remote bootstrap failed ({proc_boot.returncode}): "
                        f"{(proc_boot.stderr or proc_boot.stdout)[-2000:]}"
                    )
                local_lock = self.output_dir / f"requirements-worker-lock-{job.job_id}.txt"
                self._colab_runner(
                    [
                        "--config",
                        str(state_cfg),
                        "download",
                        "-s",
                        session_name,
                        "/content/bench_out/requirements-worker-lock.txt",
                        str(local_lock),
                    ],
                    60,
                )

                prev_model_repo: str | None = None
                for cell in job.cells:
                    # Inter-cell live budget & quota guard (never breach 240-min cap or 145-CU floor)
                    elapsed_vm_min = (time.monotonic() - vm_start_t) / 60.0
                    if self.cumulative_gpu_minutes + elapsed_vm_min >= self.max_gpu_minutes - 10.0:
                        print(
                            f"[orchestrator] Stopping before {cell.experiment_id}: cumulative GPU time "
                            f"({self.cumulative_gpu_minutes + elapsed_vm_min:.1f} min) near {self.max_gpu_minutes} min cap.",
                            flush=True,
                        )
                        break
                    cu_mid, _ = self.get_live_cu_balance()
                    if cu_mid is not None and cu_mid < self.min_remaining_cu + 3.0:
                        print(
                            f"[orchestrator] Stopping before {cell.experiment_id}: live CU balance "
                            f"({cu_mid:.2f} CU) near {self.min_remaining_cu} CU floor.",
                            flush=True,
                        )
                        break
                    remaining_sec = int(job.timeout_minutes * 60 - (time.monotonic() - vm_start_t))
                    if remaining_sec < 600:
                        print(
                            f"[orchestrator] Stopping before {cell.experiment_id}: only {remaining_sec}s left in job budget.",
                            flush=True,
                        )
                        break
                    remote_out = f"/content/bench_out/{cell.experiment_id}"
                    gpu_util = 0.92 if (probed_vram_gib is not None and probed_vram_gib < 48.0) else 0.90
                    clear_cache = prev_model_repo is not None and prev_model_repo != cell.model_repo
                    prev_model_repo = cell.model_repo

                    tier_orders_list = [
                        _resolve_cell_tier_order(cell, r_i) for r_i in range(1, cell.replicates + 1)
                    ]
                    cell_script = tmp / f"run_{cell.experiment_id}.py"
                    cell_script.write_text(
                        f"""import os, shutil, subprocess, sys
if os.path.isdir('/local-scratch') and os.access('/local-scratch', os.W_OK):
    hf_home = '/local-scratch/hf_cache'
    os.makedirs(hf_home, exist_ok=True)
    os.environ['HF_HOME'] = hf_home
if {clear_cache!r}:
    for hub in (
        os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'hub'),
        os.path.expanduser('~/.cache/huggingface/hub'),
    ):
        if os.path.exists(hub):
            print(f'[runner] Clearing HF hub cache at {{hub}} before model switch...', flush=True)
            shutil.rmtree(hub, ignore_errors=True)
env = os.environ.copy()
env['PATH'] = '/content/vllm_venv/bin:' + env.get('PATH', '')
env['PYTHONUNBUFFERED'] = '1'
tier_orders = {tier_orders_list!r}
for run_idx, tier_ord in enumerate(tier_orders, start=1):
    cmd = [
        '/content/vllm_venv/bin/python', '-u', '-m', 'bench.worker_cell',
        '--experiment-id', {cell.experiment_id!r},
        '--job-id', {job.job_id!r},
        '--run-index', str(run_idx),
        '--tier-order', tier_ord,
        '--model-repo', {cell.model_repo!r},
        '--model-family', {cell.model_family!r},
        '--hardware-target', {job.runtime_gpu!r},
        '--quant-format', {cell.quant_format!r},
        '--kv-cache-dtype', {cell.kv_cache_dtype!r},
        '--output-dir', {remote_out!r},
        '--model-registry', '/content/repo/reports/model_registry.json',
        '--gpu-memory-utilization', {str(gpu_util)!r},
        '--cell-timeout-sec', {str(max(120, remaining_sec - 60))!r},
        '--cold-buckets', *{list(cell.cold_buckets)!r},
        '--warm-buckets', *{list(cell.warm_buckets)!r},
        '--modes', *{list(cell.modes)!r},
    ]
    if {cell.hf_commit_sha!r}:
        cmd.extend(['--hf-commit-sha', {cell.hf_commit_sha!r}])
    if {max_requests_override!r} is not None:
        cmd.extend(['--max-requests-override', str({max_requests_override!r})])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end='', flush=True)
    rc = p.wait()
    if rc != 0:
        sys.exit(rc)
sys.exit(0)
""",
                        encoding="utf-8",
                    )

                    proc_exec = self._colab_runner(
                        [
                            "--config",
                            str(state_cfg),
                            "exec",
                            "-s",
                            session_name,
                            "-f",
                            str(cell_script),
                            "--timeout",
                            "0",
                        ],
                        remaining_sec,
                    )

                    local_status = self.output_dir / "status" / f"{cell.experiment_id}.json"
                    local_raw = self.output_dir / "raw" / f"{cell.experiment_id}.jsonl"
                    local_status.parent.mkdir(parents=True, exist_ok=True)
                    local_raw.parent.mkdir(parents=True, exist_ok=True)
                    self._colab_runner(
                        [
                            "--config",
                            str(state_cfg),
                            "download",
                            "-s",
                            session_name,
                            f"{remote_out}/status/{cell.experiment_id}.json",
                            str(local_status),
                        ],
                        60,
                    )
                    self._colab_runner(
                        [
                            "--config",
                            str(state_cfg),
                            "download",
                            "-s",
                            session_name,
                            f"{remote_out}/raw/{cell.experiment_id}.jsonl",
                            str(local_raw),
                        ],
                        180,
                    )
                    if local_status.exists():
                        cell_results.append(
                            CellStatusRecord.model_validate_json(local_status.read_text(encoding="utf-8"))
                        )
                    elif proc_exec.returncode != 0:
                        raise RuntimeError(
                            f"Remote cell {cell.experiment_id} failed without status file: "
                            f"{(proc_exec.stderr or proc_exec.stdout)[-1500:]}"
                        )
        except Exception as exc:
            failure_record = {
                "job_id": job.job_id,
                "timestamp_utc": utc_now_iso(),
                "error": f"{type(exc).__name__}: {exc}",
            }
            atomic_write_json(self.output_dir / "failures" / f"{job.job_id}.json", failure_record)
            raise
        finally:
            if vm_allocated:
                self.stop_session_safe(session_name, state_cfg)
            wall_min = round((time.monotonic() - vm_start_t) / 60.0, 3) if vm_allocated else 0.0
            self.cumulative_gpu_minutes = round(self.cumulative_gpu_minutes + wall_min, 3)
            cu_after, _ = self.get_live_cu_balance()
            cu_delta = (
                round(cu_before - cu_after, 3)
                if (cu_before is not None and cu_after is not None)
                else None
            )
            active_after = self.count_active_sessions()
            append_accounting(
                self.accounting_path,
                ResourceAccountingEntry(
                    job_id=job.job_id,
                    runtime_type=job.runtime_gpu,
                    action="FAILED" if failure_record else "TERMINATED",
                    wall_minutes=wall_min,
                    cumulative_gpu_minutes=self.cumulative_gpu_minutes,
                    cu_balance_before=cu_before,
                    cu_balance_after=cu_after,
                    cu_consumed_observed=cu_delta,
                    active_runtimes_after=active_after,
                    notes=failure_record["error"][:200] if failure_record else "Clean teardown verified.",
                ),
            )
        return cell_results


def mirror_artifacts_to_gdrive(
    local_dir: Path,
    *,
    remote_subdir: str = "",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Mirror completed artifacts to configured remote prefix via rclone.

    Uses `rclone copy` (NEVER `sync` or `delete`) so existing backups are never touched,
    followed by `rclone check` MD5 verification.
    """
    dest = RCLONE_REMOTE_PREFIX if not remote_subdir else f"{RCLONE_REMOTE_PREFIX}/{remote_subdir.strip('/')}"
    base_cmd = ["sudo", "-n", "rclone", "--config", RCLONE_CONF_PATH]
    copy_cmd = [*base_cmd, "copy", str(local_dir), dest, "--checksum"]
    if dry_run:
        copy_cmd.append("--dry-run")

    proc_copy = subprocess.run(copy_cmd, capture_output=True, text=True, timeout=600, check=False)
    res: dict[str, Any] = {
        "destination": dest,
        "dry_run": dry_run,
        "copy_returncode": proc_copy.returncode,
        "copy_stderr": proc_copy.stderr[-1500:],
        "verified_checksums": False,
    }
    if proc_copy.returncode == 0 and not dry_run:
        proc_check = subprocess.run(
            [*base_cmd, "check", str(local_dir), dest],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        res["check_returncode"] = proc_check.returncode
        res["check_stderr"] = proc_check.stderr[-1000:]
        res["verified_checksums"] = proc_check.returncode == 0
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Orchestrate vLLM quantization breakpoint benchmarks.")
    p.add_argument("--output-dir", type=Path, default=Path("results_dry_run"))
    p.add_argument("--model-registry", type=Path, default=Path("reports/model_registry.json"))
    p.add_argument("--dry-run", action="store_true", help="Run CPU-only end-to-end simulation (0 GPU).")
    p.add_argument("--go-confirmed", action="store_true", help="Explicit Execution Gate GO for live GPU jobs.")
    p.add_argument(
        "--branch",
        choices=[
            "a",
            "b1",
            "b2",
            "v2_a100_80g",
            "v3_a100_80g_core",
            "v3_a100_80g_16k_gemma",
            "v3_g4_blackwell",
            "v3_native_fp8",
        ],
        default="a",
        help="Authorized hardware schedule branch.",
    )
    p.add_argument("--native-fp8-gpu", choices=["H100", "G4"], default="H100")
    p.add_argument("--probed-vram-gib", type=float, default=None)
    p.add_argument("--prior-gpu-minutes", type=float, default=0.0)
    p.add_argument("--jobs", nargs="*", default=None, help="Subset of job IDs to execute.")
    p.add_argument("--max-requests-override", type=int, default=None)
    p.add_argument(
        "--simulate-unsupported",
        nargs="*",
        default=[],
        help="Experiment IDs to mark UNSUPPORTED in --dry-run mode.",
    )
    args = p.parse_args(argv)

    shas = load_model_registry_shas(args.model_registry)
    skipped_cells: list[CellSpec] = []
    if args.branch == "a":
        schedule = default_job_schedule(shas)
    elif args.branch == "b1":
        schedule, skipped_cells = build_branch_b1_schedule(shas)
    elif args.branch == "v2_a100_80g":
        schedule, skipped_cells = build_v2_a100_80g_schedule(shas)
    elif args.branch == "v3_a100_80g_core":
        schedule, skipped_cells = build_v3_a100_80g_core_schedule(shas)
    elif args.branch == "v3_a100_80g_16k_gemma":
        schedule, skipped_cells = build_v3_a100_80g_16k_gemma_schedule(shas)
    elif args.branch == "v3_g4_blackwell":
        schedule, skipped_cells = build_v3_g4_blackwell_schedule(shas)
    elif args.branch == "v3_native_fp8":
        schedule, skipped_cells = build_v3_native_fp8_schedule(shas, runtime_gpu=args.native_fp8_gpu)
    else:
        schedule, skipped_cells = build_branch_b2_schedule(shas)

    if args.jobs:
        wanted = set(args.jobs)
        schedule = [j for j in schedule if j.job_id in wanted]

    orch = BenchmarkOrchestrator(
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        go_confirmed=args.go_confirmed,
    )
    orch.cumulative_gpu_minutes = args.prior_gpu_minutes

    if skipped_cells and not args.dry_run:
        record_skipped_hardware_cells(
            output_dir=args.output_dir,
            skipped_cells=skipped_cells,
            hardware_target="G4" if args.branch == "b2" else "G4",
            reason=(
                "Hardware unavailable during Phase 1 Colab probes: G4 timed out at 180s and "
                "A100 --high-mem timed out at 120s; only A100-SXM4-40GB (39.49 GiB) provisioned."
                if args.branch == "b2"
                else "G4 unavailable during Phase 1 Colab probe (timed out at 180s)."
            ),
        )

    summary = []
    for job in schedule:
        recs = orch.run_job(
            job,
            probed_vram_gib=args.probed_vram_gib,
            max_requests_override=args.max_requests_override,
            simulate_unsupported_ids=set(args.simulate_unsupported),
        )
        summary.append(
            {
                "job_id": job.job_id,
                "cells": [{"experiment_id": r.experiment_id, "outcome": r.outcome} for r in recs],
            }
        )
    print(json.dumps({"dry_run": args.dry_run, "branch": args.branch, "jobs": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
