#!/usr/bin/env python3
"""Stage 2 Hybrid A100-SXM4-80GB (SM 8.0) Benchmark & Profiling Controller.

Implements:
- Hybrid session acquisition: `--attach-session <name>` OR `--auto-allocate-a100` (`--gpu A100 --high-mem`).
- Strict A100-80GB Hardware Gate: `NVIDIA A100` + `VRAM >= 75,000 MiB` + exact `SM 8.0` (`(8, 0)`).
  Immediately logs `HARDWARE_MISMATCH_40GB`, stops ONLY the named session, downloads zero weights,
  and outputs a ready-to-paste Colab Browser Terminal fallback command if allocated A100-40GB.
- Fail-closed full-balance authorization (`--allow-full-balance --min-reserve-cu 0.0 --drain-buffer-cu 2.0`):
  never starts/continues when `colab usage` is unreadable, unknown, or stale (>60s); drains cleanly at <= 2.0 CU.
- Prioritized Stage 2 execution (P0 -> P0.5 -> P1 -> P2 -> P3 -> P4) with `--resume` checkpointing,
  incremental artifact pull + SHA-256 + optional append-only staging to configured Drive stage directory.
- Guaranteed session-scoped teardown (`colab stop -s <name>`, never `--all`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.schemas import utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    LiveBudgetGuard,
    sha256_file,
    write_budget_status_snapshot,
)
from scripts.colab_v3_g4_probe import (  # noqa: E402
    parse_colab_sessions_output,
    parse_colab_usage_output,
)

A100_MIN_VRAM_MIB = 75000.0
A100_EXACT_COMPUTE_CAP: tuple[int, int] = (8, 0)
DEFAULT_STAGE2_OUTPUT_DIR = Path("data/results_v3_a100_80g_20261225")
DEFAULT_STAGE2_HF_HOME = "/local-scratch/hf_cache_v3_a100_stage2"
DEFAULT_STAGE2_SESSION = "a100-stage2-20261225"
DEFAULT_REMOTE_OUT = "/content/vllm_stage2_out"
DEFAULT_REMOTE_REPO = "/content/repo_stage2"
DEFAULT_REMOTE_VENV = "/content/vllm_stage2_venv"
DEFAULT_REMOTE_CU_STATUS = "/content/stage2_cu_status.json"
DEFAULT_DRIVE_STAGE_DIR = Path(
    os.environ.get("BENCH_DRIVE_STAGE_DIR", "data/drive_stage/v3_a100_80g_20261225")
)


def verify_a100_80g_hardware_gate(hw_info: dict[str, Any]) -> tuple[bool, str, str]:
    """Verify strict A100-80GB gate: NVIDIA A100 + VRAM >= 75,000 MiB + exact SM 8.0.

    Returns `(passed, status_code, message)`.
    """
    gpu_name = str(hw_info.get("gpu_name") or "")
    vram_mib = float(hw_info.get("vram_total_mib") or 0.0)
    cc_str = str(
        (hw_info.get("torch_device_props") or {}).get("compute_capability")
        or hw_info.get("compute_cap_smi")
        or hw_info.get("compute_cap")
        or "0.0"
    )
    try:
        maj_s, mn_s = cc_str.split(".", 1)
        cc_tuple = (int(maj_s), int(mn_s))
    except Exception:
        cc_tuple = (0, 0)

    if "A100" not in gpu_name.upper():
        return False, "HARDWARE_MISMATCH_GPU", f"Expected NVIDIA A100, got {gpu_name!r}"
    if cc_tuple != A100_EXACT_COMPUTE_CAP:
        return False, "HARDWARE_MISMATCH_CC", f"Expected exact SM 8.0, got {cc_str!r} ({gpu_name})"
    if vram_mib < A100_MIN_VRAM_MIB:
        return (
            False,
            "HARDWARE_MISMATCH_40GB",
            f"Allocated A100 has {vram_mib:.0f} MiB VRAM (< {A100_MIN_VRAM_MIB:.0f} MiB required for A100-80GB; likely A100-40GB).",
        )
    return True, "HARDWARE_A100_80GB_PASS", f"Verified {gpu_name} ({vram_mib:.0f} MiB, SM {cc_str})"


def format_browser_fallback_command(repo_url: str = "https://github.com/insidebeside/vllm-quant-breakpoint-bench.git") -> str:
    """Return a ready-to-paste Colab Browser Terminal fallback command when CLI allocates A100-40GB."""
    return (
        "# In Google Colab Browser (Runtime -> Change runtime type -> A100 GPU + High-RAM / 80GB):\n"
        "# Open Terminal inside Colab, verify `nvidia-smi` shows 81920 MiB (A100-SXM4-80GB), then run:\n"
        "export HF_HOME=/local-scratch/hf_cache_v3_a100_stage2\n"
        "mkdir -p $HF_HOME /content/vllm_stage2_out\n"
        f"git clone -b v3/stage2-a100-80gb {repo_url} /content/repo_stage2 || true\n"
        "# Or attach the Ubuntu controller directly to your active browser runtime:\n"
        "# First run `colab sessions` on Ubuntu to confirm the active A100-80GB runtime, then:\n"
        "# .venv/bin/python -u scripts/colab_v3_a100_stage2.py --attach-session <session_or_endpoint> "
        "--allow-full-balance --min-reserve-cu 0.0 --drain-buffer-cu 2.0 --resume\n"
    )


def build_stage2_budget_guard(
    *,
    status_file: Path,
    session_id: str,
    allow_full_balance: bool,
    min_reserve_cu: float,
    drain_buffer_cu: float,
    max_session_cu: float | None = None,
    initial_balance_cu: float | None = None,
) -> LiveBudgetGuard:
    """Construct fail-closed LiveBudgetGuard for Stage 2 full-balance or bounded execution."""
    if not allow_full_balance and (max_session_cu is None or max_session_cu <= 0):
        raise ValueError("Must pass --allow-full-balance or explicit positive --max-session-cu.")
    if min_reserve_cu < 0.0:
        raise ValueError("min_reserve_cu must be >= 0.0")
    if drain_buffer_cu < 0.5:
        raise ValueError("drain_buffer_cu must be >= 0.5 CU for graceful flush & teardown.")
    return LiveBudgetGuard(
        min_reserve_cu=min_reserve_cu,
        safety_buffer_cu=drain_buffer_cu,
        status_file=status_file,
        max_session_cu=None if allow_full_balance else max_session_cu,
        initial_balance_cu=initial_balance_cu,
        expected_session_id=session_id,
        max_snapshot_age_sec=60.0,
    )


@dataclass(frozen=True)
class Stage2WorkUnit:
    unit_id: str
    priority: str
    kind: str  # "p0_fp8_proof", "p05_profile", "worker_cell", "open_loop", "hard_eval"
    model_repo: str
    model_family: str
    quant_format: str
    kv_cache_dtype: str
    description: str
    params: dict[str, Any]


def build_stage2_program(model_shas: dict[str, str | None]) -> list[Stage2WorkUnit]:
    """Build the ordered P0 -> P0.5 -> P1 -> P2 -> P3 -> P4 Stage 2 execution plan."""
    qwen_bf16 = "Qwen/Qwen3.8-27B"
    qwen_fp8 = "Qwen/Qwen3.8-27B-FP8"
    qwen_awq = "nicosuter/Qwen3.8-27B-AWQ"
    gemma_fp8 = "LargitData/gemma-4-31b-it-fp8"
    gemma_bf16 = "google/gemma-4-31B-it"

    units: list[Stage2WorkUnit] = []

    # --- P0: SM80 FP8 Path Proof (Negative Control + Marlin W8A16 Verification) ---
    units.append(
        Stage2WorkUnit(
            unit_id="p0_sm80_fp8_proof",
            priority="P0",
            kind="p0_fp8_proof",
            model_repo=qwen_fp8,
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            description="SM80 torch._scaled_mm rejection + VLLM_STRICT_QUANT_SCHEME=1 negative control + Marlin W8A16 smoke",
            params={"hf_commit_sha": model_shas.get(qwen_fp8)},
        )
    )

    # --- P0.5: Sustained Worker-Level CUDA Kernel Profiling (n=64 per capture) ---
    p05_specs = [
        ("s2_warm_8k_c16_ct48_kv_auto", qwen_awq, "awq_compressed_tensors", "auto"),
        ("s2_warm_8k_c16_ct48_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8"),
        ("s2_warm_8k_c64_ct48_kv_auto", qwen_awq, "awq_compressed_tensors", "auto"),
        ("s2_warm_8k_c64_ct48_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8"),
        ("s2_warm_8k_c64_fp8marlin_kv_auto", qwen_fp8, "fp8", "auto"),
        ("s2_warm_8k_c64_fp8marlin_kv_fp8", qwen_fp8, "fp8", "fp8"),
    ]
    for tid, repo, qfmt, kv in p05_specs:
        units.append(
            Stage2WorkUnit(
                unit_id=f"p05_{tid}",
                priority="P0.5",
                kind="p05_profile",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"Sustained n=64 worker CUDA kernel profile: {tid}",
                params={"target_id": tid, "hf_commit_sha": model_shas.get(repo)},
            )
        )

    # --- P1: Full V3 k=3 Counterbalanced 8k Matrix (c=1,4,16,64 cold; c=1,16,64 warm) ---
    orders = ("ascending", "descending", "shuffled")
    p1_cells = [
        ("qwen38_v3_bf16_kv_auto_a100_80g", qwen_bf16, "bf16", "auto", 51.75),
        ("qwen38_v3_bf16_kv_fp8_a100_80g", qwen_bf16, "bf16", "fp8", 51.75),
        ("qwen38_v3_fp8_kv_auto_a100_80g", qwen_fp8, "fp8", "auto", 28.75),
        ("qwen38_v3_fp8_kv_fp8_a100_80g", qwen_fp8, "fp8", "fp8", 28.75),
        ("qwen38_v3_awq_ct_kv_auto_a100_80g", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("qwen38_v3_awq_ct_kv_fp8_a100_80g", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
    ]
    for exp_id, repo, qfmt, kv, wt_gib in p1_cells:
        for r_idx in (1, 2, 3):
            units.append(
                Stage2WorkUnit(
                    unit_id=f"p1_{exp_id}_r{r_idx}",
                    priority="P1",
                    kind="worker_cell",
                    model_repo=repo,
                    model_family="qwen3_8",
                    quant_format=qfmt,
                    kv_cache_dtype=kv,
                    description=f"P1 k=3 8k {exp_id} replicate r{r_idx} ({orders[r_idx - 1]})",
                    params={
                        "experiment_id": exp_id,
                        "job_id": f"stage2_p1_{qfmt}_{kv}",
                        "run_index": r_idx,
                        "tier_order": orders[r_idx - 1],
                        "hf_commit_sha": model_shas.get(repo),
                        "weight_size_gib": wt_gib,
                        "cold_buckets": ["8k"],
                        "warm_buckets": ["8k"],
                        "cold_concurrencies": [1, 4, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                        "modes": ["cold_prefill", "warm_shared_prefix_rag"],
                    },
                )
            )

    # --- P2: Open-Loop Poisson Serving + Deterministic Hard Quality Breakpoint Suite ---
    p2_open_loop = [
        ("p2_ol_ct48_kv_auto", "s2_ol_qwen38_awq_ct_kv_auto", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("p2_ol_ct48_kv_fp8", "s2_ol_qwen38_awq_ct_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
        ("p2_ol_bf16_kv_auto", "s2_ol_qwen38_bf16_kv_auto", qwen_bf16, "bf16", "auto", 51.75),
        ("p2_ol_fp8_kv_auto", "s2_ol_qwen38_fp8_kv_auto", qwen_fp8, "fp8", "auto", 28.75),
    ]
    for uid, exp_id, repo, qfmt, kv, wt_gib in p2_open_loop:
        units.append(
            Stage2WorkUnit(
                unit_id=uid,
                priority="P2",
                kind="open_loop",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"P2 Open-Loop Poisson QPS sweep [0.5..8.0]: {exp_id}",
                params={
                    "experiment_id": exp_id,
                    "hf_commit_sha": model_shas.get(repo),
                    "weight_size_gib": wt_gib,
                    "qps_levels": [0.5, 1.0, 2.0, 4.0, 8.0],
                    "requests_per_qps": 32,
                },
            )
        )

    p2_hard_eval = [
        ("p2_he_bf16_kv_auto", "s2_he_qwen38_bf16_kv_auto", qwen_bf16, "bf16", "auto", 51.75),
        ("p2_he_fp8_kv_auto", "s2_he_qwen38_fp8_kv_auto", qwen_fp8, "fp8", "auto", 28.75),
        ("p2_he_fp8_kv_fp8", "s2_he_qwen38_fp8_kv_fp8", qwen_fp8, "fp8", "fp8", 28.75),
        ("p2_he_ct48_kv_auto", "s2_he_qwen38_awq_ct_kv_auto", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("p2_he_ct48_kv_fp8", "s2_he_qwen38_awq_ct_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
    ]
    for uid, exp_id, repo, qfmt, kv, wt_gib in p2_hard_eval:
        units.append(
            Stage2WorkUnit(
                unit_id=uid,
                priority="P2",
                kind="hard_eval",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"P2 Hard Quality Breakpoint Suite (72 prompts): {exp_id}",
                params={
                    "experiment_id": exp_id,
                    "hf_commit_sha": model_shas.get(repo),
                    "weight_size_gib": wt_gib,
                },
            )
        )

    # --- P3: 16k Context Scaling + Gemma 4-31B-FP8 on 80GB ---
    p3_16k = [
        ("qwen38_v3_16k_awq_ct_kv_auto_a100_80g", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("qwen38_v3_16k_awq_ct_kv_fp8_a100_80g", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
        ("qwen38_v3_16k_bf16_kv_auto_a100_80g", qwen_bf16, "bf16", "auto", 51.75),
        ("qwen38_v3_16k_bf16_kv_fp8_a100_80g", qwen_bf16, "bf16", "fp8", 51.75),
    ]
    for exp_id, repo, qfmt, kv, wt_gib in p3_16k:
        for r_idx in (1, 2):
            units.append(
                Stage2WorkUnit(
                    unit_id=f"p3_{exp_id}_r{r_idx}",
                    priority="P3",
                    kind="worker_cell",
                    model_repo=repo,
                    model_family="qwen3_8",
                    quant_format=qfmt,
                    kv_cache_dtype=kv,
                    description=f"P3 16k scaling {exp_id} r{r_idx}",
                    params={
                        "experiment_id": exp_id,
                        "job_id": f"stage2_p3_16k_{qfmt}_{kv}",
                        "run_index": r_idx,
                        "tier_order": orders[r_idx - 1],
                        "hf_commit_sha": model_shas.get(repo),
                        "weight_size_gib": wt_gib,
                        "cold_buckets": ["16k"],
                        "warm_buckets": ["16k"],
                        "cold_concurrencies": [1, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                        "modes": ["cold_prefill", "warm_shared_prefix_rag"],
                    },
                )
            )

    for r_idx in (1, 2):
        units.append(
            Stage2WorkUnit(
                unit_id=f"p3_gemma4_fp8_kv_auto_r{r_idx}",
                priority="P3",
                kind="worker_cell",
                model_repo=gemma_fp8,
                model_family="gemma_4",
                quant_format="fp8",
                kv_cache_dtype="auto",
                description=f"P3 Gemma 4-31B-FP8 kv=auto 8k+16k on 80GB r{r_idx}",
                params={
                    "experiment_id": "gemma4_v3_fp8_kv_auto_a100_80g",
                    "job_id": "stage2_p3_gemma4_fp8_auto",
                    "run_index": r_idx,
                    "tier_order": orders[r_idx - 1],
                    "hf_commit_sha": model_shas.get(gemma_fp8),
                    "weight_size_gib": 30.98,
                    "cold_buckets": ["8k", "16k"],
                    "warm_buckets": ["8k", "16k"],
                    "cold_concurrencies": [1, 16, 64],
                    "warm_concurrencies": [1, 16, 64],
                    "modes": ["cold_prefill", "warm_shared_prefix_rag"],
                },
            )
        )
    units.append(
        Stage2WorkUnit(
            unit_id="p3_gemma4_fp8_kv_fp8_sm80_check",
            priority="P3",
            kind="worker_cell",
            model_repo=gemma_fp8,
            model_family="gemma_4",
            quant_format="fp8",
            kv_cache_dtype="fp8",
            description="P3 Gemma 4-31B-FP8 kv=fp8 SM80 triton_attn UNSUPPORTED verification on 80GB",
            params={
                "experiment_id": "gemma4_v3_fp8_kv_fp8_a100_80g",
                "job_id": "stage2_p3_gemma4_fp8_kvfp8",
                "run_index": 1,
                "tier_order": "ascending",
                "hf_commit_sha": model_shas.get(gemma_fp8),
                "weight_size_gib": 30.98,
                "cold_buckets": ["8k"],
                "warm_buckets": ["8k"],
                "cold_concurrencies": [1],
                "warm_concurrencies": [1],
                "modes": ["cold_prefill"],
            },
        )
    )

    # --- P4: Bonus Depth (k=5 Flagship Warm 8k + Gemma 4 BF16) ---
    p4_k5 = [
        ("qwen38_v3_awq_ct_kv_auto_a100_80g", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("qwen38_v3_awq_ct_kv_fp8_a100_80g", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
        ("qwen38_v3_bf16_kv_auto_a100_80g", qwen_bf16, "bf16", "auto", 51.75),
    ]
    for exp_id, repo, qfmt, kv, wt_gib in p4_k5:
        for r_idx, ord_name in ((4, "descending"), (5, "shuffled")):
            units.append(
                Stage2WorkUnit(
                    unit_id=f"p4_{exp_id}_r{r_idx}",
                    priority="P4",
                    kind="worker_cell",
                    model_repo=repo,
                    model_family="qwen3_8",
                    quant_format=qfmt,
                    kv_cache_dtype=kv,
                    description=f"P4 k=5 flagship Warm 8k extension {exp_id} r{r_idx}",
                    params={
                        "experiment_id": exp_id,
                        "job_id": f"stage2_p4_k5_{qfmt}_{kv}",
                        "run_index": r_idx,
                        "tier_order": ord_name,
                        "hf_commit_sha": model_shas.get(repo),
                        "weight_size_gib": wt_gib,
                        "cold_buckets": ["8k"],
                        "warm_buckets": ["8k"],
                        "cold_concurrencies": [1, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                        "modes": ["warm_shared_prefix_rag"],
                    },
                )
            )
    units.append(
        Stage2WorkUnit(
            unit_id="p4_gemma4_bf16_8k_r1",
            priority="P4",
            kind="worker_cell",
            model_repo=gemma_bf16,
            model_family="gemma_4",
            quant_format="bf16",
            kv_cache_dtype="auto",
            description="P4 Gemma 4-31B-it BF16 8k kv=auto on 80GB",
            params={
                "experiment_id": "gemma4_v3_bf16_kv_auto_a100_80g",
                "job_id": "stage2_p4_gemma4_bf16",
                "run_index": 1,
                "tier_order": "ascending",
                "hf_commit_sha": model_shas.get(gemma_bf16),
                "weight_size_gib": 58.25,
                "cold_buckets": ["8k"],
                "warm_buckets": ["8k"],
                "cold_concurrencies": [1, 16, 64],
                "warm_concurrencies": [1, 16, 64],
                "modes": ["cold_prefill", "warm_shared_prefix_rag"],
            },
        )
    )
    units.append(
        Stage2WorkUnit(
            unit_id="p4_he_gemma4_bf16_vs_fp8_bf16",
            priority="P4",
            kind="hard_eval",
            model_repo=gemma_bf16,
            model_family="gemma_4",
            quant_format="bf16",
            kv_cache_dtype="auto",
            description="P4 Gemma 4-31B-it BF16 Hard Eval (72 prompts)",
            params={"experiment_id": "s2_he_gemma4_bf16_kv_auto", "hf_commit_sha": model_shas.get(gemma_bf16), "weight_size_gib": 58.25},
        )
    )
    units.append(
        Stage2WorkUnit(
            unit_id="p4_he_gemma4_bf16_vs_fp8_fp8",
            priority="P4",
            kind="hard_eval",
            model_repo=gemma_fp8,
            model_family="gemma_4",
            quant_format="fp8",
            kv_cache_dtype="auto",
            description="P4 Gemma 4-31B-it FP8 Hard Eval (72 prompts)",
            params={"experiment_id": "s2_he_gemma4_fp8_kv_auto", "hf_commit_sha": model_shas.get(gemma_fp8), "weight_size_gib": 30.98},
        )
    )

    return units


def _adopt_server_assignment_into_colab_cli(
    session_id: str,
    *,
    colab_python: str = os.environ.get("COLAB_CLI_PYTHON", "python3"),
    endpoint_hint: str | None = None,
) -> dict[str, Any]:
    """Adopt an active server-side Colab assignment (incl. browser `[?]` runtimes) and refresh proxy token."""
    helper = f'''
import json, sys
from colab_cli.common import state as colab_state
from colab_cli.state import SessionState

session_id = {session_id!r}
hint = {endpoint_hint!r}
assignments = colab_state.client.list_assignments()
if not assignments:
    print(json.dumps({{"ok": False, "error": "no_active_server_assignments"}}))
    sys.exit(1)
match = None
if hint:
    match = next((a for a in assignments if a.endpoint == hint), None)
if match is None:
    existing = colab_state.store.get(session_id)
    if existing and existing.endpoint:
        match = next((a for a in assignments if a.endpoint == existing.endpoint), None)
if match is None:
    match = assignments[0]
pi = match.runtime_proxy_info
prev = colab_state.store.get(session_id)
sess = SessionState(
    name=session_id,
    token=pi.token,
    url=pi.url,
    endpoint=match.endpoint,
    token_expires_at=pi.expires_at(),
    variant=match.variant.name,
    accelerator=match.accelerator.value,
    machine_shape=match.machine_shape.name,
    kernel_id=prev.kernel_id if prev else None,
    session_id=prev.session_id if prev else None,
)
colab_state.store.add(sess)
print(json.dumps({{
    "ok": True,
    "session_id": session_id,
    "endpoint": match.endpoint,
    "accelerator": match.accelerator.value,
    "machine_shape": match.machine_shape.name,
}}))
'''
    proc = subprocess.run([colab_python, "-c", helper], capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-800:]}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError:
        return {"ok": False, "error": proc.stdout[-800:]}


STOP_ALLOWED_REASONS = frozenset({"ALL_DONE", "BUDGET_DRAIN", "HARDWARE_MISMATCH", "USER_SIGNAL"})


def should_stop_runtime_on_exit(stop_reason: str | None) -> bool:
    """Return True ONLY for explicit terminal conditions; NEVER stop a live GPU on WebSocket/proxy/poll errors."""
    return stop_reason in STOP_ALLOWED_REASONS


def build_h100_stage2_program(model_shas: dict[str, str | None]) -> list[Stage2WorkUnit]:
    """Build prioritized H100 Hopper (80 GiB, SM 9.0, native FP8) program: strict W8A8 smoke -> profiling -> matched cells -> Gemma 4 -> open-loop/hard_eval."""
    qwen_bf16 = "Qwen/Qwen3.8-27B"
    qwen_fp8 = "Qwen/Qwen3.8-27B-FP8"
    qwen_awq = "nicosuter/Qwen3.8-27B-AWQ"
    gemma_fp8 = "LargitData/gemma-4-31b-it-fp8"
    orders = ("ascending", "descending", "shuffled")

    units: list[Stage2WorkUnit] = [
        Stage2WorkUnit(
            unit_id="h100_p0_strict_w8a8_smoke",
            priority="P0",
            kind="h100_strict_smoke",
            model_repo=qwen_fp8,
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            description="H100 SM9.0 torch._scaled_mm + Triton fp8e4nv + strict VLLM_STRICT_QUANT_SCHEME=1 W8A8 smoke + worker CUDA kernel trace",
            params={"hf_commit_sha": model_shas.get(qwen_fp8)},
        ),
    ]
    for tid, repo, qfmt, kv in (
        ("s2_h100_warm_8k_c16_ct48_kv_auto", qwen_awq, "awq_compressed_tensors", "auto"),
        ("s2_h100_warm_8k_c16_ct48_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8"),
        ("s2_h100_warm_8k_c64_ct48_kv_auto", qwen_awq, "awq_compressed_tensors", "auto"),
        ("s2_h100_warm_8k_c64_ct48_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8"),
        ("s2_h100_warm_8k_c16_fp8_kv_auto", qwen_fp8, "fp8", "auto"),
        ("s2_h100_warm_8k_c16_fp8_kv_fp8", qwen_fp8, "fp8", "fp8"),
        ("s2_h100_warm_8k_c64_fp8_kv_auto", qwen_fp8, "fp8", "auto"),
        ("s2_h100_warm_8k_c64_fp8_kv_fp8", qwen_fp8, "fp8", "fp8"),
    ):
        units.append(
            Stage2WorkUnit(
                unit_id=f"h100_p05_{tid}",
                priority="P0.5",
                kind="p05_profile_h100",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"H100 SM9.0 sustained n=64 CUDA kernel profile: {tid}",
                params={"target_id": tid, "hf_commit_sha": model_shas.get(repo)},
            )
        )
    h100_cells = [
        ("qwen38_v3_fp8_kv_auto_h100", qwen_fp8, "qwen3_8", "fp8", "auto", 28.75, ["8k"], ["8k"]),
        ("qwen38_v3_fp8_kv_fp8_h100", qwen_fp8, "qwen3_8", "fp8", "fp8", 28.75, ["8k"], ["8k"]),
        ("qwen38_v3_awq_ct_kv_auto_h100", qwen_awq, "qwen3_8", "awq_compressed_tensors", "auto", 20.07, ["8k"], ["8k"]),
        ("qwen38_v3_awq_ct_kv_fp8_h100", qwen_awq, "qwen3_8", "awq_compressed_tensors", "fp8", 20.07, ["8k"], ["8k"]),
        ("qwen38_v3_bf16_kv_auto_h100", qwen_bf16, "qwen3_8", "bf16", "auto", 51.75, ["8k"], ["8k"]),
        ("qwen38_v3_bf16_kv_fp8_h100", qwen_bf16, "qwen3_8", "bf16", "fp8", 51.75, ["8k"], ["8k"]),
    ]
    for exp_id, repo, fam, qfmt, kv, wt, cb, wb in h100_cells:
        for r_idx in (1, 2, 3):
            units.append(
                Stage2WorkUnit(
                    unit_id=f"h100_p1_{exp_id}_r{r_idx}",
                    priority="P1",
                    kind="worker_cell",
                    model_repo=repo,
                    model_family=fam,
                    quant_format=qfmt,
                    kv_cache_dtype=kv,
                    description=f"H100 SM9.0 matched cell {exp_id} r{r_idx}",
                    params={
                        "experiment_id": exp_id,
                        "job_id": f"stage2_h100_{qfmt}_{kv}",
                        "run_index": r_idx,
                        "tier_order": orders[r_idx - 1],
                        "hf_commit_sha": model_shas.get(repo),
                        "weight_size_gib": wt,
                        "cold_buckets": cb,
                        "warm_buckets": wb,
                        "cold_concurrencies": [1, 4, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                        "modes": ["cold_prefill", "warm_shared_prefix_rag"],
                        "hardware_target": "H100-80GB",
                    },
                )
            )
    for exp_id, kv in (("gemma4_v3_fp8_kv_auto_h100", "auto"), ("gemma4_v3_fp8_kv_fp8_h100", "fp8")):
        for r_idx in (1, 2):
            units.append(
                Stage2WorkUnit(
                    unit_id=f"h100_p2_{exp_id}_r{r_idx}",
                    priority="P2",
                    kind="worker_cell",
                    model_repo=gemma_fp8,
                    model_family="gemma_4",
                    quant_format="fp8",
                    kv_cache_dtype=kv,
                    description=f"H100 SM9.0 Gemma 4-31B-FP8 {kv} 8k/16k r{r_idx}",
                    params={
                        "experiment_id": exp_id,
                        "job_id": f"stage2_h100_gemma4_{kv}",
                        "run_index": r_idx,
                        "tier_order": orders[r_idx - 1],
                        "hf_commit_sha": model_shas.get(gemma_fp8),
                        "weight_size_gib": 30.98,
                        "cold_buckets": ["8k", "16k"],
                        "warm_buckets": ["8k", "16k"],
                        "cold_concurrencies": [1, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                        "modes": ["cold_prefill", "warm_shared_prefix_rag"],
                        "hardware_target": "H100-80GB",
                    },
                )
            )
    for uid, exp_id, repo, qfmt, kv, wt in (
        ("h100_p3_ol_fp8_auto", "s2_h100_ol_qwen38_fp8_kv_auto", qwen_fp8, "fp8", "auto", 28.75),
        ("h100_p3_ol_fp8_fp8", "s2_h100_ol_qwen38_fp8_kv_fp8", qwen_fp8, "fp8", "fp8", 28.75),
        ("h100_p3_ol_ct48_auto", "s2_h100_ol_qwen38_awq_ct_kv_auto", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("h100_p3_ol_bf16_auto", "s2_h100_ol_qwen38_bf16_kv_auto", qwen_bf16, "bf16", "auto", 51.75),
    ):
        units.append(
            Stage2WorkUnit(
                unit_id=uid,
                priority="P3",
                kind="open_loop",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"H100 Open-Loop Poisson QPS sweep [0.5..8.0]: {exp_id}",
                params={"experiment_id": exp_id, "hf_commit_sha": model_shas.get(repo), "weight_size_gib": wt, "qps_levels": [0.5, 1.0, 2.0, 4.0, 8.0], "requests_per_qps": 32},
            )
        )
    for uid, exp_id, repo, qfmt, kv, wt in (
        ("h100_p3_he_bf16_auto", "s2_h100_he_qwen38_bf16_kv_auto", qwen_bf16, "bf16", "auto", 51.75),
        ("h100_p3_he_fp8_auto", "s2_h100_he_qwen38_fp8_kv_auto", qwen_fp8, "fp8", "auto", 28.75),
        ("h100_p3_he_fp8_fp8", "s2_h100_he_qwen38_fp8_kv_fp8", qwen_fp8, "fp8", "fp8", 28.75),
        ("h100_p3_he_ct48_auto", "s2_h100_he_qwen38_awq_ct_kv_auto", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("h100_p3_he_ct48_fp8", "s2_h100_he_qwen38_awq_ct_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
    ):
        units.append(
            Stage2WorkUnit(
                unit_id=uid,
                priority="P3",
                kind="hard_eval",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"H100 Hard Quality Breakpoint Suite (72 prompts): {exp_id}",
                params={"experiment_id": exp_id, "hf_commit_sha": model_shas.get(repo), "weight_size_gib": wt},
            )
        )
    return units


def build_g4_stage2_program(model_shas: dict[str, str | None]) -> list[Stage2WorkUnit]:
    """Build prioritized G4 Blackwell (96 GiB, SM 12.0, native FP8) program: strict W8A8 smoke -> profiling -> matched cells -> Gemma 4 -> open-loop/hard_eval."""
    qwen_bf16 = "Qwen/Qwen3.8-27B"
    qwen_fp8 = "Qwen/Qwen3.8-27B-FP8"
    qwen_awq = "nicosuter/Qwen3.8-27B-AWQ"
    gemma_fp8 = "LargitData/gemma-4-31b-it-fp8"
    orders = ("ascending", "descending", "shuffled")

    units: list[Stage2WorkUnit] = [
        Stage2WorkUnit(
            unit_id="g4_p0_strict_w8a8_smoke",
            priority="P0",
            kind="g4_strict_smoke",
            model_repo=qwen_fp8,
            model_family="qwen3_8",
            quant_format="fp8",
            kv_cache_dtype="auto",
            description="G4 SM12.0 torch._scaled_mm + Triton fp8e4nv + strict VLLM_STRICT_QUANT_SCHEME=1 W8A8 smoke + worker CUDA kernel trace",
            params={"hf_commit_sha": model_shas.get(qwen_fp8)},
        ),
    ]
    for tid, repo, qfmt, kv in (
        ("s2_g4_warm_8k_c16_ct48_kv_auto", qwen_awq, "awq_compressed_tensors", "auto"),
        ("s2_g4_warm_8k_c16_ct48_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8"),
        ("s2_g4_warm_8k_c64_ct48_kv_auto", qwen_awq, "awq_compressed_tensors", "auto"),
        ("s2_g4_warm_8k_c64_ct48_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8"),
        ("s2_g4_warm_8k_c16_fp8_kv_auto", qwen_fp8, "fp8", "auto"),
        ("s2_g4_warm_8k_c16_fp8_kv_fp8", qwen_fp8, "fp8", "fp8"),
        ("s2_g4_warm_8k_c64_fp8_kv_auto", qwen_fp8, "fp8", "auto"),
        ("s2_g4_warm_8k_c64_fp8_kv_fp8", qwen_fp8, "fp8", "fp8"),
    ):
        units.append(
            Stage2WorkUnit(
                unit_id=f"g4_p05_{tid}",
                priority="P0.5",
                kind="p05_profile_g4",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"G4 SM12.0 sustained n=64 CUDA kernel profile: {tid}",
                params={"target_id": tid, "hf_commit_sha": model_shas.get(repo)},
            )
        )
    g4_cells = [
        ("qwen38_v3_fp8_kv_auto_g4", qwen_fp8, "qwen3_8", "fp8", "auto", 28.75, ["8k"], ["8k"]),
        ("qwen38_v3_fp8_kv_fp8_g4", qwen_fp8, "qwen3_8", "fp8", "fp8", 28.75, ["8k"], ["8k"]),
        ("qwen38_v3_awq_ct_kv_auto_g4", qwen_awq, "qwen3_8", "awq_compressed_tensors", "auto", 20.07, ["8k"], ["8k"]),
        ("qwen38_v3_awq_ct_kv_fp8_g4", qwen_awq, "qwen3_8", "awq_compressed_tensors", "fp8", 20.07, ["8k"], ["8k"]),
        ("qwen38_v3_bf16_kv_auto_g4", qwen_bf16, "qwen3_8", "bf16", "auto", 51.75, ["8k"], ["8k"]),
        ("qwen38_v3_bf16_kv_fp8_g4", qwen_bf16, "qwen3_8", "bf16", "fp8", 51.75, ["8k"], ["8k"]),
        ("gemma4_v3_fp8_kv_auto_g4", gemma_fp8, "gemma_4", "fp8", "auto", 30.98, ["8k", "16k"], ["8k", "16k"]),
        ("gemma4_v3_fp8_kv_fp8_g4", gemma_fp8, "gemma_4", "fp8", "fp8", 30.98, ["8k", "16k"], ["8k", "16k"]),
    ]
    for exp_id, repo, fam, qfmt, kv, wt, cb, wb in g4_cells:
        for r_idx in (1, 2, 3):
            units.append(
                Stage2WorkUnit(
                    unit_id=f"g4_p1_{exp_id}_r{r_idx}",
                    priority="P1",
                    kind="worker_cell",
                    model_repo=repo,
                    model_family=fam,
                    quant_format=qfmt,
                    kv_cache_dtype=kv,
                    description=f"G4 SM12.0 matched cell {exp_id} r{r_idx}",
                    params={
                        "experiment_id": exp_id,
                        "job_id": f"stage2_g4_{qfmt}_{kv}",
                        "run_index": r_idx,
                        "tier_order": orders[r_idx - 1],
                        "hf_commit_sha": model_shas.get(repo),
                        "weight_size_gib": wt,
                        "cold_buckets": cb,
                        "warm_buckets": wb,
                        "cold_concurrencies": [1, 4, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                        "modes": ["cold_prefill", "warm_shared_prefix_rag"],
                        "hardware_target": "G4-Blackwell-96GB",
                    },
                )
            )
    for uid, exp_id, repo, qfmt, kv, wt in (
        ("g4_p2_ol_fp8_auto", "s2_g4_ol_qwen38_fp8_kv_auto", qwen_fp8, "fp8", "auto", 28.75),
        ("g4_p2_ol_fp8_fp8", "s2_g4_ol_qwen38_fp8_kv_fp8", qwen_fp8, "fp8", "fp8", 28.75),
        ("g4_p2_ol_ct48_auto", "s2_g4_ol_qwen38_awq_ct_kv_auto", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("g4_p2_ol_bf16_auto", "s2_g4_ol_qwen38_bf16_kv_auto", qwen_bf16, "bf16", "auto", 51.75),
    ):
        units.append(
            Stage2WorkUnit(
                unit_id=uid,
                priority="P2",
                kind="open_loop",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"G4 Open-Loop Poisson QPS sweep [0.5..8.0]: {exp_id}",
                params={"experiment_id": exp_id, "hf_commit_sha": model_shas.get(repo), "weight_size_gib": wt, "qps_levels": [0.5, 1.0, 2.0, 4.0, 8.0], "requests_per_qps": 32},
            )
        )
    for uid, exp_id, repo, qfmt, kv, wt in (
        ("g4_p2_he_bf16_auto", "s2_g4_he_qwen38_bf16_kv_auto", qwen_bf16, "bf16", "auto", 51.75),
        ("g4_p2_he_fp8_auto", "s2_g4_he_qwen38_fp8_kv_auto", qwen_fp8, "fp8", "auto", 28.75),
        ("g4_p2_he_fp8_fp8", "s2_g4_he_qwen38_fp8_kv_fp8", qwen_fp8, "fp8", "fp8", 28.75),
        ("g4_p2_he_ct48_auto", "s2_g4_he_qwen38_awq_ct_kv_auto", qwen_awq, "awq_compressed_tensors", "auto", 20.07),
        ("g4_p2_he_ct48_fp8", "s2_g4_he_qwen38_awq_ct_kv_fp8", qwen_awq, "awq_compressed_tensors", "fp8", 20.07),
    ):
        units.append(
            Stage2WorkUnit(
                unit_id=uid,
                priority="P2",
                kind="hard_eval",
                model_repo=repo,
                model_family="qwen3_8",
                quant_format=qfmt,
                kv_cache_dtype=kv,
                description=f"G4 Hard Quality Breakpoint Suite (72 prompts): {exp_id}",
                params={"experiment_id": exp_id, "hf_commit_sha": model_shas.get(repo), "weight_size_gib": wt},
            )
        )
    return units


def build_remote_self_driving_supervisor_script(
    *,
    units_plan: list[dict[str, Any]],
    completed_units: list[str],
    remote_repo: str,
    remote_out: str,
    remote_venv: str,
    hf_home: str,
    hardware_target: str,
) -> str:
    """Build ONE self-driving detached VM supervisor script that executes bootstrap + all units autonomously."""
    plan_json = json.dumps(units_plan)
    done_json = json.dumps(sorted(set(completed_units)))
    return f'''#!/usr/bin/env python3
"""Self-driving detached Colab VM supervisor (runs uninterrupted through Ubuntu network hiccups)."""
import json, os, pathlib, shutil, signal, subprocess, sys, tarfile, time, urllib.request
from datetime import datetime, timezone

REMOTE_REPO = {remote_repo!r}
REMOTE_OUT = {remote_out!r}
REMOTE_VENV = {remote_venv!r}
HF_HOME = {hf_home!r}
HARDWARE_TARGET = {hardware_target!r}
STATE_PATH = pathlib.Path(REMOTE_OUT) / "vm_supervisor_state.json"
STOP_SIGNAL_PATH = pathlib.Path("/content/stage2_stop_signal")
UNITS = json.loads({plan_json!r})
COMPLETED = set(json.loads({done_json!r}))

os.environ["HF_HOME"] = HF_HOME
os.makedirs(REMOTE_REPO, exist_ok=True)
os.makedirs(REMOTE_OUT, exist_ok=True)
os.makedirs(HF_HOME, exist_ok=True)

def _now():
    return datetime.now(timezone.utc).isoformat()

def _write_state(state):
    state["updated_at_utc"] = _now()
    state["pid"] = os.getpid()
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)

state = {{
    "started_at_utc": _now(),
    "hardware_target": HARDWARE_TARGET,
    "phase": "BOOTSTRAPPING",
    "current_unit": None,
    "completed_units": sorted(COMPLETED),
    "failed_units": [],
    "bootstrap": None,
    "status": "RUNNING",
}}
_write_state(state)

# 1. Extract bundle and fast-bootstrap locked venv (--prefer-binary)
bundle = pathlib.Path("/content/repo_stage2_bundle.tar.gz")
if bundle.is_file():
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(REMOTE_REPO)

sys.path.insert(0, REMOTE_REPO)
from scripts._colab_v3_common import ensure_hf_disk_headroom, ensure_locked_worker_venv

t_boot = time.monotonic()
try:
    py_bin = ensure_locked_worker_venv(pathlib.Path(REMOTE_REPO), pathlib.Path(REMOTE_VENV))
    uv_bin = shutil.which("uv")
    freeze = subprocess.check_output([uv_bin, "pip", "freeze", "--python", str(py_bin)], text=True)
    pathlib.Path(REMOTE_OUT, "requirements-worker-lock-v3-a100-80g.txt").write_text(freeze, encoding="utf-8")
    pathlib.Path(REMOTE_OUT, "requirements-worker-lock-actual.txt").write_text(freeze, encoding="utf-8")
    ver_out = subprocess.check_output([
        str(py_bin), "-c",
        "import json, torch, vllm, triton; print(json.dumps({{'vllm': vllm.__version__, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'triton': triton.__version__}}))"
    ], text=True).strip().splitlines()[-1]
    state["bootstrap"] = {{"ok": True, "py_bin": str(py_bin), "versions": json.loads(ver_out), "nsys": shutil.which("nsys"), "elapsed_sec": round(time.monotonic() - t_boot, 2)}}
    state["phase"] = "EXECUTING_UNITS"
    _write_state(state)
except Exception as exc:
    state["bootstrap"] = {{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}", "elapsed_sec": round(time.monotonic() - t_boot, 2)}}
    state["status"] = "BOOTSTRAP_FAILED"
    _write_state(state)
    raise

base_env = os.environ.copy()
base_env["HF_HOME"] = HF_HOME
base_env["PATH"] = f"{{REMOTE_VENV}}/bin:" + base_env.get("PATH", "")
base_env["PYTHONUNBUFFERED"] = "1"

def _run_vllm_check(model_repo, rev, strict_flag, log_path, port, do_requests, trace_dir=None):
    env = base_env.copy()
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    if strict_flag:
        env["VLLM_STRICT_QUANT_SCHEME"] = "1"
    else:
        env.pop("VLLM_STRICT_QUANT_SCHEME", None)
    if trace_dir is not None:
        env["VLLM_TORCH_PROFILER_DIR"] = str(trace_dir)
        env["VLLM_TORCH_PROFILER_WITH_STACK"] = "0"
        env["VLLM_TORCH_PROFILER_RECORD_SHAPES"] = "0"
    cmd = [
        str(py_bin), "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_repo, "--revision", rev,
        "--kv-cache-dtype", "auto", "--max-model-len", "4096",
        "--max-num-seqs", "4", "--gpu-memory-utilization", "0.85",
        "--enforce-eager", "--host", "127.0.0.1", "--port", str(port),
    ]
    t0 = time.monotonic()
    ready = False
    reqs = []
    prof_status = {{"start": None, "stop": None, "trace_files": []}}
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while time.monotonic() - t0 < 360.0:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=3.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(2.0)
            if ready and do_requests:
                if trace_dir is not None:
                    try:
                        rp = urllib.request.Request(f"http://127.0.0.1:{{port}}/start_profile", method="POST", data=b"")
                        with urllib.request.urlopen(rp, timeout=30.0) as r:
                            prof_status["start"] = r.status
                    except Exception as exc:
                        prof_status["start"] = f"error:{{type(exc).__name__}}:{{exc}}"
                for idx, msg in enumerate(["Reply with OK.", "Compute 3+4 as one digit."], start=1):
                    pl = json.dumps({{"model": model_repo, "messages": [{{"role": "user", "content": msg}}], "max_tokens": 32, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {{"enable_thinking": False}}}}).encode()
                    req = urllib.request.Request(f"http://127.0.0.1:{{port}}/v1/chat/completions", data=pl, headers={{"Content-Type": "application/json"}}, method="POST")
                    with urllib.request.urlopen(req, timeout=120.0) as r:
                        body = json.loads(r.read().decode())
                        ch = (body.get("choices") or [{{}}])[0]
                        reqs.append({{"request_index": idx, "ok": r.status == 200, "content": (ch.get("message") or {{}}).get("content"), "usage": body.get("usage")}})
                if trace_dir is not None:
                    try:
                        rp = urllib.request.Request(f"http://127.0.0.1:{{port}}/stop_profile", method="POST", data=b"")
                        with urllib.request.urlopen(rp, timeout=60.0) as r:
                            prof_status["stop"] = r.status
                        time.sleep(2.0)
                    except Exception as exc:
                        prof_status["stop"] = f"error:{{type(exc).__name__}}:{{exc}}"
                    prof_status["trace_files"] = [p.name for p in pathlib.Path(trace_dir).rglob("*") if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz"))]
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=15)
                except Exception:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            time.sleep(3.0)
    txt = pathlib.Path(log_path).read_text(encoding="utf-8", errors="replace")
    q_lines = [ln for ln in txt.splitlines() if any(k in ln.lower() for k in ("marlin", "fp8", "quant", "strict", "w8a16", "w8a8", "fallback", "cutlass", "deepgemm"))][:60]
    return {{"started": ready, "elapsed_sec": round(time.monotonic() - t0, 2), "requests": reqs, "profiler": prof_status, "quant_log_lines": q_lines, "log_tail": txt.splitlines()[-40:]}}

for u in UNITS:
    uid = u["unit_id"]
    if uid in COMPLETED:
        continue
    if STOP_SIGNAL_PATH.is_file():
        state["status"] = "STOPPED_BY_DRAIN_SIGNAL"
        state["current_unit"] = None
        _write_state(state)
        sys.exit(0)

    state["current_unit"] = uid
    _write_state(state)
    print(f"[vm-sup] >>> Starting {{uid}} ({{u['kind']}})", flush=True)
    t_u0 = time.monotonic()
    rc = 1
    try:
        pr = u["params"]
        ensure_hf_disk_headroom(u["model_repo"], pr.get("hf_commit_sha"), float(pr.get("weight_size_gib", 30.0)), hf_home=pathlib.Path(HF_HOME), min_headroom_gib=45.0)
        if u["kind"] in ("p0_fp8_proof", "g4_strict_smoke", "h100_strict_smoke"):
            is_native_strict = u["kind"] in ("g4_strict_smoke", "h100_strict_smoke")
            folder_name = "p0_g4_w8a8_smoke" if u["kind"] == "g4_strict_smoke" else ("p0_h100_w8a8_smoke" if u["kind"] == "h100_strict_smoke" else "p0_sm80_fp8_proof")
            p0_dir = pathlib.Path(REMOTE_OUT) / folder_name
            p0_dir.mkdir(parents=True, exist_ok=True)
            trace_dir = p0_dir / "torch_traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            smm_code = r"""
import json, torch
out = {{"cc": None, "e4m3fn": {{}}, "e5m2": {{}}, "triton_fp8e4nv": {{}}}}
pr = torch.cuda.get_device_properties(0)
out["cc"] = f"{{pr.major}}.{{pr.minor}}"
for name in ("float8_e4m3fn", "float8_e5m2"):
    dt = getattr(torch, name)
    try:
        a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt)
        b = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt).t()
        sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        _ = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        out[name.replace("float8_", "")] = {{"ok": True}}
    except Exception as exc:
        out[name.replace("float8_", "")] = {{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}
try:
    import triton, triton.language as tl
    out["triton_fp8e4nv"] = {{"triton_version": getattr(triton, "__version__", None), "has_float8e4nv": hasattr(tl, "float8e4nv")}}
except Exception as exc:
    out["triton_fp8e4nv"] = {{"error": f"{{type(exc).__name__}}: {{exc}}"}}
print(json.dumps(out))
"""
            smm_p = subprocess.run([str(py_bin), "-c", smm_code], capture_output=True, text=True, timeout=120, check=False)
            smm = json.loads(smm_p.stdout.strip().splitlines()[-1]) if smm_p.returncode == 0 else {{"error": smm_p.stderr[-800:]}}
            strict_res = _run_vllm_check(u["model_repo"], str(pr["hf_commit_sha"]), True, str(p0_dir / "strict_w8a8.log"), 8010, is_native_strict, trace_dir=trace_dir if is_native_strict else None)
            marlin_res = None if is_native_strict else _run_vllm_check(u["model_repo"], str(pr["hf_commit_sha"]), False, str(p0_dir / "marlin_w8a16.log"), 8011, True)
            (p0_dir / f"{{uid}}.json").write_text(json.dumps({{"hardware_target": HARDWARE_TARGET, "torch_scaled_mm": smm, "strict_check": strict_res, "marlin_check": marlin_res}}, indent=2), encoding="utf-8")
            rc = 0
        elif u["kind"] in ("p05_profile", "p05_profile_g4", "p05_profile_h100"):
            if u["kind"] == "p05_profile_g4":
                suite, sum_name = "stage2_g4", "kernel_profile_v3_g4.json"
            elif u["kind"] == "p05_profile_h100":
                suite, sum_name = "stage2_h100", "kernel_profile_v3_h100.json"
            else:
                suite, sum_name = "stage2_a100", "kernel_profile_v3_stage2_a100_80g.json"
            cmd = [
                str(py_bin), "-u", "-m", "bench.profile_kernels",
                "--output-dir", REMOTE_OUT,
                "--summary-out", f"{{REMOTE_OUT}}/reports/{{sum_name}}",
                "--backend", "auto",
                "--profile-suite", suite,
                "--hardware-target", HARDWARE_TARGET,
                "--targets", pr["target_id"],
                "--model-registry", f"{{REMOTE_REPO}}/reports/model_registry.json",
            ]
            rc = subprocess.run(cmd, env=base_env, check=False).returncode
        elif u["kind"] == "worker_cell":
            cmd = [
                str(py_bin), "-u", "-m", "bench.worker_cell",
                "--experiment-id", pr["experiment_id"],
                "--job-id", pr["job_id"],
                "--run-index", str(pr["run_index"]),
                "--tier-order", pr["tier_order"],
                "--model-repo", u["model_repo"],
                "--model-family", u["model_family"],
                "--hardware-target", pr.get("hardware_target", HARDWARE_TARGET),
                "--quant-format", u["quant_format"],
                "--kv-cache-dtype", u["kv_cache_dtype"],
                "--output-dir", REMOTE_OUT,
                "--model-registry", f"{{REMOTE_REPO}}/reports/model_registry.json",
                "--gpu-memory-utilization", "0.90",
                "--cold-buckets", *pr["cold_buckets"],
                "--warm-buckets", *pr["warm_buckets"],
                "--cold-concurrencies", *[str(c) for c in pr["cold_concurrencies"]],
                "--warm-concurrencies", *[str(c) for c in pr["warm_concurrencies"]],
                "--modes", *pr["modes"],
            ]
            if pr.get("hf_commit_sha"):
                cmd.extend(["--hf-commit-sha", pr["hf_commit_sha"]])
            rc = subprocess.run(cmd, env=base_env, check=False).returncode
        elif u["kind"] in ("open_loop", "hard_eval"):
            enable_prefix = u["kind"] == "open_loop"
            log_dir = pathlib.Path(REMOTE_OUT) / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            vllm_cmd = [
                str(py_bin), "-m", "vllm.entrypoints.openai.api_server",
                "--model", u["model_repo"], "--revision", str(pr["hf_commit_sha"]),
                "--kv-cache-dtype", u["kv_cache_dtype"],
                "--max-model-len", "20480", "--max-num-seqs", "64",
                "--gpu-memory-utilization", "0.90", "--host", "127.0.0.1", "--port", "8000",
                "--enable-prefix-caching" if enable_prefix else "--no-enable-prefix-caching",
            ]
            eval_cmd = (
                [str(py_bin), "-u", "-m", "bench.open_loop_bench", "--experiment-id", pr["experiment_id"], "--model-repo", u["model_repo"], "--base-url", "http://127.0.0.1:8000", "--output-dir", REMOTE_OUT, "--requests-per-qps", str(pr.get("requests_per_qps", 32)), "--qps", *[str(q) for q in pr.get("qps_levels", [0.5, 1.0, 2.0, 4.0, 8.0])]]
                if enable_prefix
                else [str(py_bin), "-u", "-m", "bench.hard_eval", "--experiment-id", pr["experiment_id"], "--model-repo", u["model_repo"], "--base-url", "http://127.0.0.1:8000", "--output-dir", REMOTE_OUT, "--concurrency", "4"]
            )
            with open(log_dir / f"{{pr['experiment_id']}}_vllm.log", "w", encoding="utf-8") as lf:
                proc = subprocess.Popen(vllm_cmd, stdout=lf, stderr=subprocess.STDOUT, env=base_env, start_new_session=True)
                try:
                    t0 = time.monotonic()
                    ready = False
                    while time.monotonic() - t0 < 420.0:
                        if proc.poll() is not None:
                            break
                        try:
                            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3.0) as r:
                                if r.status == 200:
                                    ready = True
                                    break
                        except Exception:
                            pass
                        time.sleep(2.0)
                    if ready:
                        rc = subprocess.run(eval_cmd, env=base_env, check=False).returncode
                finally:
                    if proc.poll() is None:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                            proc.wait(timeout=15)
                        except Exception:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    time.sleep(3.0)
    except Exception as exc:
        print(f"[vm-sup] ERROR in {{uid}}: {{type(exc).__name__}}: {{exc}}", flush=True)
        rc = 1

    elapsed = round(time.monotonic() - t_u0, 2)
    if rc == 0:
        COMPLETED.add(uid)
        state["completed_units"] = sorted(COMPLETED)
        print(f"[vm-sup] COMPLETED {{uid}} in {{elapsed}}s", flush=True)
    else:
        state["failed_units"].append({{"unit_id": uid, "rc": rc, "elapsed_sec": elapsed}})
        print(f"[vm-sup] FAILED {{uid}} rc={{rc}} in {{elapsed}}s", flush=True)
    state["current_unit"] = None
    _write_state(state)

state["status"] = "ALL_DONE"
state["phase"] = "ALL_DONE"
state["current_unit"] = None
_write_state(state)
print("[vm-sup] ALL_DONE", flush=True)
'''


def run_local_final_analysis(
    out_dir: Path,
    repo_dir: Path,
    *,
    hardware_label: str,
    gpu_tag: str = "a100_80g",
) -> dict[str, Any]:
    """Run local audit_v3 --require-live, bench.analyze, empirical cost/1M tok, claim register, and issue draft."""
    py_bin = repo_dir / ".venv" / "bin" / "python"
    if not py_bin.is_file():
        py_bin = Path(sys.executable)
    results: dict[str, Any] = {"hardware_label": hardware_label, "gpu_tag": gpu_tag, "audit_rc": None, "analyze_rc": None}

    kp_candidates = [
        out_dir / "reports" / "kernel_profile_v3_stage2_a100_80g.json",
        out_dir / "reports" / "kernel_profile_v3_h100.json",
        out_dir / "reports" / "kernel_profile_v3_g4.json",
    ]
    kp_path = next((p for p in kp_candidates if p.is_file()), None)
    summary_path = repo_dir / "reports" / f"analysis_summary_v3_{gpu_tag}.json"
    figures_dir = repo_dir / f"figures_v3_{gpu_tag}"

    audit_cmd = [
        str(py_bin), "-m", "bench.audit_v3",
        "--results-dir", str(out_dir),
        "--model-registry", str(repo_dir / "reports" / "model_registry.json"),
        "--worker-lock", str(repo_dir / "requirements-worker-lock.txt"),
        "--audit-out", str(out_dir / "reports" / "v3_integrity_audit_live.json"),
        "--require-live",
    ]
    if kp_path is not None:
        audit_cmd.extend(["--kernel-profile", str(kp_path)])
    results["audit_rc"] = subprocess.run(audit_cmd, cwd=str(repo_dir), check=False).returncode

    if (out_dir / "raw").is_dir() and any((out_dir / "raw").glob("*.jsonl")):
        ana_cmd = [
            str(py_bin), "-m", "bench.analyze",
            "--results-dir", str(out_dir),
            "--figures-dir", str(figures_dir),
            "--summary-out", str(summary_path),
            "--n-bootstrap", "2000",
            "--seed", "42",
        ]
        if kp_path is not None:
            ana_cmd.extend(["--kernel-profile", str(kp_path)])
        results["analyze_rc"] = subprocess.run(ana_cmd, cwd=str(repo_dir), check=False).returncode
        results["figures_dir"] = str(figures_dir)
        results["summary_path"] = str(summary_path)

    # Empirical Cost per 1M output tokens (from verified CU/hr + direct wall-time goodput)
    ledger_path = out_dir / "budget_ledger_stage2.json"
    emp_cu_per_hr: float | None = None
    if ledger_path.is_file():
        try:
            emp_cu_per_hr = json.loads(ledger_path.read_text(encoding="utf-8")).get("empirical_a100_80g_cu_per_hr")
        except Exception:
            emp_cu_per_hr = None
    if summary_path.is_file():
        sdata = json.loads(summary_path.read_text(encoding="utf-8"))
        # Explicitly documented illustrative Colab Pro+/PAYG CU pricing assumption (never unlabelled!)
        cu_price_usd_assumptions = {"payg_0_10_per_cu": 0.10, "pro_plus_0_10_per_cu": 0.09998}
        cost_rows: list[dict[str, Any]] = []
        for t in sdata.get("tier_summaries", []):
            gp = t.get("goodput_tok_per_sec")
            if gp is None or float(gp) <= 0:
                continue
            gp_f = float(gp)
            cu_per_1m = round((emp_cu_per_hr / 3600.0) * (1_000_000.0 / gp_f), 4) if emp_cu_per_hr else None
            cost_rows.append({
                "experiment_id": t.get("experiment_id"),
                "mode": t.get("mode"),
                "context_bucket": t.get("context_bucket"),
                "concurrency": t.get("concurrency"),
                "goodput_tok_per_sec": round(gp_f, 3),
                "empirical_cu_per_hr": emp_cu_per_hr,
                "cu_per_1m_output_tokens": cu_per_1m,
                "usd_per_1m_tokens_at_0_10_per_cu": round(cu_per_1m * cu_price_usd_assumptions["payg_0_10_per_cu"], 4) if cu_per_1m is not None else None,
            })
        cost_json = repo_dir / "reports" / f"cost_per_1m_tokens_v3_{gpu_tag}.json"
        cost_md = repo_dir / "reports" / f"cost_per_1m_tokens_v3_{gpu_tag}.md"
        atomic_write_json(cost_json, {
            "generated_at_utc": utc_now_iso(),
            "hardware_label": hardware_label,
            "empirical_cu_per_hr": emp_cu_per_hr,
            "pricing_assumption_note": "USD estimates use explicit Colab PAYG assumption ($0.10/CU). Verify live invoice before citing externally.",
            "rows": cost_rows,
        })
        md_lines = [
            f"# Empirical Cost per 1M Output Tokens — {hardware_label}",
            "",
            f"- **Empirical CU/hr:** `{emp_cu_per_hr}` (unavailable if ledger lacks >=60s measured interval)",
            "- **Pricing assumption:** `$0.10 / CU` (explicit Colab PAYG assumption; verify invoice for production claims).",
            "",
            "| Experiment | Mode | Bucket | c | Goodput (tok/s) | CU / 1M tok | USD / 1M tok (@$0.10/CU) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for r in cost_rows:
            md_lines.append(f"| `{r['experiment_id']}` | `{r['mode']}` | `{r['context_bucket']}` | {r['concurrency']} | {r['goodput_tok_per_sec']} | {r['cu_per_1m_output_tokens']} | {r['usd_per_1m_tokens_at_0_10_per_cu']} |")
        cost_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        results["cost_json_path"] = str(cost_json)
        results["cost_md_path"] = str(cost_md)

    # Claim-evidence register (strictly separating measured GPU vs deferred hardware)
    claim_path = repo_dir / "reports" / "claim_evidence_register_v3.md"
    claim_lines = [
        f"# Claim–Evidence Register V3 ({utc_now_iso()})",
        "",
        f"## Proven / Measured on {hardware_label}",
        f"- **Results Directory:** `{out_dir}`",
        f"- **Integrity Audit (`audit_v3 --require-live`) rc:** `{results['audit_rc']}`",
        f"- **Analysis Summary:** `{summary_path}` (rc=`{results['analyze_rc']}`)",
        f"- **Kernel Profile Artifact:** `{kp_path}`",
        "",
        "## Deferred / Unverified Hardware",
        "- Any target GPU not matching the measured runtime above remains **UNVERIFIED / DEFERRED**.",
        "- Never extrapolate A100 SM80 or H100 SM90 results to G4 Blackwell SM12.0 without live execution evidence.",
        "",
    ]
    claim_path.write_text("\n".join(claim_lines), encoding="utf-8")
    results["claim_register_path"] = str(claim_path)

    # Human-review-only vLLM upstream issue draft (NEVER auto-published)
    if kp_path is not None:
        kp_data = json.loads(kp_path.read_text(encoding="utf-8"))
        draft_path = repo_dir / "docs" / "VLLM_UPSTREAM_ISSUE_DRAFT.md"
        draft_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# [DRAFT FOR HUMAN REVIEW — DO NOT AUTO-PUBLISH] vLLM 0.35.0 Warm Shared-Prefix RAG `kv_cache_dtype=fp8` Analysis",
            "",
            f"- **Hardware:** {hardware_label}",
            f"- **Kernel Profile Artifact:** `{kp_path}`",
            f"- **Generated (UTC):** `{utc_now_iso()}`",
            "",
            "## Observed Worker-Level CUDA Kernel Attribution",
            "",
        ]
        for entry in kp_data.get("profiles", []):
            pr = entry.get("primary_result") or {}
            lines.append(f"### {entry.get('profile_id')} (`backend={pr.get('backend')}`, `total_cuda_ms={pr.get('total_cuda_kernel_ms')}`)")
            lines.append("```json")
            lines.append(json.dumps(pr.get("category_breakdown_pct", {}), indent=2))
            lines.append("```")
            for k in (pr.get("top_kernels") or [])[:10]:
                lines.append(f"- `{k.get('time_pct')}%` (`{k.get('total_time_ms')} ms`, `n={k.get('instances')}`) `{k.get('kernel_name')}`")
            lines.append("")
        draft_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        results["issue_draft_path"] = str(draft_path)

    return results


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "180"
    return env


def _run_colab(
    args: list[str],
    *,
    colab_bin: str = "colab",
    timeout_sec: float = 180.0,
    abort_event: threading.Event | None = None,
    stream_to_stdout: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    started = utc_now_iso()
    proc = subprocess.Popen(
        [colab_bin, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_colab_env(),
    )
    out_lines: list[str] = []
    err_lines: list[str] = []

    def _drain(pipe: Any, buf: list[str], mirror: bool) -> None:
        assert pipe is not None
        for ln in iter(pipe.readline, ""):
            buf.append(ln)
            if mirror:
                sys.stdout.write(ln)
                sys.stdout.flush()
        pipe.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_lines, stream_to_stdout), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_lines, False), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    aborted = False
    while proc.poll() is None:
        if abort_event is not None and abort_event.is_set():
            aborted = True
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        if (time.monotonic() - t0) >= timeout_sec:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        time.sleep(0.5)
    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)
    return {
        "cmd": [colab_bin, *args],
        "started_at_utc": started,
        "finished_at_utc": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "returncode": -1 if (timed_out or aborted) else int(proc.returncode or 0),
        "timed_out": timed_out,
        "aborted": aborted,
        "stdout": "".join(out_lines),
        "stderr": "".join(err_lines),
    }


def _extract_json_marker(text: str, marker: str = "__STAGE2_JSON__:") -> dict[str, Any] | None:
    for ln in reversed(text.splitlines()):
        idx = ln.find(marker)
        if idx >= 0:
            try:
                return json.loads(ln[idx + len(marker) :].strip())
            except json.JSONDecodeError:
                continue
    return None


def _build_repo_bundle(repo_dir: Path, out_tar: Path) -> None:
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in (
            "bench",
            "scripts",
            "pyproject.toml",
            "requirements-worker.txt",
            "requirements-worker-lock.txt",
            "reports/model_registry.json",
        ):
            p = repo_dir / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)


def _compute_dir_sha256(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "SHA256SUMS" or p.name.startswith("."):
            continue
        rel = p.relative_to(root).as_posix()
        out[rel] = sha256_file(p)
    return out


def _write_sha256sums(root: Path) -> Path:
    digests = _compute_dir_sha256(root)
    sums_path = root / "SHA256SUMS"
    lines = [f"{h}  {rel}" for rel, h in sorted(digests.items())]
    sums_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return sums_path


_GDRIVE_PUSH_LOCK = threading.Lock()


def _stage_to_lexvard_drive(local_dir: Path, stage_dir: Path, *, push_drive: bool = False, wait_push: bool = False) -> dict[str, Any]:
    """Copy completed non-secret Stage 2 artifacts to configured Drive stage dir (append-only, never overwriting)."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for p in sorted(local_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(local_dir)
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(p, dst)
            copied += 1
        elif hashlib.sha256(p.read_bytes()).hexdigest() != hashlib.sha256(dst.read_bytes()).hexdigest():
            ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            alt = dst.with_name(f"{dst.stem}_{ts_tag}{dst.suffix}")
            shutil.copy2(p, alt)
            copied += 1

    push_rc = None
    if push_drive and copied > 0 and shutil.which("gdrive"):
        def _do_push() -> int:
            with _GDRIVE_PUSH_LOCK:
                proc = subprocess.run(["gdrive", "push", "LEXVARD"], capture_output=True, text=True, timeout=300, check=False)
                return proc.returncode

        if wait_push:
            push_rc = _do_push()
        else:
            threading.Thread(target=_do_push, name="stage2-gdrive-push", daemon=True).start()
            push_rc = 0
    return {"staged_files_added": copied, "stage_dir": str(stage_dir), "gdrive_push_rc": push_rc}


def _remote_hw_probe_script() -> str:
    return r'''
import json, os, platform, re, shutil, subprocess, sys
from datetime import datetime, timezone

def _run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"rc": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}

res = {
    "probed_at_utc": datetime.now(timezone.utc).isoformat(),
    "hostname": platform.node(),
    "python_version": sys.version,
    "gpu_name": None,
    "vram_total_mib": None,
    "vram_total_gib": None,
    "compute_cap_smi": None,
    "driver_version": None,
    "cuda_driver_version": None,
    "torch_device_props": None,
    "free_h": _run(["free", "-h"])["stdout"],
    "df_local_scratch": _run(["df", "-h", "/local-scratch"])["stdout"],
    "df_content": _run(["df", "-h", "/content"])["stdout"],
    "local_scratch_exists": os.path.isdir("/local-scratch"),
    "local_scratch_free_gib": round(shutil.disk_usage("/local-scratch").free / (1024**3), 3) if os.path.isdir("/local-scratch") else None,
    "nvidia_smi_q_excerpt": _run(["nvidia-smi", "-q"])["stdout"][:6000],
    "tools": {"uv": shutil.which("uv"), "nsys": shutil.which("nsys")},
}
csv_p = _run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"])
if csv_p["rc"] == 0 and csv_p["stdout"].strip():
    parts = [x.strip() for x in csv_p["stdout"].strip().splitlines()[0].split(",")]
    if len(parts) >= 4:
        res["gpu_name"] = parts[0]
        res["vram_total_mib"] = float(parts[1])
        res["vram_total_gib"] = round(float(parts[1]) / 1024.0, 3)
        res["compute_cap_smi"] = parts[2]
        res["driver_version"] = parts[3]
smi_full = _run(["nvidia-smi"])["stdout"]
m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi_full or "")
if m:
    res["cuda_driver_version"] = m.group(1)
try:
    import torch
    res["torch_version"] = torch.__version__
    res["torch_cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        res["torch_device_props"] = {
            "name": pr.name,
            "major": int(pr.major),
            "minor": int(pr.minor),
            "compute_capability": f"{pr.major}.{pr.minor}",
            "total_memory_mib": round(pr.total_memory / (1024**2), 2),
            "total_memory_gib": round(pr.total_memory / (1024**3), 3),
            "multi_processor_count": int(pr.multi_processor_count),
        }
except Exception as exc:
    res["torch_error"] = f"{type(exc).__name__}: {exc}"
print("__STAGE2_JSON__:" + json.dumps(res), flush=True)
'''


def _remote_bootstrap_script(remote_repo: str, remote_out: str, remote_venv: str, hf_home: str) -> str:
    return f'''
import json, os, pathlib, shutil, subprocess, sys, tarfile, time

t0 = time.monotonic()
os.makedirs({remote_repo!r}, exist_ok=True)
os.makedirs({remote_out!r}, exist_ok=True)
os.makedirs({hf_home!r}, exist_ok=True)
os.environ["HF_HOME"] = {hf_home!r}
with tarfile.open("/content/repo_stage2_bundle.tar.gz", "r:gz") as tf:
    tf.extractall({remote_repo!r})

sys.path.insert(0, {remote_repo!r})
from scripts._colab_v3_common import ensure_locked_worker_venv

py_bin = ensure_locked_worker_venv(pathlib.Path({remote_repo!r}), pathlib.Path({remote_venv!r}))
uv_bin = shutil.which("uv")
freeze = subprocess.check_output([uv_bin, "pip", "freeze", "--python", str(py_bin)], text=True)
pathlib.Path({remote_out!r}, "requirements-worker-lock-v3-a100-80g.txt").write_text(freeze, encoding="utf-8")
pathlib.Path({remote_out!r}, "requirements-worker-lock-actual.txt").write_text(freeze, encoding="utf-8")
ver_json = subprocess.check_output([
    str(py_bin), "-c",
    "import json, torch, vllm, triton; print(json.dumps({{'vllm': vllm.__version__, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'triton': triton.__version__}}))"
], text=True).strip().splitlines()[-1]
out = {{"ok": True, "py_bin": str(py_bin), "versions": json.loads(ver_json), "nsys": shutil.which("nsys"), "elapsed_sec": round(time.monotonic() - t0, 2)}}
print("__STAGE2_JSON__:" + json.dumps(out), flush=True)
'''


def _remote_p0_fp8_proof_script(model_repo: str, expected_sha: str, hf_home: str, remote_out: str, remote_venv: str) -> str:
    py_bin = f"{remote_venv}/bin/python"
    return f'''
import json, os, pathlib, signal, subprocess, time, urllib.request

os.environ["HF_HOME"] = {hf_home!r}
os.makedirs({hf_home!r}, exist_ok=True)
p0_dir = pathlib.Path({remote_out!r}) / "p0_sm80_fp8_proof"
p0_dir.mkdir(parents=True, exist_ok=True)
py_bin = {py_bin!r}

# 1. Direct torch._scaled_mm FP8 test on SM 8.0
scaled_mm_code = r"""
import json, torch
out = {{"cc": None, "e4m3fn": {{}}, "e5m2": {{}}}}
pr = torch.cuda.get_device_properties(0)
out["cc"] = f"{{pr.major}}.{{pr.minor}}"
for name in ("float8_e4m3fn", "float8_e5m2"):
    dt = getattr(torch, name)
    try:
        a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt)
        b = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt).t()
        sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        _ = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        out[name.replace("float8_", "")] = {{"ok": True}}
    except Exception as exc:
        out[name.replace("float8_", "")] = {{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}
print(json.dumps(out))
"""
smm_proc = subprocess.run([py_bin, "-c", scaled_mm_code], capture_output=True, text=True, timeout=120, check=False)
scaled_mm = json.loads(smm_proc.stdout.strip().splitlines()[-1]) if smm_proc.returncode == 0 else {{"error": smm_proc.stderr[-1000:]}}

def _run_vllm_check(strict_flag, log_path, port, do_requests):
    env = os.environ.copy()
    env["HF_HOME"] = {hf_home!r}
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    if strict_flag:
        env["VLLM_STRICT_QUANT_SCHEME"] = "1"
    else:
        env.pop("VLLM_STRICT_QUANT_SCHEME", None)
    cmd = [
        py_bin, "-m", "vllm.entrypoints.openai.api_server",
        "--model", {model_repo!r}, "--revision", {expected_sha!r},
        "--kv-cache-dtype", "auto", "--max-model-len", "4096",
        "--max-num-seqs", "4", "--gpu-memory-utilization", "0.85",
        "--enforce-eager", "--host", "127.0.0.1", "--port", str(port),
    ]
    t0 = time.monotonic()
    ready = False
    reqs = []
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while time.monotonic() - t0 < 300.0:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=3.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(2.0)
            if ready and do_requests:
                for idx, msg in enumerate(["Reply with OK.", "Compute 3+4 as one digit."], start=1):
                    pl = json.dumps({{"model": {model_repo!r}, "messages": [{{"role": "user", "content": msg}}], "max_tokens": 32, "temperature": 0.0, "seed": 42, "chat_template_kwargs": {{"enable_thinking": False}}}}).encode()
                    req = urllib.request.Request(f"http://127.0.0.1:{{port}}/v1/chat/completions", data=pl, headers={{"Content-Type": "application/json"}}, method="POST")
                    with urllib.request.urlopen(req, timeout=120.0) as r:
                        body = json.loads(r.read().decode())
                        ch = (body.get("choices") or [{{}}])[0]
                        reqs.append({{"request_index": idx, "ok": r.status == 200, "content": (ch.get("message") or {{}}).get("content"), "usage": body.get("usage")}})
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=15)
                except Exception:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            time.sleep(3.0)
    txt = pathlib.Path(log_path).read_text(encoding="utf-8", errors="replace")
    q_lines = [ln for ln in txt.splitlines() if any(k in ln.lower() for k in ("marlin", "fp8", "quant", "strict", "w8a16", "w8a8", "fallback"))][:60]
    return {{"started": ready, "elapsed_sec": round(time.monotonic() - t0, 2), "requests": reqs, "quant_log_lines": q_lines, "log_tail": txt.splitlines()[-40:]}}

# 2. Strict W8A8 Negative Control
strict_res = _run_vllm_check(True, str(p0_dir / "p0_strict_w8a8_negative_control.log"), 8010, False)
# 3. Verified SM80 Marlin W8A16 Smoke
marlin_res = _run_vllm_check(False, str(p0_dir / "p0_marlin_w8a16_smoke.log"), 8011, True)

marlin_confirmed = marlin_res["started"] and len(marlin_res["requests"]) == 2 and all(r["ok"] for r in marlin_res["requests"]) and any("marlin" in ln.lower() for ln in marlin_res["quant_log_lines"])
summary = {{
    "hardware_label": "NVIDIA A100-SXM4-80GB (SM 8.0)",
    "model_repo": {model_repo!r},
    "revision": {expected_sha!r},
    "torch_scaled_mm_sm80": scaled_mm,
    "strict_negative_control": strict_res,
    "strict_status": "SM80_STRICT_W8A8_REJECTED_AS_EXPECTED" if not strict_res["started"] else "UNEXPECTED_STRICT_STARTUP",
    "marlin_w8a16_smoke": marlin_res,
    "active_backend_label": "SM80_SW_FP8_W8A16_MARLIN" if marlin_confirmed else "SM80_FP8_BACKEND_CHECK_NEEDED",
}}
(p0_dir / "p0_sm80_fp8_proof.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("__STAGE2_JSON__:" + json.dumps({{"strict_status": summary["strict_status"], "active_backend_label": summary["active_backend_label"]}}), flush=True)
'''


def _remote_run_p2_server_eval_script(
    *,
    kind: str,  # "open_loop" or "hard_eval"
    experiment_id: str,
    model_repo: str,
    expected_sha: str,
    kv_cache_dtype: str,
    weight_size_gib: float,
    hf_home: str,
    remote_repo: str,
    remote_out: str,
    remote_venv: str,
    params: dict[str, Any],
) -> str:
    py_bin = f"{remote_venv}/bin/python"
    enable_prefix = kind == "open_loop"
    eval_cmd = (
        [
            py_bin, "-u", "-m", "bench.open_loop_bench",
            "--experiment-id", experiment_id,
            "--model-repo", model_repo,
            "--base-url", "http://127.0.0.1:8000",
            "--output-dir", remote_out,
            "--requests-per-qps", str(params.get("requests_per_qps", 32)),
            "--qps", *[str(q) for q in params.get("qps_levels", [0.5, 1.0, 2.0, 4.0, 8.0])],
        ]
        if kind == "open_loop"
        else [
            py_bin, "-u", "-m", "bench.hard_eval",
            "--experiment-id", experiment_id,
            "--model-repo", model_repo,
            "--base-url", "http://127.0.0.1:8000",
            "--output-dir", remote_out,
            "--concurrency", "4",
        ]
    )
    return f'''
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

os.environ["HF_HOME"] = {hf_home!r}
os.makedirs({hf_home!r}, exist_ok=True)
sys.path.insert(0, {remote_repo!r})
from scripts._colab_v3_common import ensure_hf_disk_headroom

# Evict ONLY inside isolated stage2 HF cache when disk headroom < 45 GiB
ensure_hf_disk_headroom({model_repo!r}, {expected_sha!r}, {weight_size_gib!r}, hf_home=pathlib.Path({hf_home!r}), min_headroom_gib=45.0)

py_bin = {py_bin!r}
env = os.environ.copy()
env["HF_HOME"] = {hf_home!r}
env["PATH"] = "{remote_venv}/bin:" + env.get("PATH", "")
env["PYTHONUNBUFFERED"] = "1"
vllm_cmd = [
    py_bin, "-m", "vllm.entrypoints.openai.api_server",
    "--model", {model_repo!r}, "--revision", {expected_sha!r},
    "--kv-cache-dtype", {kv_cache_dtype!r},
    "--max-model-len", "20480", "--max-num-seqs", "64",
    "--gpu-memory-utilization", "0.90",
    "--host", "127.0.0.1", "--port", "8000",
    "--enable-prefix-caching" if {enable_prefix!r} else "--no-enable-prefix-caching",
]
log_dir = pathlib.Path({remote_out!r}) / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
log_path = log_dir / "{experiment_id}_vllm.log"
rc = 1
with open(log_path, "w", encoding="utf-8") as lf:
    proc = subprocess.Popen(vllm_cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 420.0:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2.0)
        if not ready:
            raise RuntimeError("vLLM failed to become healthy within 420s")
        ev_p = subprocess.run({eval_cmd!r}, env=env, check=False)
        rc = ev_p.returncode
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        time.sleep(3.0)
print("__STAGE2_JSON__:" + json.dumps({{"rc": rc, "experiment_id": {experiment_id!r}}}), flush=True)
'''


def _exec_remote_detached(
    *,
    colab_bin: str,
    session_id: str,
    job_tag: str,
    script_code: str,
    timeout_sec: float,
    abort_event: threading.Event | None = None,
    poll_interval_sec: float = 15.0,
    stream_to_stdout: bool = True,
) -> dict[str, Any]:
    """Run a long remote script detached via nohup on the Colab VM and poll every 15s.

    Eliminates Jupyter WebSocket `Connection was lost.` failures on multi-minute jobs
    and continuously keeps the Colab runtime active headlessly without a browser tab.
    """
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in job_tag)[:64]
    remote_script = f"/content/_stage2_job_{safe_tag}.py"
    remote_log = f"/content/_stage2_job_{safe_tag}.log"
    remote_rc = f"/content/_stage2_job_{safe_tag}.rc"
    remote_pid = f"/content/_stage2_job_{safe_tag}.pid"

    # Upload script file via Contents API
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script_code)
        local_script = Path(tf.name)
    try:
        up = _run_colab(["upload", "-s", session_id, str(local_script), remote_script], colab_bin=colab_bin, timeout_sec=60.0)
        if up["returncode"] != 0:
            _adopt_server_assignment_into_colab_cli(session_id)
            up = _run_colab(["upload", "-s", session_id, str(local_script), remote_script], colab_bin=colab_bin, timeout_sec=60.0)
            if up["returncode"] != 0:
                return {"returncode": 1, "timed_out": False, "aborted": False, "stdout": "", "stderr": f"upload_failed:{up['stderr']}"}
    finally:
        local_script.unlink(missing_ok=True)

    # Launch detached via nohup + python3 -u
    launcher = f'''
import os, pathlib, subprocess
for p in ({remote_log!r}, {remote_rc!r}, {remote_pid!r}):
    try:
        os.remove(p)
    except FileNotFoundError:
        pass
cmd = (
    f"nohup python3 -u {remote_script} > {remote_log} 2>&1 ; "
    f"echo $? > {remote_rc}.tmp && mv {remote_rc}.tmp {remote_rc}"
)
p = subprocess.Popen(["bash", "-c", cmd], start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pathlib.Path({remote_pid!r}).write_text(str(p.pid), encoding="utf-8")
print(f"LAUNCHED_PID={{p.pid}}", flush=True)
'''
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(launcher)
        local_launch = Path(tf.name)
    try:
        lr = _run_colab(["exec", "-s", session_id, "--timeout", "60", "-f", str(local_launch)], colab_bin=colab_bin, timeout_sec=90.0)
        if lr["returncode"] != 0:
            return {"returncode": 1, "timed_out": False, "aborted": False, "stdout": lr["stdout"], "stderr": f"launch_failed:{lr['stderr']}"}
    finally:
        local_launch.unlink(missing_ok=True)

    t0 = time.monotonic()
    byte_offset = 0
    collected_out: list[str] = []
    consecutive_errors = 0

    while True:
        if abort_event is not None and abort_event.is_set():
            return {"returncode": -1, "timed_out": False, "aborted": True, "stdout": "".join(collected_out), "stderr": "aborted_by_budget_guard"}
        if (time.monotonic() - t0) >= timeout_sec:
            return {"returncode": -1, "timed_out": True, "aborted": False, "stdout": "".join(collected_out), "stderr": f"detached_job_timeout_{timeout_sec}s"}

        poll_code = f'''
import json, os, pathlib
log_p = pathlib.Path({remote_log!r})
rc_p = pathlib.Path({remote_rc!r})
off = {byte_offset!r}
chunk = ""
new_off = off
if log_p.is_file():
    with open(log_p, "rb") as fh:
        fh.seek(off)
        raw = fh.read(65536)
        new_off = off + len(raw)
        chunk = raw.decode("utf-8", errors="replace")
done = rc_p.is_file()
rc_val = int(rc_p.read_text().strip()) if done else None
print("__STAGE2_POLL__:" + json.dumps({{"done": done, "rc": rc_val, "new_off": new_off, "chunk": chunk}}), flush=True)
'''
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(poll_code)
            local_poll = Path(tf.name)
        try:
            pr = _run_colab(["exec", "-s", session_id, "--timeout", "45", "-f", str(local_poll)], colab_bin=colab_bin, timeout_sec=60.0)
        finally:
            local_poll.unlink(missing_ok=True)

        pmeta = _extract_json_marker(pr["stdout"], marker="__STAGE2_POLL__:")
        if pmeta is None:
            consecutive_errors += 1
            print(f"[stage2-poll] Transient poll hiccup #{consecutive_errors} on {job_tag}; refreshing proxy token...", flush=True)
            ref = _adopt_server_assignment_into_colab_cli(session_id)
            if not ref.get("ok") and consecutive_errors >= 3:
                return {
                    "returncode": 1,
                    "timed_out": False,
                    "aborted": False,
                    "stdout": "".join(collected_out),
                    "stderr": f"runtime_lost_during_{job_tag}:{ref}",
                }
            if consecutive_errors >= 6:
                return {
                    "returncode": 1,
                    "timed_out": False,
                    "aborted": False,
                    "stdout": "".join(collected_out),
                    "stderr": f"poll_failed_6x:{pr['stderr'][-600:]}",
                }
            time.sleep(min(poll_interval_sec, 10.0))
            continue

        consecutive_errors = 0
        byte_offset = int(pmeta.get("new_off", byte_offset))
        chunk = str(pmeta.get("chunk") or "")
        if chunk:
            collected_out.append(chunk)
            if stream_to_stdout:
                sys.stdout.write(chunk)
                sys.stdout.flush()
        if pmeta.get("done"):
            return {
                "returncode": int(pmeta.get("rc") or 0),
                "timed_out": False,
                "aborted": False,
                "stdout": "".join(collected_out),
                "stderr": "",
            }
        time.sleep(poll_interval_sec)


def _pull_remote_outputs(colab_bin: str, session_id: str, remote_out: str, local_dir: Path) -> list[str]:
    """Pack and pull non-binary Stage 2 outputs from Colab VM back to Ubuntu server atomically."""
    tar_script = f'''
import json, os, tarfile
src = {remote_out!r}
out_tar = "/content/stage2_sync.tar.gz"
added = []
with tarfile.open(out_tar, "w:gz") as tf:
    for root, _, files in os.walk(src):
        for fn in files:
            fp = os.path.join(root, fn)
            low = fn.lower()
            if low.endswith((".nsys-rep", ".sqlite")) or os.path.getsize(fp) > 25 * 1024 * 1024:
                continue
            arc = os.path.relpath(fp, src)
            tf.add(fp, arcname=arc)
            added.append(arc)
print("__STAGE2_JSON__:" + json.dumps({{"count": len(added)}}), flush=True)
'''
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(tar_script)
        sp = Path(tf.name)
    try:
        r = _run_colab(["exec", "-s", session_id, "--timeout", "180", "-f", str(sp)], colab_bin=colab_bin, timeout_sec=240.0)
    finally:
        sp.unlink(missing_ok=True)
    meta = _extract_json_marker(r["stdout"])
    if not meta or meta.get("count", 0) == 0:
        return []
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf2:
        local_tar = Path(tf2.name)
    try:
        dl = _run_colab(["download", "-s", session_id, "/content/stage2_sync.tar.gz", str(local_tar)], colab_bin=colab_bin, timeout_sec=180.0)
        if dl["returncode"] != 0 or not local_tar.is_file():
            return []
        extracted: list[str] = []
        local_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r:gz") as tar:
            for m in tar.getmembers():
                if not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts:
                    continue
                dest = local_dir / m.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                fh = tar.extractfile(m)
                if fh is None:
                    continue
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(fh.read())
                os.replace(tmp, dest)
                extracted.append(m.name)
        return extracted
    finally:
        local_tar.unlink(missing_ok=True)


def run_stage2_controller(args: argparse.Namespace) -> int:
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint_state.json"
    status_file = out_dir / ".stage2_live_cu_status.json"

    ckpt: dict[str, Any] = {
        "started_at_utc": utc_now_iso(),
        "hardware_label": "NVIDIA A100-SXM4-80GB (SM 8.0)",
        "completed_units": [],
        "failed_units": [],
        "unit_cu_ledger": [],
        "status": "INITIALIZING",
    }
    if args.resume and ckpt_path.is_file():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    reg = json.loads((args.repo_dir / "reports" / "model_registry.json").read_text(encoding="utf-8"))
    shas = {m["repo_id"]: m.get("sha") for m in reg.get("models", [])}
    program = build_stage2_program(shas)
    if args.priorities:
        allowed_p = set(args.priorities)
        program = [u for u in program if u.priority in allowed_p]

    session_id = args.session_id
    runtime_active = False
    attached_existing = False
    stop_reason: str | None = None
    abort_event = threading.Event()
    stop_monitor = threading.Event()
    cu_seq = 0
    cu_lock = threading.Lock()
    ledger_entries: list[dict[str, Any]] = []
    t_session_start: float | None = None
    b0: float | None = None
    guard: LiveBudgetGuard | None = None

    def _poll_usage_and_record(label: str, *, push_remote: bool = False) -> dict[str, Any]:
        nonlocal cu_seq, b0, guard
        with cu_lock:
            u = _run_colab(["usage"], colab_bin=args.colab_bin, timeout_sec=60.0)
            parsed = parse_colab_usage_output(u["stdout"] + "\n" + u["stderr"])
            bal = parsed.get("balance_cu")
            ts = u["finished_at_utc"]
            if b0 is None and bal is not None:
                b0 = bal
                guard = build_stage2_budget_guard(
                    status_file=status_file,
                    session_id=session_id,
                    allow_full_balance=args.allow_full_balance,
                    min_reserve_cu=args.min_reserve_cu,
                    drain_buffer_cu=args.drain_buffer_cu,
                    max_session_cu=args.max_session_cu,
                    initial_balance_cu=b0,
                )
            allowed = False
            reason = "unreadable_balance"
            if u["returncode"] == 0 and bal is not None:
                cu_seq += 1
                write_budget_status_snapshot(
                    status_file,
                    balance_cu=bal,
                    session_id=session_id,
                    sequence=cu_seq,
                    source="colab usage",
                    observed_at_utc=ts,
                )
                if push_remote and runtime_active:
                    _run_colab(["upload", "-s", session_id, str(status_file), DEFAULT_REMOTE_CU_STATUS], colab_bin=args.colab_bin, timeout_sec=30.0)
                assert guard is not None
                allowed, snap = guard.check_can_continue(label, estimated_step_cu=0.0)
                reason = str(snap.get("reason"))
            else:
                abort_event.set()
            delta = round(b0 - bal, 4) if (b0 is not None and bal is not None) else None
            entry = {
                "label": label,
                "timestamp_utc": ts,
                "balance_cu": bal,
                "delta_from_b0_cu": delta,
                "usage_rate_cu_per_hr": parsed.get("usage_rate_cu_per_hr"),
                "active_assignments": parsed.get("active_assignments"),
                "allowed": allowed,
                "reason": reason,
            }
            ledger_entries.append(entry)
            if not allowed and label not in ("teardown_before", "teardown_after"):
                abort_event.set()
            return entry

    def _stop_named_session_only() -> dict[str, Any]:
        stop_r = _run_colab(["stop", "-s", session_id], colab_bin=args.colab_bin, timeout_sec=90.0)
        sess_r = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
        return {
            "stop_cmd": stop_r["cmd"],
            "stop_rc": stop_r["returncode"],
            "sessions_after": parse_colab_sessions_output(sess_r["stdout"] + "\n" + sess_r["stderr"]),
        }

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_reason
        stop_reason = "USER_SIGNAL"
        abort_event.set()
        if runtime_active:
            _stop_named_session_only()
        raise SystemExit(130)

    prev_int = signal.signal(signal.SIGINT, _on_sig)
    prev_term = signal.signal(signal.SIGTERM, _on_sig)
    mon_thread: threading.Thread | None = None

    try:
        # 1. Preflight
        sess_pre = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
        sess_parsed = parse_colab_sessions_output(sess_pre["stdout"] + "\n" + sess_pre["stderr"])
        cp0 = _poll_usage_and_record("preflight_before_alloc")
        print(f"[stage2] Preflight: B0={b0} CU | drain_buffer={args.drain_buffer_cu} CU | active_sessions={sess_parsed['active_count']}", flush=True)
        if not cp0["allowed"]:
            ckpt["status"] = f"BLOCKED_BUDGET:{cp0['reason']}"
            atomic_write_json(ckpt_path, ckpt)
            return 2

        # 2. Attach or Allocate A100-80GB (--gpu A100 --high-mem, optional 1-shot default A100 probe)
        if args.attach_session:
            adopted = _adopt_server_assignment_into_colab_cli(
                session_id,
                endpoint_hint=args.attach_session,
            )
            if not adopted.get("ok"):
                print(f"[stage2] Failed to adopt session {args.attach_session}: {adopted}", file=sys.stderr)
                return 2
            attached_existing = True
            runtime_active = True
            t_session_start = time.monotonic()
            print(f"[stage2] Adopted active session {session_id}: {adopted}", flush=True)
        elif sess_parsed["active_count"] > 0:
            adopted = _adopt_server_assignment_into_colab_cli(session_id)
            if not adopted.get("ok"):
                print(f"[stage2] Failed to adopt existing session: {adopted}", file=sys.stderr)
                return 2
            attached_existing = True
            runtime_active = True
            t_session_start = time.monotonic()
            print(f"[stage2] Adopted existing active Colab session: {adopted}", flush=True)
        elif args.auto_allocate_a100:
            alloc_attempts = []
            plan: list[tuple[str, list[str]]] = [
                ("a100_high_mem_1", ["new", "-s", session_id, "--gpu", "A100", "--high-mem"]),
                ("a100_high_mem_2", ["new", "-s", session_id, "--gpu", "A100", "--high-mem"]),
            ]
            if args.try_default_a100_if_hm_503:
                plan.append(("a100_default_probe", ["new", "-s", session_id, "--gpu", "A100"]))
            for idx_a, (label_a, cmd_a) in enumerate(plan, start=1):
                print(f"[stage2] Allocation attempt {idx_a}/{len(plan)} ({label_a}): colab {' '.join(cmd_a)} ...", flush=True)
                al = _run_colab(cmd_a, colab_bin=args.colab_bin, timeout_sec=180.0)
                s_chk = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
                s_parsed = parse_colab_sessions_output(s_chk["stdout"] + "\n" + s_chk["stderr"])
                u_chk = _poll_usage_and_record(f"after_alloc_{label_a}")
                alloc_attempts.append({
                    "attempt": idx_a,
                    "label": label_a,
                    "cmd": cmd_a,
                    "rc": al["returncode"],
                    "timed_out": al["timed_out"],
                    "elapsed_sec": al["elapsed_sec"],
                    "stdout_tail": al["stdout"][-800:],
                    "stderr_tail": al["stderr"][-800:],
                    "sessions": s_parsed,
                    "usage": u_chk,
                })
                if al["returncode"] == 0 or any(session_id in ln for ln in s_parsed["sessions"]):
                    runtime_active = True
                    t_session_start = time.monotonic()
                    break
                if idx_a < len(plan) and s_parsed["active_count"] == 0 and (u_chk["delta_from_b0_cu"] is None or abs(u_chk["delta_from_b0_cu"]) <= 0.005):
                    wait_s = 45.0 if label_a == "a100_high_mem_1" else 5.0
                    print(f"[stage2] {label_a} failed (0 sessions, 0.00 CU delta); waiting {wait_s:.0f}s before next attempt...", flush=True)
                    time.sleep(wait_s)
                else:
                    break
            ckpt["allocation_attempts"] = alloc_attempts
            if not runtime_active:
                ckpt["status"] = "ALLOCATION_UNAVAILABLE"
                atomic_write_json(ckpt_path, ckpt)
                print("[stage2] A100 allocation unavailable after bounded attempts.", flush=True)
                print(format_browser_fallback_command(), flush=True)
                return 3
        else:
            print("[stage2] No active session and --auto-allocate-a100 not set.", file=sys.stderr)
            return 2

        # Start 30s background live CU monitor
        def _bg_monitor() -> None:
            while not stop_monitor.wait(30.0):
                if not runtime_active:
                    break
                ev = _poll_usage_and_record("bg_monitor_30s", push_remote=True)
                if not ev["allowed"]:
                    print(f"[stage2-monitor] DRAIN/STOP triggered: {ev['reason']}", flush=True)
                    abort_event.set()
                    break

        mon_thread = threading.Thread(target=_bg_monitor, name="stage2-cu-monitor", daemon=True)
        mon_thread.start()

        # 3. Strict A100-80GB Hardware Gate BEFORE downloading any weights
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(_remote_hw_probe_script())
            hp_path = Path(tf.name)
        try:
            hp_res = _run_colab(["exec", "-s", session_id, "--timeout", "180", "-f", str(hp_path)], colab_bin=args.colab_bin, timeout_sec=240.0)
        finally:
            hp_path.unlink(missing_ok=True)
        hw_info = _extract_json_marker(hp_res["stdout"]) or {"raw_stdout": hp_res["stdout"][-1500:], "raw_stderr": hp_res["stderr"][-1500:]}
        hw_ok, hw_code, hw_msg = verify_a100_80g_hardware_gate(hw_info)
        hw_info["hardware_gate"] = {"passed": hw_ok, "status": hw_code, "message": hw_msg}
        atomic_write_json(out_dir / "hardware_probe_a100_80g.json", hw_info)
        print(f"[stage2] Hardware gate: {hw_code} — {hw_msg}", flush=True)
        if not hw_ok:
            stop_reason = "HARDWARE_MISMATCH"
            ckpt["status"] = hw_code
            ckpt["hardware_gate"] = hw_info["hardware_gate"]
            atomic_write_json(ckpt_path, ckpt)
            if hw_code == "HARDWARE_MISMATCH_40GB":
                print("\n=== COLAB BROWSER TERMINAL FALLBACK COMMAND (A100-80GB) ===", flush=True)
                print(format_browser_fallback_command(), flush=True)
            return 4

        # 4. Upload repo bundle + ONE self-driving detached VM supervisor script
        with tempfile.TemporaryDirectory(prefix="stage2-up-") as td:
            bundle = Path(td) / "repo_stage2_bundle.tar.gz"
            _build_repo_bundle(args.repo_dir, bundle)
            up = _run_colab(["upload", "-s", session_id, str(bundle), "/content/repo_stage2_bundle.tar.gz"], colab_bin=args.colab_bin, timeout_sec=120.0)
            if up["returncode"] != 0:
                _adopt_server_assignment_into_colab_cli(session_id)
                up = _run_colab(["upload", "-s", session_id, str(bundle), "/content/repo_stage2_bundle.tar.gz"], colab_bin=args.colab_bin, timeout_sec=120.0)
                if up["returncode"] != 0:
                    raise RuntimeError(f"Failed uploading repo bundle: {up['stderr']}")

            sup_code = build_remote_self_driving_supervisor_script(
                units_plan=[
                    {
                        "unit_id": u.unit_id,
                        "priority": u.priority,
                        "kind": u.kind,
                        "model_repo": u.model_repo,
                        "model_family": u.model_family,
                        "quant_format": u.quant_format,
                        "kv_cache_dtype": u.kv_cache_dtype,
                        "params": u.params,
                    }
                    for u in program
                ],
                completed_units=list(ckpt.get("completed_units") or []),
                remote_repo=DEFAULT_REMOTE_REPO,
                remote_out=DEFAULT_REMOTE_OUT,
                remote_venv=DEFAULT_REMOTE_VENV,
                hf_home=args.hf_home,
                hardware_target="A100-80GB",
            )
            sup_local = Path(td) / "stage2_vm_supervisor.py"
            sup_local.write_text(sup_code, encoding="utf-8")
            up_sup = _run_colab(["upload", "-s", session_id, str(sup_local), "/content/stage2_vm_supervisor.py"], colab_bin=args.colab_bin, timeout_sec=60.0)
            if up_sup["returncode"] != 0:
                raise RuntimeError(f"Failed uploading VM supervisor: {up_sup['stderr']}")

        # Launch ONE detached nohup VM supervisor (survives any Ubuntu network/WebSocket hiccup!)
        launch_sup = (
            "import os, pathlib, subprocess\n"
            "for p in ('/content/stage2_stop_signal',):\n"
            "    try: os.remove(p)\n"
            "    except FileNotFoundError: pass\n"
            "p = subprocess.Popen(['bash', '-c', 'nohup python3 -u /content/stage2_vm_supervisor.py > /content/stage2_vm_supervisor.log 2>&1 & echo $! > /content/stage2_vm_supervisor.pid'], "
            "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "print('VM_SUPERVISOR_LAUNCHED', flush=True)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(launch_sup)
            lp = Path(tf.name)
        try:
            lr = _run_colab(["exec", "-s", session_id, "--timeout", "60", "-f", str(lp)], colab_bin=args.colab_bin, timeout_sec=90.0)
            if lr["returncode"] != 0:
                raise RuntimeError(f"Failed launching VM supervisor: {lr['stderr']}")
        finally:
            lp.unlink(missing_ok=True)
        print("[stage2] Launched self-driving detached VM supervisor (/content/stage2_vm_supervisor.py).", flush=True)

        # 5. Resilient polling loop: NEVER kills live GPU on WebSocket/proxy hiccups!
        completed_set = set(ckpt.get("completed_units") or [])
        last_pulled_done: set[str] = set(completed_set)
        consecutive_poll_errs = 0
        while True:
            cu_ev = _poll_usage_and_record("supervisor_poll", push_remote=True)
            if not cu_ev["allowed"] or abort_event.is_set():
                stop_reason = "BUDGET_DRAIN"
                print(f"[stage2] BUDGET_DRAIN triggered ({cu_ev['reason']}); signaling VM graceful drain...", flush=True)
                with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tf:
                    tf.write("drain\n")
                    sp = Path(tf.name)
                try:
                    _run_colab(["upload", "-s", session_id, str(sp), "/content/stage2_stop_signal"], colab_bin=args.colab_bin, timeout_sec=30.0)
                finally:
                    sp.unlink(missing_ok=True)
                _pull_remote_outputs(args.colab_bin, session_id, DEFAULT_REMOTE_OUT, out_dir)
                _write_sha256sums(out_dir)
                ckpt["status"] = f"BUDGET_DRAIN:{cu_ev['reason']}"
                atomic_write_json(ckpt_path, ckpt)
                break

            poll_py = (
                "import json, pathlib\n"
                f"sp = pathlib.Path({DEFAULT_REMOTE_OUT!r}) / 'vm_supervisor_state.json'\n"
                "st = json.loads(sp.read_text()) if sp.is_file() else {'status': 'STARTING'}\n"
                "lp = pathlib.Path('/content/stage2_vm_supervisor.log')\n"
                "tail = lp.read_text(errors='replace').splitlines()[-8:] if lp.is_file() else []\n"
                "print('__STAGE2_JSON__:' + json.dumps({'state': st, 'log_tail': tail}), flush=True)\n"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(poll_py)
                pp = Path(tf.name)
            try:
                pr = _run_colab(["exec", "-s", session_id, "--timeout", "45", "-f", str(pp)], colab_bin=args.colab_bin, timeout_sec=60.0)
            finally:
                pp.unlink(missing_ok=True)

            pm = _extract_json_marker(pr["stdout"])
            if pm is None:
                consecutive_poll_errs += 1
                backoff_s = min(60.0, 5.0 * consecutive_poll_errs)
                print(f"[stage2] Transient poll error #{consecutive_poll_errs}; refreshing proxy token (NEVER stopping VM)...", flush=True)
                ref = _adopt_server_assignment_into_colab_cli(session_id)
                if not ref.get("ok"):
                    sess_chk = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
                    sess_p = parse_colab_sessions_output(sess_chk["stdout"] + "\n" + sess_chk["stderr"])
                    if sess_p["active_count"] == 0:
                        print("[stage2] Server confirms VM vanished (PREEMPTED). Preserving checkpoints and exiting without stop.", flush=True)
                        ckpt["status"] = "PREEMPTED"
                        atomic_write_json(ckpt_path, ckpt)
                        return 10
                time.sleep(backoff_s)
                continue

            consecutive_poll_errs = 0
            vm_state = pm.get("state") or {}
            vm_done = set(vm_state.get("completed_units") or [])
            vm_status = str(vm_state.get("status") or "RUNNING")
            newly_done = sorted(vm_done - last_pulled_done)

            if newly_done or (vm_state.get("bootstrap") and not (out_dir / "env_manifest_v3_a100_80g.json").is_file()):
                pulled = _pull_remote_outputs(args.colab_bin, session_id, DEFAULT_REMOTE_OUT, out_dir)
                _write_sha256sums(out_dir)
                if vm_state.get("bootstrap"):
                    atomic_write_json(
                        out_dir / "env_manifest_v3_a100_80g.json",
                        {
                            "generated_at_utc": utc_now_iso(),
                            "hardware_label": "NVIDIA A100-SXM4-80GB (SM 8.0)",
                            "session_id": session_id,
                            "attached_existing": attached_existing,
                            "hardware_probe": hw_info,
                            "bootstrap": vm_state["bootstrap"],
                            "isolated_hf_home": args.hf_home,
                        },
                    )
                completed_set |= vm_done
                last_pulled_done |= vm_done
                ckpt["completed_units"] = sorted(completed_set)
                ckpt["failed_units"] = vm_state.get("failed_units") or []
                ckpt["vm_phase"] = vm_state.get("phase")
                ckpt["current_unit"] = vm_state.get("current_unit")
                atomic_write_json(ckpt_path, ckpt)
                if newly_done:
                    print(f"[stage2] Synced newly completed units: {newly_done} (pulled={len(pulled)}, CU={cu_ev.get('balance_cu')})", flush=True)
                if args.stage_to_drive_dir is not None:
                    _stage_to_lexvard_drive(out_dir, args.stage_to_drive_dir, push_drive=args.push_drive_incremental)

            if vm_status == "ALL_DONE":
                stop_reason = "ALL_DONE"
                ckpt["status"] = "ALL_DONE"
                _pull_remote_outputs(args.colab_bin, session_id, DEFAULT_REMOTE_OUT, out_dir)
                _write_sha256sums(out_dir)
                atomic_write_json(ckpt_path, ckpt)
                print("[stage2] VM supervisor reported ALL_DONE!", flush=True)
                break
            if vm_status == "BOOTSTRAP_FAILED":
                print(f"[stage2] VM bootstrap failed: {vm_state.get('bootstrap')}", flush=True)
                ckpt["status"] = "BOOTSTRAP_FAILED"
                atomic_write_json(ckpt_path, ckpt)
                break

            time.sleep(25.0)

        return 0
    finally:
        stop_monitor.set()
        if mon_thread is not None:
            mon_thread.join(timeout=5.0)
        teardown_info: dict[str, Any] = {
            "runtime_active_before_teardown": runtime_active,
            "stop_reason": stop_reason,
            "stopped_runtime": False,
        }
        # STRICT RULE 1: ONLY call colab stop on ALL_DONE, BUDGET_DRAIN, HARDWARE_MISMATCH, or USER_SIGNAL.
        # NEVER kill a live GPU on transient WebSocket/proxy/polling errors!
        if runtime_active and should_stop_runtime_on_exit(stop_reason):
            _poll_usage_and_record("teardown_before")
            teardown_info.update(_stop_named_session_only())
            teardown_info["stopped_runtime"] = True
            _poll_usage_and_record("teardown_after")
        elif runtime_active:
            print(f"[stage2] Preserving live runtime (stop_reason={stop_reason!r} not in terminal stop set).", flush=True)
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

        wall_sec = round(time.monotonic() - t_session_start, 2) if t_session_start else 0.0
        b_end = ledger_entries[-1]["balance_cu"] if ledger_entries else None
        cu_delta = round(b0 - b_end, 4) if (b0 is not None and b_end is not None) else None
        emp_cu_hr = round(cu_delta / (wall_sec / 3600.0), 3) if (wall_sec >= 60.0 and cu_delta is not None and cu_delta >= 0.0) else None

        ledger = {
            "session_id": session_id,
            "hardware_label": "NVIDIA A100-SXM4-80GB (SM 8.0)",
            "b0_cu": b0,
            "b_end_cu": b_end,
            "cu_delta_total": cu_delta,
            "wall_time_sec": wall_sec,
            "empirical_a100_80g_cu_per_hr": emp_cu_hr,
            "stop_reason": stop_reason,
            "teardown": teardown_info,
            "entries": ledger_entries,
        }
        atomic_write_json(out_dir / "budget_ledger_stage2.json", ledger)
        ckpt["finished_at_utc"] = utc_now_iso()
        ckpt["budget_summary"] = {
            "b0_cu": b0,
            "b_end_cu": b_end,
            "cu_delta_total": cu_delta,
            "empirical_a100_80g_cu_per_hr": emp_cu_hr,
        }
        atomic_write_json(ckpt_path, ckpt)
        _write_sha256sums(out_dir)
        if args.stage_to_drive_dir is not None:
            _stage_to_lexvard_drive(out_dir, args.stage_to_drive_dir, push_drive=args.push_drive_incremental, wait_push=True)
        if stop_reason in ("ALL_DONE", "BUDGET_DRAIN"):
            ana_res = run_local_final_analysis(out_dir, args.repo_dir, hardware_label="NVIDIA A100-SXM4-80GB (SM 8.0)")
            atomic_write_json(out_dir / "local_final_analysis_status.json", ana_res)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2 Hybrid A100-SXM4-80GB (SM 8.0) Controller.")
    p.add_argument("--attach-session", default=None, help="Attach to existing active Colab A100-80GB session.")
    p.add_argument("--auto-allocate-a100", action="store_true", help="Allocate A100 --high-mem if no session is active.")
    p.add_argument("--try-default-a100-if-hm-503", action="store_true", help="If A100 --high-mem 503s, test 1 default --gpu A100 attempt gated by strict >=75,000 MiB VRAM check.")
    p.add_argument("--session-id", default=DEFAULT_STAGE2_SESSION)
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE2_OUTPUT_DIR)
    p.add_argument("--hf-home", default=DEFAULT_STAGE2_HF_HOME)
    p.add_argument("--allow-full-balance", action="store_true", help="Authorize spending balance down to drain buffer.")
    p.add_argument("--min-reserve-cu", type=float, default=0.0)
    p.add_argument("--drain-buffer-cu", type=float, default=2.0)
    p.add_argument("--max-session-cu", type=float, default=None)
    p.add_argument("--priorities", nargs="*", choices=["P0", "P0.5", "P1", "P2", "P3", "P4"], default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--colab-bin", default="colab")
    p.add_argument("--stage-to-drive-dir", type=Path, default=DEFAULT_DRIVE_STAGE_DIR)
    p.add_argument("--push-drive-incremental", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_stage2_controller(args)


if __name__ == "__main__":
    raise SystemExit(main())
