#!/usr/bin/env python3
"""Host-side resumable supervisor for end-to-end Modal V3 research execution.

Tracks & Ephemeral Execution Sequence:
- Step 0 (PREFETCH): CPU-only HF model prefetch into persistent `vllm-quant-hf-cache`
- Track A (`A100-80GB` PCIe, SM 8.0):
    * A1: Level 1 HW Probe + Level 2 SM80 FP8 Path Proof
    * A2: Sustained Worker-Level CUDA Kernel Profiling (c=16 & c=64, n=64, Warm 8k)
    * A3-Pass1: Complete 6-cell V3 SHA-256 Matrix (k=1)
    * A4: Open-Loop Poisson QPS + 72-Prompt Hard Eval
    * A3-Pass2: Counterbalanced k=2/k=3 Confirmation on flagship cells
- Track B (`B200` 180GB HBM3e SM 10.0 -> fail-fast fallback `H200` 141GB SM 9.0):
    * B1: Combined HW probe + `torch._scaled_mm` + Triton `fp8e4nv` + `VLLM_STRICT_QUANT_SCHEME=1`
      2-req W8A8 smoke (`kv=auto` & `kv=fp8`) + worker CUDA kernel trace in ONE container
    * B2: Matched 8k (Cold+Warm, c=1,4,16,64): Pass 1 (k=1 across 5 cells) + Pass 2 (k=3 on FP8 auto, k=2 on FP8 fp8)
    * B3: Gemma 4-31B-FP8 Double-Wall Unlock (8k & 16k, kv=auto & kv=fp8)
    * B4: Sustained c=64 Warm 8k CUDA kernel diff (FP8 & CT-INT4/8) + native FP8 Hard Eval & Open-Loop
- Track C (Causal Proof + 3rd-Tier Workstation Anchor):
    * C1: A100-80GB exact 1,600-token-aligned 2x2 causal ablation
    * C2: RTX-PRO-6000 96GB SM 12.0 combined HW probe/strict W8A8 smoke + k=1 matched 8k FP8 kv=auto
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.schemas import utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402
from scripts.drive_append_uploader import DriveAppendUploader, sha256_file  # noqa: E402

# Configurable per-second GPU budget weights (override via environment if needed)
MODAL_RATE_USD_PER_SEC: dict[str, float] = {
    "A100-80GB": float(os.environ.get("MODAL_RATE_A100_SEC", "0.00075")),
    "RTX-PRO-6000": float(os.environ.get("MODAL_RATE_RTX6000_SEC", "0.00094")),
    "H100": float(os.environ.get("MODAL_RATE_H100_SEC", "0.00119")),
    "H200": float(os.environ.get("MODAL_RATE_H200_SEC", "0.00139")),
    "B200": float(os.environ.get("MODAL_RATE_B200_SEC", "0.00208")),
    "CPU_PREFETCH": float(os.environ.get("MODAL_RATE_CPU_SEC", "0.00010")),
}

GLOBAL_HARD_CAP_USD = float(os.environ.get("MODAL_GLOBAL_CAP_UNITS", "27.0"))
TRACK_A_CAP_USD = 8.50
TRACK_B_CAP_USD = 14.50
TRACK_C_CAP_USD = 2.50
TRACK_C2_MAX_CUMULATIVE_SPEND_USD = 24.80
MODAL_OVERHEAD_MULTIPLIER = 1.20

RESULTS_VOLUME_NAME = "vllm-quant-results-v3"
DEFAULT_RUN_SUBDIR = "v3_modal_20261225"
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "results_v3_modal_20261225"
DEFAULT_MODAL_BIN = str(REPO_ROOT / ".venv" / "bin" / "modal")
RUNNER_SCRIPT = str(REPO_ROOT / "scripts" / "modal_v3_runner.py")


def load_model_registry_shas(path: Path = REPO_ROOT / "reports" / "model_registry.json") -> dict[str, str]:
    reg = json.loads(path.read_text(encoding="utf-8"))
    return {m["repo_id"]: m["sha"] for m in reg.get("models", []) if m.get("repo_id") and m.get("sha")}


class ModalBudgetLedger:
    """Atomic, fail-closed spend guard enforcing per-track and global budget caps."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        global_cap_usd: float = GLOBAL_HARD_CAP_USD,
        track_caps_usd: dict[str, float] | None = None,
    ) -> None:
        self.ledger_path = ledger_path
        self.global_cap_usd = float(global_cap_usd)
        self.overhead_multiplier = float(MODAL_OVERHEAD_MULTIPLIER)
        self.track_caps_usd = dict(
            track_caps_usd
            or {
                "PREFETCH": 0.50,
                "TRACK_A": TRACK_A_CAP_USD,
                "TRACK_B": TRACK_B_CAP_USD,
                "TRACK_C": TRACK_C_CAP_USD,
            }
        )
        self.data = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.ledger_path.is_file():
            loaded = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            # Sync updated published rates, overhead multiplier & rebalanced caps without altering spend history
            loaded["global_hard_cap_usd"] = self.global_cap_usd
            loaded["overhead_multiplier"] = self.overhead_multiplier
            loaded["track_caps_usd"] = self.track_caps_usd
            loaded["rates_usd_per_sec"] = MODAL_RATE_USD_PER_SEC
            ts = loaded.setdefault("track_spent_usd", {})
            for tk in ("PREFETCH", "TRACK_A", "TRACK_B", "TRACK_C"):
                ts.setdefault(tk, 0.0)
            loaded["updated_at_utc"] = utc_now_iso()
            atomic_write_json(self.ledger_path, loaded)
            return loaded
        init = {
            "created_at_utc": utc_now_iso(),
            "updated_at_utc": utc_now_iso(),
            "credit_pool_usd": 30.00,
            "global_hard_cap_usd": self.global_cap_usd,
            "overhead_multiplier": self.overhead_multiplier,
            "track_caps_usd": self.track_caps_usd,
            "rates_usd_per_sec": MODAL_RATE_USD_PER_SEC,
            "total_spent_usd": 0.0,
            "track_spent_usd": {"PREFETCH": 0.0, "TRACK_A": 0.0, "TRACK_B": 0.0, "TRACK_C": 0.0},
            "entries": [],
        }
        atomic_write_json(self.ledger_path, init)
        return init

    @property
    def total_spent_usd(self) -> float:
        return round(float(self.data.get("total_spent_usd", 0.0)), 6)

    def track_spent_usd(self, track: str) -> float:
        return round(float((self.data.get("track_spent_usd") or {}).get(track, 0.0)), 6)

    def remaining_global_usd(self) -> float:
        return round(max(0.0, self.global_cap_usd - self.total_spent_usd), 6)

    def effective_track_cap_usd(self, track: str, *, track_a_finished: bool = False) -> float:
        base_cap = float(self.track_caps_usd.get(track, self.global_cap_usd))
        if track == "TRACK_B" and track_a_finished:
            unused_a = max(0.0, float(self.track_caps_usd.get("TRACK_A", TRACK_A_CAP_USD)) - self.track_spent_usd("TRACK_A"))
            # Roll unused Track A headroom into Track B while always preserving Track C $2.50 reserve
            max_b_preserving_c = max(base_cap, self.global_cap_usd - self.track_caps_usd.get("TRACK_C", TRACK_C_CAP_USD) - self.track_spent_usd("TRACK_A") - self.track_spent_usd("PREFETCH"))
            return round(min(base_cap + unused_a, max_b_preserving_c), 6)
        if track == "TRACK_C":
            # Unused Track A/B headroom may also cover Track C if strictly under global cap
            return round(max(base_cap, self.remaining_global_usd() + self.track_spent_usd("TRACK_C")), 6)
        return base_cap

    def can_afford(
        self,
        track: str,
        projected_usd: float,
        *,
        track_a_finished: bool = False,
        max_cumulative_usd: float | None = None,
    ) -> tuple[bool, str]:
        if projected_usd < 0:
            raise ValueError("projected_usd must be non-negative")
        if max_cumulative_usd is not None and self.total_spent_usd > max_cumulative_usd:
            return (
                False,
                f"cumulative_threshold_exceeded: {self.total_spent_usd:.4f} > {max_cumulative_usd:.2f}",
            )
        next_global = self.total_spent_usd + projected_usd
        if next_global > self.global_cap_usd:
            return (
                False,
                f"global_cap_exceeded: {self.total_spent_usd:.4f} + {projected_usd:.4f} > {self.global_cap_usd:.2f}",
            )
        track_cap = self.effective_track_cap_usd(track, track_a_finished=track_a_finished)
        next_track = self.track_spent_usd(track) + projected_usd
        if next_track > track_cap:
            return (
                False,
                f"track_cap_exceeded({track}): {self.track_spent_usd(track):.4f} + {projected_usd:.4f} > {track_cap:.2f}",
            )
        return True, "ok"

    def record_reconciliation(
        self,
        *,
        target_total_usd: float,
        track: str = "TRACK_A",
        note: str = "Modal UI live billing reconciliation",
    ) -> dict[str, Any]:
        """Record an auditable reconciliation adjustment so total_spent_usd matches live Modal UI."""
        delta = round(max(0.0, float(target_total_usd) - self.total_spent_usd), 6)
        entry = {
            "recorded_at_utc": utc_now_iso(),
            "step_id": "BILLING_RECONCILIATION_MODAL_UI",
            "track": track,
            "gpu": "RECONCILIATION",
            "rate_usd_per_sec": 0.0,
            "container_wall_sec": 0.0,
            "host_wall_sec": 0.0,
            "billed_sec": 0.0,
            "raw_gpu_cost_usd": 0.0,
            "overhead_multiplier": self.overhead_multiplier,
            "cost_usd": delta,
            "status": "RECONCILED",
            "note": note,
        }
        self.data.setdefault("entries", []).append(entry)
        self.data.setdefault("track_spent_usd", {})[track] = round(self.track_spent_usd(track) + delta, 6)
        self.data["total_spent_usd"] = round(self.total_spent_usd + delta, 6)
        self.data["updated_at_utc"] = utc_now_iso()
        atomic_write_json(self.ledger_path, self.data)
        return entry

    def record_spend(
        self,
        *,
        step_id: str,
        track: str,
        gpu: str,
        container_wall_sec: float | None,
        host_wall_sec: float,
        status: str,
        note: str = "",
    ) -> dict[str, Any]:
        rate = MODAL_RATE_USD_PER_SEC.get(gpu, MODAL_RATE_USD_PER_SEC["B200"])
        billed_sec = (
            float(container_wall_sec)
            if (container_wall_sec is not None and container_wall_sec > 0)
            else float(host_wall_sec)
        )
        raw_cost_usd = round(billed_sec * rate, 6)
        cost_usd = round(raw_cost_usd * self.overhead_multiplier, 6)
        entry = {
            "recorded_at_utc": utc_now_iso(),
            "step_id": step_id,
            "track": track,
            "gpu": gpu,
            "rate_usd_per_sec": rate,
            "container_wall_sec": round(float(container_wall_sec), 3) if container_wall_sec is not None else None,
            "host_wall_sec": round(float(host_wall_sec), 3),
            "billed_sec": round(billed_sec, 3),
            "raw_gpu_cost_usd": raw_cost_usd,
            "overhead_multiplier": self.overhead_multiplier,
            "cost_usd": cost_usd,
            "status": status,
            "note": note,
        }
        self.data.setdefault("entries", []).append(entry)
        self.data.setdefault("track_spent_usd", {})[track] = round(self.track_spent_usd(track) + cost_usd, 6)
        self.data["total_spent_usd"] = round(self.total_spent_usd + cost_usd, 6)
        self.data["updated_at_utc"] = utc_now_iso()
        atomic_write_json(self.ledger_path, self.data)
        return entry


def classify_track_b_probe_decision(
    *,
    requested_gpu: str,
    probe_rc: int,
    probe_result: dict[str, Any] | None,
    stderr_text: str,
) -> dict[str, Any]:
    """Classify Track B/C hardware probe + strict wheel outcome (B200 -> H200 fallback, or RTX-PRO-6000)."""
    fallback_eligible = requested_gpu == "B200"
    if probe_rc != 0 or not probe_result:
        err_low = (stderr_text or "").lower()
        blocked = any(
            tok in err_low
            for tok in ("not available", "quota", "plan", "permission", "unauthorized", "invalid", "gpu", "capacity", "starter")
        )
        return {
            "accepted": False,
            "should_fallback_h200": fallback_eligible,
            "reason": f"modal_launch_failed_rc={probe_rc}" + ("_gpu_restricted" if blocked else ""),
        }

    if probe_result.get("wheel_incompatible"):
        return {
            "accepted": False,
            "should_fallback_h200": fallback_eligible,
            "reason": f"sm_wheel_incompatible:{str(probe_result.get('wheel_error_excerpt') or '')[:160]}",
        }

    vram_mib = float(probe_result.get("vram_total_mib") or 0.0)
    cc = str(probe_result.get("compute_capability") or "")
    try:
        sm_tuple = tuple(int(x) for x in cc.split(".")[:2])
    except Exception:
        sm_tuple = (0, 0)

    if requested_gpu == "B200":
        if vram_mib < 170000.0:
            return {"accepted": False, "should_fallback_h200": True, "reason": f"b200_vram_below_170000:{vram_mib}"}
        if sm_tuple != (10, 0):
            return {"accepted": False, "should_fallback_h200": True, "reason": f"b200_sm_mismatch:{cc}"}
    elif requested_gpu == "H200":
        if vram_mib < 135000.0:
            return {"accepted": False, "should_fallback_h200": False, "reason": f"h200_vram_below_135000:{vram_mib}"}
        if sm_tuple != (9, 0):
            return {"accepted": False, "should_fallback_h200": False, "reason": f"h200_sm_mismatch:{cc}"}
    elif requested_gpu == "RTX-PRO-6000":
        if vram_mib < 90000.0:
            return {"accepted": False, "should_fallback_h200": False, "reason": f"rtx_vram_below_90000:{vram_mib}"}
        if sm_tuple != (12, 0):
            return {"accepted": False, "should_fallback_h200": False, "reason": f"rtx_sm_mismatch:{cc}"}
    else:
        if vram_mib < 75000.0 or sm_tuple < (8, 9):
            return {"accepted": False, "should_fallback_h200": False, "reason": f"hw_gate_failed:{vram_mib},{cc}"}

    # Check if strict smoke failed due to SM incompatibility on B200
    smokes = probe_result.get("smoke_summaries") or {}
    if requested_gpu == "B200" and smokes:
        auto_cls = (smokes.get("auto") or {}).get("classification")
        if auto_cls == "INCOMPATIBLE_WHEEL":
            return {"accepted": False, "should_fallback_h200": True, "reason": "b200_vllm_035_incompatible_wheel"}

    return {
        "accepted": True,
        "should_fallback_h200": False,
        "reason": "ok",
        "observed_gpu_name": probe_result.get("gpu_name"),
        "observed_sm": cc,
        "observed_vram_mib": vram_mib,
        "smoke_summaries": smokes,
    }


@dataclass
class ModalStep:
    step_id: str
    track: str
    task: str
    gpu: str
    projected_sec: float
    timeout_sec: int
    spec: dict[str, Any]
    out_prefix: str = ""
    description: str = ""
    max_cumulative_usd: float | None = None


def build_track_a_steps(shas: dict[str, str]) -> list[ModalStep]:
    """Build Track A (A100-80GB PCIe SM 8.0) step sequence within $8.50 cap."""
    gpu = "A100-80GB"
    steps: list[ModalStep] = [
        ModalStep(
            step_id="A1_hw_probe",
            track="TRACK_A",
            task="hardware_probe",
            gpu=gpu,
            projected_sec=180.0,
            timeout_sec=900,
            out_prefix="modal_a100_80g",
            spec={},
            description="Level 1 A100-80GB hardware, CUDA, _scaled_mm & Triton fp8e4nv probe",
        ),
        ModalStep(
            step_id="A1_sm80_strict_reject",
            track="TRACK_A",
            task="strict_fp8_smoke",
            gpu=gpu,
            projected_sec=180.0,
            timeout_sec=900,
            spec={
                "smoke_id": "a100_sm80_strict_fp8_negative_control",
                "model_repo": "Qwen/Qwen3.8-27B-FP8",
                "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
                "kv_cache_dtype": "auto",
                "strict_quant": True,
                "expect_sm80_rejection": True,
                "profile_worker_kernels": False,
            },
            description="Level 2 SM80 negative control: VLLM_STRICT_QUANT_SCHEME=1 rejection",
        ),
        ModalStep(
            step_id="A1_sm80_marlin_smoke",
            track="TRACK_A",
            task="strict_fp8_smoke",
            gpu=gpu,
            projected_sec=240.0,
            timeout_sec=1200,
            spec={
                "smoke_id": "a100_sm80_sw_fp8_marlin_smoke",
                "model_repo": "Qwen/Qwen3.8-27B-FP8",
                "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
                "kv_cache_dtype": "auto",
                "strict_quant": False,
                "expect_sm80_rejection": False,
                "profile_worker_kernels": True,
            },
            description="Level 2 SM80 SW FP8 Marlin W8A16 2-req smoke + worker kernel proof",
        ),
        ModalStep(
            step_id="A2_prof_ct48_c16_c64",
            track="TRACK_A",
            task="kernel_profile",
            gpu=gpu,
            projected_sec=900.0,
            timeout_sec=2400,
            spec={
                "summary_filename": "kernel_profile_a100_80g.json",
                "targets": [
                    {
                        "profile_id": "s2_warm_8k_c16_ct48_kv_auto",
                        "label": "A100 Warm 8k c=16 CT-INT4/8 kv=auto (n=64)",
                        "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
                        "quant_format": "awq_compressed_tensors",
                        "kv_cache_dtype": "auto",
                        "concurrency": 16,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": "s2_warm_8k_c16_ct48_kv_fp8",
                        "label": "A100 Warm 8k c=16 CT-INT4/8 kv=fp8 (n=64)",
                        "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
                        "quant_format": "awq_compressed_tensors",
                        "kv_cache_dtype": "fp8",
                        "concurrency": 16,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": "s2_warm_8k_c64_ct48_kv_auto",
                        "label": "A100 Warm 8k c=64 CT-INT4/8 kv=auto (n=64)",
                        "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
                        "quant_format": "awq_compressed_tensors",
                        "kv_cache_dtype": "auto",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": "s2_warm_8k_c64_ct48_kv_fp8",
                        "label": "A100 Warm 8k c=64 CT-INT4/8 kv=fp8 (n=64)",
                        "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
                        "quant_format": "awq_compressed_tensors",
                        "kv_cache_dtype": "fp8",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                ],
            },
            description="Level 4 A100 sustained c=16 & c=64 CT-INT4/8 kv=auto vs kv=fp8 CUDA kernel diff",
        ),
        ModalStep(
            step_id="A2_prof_fp8marlin_c64",
            track="TRACK_A",
            task="kernel_profile",
            gpu=gpu,
            projected_sec=600.0,
            timeout_sec=2100,
            spec={
                "summary_filename": "kernel_profile_a100_80g.json",
                "targets": [
                    {
                        "profile_id": "s2_warm_8k_c64_fp8marlin_kv_auto",
                        "label": "A100 Warm 8k c=64 SM80-FP8-Marlin kv=auto (n=64)",
                        "model_repo": "Qwen/Qwen3.8-27B-FP8",
                        "quant_format": "fp8",
                        "kv_cache_dtype": "auto",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": "s2_warm_8k_c64_fp8marlin_kv_fp8",
                        "label": "A100 Warm 8k c=64 SM80-FP8-Marlin kv=fp8 (n=64)",
                        "model_repo": "Qwen/Qwen3.8-27B-FP8",
                        "quant_format": "fp8",
                        "kv_cache_dtype": "fp8",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                ],
            },
            description="Level 4 A100 control pair: SM80 FP8 Marlin kv=auto vs kv=fp8 c=64 CUDA kernel diff",
        ),
    ]

    a3_cells = [
        ("v3_a100_qwen38_bf16_kv_fp8", "Qwen/Qwen3.8-27B", "bf16", "fp8"),
        ("v3_a100_qwen38_fp8_kv_auto", "Qwen/Qwen3.8-27B-FP8", "fp8", "auto"),
        ("v3_a100_qwen38_fp8_kv_fp8", "Qwen/Qwen3.8-27B-FP8", "fp8", "fp8"),
        ("v3_a100_qwen38_bf16_kv_auto", "Qwen/Qwen3.8-27B", "bf16", "auto"),
        ("v3_a100_qwen38_ct48_kv_auto", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "auto"),
        ("v3_a100_qwen38_ct48_kv_fp8", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "fp8"),
    ]
    for exp_id, repo, qfmt, kv in a3_cells:
        steps.append(
            ModalStep(
                step_id=f"A3_p1_{exp_id}_r1",
                track="TRACK_A",
                task="benchmark",
                gpu=gpu,
                projected_sec=540.0,
                timeout_sec=2400,
                spec={
                    "experiment_id": exp_id,
                    "job_id": "v3_modal_a100_p1",
                    "model_repo": repo,
                    "model_family": "qwen3_8",
                    "hardware_target": "A100-80GB-PCIe",
                    "quant_format": qfmt,
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas[repo],
                    "run_index": 1,
                    "tier_order": "ascending",
                    "cold_buckets": ["8k"],
                    "warm_buckets": ["8k"],
                    "cold_concurrencies": [1, 4, 16, 64],
                    "warm_concurrencies": [1, 16, 64],
                },
                description=f"Level 3 A100 Pass 1 (r1 ascending): {exp_id}",
            )
        )

    a4_configs = [
        ("v3_a100_ext_bf16_kv_auto", "Qwen/Qwen3.8-27B", "bf16", "auto", True, True),
        ("v3_a100_ext_fp8_kv_auto", "Qwen/Qwen3.8-27B-FP8", "fp8", "auto", True, True),
        ("v3_a100_ext_fp8_kv_fp8", "Qwen/Qwen3.8-27B-FP8", "fp8", "fp8", False, True),
        ("v3_a100_ext_ct48_kv_auto", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "auto", True, True),
        ("v3_a100_ext_ct48_kv_fp8", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "fp8", True, True),
    ]
    for exp_id, repo, qfmt, kv, do_ol, do_he in a4_configs:
        steps.append(
            ModalStep(
                step_id=f"A4_{exp_id}",
                track="TRACK_A",
                task="ext_validity",
                gpu=gpu,
                projected_sec=420.0 if do_ol else 240.0,
                timeout_sec=2400,
                spec={
                    "experiment_id": exp_id,
                    "model_repo": repo,
                    "model_family": "qwen3_8",
                    "quant_format": qfmt,
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas[repo],
                    "run_open_loop": do_ol,
                    "run_hard_eval": do_he,
                    "qps_levels": [0.5, 1.0, 2.0, 4.0, 8.0],
                    "requests_per_qps": 24,
                    "hard_eval_concurrency": 8,
                },
                description=f"A4 External Validity (open_loop={do_ol}, hard_eval={do_he}): {exp_id}",
            )
        )

    flagship_a100 = [
        ("v3_a100_qwen38_ct48_kv_auto", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "auto"),
        ("v3_a100_qwen38_ct48_kv_fp8", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "fp8"),
        ("v3_a100_qwen38_fp8_kv_auto", "Qwen/Qwen3.8-27B-FP8", "fp8", "auto"),
        ("v3_a100_qwen38_fp8_kv_fp8", "Qwen/Qwen3.8-27B-FP8", "fp8", "fp8"),
        ("v3_a100_qwen38_bf16_kv_auto", "Qwen/Qwen3.8-27B", "bf16", "auto"),
    ]
    for r_idx, order in ((2, "descending"), (3, "shuffled")):
        for exp_id, repo, qfmt, kv in flagship_a100:
            steps.append(
                ModalStep(
                    step_id=f"A3_p2_{exp_id}_r{r_idx}",
                    track="TRACK_A",
                    task="benchmark",
                    gpu=gpu,
                    projected_sec=480.0,
                    timeout_sec=2400,
                    spec={
                        "experiment_id": exp_id,
                        "job_id": f"v3_modal_a100_p2_r{r_idx}",
                        "model_repo": repo,
                        "model_family": "qwen3_8",
                        "hardware_target": "A100-80GB-PCIe",
                        "quant_format": qfmt,
                        "kv_cache_dtype": kv,
                        "hf_commit_sha": shas[repo],
                        "run_index": r_idx,
                        "tier_order": order,
                        "cold_buckets": ["8k"],
                        "warm_buckets": ["8k"],
                        "cold_concurrencies": [1, 4, 16, 64],
                        "warm_concurrencies": [1, 16, 64],
                    },
                    description=f"Level 3 A100 Pass 2 (r{r_idx} {order}): {exp_id}",
                )
            )
    return steps


def build_track_b_steps(gpu: str, hw_slug: str, shas: dict[str, str]) -> list[ModalStep]:
    """Build Track B (B200 180GB SM 10.0 -> fallback H200 141GB SM 9.0) steps inside $16.00 cap.

    Note: B1 combined probe+strict smoke runs BEFORE this list in `run_all()` to select `gpu`.
    """
    hw_label = "B200-180GB" if gpu == "B200" else "H200-141GB"
    # Faster GPUs complete each 8k replicate significantly faster (~300s on B200, ~420s on H200)
    rep_proj = 320.0 if gpu == "B200" else 420.0
    steps: list[ModalStep] = []

    # B2-Pass1: k=1 discovery across ALL 5 priority cells FIRST
    b2_cells = [
        (f"v3_{hw_slug}_qwen38_fp8_kv_auto", "Qwen/Qwen3.8-27B-FP8", "fp8", "auto"),
        (f"v3_{hw_slug}_qwen38_fp8_kv_fp8", "Qwen/Qwen3.8-27B-FP8", "fp8", "fp8"),
        (f"v3_{hw_slug}_qwen38_ct48_kv_auto", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "auto"),
        (f"v3_{hw_slug}_qwen38_ct48_kv_fp8", "nicosuter/Qwen3.8-27B-AWQ", "awq_compressed_tensors", "fp8"),
        (f"v3_{hw_slug}_qwen38_bf16_kv_auto", "Qwen/Qwen3.8-27B", "bf16", "auto"),
    ]
    for exp_id, repo, qfmt, kv in b2_cells:
        steps.append(
            ModalStep(
                step_id=f"B2_p1_{exp_id}_r1",
                track="TRACK_B",
                task="benchmark",
                gpu=gpu,
                projected_sec=rep_proj,
                timeout_sec=2400,
                spec={
                    "experiment_id": exp_id,
                    "job_id": f"v3_modal_{hw_slug}_p1",
                    "model_repo": repo,
                    "model_family": "qwen3_8",
                    "hardware_target": hw_label,
                    "quant_format": qfmt,
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas[repo],
                    "run_index": 1,
                    "tier_order": "ascending",
                    "cold_buckets": ["8k"],
                    "warm_buckets": ["8k"],
                    "cold_concurrencies": [1, 4, 16, 64],
                    "warm_concurrencies": [1, 16, 64],
                },
                description=f"B2 Pass 1 {hw_label} (r1 ascending): {exp_id}",
            )
        )

    # B2-Pass2a: 1 flagship replicate pair (r2 descending on FP8 auto vs fp8) right after Pass 1
    flagship_fp8 = [
        (f"v3_{hw_slug}_qwen38_fp8_kv_auto", "Qwen/Qwen3.8-27B-FP8", "fp8", "auto"),
        (f"v3_{hw_slug}_qwen38_fp8_kv_fp8", "Qwen/Qwen3.8-27B-FP8", "fp8", "fp8"),
    ]
    for exp_id, repo, qfmt, kv in flagship_fp8:
        steps.append(
            ModalStep(
                step_id=f"B2_p2_{exp_id}_r2",
                track="TRACK_B",
                task="benchmark",
                gpu=gpu,
                projected_sec=rep_proj,
                timeout_sec=2400,
                spec={
                    "experiment_id": exp_id,
                    "job_id": f"v3_modal_{hw_slug}_p2_r2",
                    "model_repo": repo,
                    "model_family": "qwen3_8",
                    "hardware_target": hw_label,
                    "quant_format": qfmt,
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas[repo],
                    "run_index": 2,
                    "tier_order": "descending",
                    "cold_buckets": ["8k"],
                    "warm_buckets": ["8k"],
                    "cold_concurrencies": [1, 4, 16, 64],
                    "warm_concurrencies": [1, 16, 64],
                },
                description=f"B2 Pass 2 {hw_label} flagship replicate (r2 descending): {exp_id}",
            )
        )

    # B3: Gemma 4-31B-FP8 Double-Wall Unlock (8k & 16k, kv=auto + kv=fp8 test)
    for kv in ("auto", "fp8"):
        exp_id = f"v3_{hw_slug}_gemma4_31b_fp8_kv_{kv}"
        steps.append(
            ModalStep(
                step_id=f"B3_{exp_id}",
                track="TRACK_B",
                task="benchmark",
                gpu=gpu,
                projected_sec=480.0 if gpu == "B200" else 560.0,
                timeout_sec=2400,
                spec={
                    "experiment_id": exp_id,
                    "job_id": f"v3_modal_{hw_slug}_gemma4",
                    "model_repo": "LargitData/gemma-4-31b-it-fp8",
                    "model_family": "gemma_4",
                    "hardware_target": hw_label,
                    "quant_format": "fp8",
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas["LargitData/gemma-4-31b-it-fp8"],
                    "run_index": 1,
                    "tier_order": "ascending",
                    "max_model_len": 20480,
                    "cold_buckets": ["8k", "16k"],
                    "warm_buckets": ["8k", "16k"],
                    "cold_concurrencies": [1, 16, 64],
                    "warm_concurrencies": [1, 16, 64],
                },
                description=f"B3 Gemma 4-31B-FP8 8k & 16k unlock test (kv={kv}) on {hw_label}",
            )
        )

    # B4: Sustained c=64 Warm 8k worker CUDA kernel diff (FP8 & CT-INT4/8 in ONE container to save cold starts)
    steps.append(
        ModalStep(
            step_id=f"B4_prof_{hw_slug}_c64_all",
            track="TRACK_B",
            task="kernel_profile",
            gpu=gpu,
            projected_sec=600.0 if gpu == "B200" else 720.0,
            timeout_sec=2400,
            spec={
                "summary_filename": f"kernel_profile_{hw_slug}.json",
                "targets": [
                    {
                        "profile_id": f"s2_{hw_slug}_warm_8k_c64_fp8_kv_auto",
                        "label": f"{hw_label} Warm 8k c=64 FP8-W8A8 kv=auto (n=64)",
                        "model_repo": "Qwen/Qwen3.8-27B-FP8",
                        "quant_format": "fp8",
                        "kv_cache_dtype": "auto",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": f"s2_{hw_slug}_warm_8k_c64_fp8_kv_fp8",
                        "label": f"{hw_label} Warm 8k c=64 FP8-W8A8 kv=fp8 (n=64)",
                        "model_repo": "Qwen/Qwen3.8-27B-FP8",
                        "quant_format": "fp8",
                        "kv_cache_dtype": "fp8",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": f"s2_{hw_slug}_warm_8k_c64_ct48_kv_auto",
                        "label": f"{hw_label} Warm 8k c=64 CT-INT4/8 kv=auto (n=64)",
                        "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
                        "quant_format": "awq_compressed_tensors",
                        "kv_cache_dtype": "auto",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                    {
                        "profile_id": f"s2_{hw_slug}_warm_8k_c64_ct48_kv_fp8",
                        "label": f"{hw_label} Warm 8k c=64 CT-INT4/8 kv=fp8 (n=64)",
                        "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
                        "quant_format": "awq_compressed_tensors",
                        "kv_cache_dtype": "fp8",
                        "concurrency": 64,
                        "n_requests": 64,
                    },
                ],
            },
            description=f"B4 {hw_label} sustained c=64 Warm 8k CUDA kernel diff (FP8 & CT-INT4/8, kv=auto/fp8)",
        )
    )

    # B4b: Native HW FP8 W8A8 Hard Eval (72 prompts) + Open-Loop QPS if headroom permits
    for kv in ("auto", "fp8"):
        steps.append(
            ModalStep(
                step_id=f"B4_ext_{hw_slug}_fp8_kv_{kv}",
                track="TRACK_B",
                task="ext_validity",
                gpu=gpu,
                projected_sec=280.0 if gpu == "B200" else 340.0,
                timeout_sec=2400,
                spec={
                    "experiment_id": f"v3_{hw_slug}_ext_fp8_kv_{kv}",
                    "model_repo": "Qwen/Qwen3.8-27B-FP8",
                    "model_family": "qwen3_8",
                    "quant_format": "fp8",
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
                    "run_open_loop": True,
                    "run_hard_eval": True,
                    "qps_levels": [0.5, 1.0, 2.0, 4.0, 8.0],
                    "requests_per_qps": 24,
                    "hard_eval_concurrency": 8,
                },
                description=f"B4 {hw_label} native HW FP8 W8A8 kv={kv}: Open-Loop QPS + 72-prompt Hard Eval",
            )
        )

    # B2-Pass2b: Optional r3 shuffled confirmation on flagship FP8 auto/fp8 if budget headroom remains
    for exp_id, repo, qfmt, kv in flagship_fp8:
        steps.append(
            ModalStep(
                step_id=f"B2_p2_{exp_id}_r3",
                track="TRACK_B",
                task="benchmark",
                gpu=gpu,
                projected_sec=rep_proj,
                timeout_sec=2400,
                spec={
                    "experiment_id": exp_id,
                    "job_id": f"v3_modal_{hw_slug}_p2_r3",
                    "model_repo": repo,
                    "model_family": "qwen3_8",
                    "hardware_target": hw_label,
                    "quant_format": qfmt,
                    "kv_cache_dtype": kv,
                    "hf_commit_sha": shas[repo],
                    "run_index": 3,
                    "tier_order": "shuffled",
                    "cold_buckets": ["8k"],
                    "warm_buckets": ["8k"],
                    "cold_concurrencies": [1, 4, 16, 64],
                    "warm_concurrencies": [1, 16, 64],
                },
                description=f"B2 Pass 2b {hw_label} optional k=3 upgrade (r3 shuffled): {exp_id}",
            )
        )
    return steps


def build_track_c_steps(shas: dict[str, str]) -> tuple[ModalStep, ModalStep, list[ModalStep]]:
    """Build Track C: C1 A100 causal ablation (highest priority) + C2 RTX-PRO-6000 probe & k=1 FP8."""
    c1_step = ModalStep(
        step_id="C1_a100_prefix_alignment_ablation",
        track="TRACK_C",
        task="causal_ablation",
        gpu="A100-80GB",
        projected_sec=360.0,
        timeout_sec=1800,
        spec={
            "model_repo": "nicosuter/Qwen3.8-27B-AWQ",
            "hf_commit_sha": shas["nicosuter/Qwen3.8-27B-AWQ"],
            "target_prefix_tokens": [7488, 8000],
            "concurrency": 64,
            "n_requests": 64,
            "max_tokens": 128,
        },
        description="C1 A100 2x2 causal ablation: prefix 7,488 (9x832) vs 8,000 (5x1600) x kv=auto/fp8",
    )

    c2_probe = ModalStep(
        step_id="C2_rtx_pro_6000_probe_and_smoke",
        track="TRACK_C",
        task="b1_probe_and_smoke",
        gpu="RTX-PRO-6000",
        projected_sec=360.0,
        timeout_sec=1500,
        out_prefix="rtx_pro_6000",
        max_cumulative_usd=TRACK_C2_MAX_CUMULATIVE_SPEND_USD,
        spec={
            "out_prefix": "rtx_pro_6000",
            "smoke_prefix": "rtx_pro_6000",
            "model_repo": "Qwen/Qwen3.8-27B-FP8",
            "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
            "kv_dtypes": ["auto", "fp8"],
        },
        description="C2 RTX-PRO-6000 96GB SM 12.0 Level 1 probe + Level 2 strict W8A8 smoke",
    )

    c2_bench: list[ModalStep] = [
        ModalStep(
            step_id=f"C2_v3_rtx_pro_6000_qwen38_fp8_kv_{kv}_r1",
            track="TRACK_C",
            task="benchmark",
            gpu="RTX-PRO-6000",
            projected_sec=540.0,
            timeout_sec=2400,
            max_cumulative_usd=TRACK_C2_MAX_CUMULATIVE_SPEND_USD,
            spec={
                "experiment_id": f"v3_rtx_pro_6000_qwen38_fp8_kv_{kv}",
                "job_id": "v3_modal_rtx_pro_6000_c2",
                "model_repo": "Qwen/Qwen3.8-27B-FP8",
                "model_family": "qwen3_8",
                "hardware_target": "RTX-PRO-6000-96GB",
                "quant_format": "fp8",
                "kv_cache_dtype": kv,
                "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
                "run_index": 1,
                "tier_order": "ascending",
                "cold_buckets": ["8k"],
                "warm_buckets": ["8k"],
                "cold_concurrencies": [1, 4, 16, 64],
                "warm_concurrencies": [1, 16, 64],
            },
            description=f"C2 RTX-PRO-6000 96GB matched 8k FP8 kv={kv} (3rd-tier FinOps anchor)",
        )
        for kv in ("auto", "fp8")
    ]
    return c1_step, c2_probe, c2_bench


class ModalV3Orchestrator:
    """Resumable host supervisor executing Prefetch -> Track A -> Track B -> Track C with Drive sync."""

    def __init__(
        self,
        *,
        results_dir: Path = DEFAULT_RESULTS_DIR,
        run_subdir: str = DEFAULT_RUN_SUBDIR,
        modal_bin: str = DEFAULT_MODAL_BIN,
        dry_run: bool = False,
        enable_drive_sync: bool = True,
        global_cap_usd: float = GLOBAL_HARD_CAP_USD,
        track_a_cap_usd: float = TRACK_A_CAP_USD,
        track_b_cap_usd: float = TRACK_B_CAP_USD,
        track_c_cap_usd: float = TRACK_C_CAP_USD,
    ) -> None:
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.run_subdir = run_subdir
        self.modal_bin = modal_bin
        self.dry_run = dry_run
        self.enable_drive_sync = enable_drive_sync
        self.ledger_path = self.results_dir / "modal_budget_ledger.json"
        self.ckpt_path = self.results_dir / "checkpoint_state.json"
        self.log_path = self.results_dir / "orchestrator.log"
        self.ledger = ModalBudgetLedger(
            self.ledger_path,
            global_cap_usd=global_cap_usd,
            track_caps_usd={
                "PREFETCH": 0.50,
                "TRACK_A": track_a_cap_usd,
                "TRACK_B": track_b_cap_usd,
                "TRACK_C": track_c_cap_usd,
            },
        )
        self.ckpt = self._load_or_init_ckpt()
        self.uploader = DriveAppendUploader(run_subdir) if enable_drive_sync else None

    def _load_or_init_ckpt(self) -> dict[str, Any]:
        if self.ckpt_path.is_file():
            return json.loads(self.ckpt_path.read_text(encoding="utf-8"))
        init = {
            "started_at_utc": utc_now_iso(),
            "updated_at_utc": utc_now_iso(),
            "run_subdir": self.run_subdir,
            "step_counter": 0,
            "completed_steps": {},
            "skipped_steps": {},
            "failed_steps": {},
            "track_b_selected_gpu": None,
            "track_b_hw_slug": None,
            "track_c2_rtx_accepted": None,
        }
        atomic_write_json(self.ckpt_path, init)
        return init

    def _save_ckpt(self) -> None:
        self.ckpt["updated_at_utc"] = utc_now_iso()
        atomic_write_json(self.ckpt_path, self.ckpt)

    def log(self, msg: str) -> None:
        line = f"[{utc_now_iso()}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _extract_modal_result(self, stdout_text: str, result_file: Path) -> dict[str, Any] | None:
        if result_file.is_file():
            try:
                return json.loads(result_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        marker = "__MODAL_RESULT_JSON__:"
        for ln in reversed((stdout_text or "").splitlines()):
            idx = ln.find(marker)
            if idx >= 0:
                try:
                    return json.loads(ln[idx + len(marker) :].strip())
                except Exception:
                    continue
        return None

    def _pull_results_volume(self) -> dict[str, Any]:
        if self.dry_run:
            return {"rc": 0, "dry_run": True}
        staging_parent = self.results_dir.parent / f".modal_pull_{self.run_subdir}"
        staging_parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.modal_bin,
            "volume",
            "get",
            "--force",
            RESULTS_VOLUME_NAME,
            self.run_subdir,
            str(staging_parent),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        pulled_root = staging_parent / self.run_subdir
        copied_files = 0
        if pulled_root.is_dir():
            for src in pulled_root.rglob("*"):
                if not src.is_file():
                    continue
                rel = src.relative_to(pulled_root)
                dst = self.results_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                    copied_files += 1
        return {"rc": proc.returncode, "copied_files": copied_files, "stderr_tail": (proc.stderr or "")[-400:]}

    def _write_sha256sums(self) -> Path:
        sums_path = self.results_dir / "SHA256SUMS"
        lines: list[str] = []
        for p in sorted(self.results_dir.rglob("*")):
            if not p.is_file() or p.name.startswith(".") or p.name == "SHA256SUMS":
                continue
            lines.append(f"{sha256_file(p)}  {p.relative_to(self.results_dir).as_posix()}")
        tmp = sums_path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(tmp, sums_path)
        return sums_path

    def _sync_drive_step(self, step_id: str) -> dict[str, Any]:
        self._write_sha256sums()
        if not self.uploader or self.dry_run:
            return {"skipped": True}
        self.ckpt["step_counter"] = int(self.ckpt.get("step_counter", 0)) + 1
        self._save_ckpt()
        res = self.uploader.upload_step_snapshot(
            step_index=self.ckpt["step_counter"],
            step_tag=step_id,
            local_results_dir=self.results_dir,
            checkpoint_path=self.ckpt_path,
            budget_path=self.ledger_path,
            log_path=self.log_path,
            push=True,
            async_push=False,
        )
        push_rc = (res.get("push") or {}).get("returncode")
        self.log(f"[drive] step={step_id} staged={res['staged_count']} push_rc={push_rc} prefix={res['drive_prefix']}")
        return res

    def run_step(self, step: ModalStep, *, track_a_finished: bool = False) -> tuple[bool, dict[str, Any] | None, str]:
        """Execute one Modal step with fail-closed budget guard, pull, checkpoint, and Drive sync."""
        if step.step_id in self.ckpt.get("completed_steps", {}):
            self.log(f"[RESUME] Skipping already-completed step: {step.step_id}")
            return True, self.ckpt["completed_steps"][step.step_id], "resumed"

        rate = MODAL_RATE_USD_PER_SEC.get(step.gpu, MODAL_RATE_USD_PER_SEC["B200"])
        projected_usd = round(step.projected_sec * rate * self.ledger.overhead_multiplier, 4)
        ok_budget, budget_reason = self.ledger.can_afford(
            step.track,
            projected_usd,
            track_a_finished=track_a_finished,
            max_cumulative_usd=step.max_cumulative_usd,
        )
        if not ok_budget:
            self.log(f"[BUDGET_GUARD] SKIP {step.step_id} (projected=${projected_usd:.3f}): {budget_reason}")
            self.ckpt.setdefault("skipped_steps", {})[step.step_id] = {
                "skipped_at_utc": utc_now_iso(),
                "reason": budget_reason,
                "projected_usd": projected_usd,
            }
            self._save_ckpt()
            return False, None, budget_reason

        self.log(
            f"[START] {step.step_id} | track={step.track} gpu={step.gpu} "
            f"proj=${projected_usd:.3f} spent=${self.ledger.total_spent_usd:.3f}/${self.ledger.global_cap_usd:.2f} "
            f"({step.description})"
        )

        if self.dry_run:
            fake_wall = min(10.0, step.projected_sec * 0.05)
            self.ledger.record_spend(
                step_id=step.step_id,
                track=step.track,
                gpu=step.gpu,
                container_wall_sec=fake_wall,
                host_wall_sec=fake_wall,
                status="DRY_RUN_OK",
            )
            res: dict[str, Any] = {
                "task": step.task,
                "gpu": step.gpu,
                "dry_run": True,
                "container_wall_sec": fake_wall,
                "hardware_gate_passed": True,
                "wheel_incompatible": False,
                "vram_total_mib": 183359.0 if step.gpu == "B200" else (143771.0 if step.gpu == "H200" else 97887.0),
                "compute_capability": "10.0" if step.gpu == "B200" else ("9.0" if step.gpu == "H200" else "12.0"),
            }
            self.ckpt.setdefault("completed_steps", {})[step.step_id] = res
            self._save_ckpt()
            return True, res, ""

        res_file = self.results_dir / "step_results" / f"{step.step_id}.json"
        res_file.parent.mkdir(parents=True, exist_ok=True)
        spec_file = self.results_dir / "step_specs" / f"{step.step_id}.json"
        spec_file.parent.mkdir(parents=True, exist_ok=True)
        spec_file.write_text(json.dumps(step.spec, indent=2) + "\n", encoding="utf-8")
        cmd = [
            self.modal_bin,
            "run",
            RUNNER_SCRIPT,
            "--task",
            step.task,
            "--gpu",
            step.gpu if step.gpu != "CPU_PREFETCH" else "A100-80GB",
            "--run-subdir",
            self.run_subdir,
            "--spec-file",
            str(spec_file),
            "--timeout-sec",
            str(step.timeout_sec),
            "--result-out",
            str(res_file),
        ]
        if step.out_prefix:
            cmd.extend(["--out-prefix", step.out_prefix])

        t0 = time.monotonic()
        step_log_path = self.results_dir / "step_logs" / f"{step.step_id}.log"
        step_log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=step.timeout_sec + 600, check=False
            )
            host_wall = time.monotonic() - t0
            rc = proc.returncode
            stdout_txt = proc.stdout or ""
            stderr_txt = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            host_wall = time.monotonic() - t0
            rc = -1
            stdout_txt = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr_txt = f"TimeoutExpired after {host_wall:.1f}s"

        step_log_path.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {rc}\nHOST_WALL_SEC: {host_wall:.2f}\n"
            f"--- STDOUT ---\n{stdout_txt}\n--- STDERR ---\n{stderr_txt}\n",
            encoding="utf-8",
        )
        parsed = self._extract_modal_result(stdout_txt, res_file)
        container_wall = parsed.get("container_wall_sec") if isinstance(parsed, dict) else None

        effective_host_wall = host_wall
        if rc != 0 and container_wall is None and host_wall < 25.0:
            effective_host_wall = 0.0

        spend_entry = self.ledger.record_spend(
            step_id=step.step_id,
            track=step.track,
            gpu=step.gpu,
            container_wall_sec=container_wall,
            host_wall_sec=effective_host_wall,
            status="OK" if rc == 0 else f"FAILED_RC_{rc}",
            note=(stderr_txt[-200:] if rc != 0 else ""),
        )
        self.log(
            f"[DONE] {step.step_id} rc={rc} billed={spend_entry['billed_sec']:.1f}s "
            f"cost=${spend_entry['cost_usd']:.4f} total=${self.ledger.total_spent_usd:.4f}/${self.ledger.global_cap_usd:.2f}"
        )

        if step.task != "prefetch":
            pull_info = self._pull_results_volume()
            self.log(f"[pull] rc={pull_info['rc']} copied_files={pull_info.get('copied_files', 0)}")

        if rc == 0 and parsed is not None:
            self.ckpt.setdefault("completed_steps", {})[step.step_id] = parsed
            self._save_ckpt()
            self._sync_drive_step(step.step_id)
            return True, parsed, ""

        self.ckpt.setdefault("failed_steps", {})[step.step_id] = {
            "failed_at_utc": utc_now_iso(),
            "rc": rc,
            "stderr_tail": stderr_txt[-600:],
        }
        self._save_ckpt()
        self._sync_drive_step(f"{step.step_id}_fail")
        return False, parsed, stderr_txt[-1000:]

    def run_all(self, *, tracks: tuple[str, ...] = ("PREFETCH", "TRACK_A", "TRACK_B", "TRACK_C")) -> dict[str, Any]:
        shas = load_model_registry_shas()
        self.log(
            f"=== Modal V3 Autonomous Run START | tracks={tracks} "
            f"caps(A=${self.ledger.track_caps_usd['TRACK_A']:.2f}, B=${self.ledger.track_caps_usd['TRACK_B']:.2f}, "
            f"C=${self.ledger.track_caps_usd['TRACK_C']:.2f}, Global=${self.ledger.global_cap_usd:.2f}) ==="
        )

        # 0. CPU-only HF Prefetch
        if "PREFETCH" in tracks:
            prefetch_models = [
                {"repo_id": "nicosuter/Qwen3.8-27B-AWQ", "revision": shas["nicosuter/Qwen3.8-27B-AWQ"]},
                {"repo_id": "Qwen/Qwen3.8-27B-FP8", "revision": shas["Qwen/Qwen3.8-27B-FP8"]},
                {"repo_id": "Qwen/Qwen3.8-27B", "revision": shas["Qwen/Qwen3.8-27B"]},
                {"repo_id": "LargitData/gemma-4-31b-it-fp8", "revision": shas["LargitData/gemma-4-31b-it-fp8"]},
            ]
            self.run_step(
                ModalStep(
                    step_id="P0_cpu_prefetch_hf_models",
                    track="PREFETCH",
                    task="prefetch",
                    gpu="CPU_PREFETCH",
                    projected_sec=900.0,
                    timeout_sec=3600,
                    spec=prefetch_models,  # type: ignore[arg-type]
                    description="CPU-only HF prefetch of all 4 pinned repos into vllm-quant-hf-cache",
                )
            )

        # 1. Track A: NVIDIA A100-80GB PCIe (SM 8.0)
        if "TRACK_A" in tracks:
            self.log(f"=== TRACK A: NVIDIA A100-80GB PCIe (cap=${self.ledger.track_caps_usd['TRACK_A']:.2f}) ===")
            for step in build_track_a_steps(shas):
                self.run_step(step)

        track_a_done = True

        # 2. Track B: B200 180GB SM 10.0 -> Automatic fail-fast fallback H200 141GB SM 9.0
        if "TRACK_B" in tracks:
            eff_b_cap = self.ledger.effective_track_cap_usd("TRACK_B", track_a_finished=track_a_done)
            self.log(f"=== TRACK B: B200 180GB SM 10.0 (fallback H200 141GB SM 9.0, eff_cap=${eff_b_cap:.2f}) ===")
            selected_gpu = self.ckpt.get("track_b_selected_gpu")
            selected_slug = self.ckpt.get("track_b_hw_slug")

            if not selected_gpu:
                b1_b200 = ModalStep(
                    step_id="B1_b200_probe_and_strict_smoke",
                    track="TRACK_B",
                    task="b1_probe_and_smoke",
                    gpu="B200",
                    projected_sec=480.0,
                    timeout_sec=1800,
                    out_prefix="track_b",
                    spec={
                        "out_prefix": "track_b",
                        "smoke_prefix": "b200",
                        "model_repo": "Qwen/Qwen3.8-27B-FP8",
                        "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
                        "kv_dtypes": ["auto", "fp8"],
                    },
                    description="B1 Combined B200 180GB SM 10.0 Level 1 probe + Level 2 strict W8A8 smoke (auto & fp8)",
                )
                ok_b, res_b, err_b = self.run_step(b1_b200, track_a_finished=track_a_done)
                dec_b = classify_track_b_probe_decision(
                    requested_gpu="B200",
                    probe_rc=0 if ok_b else 1,
                    probe_result=res_b,
                    stderr_text=err_b,
                )
                if dec_b["accepted"]:
                    selected_gpu = "B200"
                    selected_slug = "b200"
                    self.log(f"[TRACK_B] SELECTED NVIDIA B200 180GB SM 10.0: {dec_b}")
                else:
                    atomic_write_json(
                        self.results_dir / "hardware_probe_b200_attempt.json",
                        {
                            "attempted_at_utc": utc_now_iso(),
                            "requested_gpu": "B200",
                            "decision": dec_b,
                            "probe_result": res_b,
                            "stderr_excerpt": err_b[-1000:],
                        },
                    )
                    self._sync_drive_step("B1_b200_fallback_log")
                    self.log(f"[TRACK_B] B200 unavailable/incompatible ({dec_b['reason']}) -> Falling back to H200 141GB SM 9.0")
                    b1_h200 = ModalStep(
                        step_id="B1_h200_probe_and_strict_smoke",
                        track="TRACK_B",
                        task="b1_probe_and_smoke",
                        gpu="H200",
                        projected_sec=480.0,
                        timeout_sec=1800,
                        out_prefix="track_b",
                        spec={
                            "out_prefix": "track_b",
                            "smoke_prefix": "h200",
                            "model_repo": "Qwen/Qwen3.8-27B-FP8",
                            "hf_commit_sha": shas["Qwen/Qwen3.8-27B-FP8"],
                            "kv_dtypes": ["auto", "fp8"],
                        },
                        description="B1 Combined H200 141GB SM 9.0 fallback Level 1 probe + Level 2 strict W8A8 smoke",
                    )
                    ok_h, res_h, err_h = self.run_step(b1_h200, track_a_finished=track_a_done)
                    dec_h = classify_track_b_probe_decision(
                        requested_gpu="H200",
                        probe_rc=0 if ok_h else 1,
                        probe_result=res_h,
                        stderr_text=err_h,
                    )
                    if dec_h["accepted"]:
                        selected_gpu = "H200"
                        selected_slug = "h200"
                        self.log(f"[TRACK_B] SELECTED NVIDIA H200 141GB SM 9.0 fallback: {dec_h}")
                    else:
                        self.log(f"[TRACK_B] FATAL: Both B200 and H200 probes failed: {dec_h}")

                if selected_gpu:
                    self.ckpt["track_b_selected_gpu"] = selected_gpu
                    self.ckpt["track_b_hw_slug"] = selected_slug
                    self._save_ckpt()

            if selected_gpu and selected_slug:
                for step in build_track_b_steps(selected_gpu, selected_slug, shas):
                    self.run_step(step, track_a_finished=track_a_done)

        # 3. Track C: C1 A100 Causal Proof + C2 RTX-PRO-6000 3rd-Tier FinOps Anchor
        if "TRACK_C" in tracks:
            self.log(f"=== TRACK C: Causal Ablation (C1) + RTX-PRO-6000 3rd-Tier FinOps (C2) | spent=${self.ledger.total_spent_usd:.3f}/${self.ledger.global_cap_usd:.2f} ===")
            c1_step, c2_probe, c2_bench = build_track_c_steps(shas)
            # C1 ALWAYS runs first (highest priority in Track C, ~$0.25-$0.35)
            self.run_step(c1_step, track_a_finished=track_a_done)

            # C2 runs ONLY if cumulative spend <= $24.80 and RTX-PRO-6000 passes SM 12.0 gate
            if self.ckpt.get("track_c2_rtx_accepted") is None:
                ok_c2, res_c2, err_c2 = self.run_step(c2_probe, track_a_finished=track_a_done)
                dec_c2 = classify_track_b_probe_decision(
                    requested_gpu="RTX-PRO-6000",
                    probe_rc=0 if ok_c2 else 1,
                    probe_result=res_c2,
                    stderr_text=err_c2,
                )
                self.ckpt["track_c2_rtx_accepted"] = bool(dec_c2["accepted"])
                self._save_ckpt()
                if not dec_c2["accepted"]:
                    atomic_write_json(
                        self.results_dir / "hardware_probe_rtx_pro_6000_attempt.json",
                        {
                            "attempted_at_utc": utc_now_iso(),
                            "requested_gpu": "RTX-PRO-6000",
                            "decision": dec_c2,
                            "probe_result": res_c2,
                            "stderr_excerpt": err_c2[-1000:],
                        },
                    )
                    self._sync_drive_step("C2_rtx_pro_6000_unavailable")
                    self.log(f"[TRACK_C] RTX-PRO-6000 unavailable/skipped ({dec_c2['reason']}); proceeding cleanly.")

            if self.ckpt.get("track_c2_rtx_accepted"):
                for step in c2_bench:
                    self.run_step(step, track_a_finished=track_a_done)

        manifest = {
            "generated_at_utc": utc_now_iso(),
            "run_subdir": self.run_subdir,
            "platform": "Modal Serverless GPU",
            "track_b_selected_gpu": self.ckpt.get("track_b_selected_gpu"),
            "track_c2_rtx_accepted": self.ckpt.get("track_c2_rtx_accepted"),
            "total_spent_usd": self.ledger.total_spent_usd,
            "track_spent_usd": self.ledger.data.get("track_spent_usd"),
            "completed_steps": sorted(self.ckpt.get("completed_steps", {}).keys()),
            "skipped_steps": self.ckpt.get("skipped_steps", {}),
            "failed_steps": self.ckpt.get("failed_steps", {}),
        }
        atomic_write_json(self.results_dir / "v3_execution_manifest.json", manifest)
        self._sync_drive_step("orchestrator_complete")
        self.log(
            f"=== Modal V3 Autonomous Run COMPLETE | total_spent=${self.ledger.total_spent_usd:.4f}/${self.ledger.global_cap_usd:.2f} ==="
        )
        return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Autonomous resumable Modal V3 GPU orchestrator.")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--run-subdir", default=DEFAULT_RUN_SUBDIR)
    p.add_argument("--modal-bin", default=DEFAULT_MODAL_BIN)
    p.add_argument(
        "--tracks",
        nargs="+",
        default=["PREFETCH", "TRACK_A", "TRACK_B", "TRACK_C"],
        choices=["PREFETCH", "TRACK_A", "TRACK_B", "TRACK_C"],
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-drive-sync", action="store_true")
    args = p.parse_args(argv)

    orch = ModalV3Orchestrator(
        results_dir=args.results_dir,
        run_subdir=args.run_subdir,
        modal_bin=args.modal_bin,
        dry_run=args.dry_run,
        enable_drive_sync=not args.no_drive_sync,
    )
    orch.run_all(tracks=tuple(args.tracks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
