#!/usr/bin/env python3
"""Colab V3 Block 3 Runner: 16k Extension & Gemma 4-31B-FP8 (8k + 16k, kv=auto & fp8) on A100-80GB.

Runs on A100-SXM4-80GB with live CU reserve guard, hot scratch HF cache preservation,
and immediate persistence after every replicate:
- LargitData/gemma-4-31b-it-fp8 (kv=auto & kv=fp8, 8k + 16k cold & disjoint warm, k=3 counterbalanced)
- nicosuter/Qwen3.8-27B-AWQ CT-INT4/8 (kv=auto, 16k cold & disjoint warm, k=3 counterbalanced)
- Qwen/Qwen3.8-27B-FP8 Marlin W8A16 (kv=auto, 16k cold & disjoint warm, k=3 counterbalanced)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.orchestrator import build_v3_a100_80g_16k_gemma_schedule, load_model_registry_shas  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    DEFAULT_DRIVE_DIR,
    DEFAULT_LOCAL_OUT,
    DEFAULT_MIN_RESERVE_CU,
    DEFAULT_VENV_DIR,
    LiveBudgetGuard,
    configure_hf_scratch,
    ensure_locked_worker_venv,
    flush_to_drive,
    probe_and_verify_gpu,
    run_v3_jobs_resilient,
    unassign_colab_runtime_safe,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Colab V3 Block 3: Gemma 4 8k+16k & Qwen3.8 16k k=3 counterbalanced matrix.")
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_OUT)
    p.add_argument("--drive-dir", type=Path, default=DEFAULT_DRIVE_DIR)
    p.add_argument("--venv-dir", type=Path, default=DEFAULT_VENV_DIR)
    p.add_argument("--hardware-target", default="A100-80GB")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--min-reserve-cu", type=float, default=DEFAULT_MIN_RESERVE_CU)
    p.add_argument("--cu-status-file", type=Path, default=None)
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-requests-override", type=int, default=None)
    p.add_argument("--no-unassign", action="store_true")
    args = p.parse_args(argv)

    summary: dict[str, object] = {}
    budget_guard = (
        LiveBudgetGuard(min_reserve_cu=args.min_reserve_cu, status_file=args.cu_status_file)
        if args.cu_status_file is not None
        else None
    )
    try:
        probe_and_verify_gpu(required_gpu_substr="A100", min_vram_mib=75000.0, dry_run=args.dry_run)
        configure_hf_scratch()
        if args.dry_run or args.skip_bootstrap:
            py_bin = args.venv_dir / "bin" / "python" if (args.skip_bootstrap and (args.venv_dir / "bin" / "python").exists()) else Path(sys.executable)
        else:
            py_bin = ensure_locked_worker_venv(args.repo_dir, args.venv_dir)
            freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", str(py_bin)], text=True)
            args.local_dir.mkdir(parents=True, exist_ok=True)
            (args.local_dir / "requirements-worker-lock-actual.txt").write_text(freeze, encoding="utf-8")

        shas = load_model_registry_shas(args.repo_dir / "reports" / "model_registry.json")
        jobs, _ = build_v3_a100_80g_16k_gemma_schedule(shas)
        summary = run_v3_jobs_resilient(
            jobs,
            repo_dir=args.repo_dir,
            local_dir=args.local_dir,
            drive_dir=args.drive_dir,
            py_bin=py_bin,
            hardware_target=args.hardware_target,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dry_run=args.dry_run,
            max_requests_override=args.max_requests_override,
            budget_guard=budget_guard,
        )
        print(json.dumps({"block": "v3_block3_16k_gemma", **summary}, indent=2), flush=True)
        return 0 if (not summary.get("failed") and not summary.get("budget_stopped")) else (2 if summary.get("budget_stopped") else 1)
    finally:
        flush_to_drive(args.local_dir, args.drive_dir)
        unassign_colab_runtime_safe(skip=args.no_unassign or args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
