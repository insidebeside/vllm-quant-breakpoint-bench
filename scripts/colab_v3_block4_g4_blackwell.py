#!/usr/bin/env python3
"""Colab V3 Block 4 Runner: G4 Blackwell (RTX PRO 6000 96 GB, Native FP8) Control & Profiling.

Fail-closed invariants enforced:
- Live execution requires an explicit LiveBudgetGuard (`--cu-status-file`, `--max-session-cu`,
  `--min-reserve-cu`, `--session-id`); `budget_guard=None` is prohibited for live runs.
- Exact Blackwell SM 12.0 hardware gate (`compute_cap == (12, 0)`, `VRAM >= 90,000 MiB`,
  `NVIDIA RTX PRO 6000 Blackwell Server Edition`).
- Explicit `--mode` (`probe-only`, `smoke-w8a8`, `partial-bench`) is mandatory.
- Stage 1 rejects `partial-bench` unless `--authorize-stage2` and explicit job/replicate/bucket/concurrency
  scope flags are all supplied. Full Block 4 cannot be launched accidentally by default.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.orchestrator import CellSpec, JobSpec, build_v3_g4_blackwell_schedule, load_model_registry_shas  # noqa: E402
from bench.schemas import utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    DEFAULT_DRIVE_DIR,
    DEFAULT_LOCAL_OUT,
    DEFAULT_VENV_DIR,
    G4_MIN_VRAM_MIB,
    G4_REQUIRED_COMPUTE_CAP,
    G4_TARGET_GPU_NAME,
    HardwareVerificationError,
    LiveBudgetGuard,
    configure_hf_scratch,
    ensure_locked_worker_venv,
    flush_to_drive,
    probe_and_verify_gpu,
    run_v3_jobs_resilient,
    unassign_colab_runtime_safe,
)

ALLOWED_MODES = ("probe-only", "smoke-w8a8", "partial-bench")
STAGE1_ALLOWED_MODES = ("probe-only", "smoke-w8a8")


def _filter_partial_bench_jobs(
    jobs: list[JobSpec],
    *,
    requested_jobs: list[str],
    replicates: int,
    context_buckets: list[str],
) -> list[JobSpec]:
    req_set = set(requested_jobs)
    matched: list[JobSpec] = []
    bucket_tuple = tuple(context_buckets)
    for job in jobs:
        if job.job_id not in req_set:
            continue
        new_cells: list[CellSpec] = []
        for cell in job.cells:
            cold_b = tuple(b for b in cell.cold_buckets if b in bucket_tuple)
            warm_b = tuple(b for b in cell.warm_buckets if b in bucket_tuple)
            if not cold_b and not warm_b:
                continue
            new_cells.append(
                CellSpec(
                    experiment_id=cell.experiment_id,
                    model_repo=cell.model_repo,
                    model_family=cell.model_family,
                    quant_format=cell.quant_format,
                    kv_cache_dtype=cell.kv_cache_dtype,
                    hf_commit_sha=cell.hf_commit_sha,
                    weight_size_gib=cell.weight_size_gib,
                    cold_buckets=cold_b,
                    warm_buckets=warm_b,
                    modes=cell.modes,
                    replicates=replicates,
                    tier_order_schedule=cell.tier_order_schedule[:replicates],
                )
            )
        if new_cells:
            matched.append(
                JobSpec(
                    job_id=job.job_id,
                    description=job.description,
                    runtime_gpu=job.runtime_gpu,
                    expected_minutes=job.expected_minutes,
                    timeout_minutes=job.timeout_minutes,
                    min_vram_gib=job.min_vram_gib,
                    high_mem=job.high_mem,
                    cells=tuple(new_cells),
                )
            )
    return matched


def validate_block4_args(args: argparse.Namespace) -> tuple[bool, str | None]:
    """Fail-closed validation of mode, scope, and live budget guard arguments."""
    if not args.mode or args.mode not in ALLOWED_MODES:
        return (
            False,
            "REFUSED: explicit --mode is required (choices: probe-only, smoke-w8a8, partial-bench). "
            "Refusing to start GPU work without explicit scope.",
        )

    if args.mode == "partial-bench":
        if not args.authorize_stage2:
            return (
                False,
                "REFUSED: --mode partial-bench is rejected during Stage 1 and requires separate "
                "Stage 2 authorization (--authorize-stage2).",
            )
        missing_scope = []
        if not args.jobs:
            missing_scope.append("--jobs")
        if args.replicates is None or args.replicates < 1:
            missing_scope.append("--replicates")
        if not args.context_buckets:
            missing_scope.append("--context-buckets")
        if not args.concurrency:
            missing_scope.append("--concurrency")
        if missing_scope:
            return (
                False,
                f"REFUSED: --mode partial-bench requires explicit scope flags: {', '.join(missing_scope)}. "
                "Default full Block 4 launch is prohibited.",
            )

    if not args.dry_run:
        missing_budget = []
        if args.cu_status_file is None:
            missing_budget.append("--cu-status-file")
        if args.max_session_cu is None or args.max_session_cu <= 0:
            missing_budget.append("--max-session-cu")
        if args.min_reserve_cu is None or args.min_reserve_cu < 0:
            missing_budget.append("--min-reserve-cu")
        if not args.session_id:
            missing_budget.append("--session-id")
        if missing_budget:
            return (
                False,
                f"REFUSED: live GPU execution requires explicit fail-closed budget flags: {', '.join(missing_budget)}. "
                "budget_guard=None and historical default reserves are prohibited.",
            )

    return True, None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Colab V3 Block 4: Fail-closed G4 Blackwell SM12.0 runner (explicit mode & budget required)."
    )
    p.add_argument("--mode", choices=list(ALLOWED_MODES), default=None, help="Explicit execution mode (required).")
    p.add_argument("--authorize-stage2", action="store_true", help="Explicit Stage 2 authorization for partial-bench.")
    p.add_argument("--jobs", nargs="+", default=None, help="Explicit job IDs for partial-bench.")
    p.add_argument("--replicates", type=int, default=None, help="Explicit replicate count for partial-bench.")
    p.add_argument("--context-buckets", nargs="+", choices=["2k", "8k", "16k"], default=None)
    p.add_argument("--concurrency", nargs="+", type=int, default=None)
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory (overrides --local-dir).")
    p.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_OUT)
    p.add_argument("--drive-dir", type=Path, default=DEFAULT_DRIVE_DIR)
    p.add_argument("--venv-dir", type=Path, default=DEFAULT_VENV_DIR)
    p.add_argument("--hardware-target", default="G4-Blackwell-96GB")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--profile-backend", choices=["auto", "nsys", "torch_profiler", "both"], default="auto")
    p.add_argument("--max-session-cu", type=float, default=None)
    p.add_argument("--min-reserve-cu", type=float, default=None)
    p.add_argument("--cu-status-file", type=Path, default=None)
    p.add_argument("--session-id", default=None)
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--skip-profile", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-requests-override", type=int, default=None)
    p.add_argument("--no-unassign", action="store_true")
    args = p.parse_args(argv)

    ok_args, err_msg = validate_block4_args(args)
    if not ok_args:
        print(f"[v3-block4] {err_msg}", file=sys.stderr, flush=True)
        return 2

    out_dir: Path = args.output_dir if args.output_dir is not None else args.local_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    budget_guard: LiveBudgetGuard | None = None
    if not args.dry_run:
        assert args.cu_status_file is not None
        assert args.min_reserve_cu is not None
        assert args.max_session_cu is not None
        budget_guard = LiveBudgetGuard(
            min_reserve_cu=args.min_reserve_cu,
            max_session_cu=args.max_session_cu,
            status_file=args.cu_status_file,
            expected_session_id=args.session_id,
        )
        allowed, snap = budget_guard.check_can_continue("pre_gpu_probe", estimated_step_cu=0.5)
        if not allowed:
            print(f"[v3-block4] BUDGET BLOCKED before GPU probe: {snap.get('reason')}", file=sys.stderr, flush=True)
            return 2

    summary: dict[str, Any] = {}
    profile_rc = 0
    try:
        try:
            gpu_info = probe_and_verify_gpu(
                required_gpu_substr=G4_TARGET_GPU_NAME,
                min_vram_mib=G4_MIN_VRAM_MIB,
                min_compute_cap=G4_REQUIRED_COMPUTE_CAP,
                exact_compute_cap=G4_REQUIRED_COMPUTE_CAP,
                dry_run=args.dry_run,
            )
        except HardwareVerificationError as exc:
            mismatch_record = {
                "recorded_at_utc": utc_now_iso(),
                "status": "HARDWARE_MISMATCH",
                "error": str(exc),
                "required_gpu": G4_TARGET_GPU_NAME,
                "required_compute_cap": f"{G4_REQUIRED_COMPUTE_CAP[0]}.{G4_REQUIRED_COMPUTE_CAP[1]}",
                "required_min_vram_mib": G4_MIN_VRAM_MIB,
            }
            atomic_write_json(out_dir / "hardware_probe_g4.json", mismatch_record)
            print(f"[v3-block4] HARDWARE_MISMATCH: {exc}", file=sys.stderr, flush=True)
            return 4

        if args.mode == "probe-only":
            probe_record = {
                "recorded_at_utc": utc_now_iso(),
                "status": "HARDWARE_PROBE_PASS",
                "mode": "probe-only",
                "gpu_info": gpu_info,
                "model_weights_downloaded": False,
            }
            atomic_write_json(out_dir / "hardware_probe_g4.json", probe_record)
            print(json.dumps(probe_record, indent=2), flush=True)
            return 0

        if args.mode == "smoke-w8a8":
            smoke_record = {
                "recorded_at_utc": utc_now_iso(),
                "mode": "smoke-w8a8",
                "status": "DRY_RUN_SMOKE_DELEGATED" if args.dry_run else "USE_STAGE1_PROBE_CONTROLLER",
                "gpu_info": gpu_info,
                "full_block4_invoked": False,
                "note": "Use scripts/colab_v3_g4_probe.py --mode smoke-w8a8 --controller for Stage 1 live W8A8 smoke.",
            }
            atomic_write_json(out_dir / "smoke_mode_guard.json", smoke_record)
            print(json.dumps(smoke_record, indent=2), flush=True)
            return 0 if args.dry_run else 2

        # Stage 2 explicitly authorized partial-bench path
        configure_hf_scratch()
        if args.dry_run or args.skip_bootstrap:
            py_bin = (
                args.venv_dir / "bin" / "python"
                if (args.skip_bootstrap and (args.venv_dir / "bin" / "python").exists())
                else Path(sys.executable)
            )
        else:
            py_bin = ensure_locked_worker_venv(args.repo_dir, args.venv_dir)
            freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", str(py_bin)], text=True)
            (out_dir / "requirements-worker-lock-actual.txt").write_text(freeze, encoding="utf-8")

        shas = load_model_registry_shas(args.repo_dir / "reports" / "model_registry.json")
        all_jobs, _ = build_v3_g4_blackwell_schedule(shas)
        selected_jobs = _filter_partial_bench_jobs(
            all_jobs,
            requested_jobs=list(args.jobs),
            replicates=int(args.replicates),
            context_buckets=list(args.context_buckets),
        )
        if not selected_jobs:
            print(f"[v3-block4] REFUSED: no G4 jobs matched --jobs={args.jobs} and --context-buckets={args.context_buckets}", file=sys.stderr, flush=True)
            return 2

        summary = run_v3_jobs_resilient(
            selected_jobs,
            repo_dir=args.repo_dir,
            local_dir=out_dir,
            drive_dir=args.drive_dir,
            py_bin=py_bin,
            hardware_target=args.hardware_target,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dry_run=args.dry_run,
            max_requests_override=args.max_requests_override,
            budget_guard=budget_guard,
        )

        if not args.skip_profile and not summary.get("budget_stopped"):
            kp_out = out_dir / "reports" / "kernel_profile_v3_g4.json"
            drive_kp = args.drive_dir / "reports" / "kernel_profile_v3_g4.json"
            if kp_out.is_file() or (
                args.drive_dir is not None
                and drive_kp.is_file()
                and str(args.drive_dir).startswith("/content/drive") is False
            ):
                print(f"[v3-colab] SKIP already-completed G4 kernel profile ({kp_out.name})", flush=True)
            else:
                if not args.dry_run and budget_guard is not None:
                    allowed, snap = budget_guard.check_can_continue("pre_g4_profile", estimated_step_cu=2.0)
                    if not allowed:
                        summary["budget_stopped"] = True
                        summary["budget_stop_reason"] = snap.get("reason")
                        return 2
                env = os.environ.copy()
                env["PATH"] = f"{py_bin.parent}:{env.get('PATH', '')}"
                env["PYTHONUNBUFFERED"] = "1"
                prof_cmd = [
                    str(py_bin),
                    "-u",
                    "-m",
                    "bench.profile_kernels",
                    "--output-dir",
                    str(out_dir),
                    "--summary-out",
                    str(kp_out),
                    "--backend",
                    args.profile_backend,
                    "--profile-suite",
                    "g4",
                    "--hardware-target",
                    args.hardware_target,
                    "--targets",
                    "g4_warm_8k_c64_ct48_kv_auto",
                    "g4_warm_8k_c64_ct48_kv_fp8",
                    "--model-registry",
                    str(args.repo_dir / "reports" / "model_registry.json"),
                ]
                if args.dry_run:
                    prof_cmd.append("--dry-run")
                print("[v3-colab] Running G4 Warm 8k c=64 CUDA kernel profile (kv=auto vs kv=fp8)...", flush=True)
                profile_rc = subprocess.run(prof_cmd, env=env, check=False).returncode
                flush_to_drive(out_dir, args.drive_dir)

        print(
            json.dumps({"block": "v3_block4_g4_blackwell", "mode": args.mode, "profile_rc": profile_rc, **summary}, indent=2),
            flush=True,
        )
        return (
            0
            if (not summary.get("failed") and not summary.get("budget_stopped") and profile_rc == 0)
            else (2 if summary.get("budget_stopped") else 1)
        )
    finally:
        flush_to_drive(out_dir, args.drive_dir)
        unassign_colab_runtime_safe(skip=args.no_unassign or args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
