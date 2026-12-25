#!/usr/bin/env python3
"""Colab V3 Block 2 Runner: Targeted Microarchitectural CUDA Kernel Profiling.

Profiles the 4 core breakpoint pairs on A100-SXM4-80GB using CUPTI-only `nsys`
(`--trace=cuda,nvtx --sample=none --cpuctxsw=none --stats=true`) + vLLM built-in
PyTorch profiler (`VLLM_TORCH_PROFILER_DIR` + `/start_profile` & `/stop_profile`):
1. Warm 8k c=64 CT-INT4/8 kv=auto
2. Warm 8k c=64 CT-INT4/8 kv=fp8
3. Cold 8k c=64 BF16 kv=auto
4. Cold 8k c=64 CT-INT4/8 kv=auto
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    restore_from_drive,
    unassign_colab_runtime_safe,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Colab V3 Block 2: Microarchitectural CUDA kernel profiling.")
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_OUT)
    p.add_argument("--drive-dir", type=Path, default=DEFAULT_DRIVE_DIR)
    p.add_argument("--venv-dir", type=Path, default=DEFAULT_VENV_DIR)
    p.add_argument("--backend", choices=["auto", "nsys", "torch_profiler", "both"], default="auto")
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--min-reserve-cu", type=float, default=DEFAULT_MIN_RESERVE_CU)
    p.add_argument("--cu-status-file", type=Path, default=None)
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-unassign", action="store_true")
    args = p.parse_args(argv)

    try:
        probe_and_verify_gpu(required_gpu_substr="A100", min_vram_mib=75000.0, dry_run=args.dry_run)
        if args.cu_status_file is not None and not args.dry_run:
            guard = LiveBudgetGuard(min_reserve_cu=args.min_reserve_cu, status_file=args.cu_status_file)
            allowed, snap = guard.check_can_continue("v3_block2_profile", estimated_step_cu=3.0)
            if not allowed:
                print(f"[v3-colab] BUDGET STOP before Block 2: {snap.get('reason')}", flush=True)
                return 2

        configure_hf_scratch()
        restore_from_drive(args.drive_dir, args.local_dir)
        if args.dry_run or args.skip_bootstrap:
            py_bin = args.venv_dir / "bin" / "python" if (args.skip_bootstrap and (args.venv_dir / "bin" / "python").exists()) else Path(sys.executable)
        else:
            py_bin = ensure_locked_worker_venv(args.repo_dir, args.venv_dir)

        summary_out = args.local_dir / "reports" / "kernel_profile_v3.json"
        if summary_out.is_file() and not args.dry_run:
            print(f"[v3-colab] Existing kernel profile found at {summary_out}; resuming per-target.", flush=True)

        env = os.environ.copy()
        env["PATH"] = f"{py_bin.parent}:{env.get('PATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            str(py_bin),
            "-u",
            "-m",
            "bench.profile_kernels",
            "--output-dir",
            str(args.local_dir),
            "--summary-out",
            str(summary_out),
            "--backend",
            args.backend,
            "--model-registry",
            str(args.repo_dir / "reports" / "model_registry.json"),
        ]
        if args.targets:
            cmd.extend(["--targets", *args.targets])
        if args.dry_run:
            cmd.append("--dry-run")

        proc = subprocess.run(cmd, env=env, check=False)
        return proc.returncode
    finally:
        flush_to_drive(args.local_dir, args.drive_dir)
        unassign_colab_runtime_safe(skip=args.no_unassign or args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
