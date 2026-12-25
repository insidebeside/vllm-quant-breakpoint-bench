#!/usr/bin/env python3
"""Unified V3 A100-80GB Runner: Blocks 1 -> 2 -> 3 in ONE verified runtime.

Two supported execution modes:
1. In-VM wrapper mode (default):
   - Runs inside an active Colab A100-80GB runtime (or CPU --dry-run).
   - Verifies live nvidia-smi (A100, >= 75,000 MiB VRAM), configures /local-scratch HF cache once,
     bootstraps locked /content/vllm_venv once, preserves hot HF cache across blocks.
   - Invokes Blocks 1 -> 2 -> 3 passing --no-unassign and --skip-bootstrap to each.
   - Single outer try/finally flushes artifacts + v3_execution_manifest.json and calls
     google.colab.runtime.unassign() EXACTLY ONCE.
2. Oracle Remote Controller mode (--remote-colab):
   - Runs from the Oracle server inside tmux `vllm-bench`.
   - Queries live CU balance, adopts an existing active server-side runtime (including [?] browser
     sessions) or makes at most 2 bounded single-POST allocations (COLAB_CLI_ASSIGN_RETRIES=0).
   - Verifies real A100-80GB (>= 75,000 MiB) immediately before downloading weights.
   - Refreshes the 3600s Colab runtime proxy token before every step.
   - Runs Blocks 1 -> 2 -> 3 step-by-step (replicate-by-replicate / target-by-target), pulling
     artifacts to Oracle `data/results_v3/` and mirroring via non-destructive `rclone copy`
     after every completed step while enforcing the hard 10-CU safety reserve.
   - Optional Phase 5 k=5 extension for the 3 critical 8k contrasts when live CU >= 45.0.
   - Single outer try/finally unassigns the runtime ONCE and verifies 0 active assignments.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.orchestrator import (  # noqa: E402
    CellSpec,
    JobSpec,
    _resolve_cell_tier_order,
    build_v3_a100_80g_16k_gemma_schedule,
    build_v3_a100_80g_core_schedule,
    build_v3_g4_blackwell_schedule,
    load_model_registry_shas,
    mirror_artifacts_to_gdrive,
)
from bench.profile_kernels import default_profile_targets, g4_profile_targets  # noqa: E402
from bench.schemas import ResourceAccountingEntry, utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    DEFAULT_DRIVE_DIR,
    DEFAULT_LOCAL_OUT,
    DEFAULT_MIN_RESERVE_CU,
    DEFAULT_VENV_DIR,
    HardwareVerificationError,
    LiveBudgetGuard,
    configure_hf_scratch,
    ensure_locked_worker_venv,
    flush_to_drive,
    is_drive_mounted,
    is_replicate_completed,
    probe_and_verify_gpu,
    restore_from_drive,
    sha256_file,
    unassign_colab_runtime_safe,
)

CRITICAL_K5_CELLS = (
    "qwen38_v3_bf16_kv_auto_a100_80g",
    "qwen38_v3_awq_ct_kv_auto_a100_80g",
    "qwen38_v3_awq_ct_kv_fp8_a100_80g",
)
K5_MIN_CU_TO_EXTEND = 45.0


def build_k5_extension_jobs(model_shas: dict[str, str | None] | None = None) -> list[JobSpec]:
    """Build r4 (descending) and r5 (shuffled) extension specs for the 3 critical 8k contrasts."""
    shas = model_shas or {}
    return [
        JobSpec(
            job_id="job_v3_k5_critical_8k_a100_80g",
            description="V3 Phase 5 k=5 extension (r4=descending, r5=shuffled) on critical 8k contrasts",
            runtime_gpu="A100",
            expected_minutes=60.0,
            timeout_minutes=90.0,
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
                    replicates=5,
                    tier_order_schedule=("ascending", "descending", "shuffled", "descending", "shuffled"),
                ),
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
                    replicates=5,
                    tier_order_schedule=("ascending", "descending", "shuffled", "descending", "shuffled"),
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
                    replicates=5,
                    tier_order_schedule=("ascending", "descending", "shuffled", "descending", "shuffled"),
                ),
            ),
        )
    ]


def collect_artifact_sha256(root_dir: Path) -> dict[str, str]:
    """Build deterministic SHA-256 manifest of key artifacts under root_dir."""
    checksums: dict[str, str] = {}
    if not root_dir.exists():
        return checksums
    patterns = (
        "raw/*.jsonl",
        "status/*.json",
        "status/replicates/*.json",
        "checkpoints/*.json",
        "profiles/*/profile_result.json",
        "profiles/*/*.csv",
        "reports/*.json",
        "reports/*.csv",
        "requirements-worker-lock-actual.txt",
    )
    matched: set[Path] = set()
    for pat in patterns:
        for p in root_dir.glob(pat):
            if p.is_file():
                matched.add(p)
    for p in sorted(matched):
        rel = p.relative_to(root_dir).as_posix()
        checksums[rel] = sha256_file(p)
    return checksums


def write_execution_manifest(
    local_dir: Path,
    manifest: dict[str, Any],
    drive_dir: Path | None = None,
) -> Path:
    manifest["artifact_sha256"] = collect_artifact_sha256(local_dir)
    manifest["updated_at_utc"] = utc_now_iso()
    out_path = local_dir / "v3_execution_manifest.json"
    atomic_write_json(out_path, manifest)
    if drive_dir is not None and is_drive_mounted(drive_dir):
        flush_to_drive(local_dir, drive_dir)
    return out_path


def _try_mount_colab_drive() -> bool:
    try:
        from google.colab import drive  # type: ignore

        print("[v3-run-all] Mounting Google Drive at /content/drive...", flush=True)
        drive.mount("/content/drive")
        return os.path.ismount("/content/drive")
    except Exception as exc:
        print(f"[v3-run-all] Drive mount unavailable: {type(exc).__name__}: {exc}", flush=True)
        return False


def _run_in_vm_child_block(
    script_path: Path,
    argv: list[str],
    *,
    env: dict[str, str],
) -> int:
    cmd = [sys.executable, "-u", str(script_path), *argv]
    print(f"\n[v3-run-all] >>> Executing child block: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def run_in_vm_all(args: argparse.Namespace) -> int:
    """In-VM single-runtime wrapper executing Blocks 1 -> 2 -> 3 with ONE outer unassign()."""
    started_at = utc_now_iso()
    local_dir: Path = args.local_dir
    drive_dir: Path = args.drive_dir
    local_dir.mkdir(parents=True, exist_ok=True)

    budget_guard = LiveBudgetGuard(
        min_reserve_cu=args.min_reserve_cu,
        status_file=args.cu_status_file,
    )
    cu_start_snap = budget_guard.poll()

    manifest: dict[str, Any] = {
        "mode": "in_vm_run_all",
        "dry_run": bool(args.dry_run),
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "gpu_identity": None,
        "hf_cache_dir": None,
        "hf_cache_events": [],
        "min_reserve_cu": args.min_reserve_cu,
        "cu_before": cu_start_snap.get("current_balance"),
        "usable_budget_before_cu": cu_start_snap.get("usable_budget_cu"),
        "cu_after": None,
        "cu_consumed": None,
        "budget_stopped": False,
        "budget_stop_reason": None,
        "blocks": {},
        "exit_code": None,
    }

    overall_rc = 1
    try:
        gpu_info = probe_and_verify_gpu(
            required_gpu_substr="A100",
            min_vram_mib=75000.0,
            dry_run=args.dry_run,
        )
        manifest["gpu_identity"] = gpu_info
        print(f"[v3-run-all] Verified GPU: {json.dumps(gpu_info)}", flush=True)

        if not args.dry_run and not args.oracle_pull_mode:
            if not is_drive_mounted(drive_dir):
                if args.mount_drive:
                    _try_mount_colab_drive()
                if not is_drive_mounted(drive_dir):
                    raise RuntimeError(
                        f"Durable storage gate failed: {drive_dir} is not mounted. "
                        "Mount Google Drive (--mount-drive) or pass --oracle-pull-mode."
                    )

        hf_dir = configure_hf_scratch()
        manifest["hf_cache_dir"] = str(hf_dir) if hf_dir else None
        restore_from_drive(drive_dir, local_dir)

        if args.dry_run or args.skip_bootstrap:
            py_bin = Path(sys.executable)
        else:
            py_bin = ensure_locked_worker_venv(args.repo_dir, args.venv_dir)
            freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", str(py_bin)], text=True)
            (local_dir / "requirements-worker-lock-actual.txt").write_text(freeze, encoding="utf-8")

        env = os.environ.copy()
        env["PATH"] = f"{py_bin.parent}:{env.get('PATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        if hf_dir is not None:
            env["HF_HOME"] = str(hf_dir)

        common_child_args = [
            "--repo-dir",
            str(args.repo_dir),
            "--local-dir",
            str(local_dir),
            "--drive-dir",
            str(drive_dir),
            "--venv-dir",
            str(args.venv_dir),
            "--skip-bootstrap",
            "--no-unassign",
            "--min-reserve-cu",
            str(args.min_reserve_cu),
        ]
        if args.cu_status_file is not None:
            common_child_args.extend(["--cu-status-file", str(args.cu_status_file)])
        if args.dry_run:
            common_child_args.append("--dry-run")

        scripts_dir = args.repo_dir / "scripts"
        blocks: list[tuple[str, Path, list[str], float]] = [
            (
                "block1_core",
                scripts_dir / "colab_v3_block1_core.py",
                [
                    "--hardware-target",
                    args.hardware_target,
                    "--gpu-memory-utilization",
                    str(args.gpu_memory_utilization),
                    *(["--max-requests-override", str(args.max_requests_override)] if args.max_requests_override is not None else []),
                ],
                3.0,
            ),
            (
                "block2_profile",
                scripts_dir / "colab_v3_block2_profile.py",
                ["--backend", args.profile_backend],
                3.0,
            ),
            (
                "block3_16k_gemma",
                scripts_dir / "colab_v3_block3_16k_gemma.py",
                [
                    "--hardware-target",
                    args.hardware_target,
                    "--gpu-memory-utilization",
                    str(args.gpu_memory_utilization),
                    *(["--max-requests-override", str(args.max_requests_override)] if args.max_requests_override is not None else []),
                ],
                3.0,
            ),
        ]

        any_failed = False
        for block_name, script_path, extra_args, est_cu in blocks:
            if not args.dry_run and args.cu_status_file is not None:
                allowed, snap = budget_guard.check_can_continue(block_name, estimated_step_cu=est_cu)
                if not allowed:
                    manifest["budget_stopped"] = True
                    manifest["budget_stop_reason"] = snap.get("reason")
                    manifest["blocks"][block_name] = {"status": "BUDGET_STOPPED", "reason": snap.get("reason")}
                    print(f"[v3-run-all] BUDGET STOP before {block_name}: {snap.get('reason')}", flush=True)
                    break

            t0 = time.monotonic()
            rc = _run_in_vm_child_block(script_path, [*common_child_args, *extra_args], env=env)
            elapsed = round(time.monotonic() - t0, 2)
            status = "COMPLETED" if rc == 0 else ("BUDGET_STOPPED" if rc == 2 else "FAILED")
            manifest["blocks"][block_name] = {"status": status, "returncode": rc, "elapsed_sec": elapsed}
            write_execution_manifest(local_dir, manifest, drive_dir)
            if rc == 2:
                manifest["budget_stopped"] = True
                manifest["budget_stop_reason"] = f"{block_name} stopped at CU reserve guard"
                break
            if rc != 0:
                any_failed = True
                if args.fail_fast:
                    break

        overall_rc = 0 if (not any_failed and not manifest["budget_stopped"]) else (2 if manifest["budget_stopped"] else 1)
        manifest["exit_code"] = overall_rc
        return overall_rc
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["exit_code"] = 1
        raise
    finally:
        cu_end_snap = budget_guard.poll()
        manifest["finished_at_utc"] = utc_now_iso()
        manifest["cu_after"] = cu_end_snap.get("current_balance")
        if manifest["cu_before"] is not None and manifest["cu_after"] is not None:
            manifest["cu_consumed"] = round(float(manifest["cu_before"]) - float(manifest["cu_after"]), 4)
        write_execution_manifest(local_dir, manifest, drive_dir)
        flush_to_drive(local_dir, drive_dir)
        unassign_colab_runtime_safe(skip=args.no_unassign or args.dry_run)


# ---------------------------------------------------------------------------
# Oracle Remote Controller Mode (drives Colab VM via colab_cli Python APIs)
# ---------------------------------------------------------------------------


def _build_remote_bundle(repo_dir: Path, bundle_path: Path) -> None:
    with tarfile.open(bundle_path, "w:gz") as tf:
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


def _append_remote_accounting(oracle_dir: Path, entry: ResourceAccountingEntry) -> None:
    log_path = oracle_dir / "resource_accounting.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def _exec_remote_py(
    runtime_factory: Any,
    code: str,
    *,
    idle_timeout_sec: float = 600.0,
) -> tuple[str, bool, str]:
    """Execute Python code in the remote Colab kernel, streaming stdout safely."""
    rt = runtime_factory()
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    has_error = False

    def _on_out(item: dict[str, Any]) -> None:
        nonlocal has_error
        otype = item.get("output_type")
        if otype == "stream":
            txt = item.get("text", "")
            if isinstance(txt, list):
                txt = "".join(txt)
            if item.get("name") == "stderr":
                err_chunks.append(txt)
                sys.stderr.write(txt)
                sys.stderr.flush()
            else:
                out_chunks.append(txt)
                sys.stdout.write(txt)
                sys.stdout.flush()
        elif otype == "error":
            has_error = True
            ename = item.get("ename", "Error")
            evalue = item.get("evalue", "")
            err_line = f"{ename}: {evalue}\n"
            err_chunks.append(err_line)
            sys.stderr.write(err_line)
            sys.stderr.flush()

    try:
        outputs = rt.execute_code(code, allow_stdin=False, output_hook=_on_out, timeout=idle_timeout_sec)
        for o in outputs:
            if o.get("output_type") == "error":
                has_error = True
    finally:
        rt.stop(shutdown_kernel=False)
    return "".join(out_chunks), has_error, "".join(err_chunks)


def _extract_marked_json(stdout_text: str, marker: str = "__V3_JSON__:") -> dict[str, Any] | None:
    for line in reversed(stdout_text.splitlines()):
        idx = line.find(marker)
        if idx >= 0:
            raw = line[idx + len(marker) :].strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    return None


def _pull_remote_artifacts(
    contents_factory: Any,
    runtime_factory: Any,
    remote_dir: str,
    local_dir: Path,
    *,
    include_heavy_profiles: bool = False,
) -> list[str]:
    """Pack remote V3 artifacts into a tar.gz (excluding >25MB binaries unless requested) and extract locally."""
    tar_remote = "/content/v3_sync_bundle.tar.gz"
    tar_code = f"""
import json, os, tarfile
src_root = {remote_dir!r}
out_tar = {tar_remote!r}
include_heavy = {include_heavy_profiles!r}
files_added = []
with tarfile.open(out_tar, "w:gz") as tf:
    for sub in ("raw", "status", "checkpoints", "logs", "reports", "profiles"):
        base = os.path.join(src_root, sub)
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for fn in files:
                fp = os.path.join(root, fn)
                if not include_heavy and sub == "profiles":
                    low = fn.lower()
                    if low.endswith((".nsys-rep", ".sqlite")) or os.path.getsize(fp) > 25 * 1024 * 1024:
                        continue
                arc = os.path.relpath(fp, src_root)
                tf.add(fp, arcname=arc)
                files_added.append(arc)
    for top in ("requirements-worker-lock-actual.txt", "v3_execution_manifest.json"):
        fp = os.path.join(src_root, top)
        if os.path.isfile(fp):
            tf.add(fp, arcname=top)
            files_added.append(top)
print("__V3_JSON__:" + json.dumps({{"count": len(files_added), "bytes": os.path.getsize(out_tar)}}), flush=True)
"""
    out, err_flag, _ = _exec_remote_py(runtime_factory, tar_code, idle_timeout_sec=300.0)
    if err_flag:
        print("[v3-remote] WARNING: remote tar packing reported error", flush=True)
    meta = _extract_marked_json(out)
    if not meta or meta.get("count", 0) == 0:
        return []

    local_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        local_tar = Path(tf.name)
    try:
        contents_factory().download(tar_remote, str(local_tar))
        extracted: list[str] = []
        with tarfile.open(local_tar, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    continue
                if not member.isfile():
                    continue
                dest = local_dir / member.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                data_fh = tar.extractfile(member)
                if data_fh is None:
                    continue
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with open(tmp, "wb") as out_fh:
                    out_fh.write(data_fh.read())
                os.replace(tmp, dest)
                extracted.append(member.name)
        return extracted
    finally:
        local_tar.unlink(missing_ok=True)


def run_remote_colab(args: argparse.Namespace) -> int:
    """Drive V3 A100-80GB (Blocks 1->2->3) or G4 Blackwell (Block 4) on one verified Colab runtime from Oracle."""
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    from colab_cli.client import Accelerator, Assignment, ColabRequestError, Shape, Variant  # type: ignore
    from colab_cli.common import state as colab_state  # type: ignore
    from colab_cli.contents import ContentsClient  # type: ignore
    from colab_cli.runtime import ColabRuntime  # type: ignore
    from colab_cli.state import SessionState  # type: ignore

    target_gpu: str = args.remote_gpu
    if target_gpu == "G4" and not getattr(args, "authorize_stage2", False):
        print(
            "[v3-remote] REFUSED: full Block 4 G4 matrix requires explicit --authorize-stage2 authorization. "
            "Use scripts/colab_v3_g4_probe.py for Stage 1 bounded probe/smoke.",
            flush=True,
        )
        return 2
    hw_target_label = "G4-Blackwell-96GB" if target_gpu == "G4" else "A100-80GB"
    oracle_dir: Path = args.oracle_output_dir
    oracle_dir.mkdir(parents=True, exist_ok=True)
    remote_out = "/content/vllm_quant_v3_out"
    remote_repo = "/content/repo"
    session_name = "v3-g4-96g" if target_gpu == "G4" else "v3-a100-80g"
    job_label = "v3_g4_blackwell_block4" if target_gpu == "G4" else "v3_a100_80g_run_all"

    client = colab_state.client

    def _fetch_cu() -> dict[str, Any]:
        info = client.get_consumption_user_info()
        return {
            "current_balance": info.paid_compute_units_balance,
            "consumption_rate_hourly": info.consumption_rate_hourly,
            "assignments_count": info.assignments_count,
            "source": "colab_cli_ccu_info",
        }

    cu_before_raw = _fetch_cu()
    cu_before = float(cu_before_raw["current_balance"])
    usable_before = max(0.0, cu_before - args.min_reserve_cu)
    print(
        f"[v3-remote] Live CU balance: {cu_before:.3f} | hard reserve: {args.min_reserve_cu:.2f} | "
        f"usable budget: {usable_before:.3f} CU",
        flush=True,
    )
    if cu_before - 2.5 <= args.min_reserve_cu:
        print("[v3-remote] ABORT: live CU balance already at or below reserve + safety buffer.", flush=True)
        return 2

    manifest: dict[str, Any] = {
        "mode": "oracle_remote_colab",
        "dry_run": False,
        "started_at_utc": utc_now_iso(),
        "finished_at_utc": None,
        "endpoint": None,
        "gpu_identity": None,
        "hf_cache_events": [],
        "min_reserve_cu": args.min_reserve_cu,
        "cu_before": round(cu_before, 4),
        "usable_budget_before_cu": round(usable_before, 4),
        "cu_after": None,
        "cu_consumed": None,
        "budget_stopped": False,
        "budget_stop_reason": None,
        "blocks": (
            {
                "block4_g4_blackwell": {"completed": [], "skipped": [], "failed": []},
                "block4_g4_profile": {"completed": [], "skipped": [], "failed": []},
            }
            if target_gpu == "G4"
            else {
                "block1_core": {"completed": [], "skipped": [], "failed": []},
                "block2_profile": {"completed": [], "skipped": [], "failed": []},
                "block3_16k_gemma": {"completed": [], "skipped": [], "failed": []},
                "k5_critical_8k": {"completed": [], "skipped": [], "failed": []},
            }
        ),
        "drive_mirror_last": None,
        "exit_code": None,
    }

    current_session: SessionState | None = None
    allocated_endpoint: str | None = None
    t_vm_start = time.monotonic()

    def _refresh_session() -> SessionState:
        nonlocal current_session
        assert allocated_endpoint is not None
        assignments = client.list_assignments()
        match = next((a for a in assignments if a.endpoint == allocated_endpoint), None)
        if match is None:
            raise RuntimeError(f"Assigned Colab endpoint {allocated_endpoint} vanished from server.")
        pi = match.runtime_proxy_info
        prev_kid = current_session.kernel_id if current_session else None
        prev_sid = current_session.session_id if current_session else None
        current_session = SessionState(
            name=session_name,
            token=pi.token,
            url=pi.url,
            endpoint=match.endpoint,
            token_expires_at=pi.expires_at(),
            variant=match.variant.name,
            accelerator=match.accelerator.value,
            machine_shape=match.machine_shape.name,
            kernel_id=prev_kid,
            session_id=prev_sid,
        )
        colab_state.store.add(current_session)
        return current_session

    def _rt_factory() -> ColabRuntime:
        s = _refresh_session()

        def _on_kid(kid: str) -> None:
            s.kernel_id = kid
            colab_state.store.add(s)

        def _on_sid(sid: str) -> None:
            s.session_id = sid
            colab_state.store.add(s)

        return ColabRuntime(
            s.url,
            s.token,
            session_name=s.name,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=_on_kid,
            on_session_started=_on_sid,
        )

    def _contents_factory() -> ContentsClient:
        s = _refresh_session()
        return ContentsClient(s)

    def _sync_and_mirror(label: str, *, include_heavy: bool = False) -> dict[str, Any]:
        cu_snap = _fetch_cu()
        pulled = _pull_remote_artifacts(
            _contents_factory,
            _rt_factory,
            remote_out,
            oracle_dir,
            include_heavy_profiles=include_heavy,
        )
        print(f"[v3-remote] Pulled {len(pulled)} file(s) after {label} (CU={cu_snap['current_balance']:.3f})", flush=True)
        # Update live_cu_status.json on remote VM too
        try:
            payload = {
                "current_balance": cu_snap["current_balance"],
                "consumption_rate_hourly": cu_snap["consumption_rate_hourly"],
                "polled_at_epoch": time.time(),
            }
            _exec_remote_py(
                _rt_factory,
                f"import json, pathlib; p = pathlib.Path('{remote_out}/live_cu_status.json'); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps({payload!r}))",
                idle_timeout_sec=30.0,
            )
        except Exception:
            pass
        if not args.skip_gdrive_mirror:
            mres = mirror_artifacts_to_gdrive(oracle_dir, remote_subdir="data/results_v3")
            manifest["drive_mirror_last"] = {"label": label, "at_utc": utc_now_iso(), "verified_checksums": mres.get("verified_checksums"), "copy_rc": mres.get("copy_returncode")}
        write_execution_manifest(oracle_dir, manifest)
        return cu_snap

    def _check_budget(label: str, est_cu: float = 2.5) -> tuple[bool, float]:
        snap = _fetch_cu()
        bal = float(snap["current_balance"])
        margin = max(2.5, est_cu)
        allowed = (bal - margin) > args.min_reserve_cu
        if not allowed:
            reason = f"balance {bal:.2f} CU - margin {margin:.2f} CU <= hard reserve {args.min_reserve_cu:.2f} CU"
            manifest["budget_stopped"] = True
            manifest["budget_stop_reason"] = reason
            print(f"[v3-remote] BUDGET STOP before {label}: {reason}", flush=True)
        return allowed, bal

    try:
        # 1. Adopt existing active server assignment OR run at most 2 bounded single-POST allocations
        existing = client.list_assignments()
        if existing:
            a = existing[0]
            allocated_endpoint = a.endpoint
            print(
                f"[v3-remote] Adopting existing server-side runtime: {a.endpoint} "
                f"(accelerator={a.accelerator.value}, shape={a.machine_shape.name})",
                flush=True,
            )
            _refresh_session()
        else:
            req_acc = Accelerator.G4 if target_gpu == "G4" else Accelerator.A100
            req_shape = Shape.STANDARD if target_gpu == "G4" else Shape.HIGH_RAM
            for attempt in range(1, args.max_alloc_attempts + 1):
                nbh = uuid.uuid4()
                print(
                    f"[v3-remote] Allocation attempt {attempt}/{args.max_alloc_attempts}: "
                    f"{req_acc.value} {req_shape.name} (single POST, COLAB_CLI_ASSIGN_RETRIES=0)...",
                    flush=True,
                )
                try:
                    res = client.assign(
                        nbh,
                        variant=Variant.GPU,
                        accelerator=req_acc,
                        shape=req_shape,
                    )
                    allocated_endpoint = res.endpoint
                    _refresh_session()
                    break
                except ColabRequestError as exc:
                    print(f"[v3-remote] Attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                    # Reconcile same nbh in case backend provisioned asynchronously after the 30s GFE timeout
                    time.sleep(10)
                    try:
                        chk = client._get_assignment(nbh, Variant.GPU, req_acc, req_shape)
                        if isinstance(chk, Assignment):
                            allocated_endpoint = chk.endpoint
                            print(f"[v3-remote] Reconciled async assignment via GET same nbh: {allocated_endpoint}", flush=True)
                            _refresh_session()
                            break
                        live_list = client.list_assignments()
                        if live_list:
                            allocated_endpoint = live_list[0].endpoint
                            print(f"[v3-remote] Reconciled async assignment via list_assignments: {allocated_endpoint}", flush=True)
                            _refresh_session()
                            break
                    except Exception as rec_exc:
                        print(f"[v3-remote] Async reconcile check returned: {type(rec_exc).__name__}: {str(rec_exc)[:180]}", flush=True)
                    if attempt < args.max_alloc_attempts:
                        time.sleep(args.alloc_retry_delay_sec)
                except Exception as exc:
                    print(f"[v3-remote] Attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                    if attempt < args.max_alloc_attempts:
                        time.sleep(args.alloc_retry_delay_sec)
            if not allocated_endpoint:
                manifest["error"] = f"{hw_target_label} allocation failed after {args.max_alloc_attempts} bounded attempts."
                manifest["exit_code"] = 3
                write_execution_manifest(oracle_dir, manifest)
                return 3

        manifest["endpoint"] = allocated_endpoint
        t_vm_start = time.monotonic()

        # 2. Verify REAL hardware BEFORE downloading any model weights!
        probe_code = """
import json, pathlib, re, shutil, subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"],
    text=True,
).strip().splitlines()[0]
name, vram_s, cc, drv = [x.strip() for x in out.split(",")[:4]]
full_smi = subprocess.check_output(["nvidia-smi"], text=True)
m_cuda = re.search(r"CUDA Version:\\s*([0-9]+\\.[0-9]+)", full_smi)
ram_gib = None
for ln in pathlib.Path("/proc/meminfo").read_text().splitlines():
    if ln.startswith("MemTotal:"):
        ram_gib = round(int(ln.split()[1]) / (1024 * 1024), 2)
        break
def ds(p):
    if not os.path.exists(p): return None
    d = shutil.disk_usage(p)
    return {"total_gib": round(d.total/1024**3, 2), "free_gib": round(d.free/1024**3, 2)}
import os
print("__V3_JSON__:" + json.dumps({
    "gpu_name": name,
    "vram_total_mib": float(vram_s),
    "compute_cap": cc,
    "driver_version": drv,
    "cuda_version": m_cuda.group(1) if m_cuda else None,
    "ram_total_gib": ram_gib,
    "local_scratch_disk": ds("/local-scratch"),
    "content_disk": ds("/content"),
}), flush=True)
"""
        p_out, p_err, _ = _exec_remote_py(_rt_factory, probe_code, idle_timeout_sec=120.0)
        gpu_info = _extract_marked_json(p_out)
        if p_err or not gpu_info:
            raise HardwareVerificationError("Failed to probe remote GPU via nvidia-smi.")
        manifest["gpu_identity"] = gpu_info
        gpu_name_up = str(gpu_info.get("gpu_name", "")).upper()
        vram_mib = float(gpu_info.get("vram_total_mib", 0.0))
        cc_str = str(gpu_info.get("compute_cap", "0.0"))
        try:
            cc_parts = cc_str.split(".", 1)
            cc_tuple = (int(cc_parts[0]), int(cc_parts[1]))
        except Exception:
            cc_tuple = (0, 0)

        if target_gpu == "G4":
            if (
                cc_tuple != (12, 0)
                or vram_mib < 90000.0
                or "NVIDIA RTX PRO 6000 BLACKWELL SERVER EDITION" not in gpu_name_up
            ):
                manifest["exit_code"] = 4
                raise HardwareVerificationError(
                    f"Rejected non-SM12.0 or non-RTX-PRO-6000 GPU for G4 immediately before weight download: {gpu_info}"
                )
            print(f"[v3-remote] VERIFIED G4 Blackwell SM12.0: {json.dumps(gpu_info)}", flush=True)
        else:
            if "A100" not in gpu_name_up or vram_mib < 75000.0:
                manifest["exit_code"] = 4
                raise HardwareVerificationError(
                    f"Rejected downgraded GPU immediately before weight download: {gpu_info}"
                )
            print(f"[v3-remote] VERIFIED A100-80GB: {json.dumps(gpu_info)}", flush=True)

        _append_remote_accounting(
            oracle_dir,
            ResourceAccountingEntry(
                job_id=job_label,
                runtime_type=f"{gpu_info['gpu_name']}",
                action="START",
                wall_minutes=0.0,
                cumulative_gpu_minutes=0.0,
                cu_balance_before=cu_before,
                active_runtimes_after=1,
                notes=f"endpoint={allocated_endpoint} vram={gpu_info['vram_total_mib']} MiB cc={cc_str}",
            ),
        )

        # 3. Upload repo bundle + prior local results_v3 (if resuming)
        with tempfile.TemporaryDirectory(prefix="v3-upload-") as tmpd:
            bundle_path = Path(tmpd) / "repo_v3_bundle.tar.gz"
            _build_remote_bundle(args.repo_dir, bundle_path)
            _contents_factory().upload(str(bundle_path), "/content/repo_v3_bundle.tar.gz")

            # Seed existing completed artifacts for idempotent resume
            has_prior = any((oracle_dir / sub).exists() for sub in ("raw", "status", "checkpoints", "profiles", "reports"))
            if has_prior:
                prior_tar = Path(tmpd) / "prior_v3_out.tar.gz"
                with tarfile.open(prior_tar, "w:gz") as tf:
                    for sub in ("raw", "status", "checkpoints", "profiles", "reports"):
                        sp = oracle_dir / sub
                        if sp.exists():
                            tf.add(sp, arcname=sub)
                _contents_factory().upload(str(prior_tar), "/content/prior_v3_out.tar.gz")

        # 4. Bootstrap repo, /local-scratch HF cache, and locked vllm venv ONCE
        boot_code = f"""
import json, os, pathlib, shutil, subprocess, sys, tarfile, time
t0 = time.monotonic()
os.makedirs({remote_repo!r}, exist_ok=True)
with tarfile.open("/content/repo_v3_bundle.tar.gz", "r:gz") as tf:
    tf.extractall({remote_repo!r})
os.makedirs({remote_out!r}, exist_ok=True)
if os.path.isfile("/content/prior_v3_out.tar.gz"):
    with tarfile.open("/content/prior_v3_out.tar.gz", "r:gz") as tf:
        tf.extractall({remote_out!r})
if os.path.isdir("/local-scratch") and os.access("/local-scratch", os.W_OK):
    os.environ["HF_HOME"] = "/local-scratch/hf_cache"
    os.makedirs("/local-scratch/hf_cache", exist_ok=True)
    print("[v3-remote-boot] HF_HOME=/local-scratch/hf_cache", flush=True)
sys.path.insert(0, {remote_repo!r})
from scripts._colab_v3_common import ensure_locked_worker_venv
py_bin = ensure_locked_worker_venv(pathlib.Path({remote_repo!r}), pathlib.Path("/content/vllm_venv"))
uv_bin = shutil.which("uv")
freeze = subprocess.check_output([uv_bin, "pip", "freeze", "--python", str(py_bin)], text=True)
pathlib.Path({remote_out!r}, "requirements-worker-lock-actual.txt").write_text(freeze, encoding="utf-8")
nsys = shutil.which("nsys")
ver = subprocess.check_output([str(py_bin), "-c", "import torch, vllm; print(f'torch={{torch.__version__}} cuda={{torch.version.cuda}} vllm={{vllm.__version__}}')"], text=True).strip()
print(f"[v3-remote-boot] READY in {{time.monotonic()-t0:.1f}}s: {{ver}} | nsys={{nsys}}", flush=True)
print("__V3_JSON__:" + json.dumps({{"py_bin": str(py_bin), "ver": ver, "nsys": nsys}}), flush=True)
"""
        b_out, b_err, _ = _exec_remote_py(_rt_factory, boot_code, idle_timeout_sec=900.0)
        if b_err:
            raise RuntimeError("Remote bootstrap failed; inspect stderr above.")
        boot_info = _extract_marked_json(b_out) or {}
        manifest["bootstrap"] = boot_info
        _sync_and_mirror("bootstrap")

        shas = load_model_registry_shas(args.repo_dir / "reports" / "model_registry.json")

        def _run_remote_replicate_block(block_key: str, jobs: Sequence[JobSpec], *, only_r_ge: int = 1) -> None:
            for job in jobs:
                for cell in job.cells:
                    for run_idx in range(only_r_ge, cell.replicates + 1):
                        tag = f"{cell.experiment_id}:r{run_idx}"
                        if is_replicate_completed(oracle_dir, None, cell.experiment_id, run_idx):
                            print(f"[v3-remote] SKIP already-completed {tag}", flush=True)
                            manifest["blocks"][block_key]["skipped"].append(tag)
                            continue
                        allowed, _ = _check_budget(tag, est_cu=2.5)
                        if not allowed:
                            return
                        tier_ord = _resolve_cell_tier_order(cell, run_idx)
                        step_code = f"""
import json, os, pathlib, subprocess, sys
sys.path.insert(0, {remote_repo!r})
from scripts._colab_v3_common import configure_hf_scratch, ensure_hf_disk_headroom
hf_dir = configure_hf_scratch()
ev = ensure_hf_disk_headroom({cell.model_repo!r}, {cell.hf_commit_sha!r}, {cell.weight_size_gib!r}, hf_home=hf_dir)
env = os.environ.copy()
env["PATH"] = "/content/vllm_venv/bin:" + env.get("PATH", "")
env["PYTHONUNBUFFERED"] = "1"
if hf_dir is not None:
    env["HF_HOME"] = str(hf_dir)
cmd = [
    "/content/vllm_venv/bin/python", "-u", "-m", "bench.worker_cell",
    "--experiment-id", {cell.experiment_id!r},
    "--job-id", {job.job_id!r},
    "--run-index", {str(run_idx)!r},
    "--tier-order", {tier_ord!r},
    "--model-repo", {cell.model_repo!r},
    "--model-family", {cell.model_family!r},
    "--hardware-target", {hw_target_label!r},
    "--quant-format", {cell.quant_format!r},
    "--kv-cache-dtype", {cell.kv_cache_dtype!r},
    "--output-dir", {remote_out!r},
    "--model-registry", "{remote_repo}/reports/model_registry.json",
    "--gpu-memory-utilization", {str(args.gpu_memory_utilization)!r},
    "--cold-buckets", *{list(cell.cold_buckets)!r},
    "--warm-buckets", *{list(cell.warm_buckets)!r},
    "--modes", *{list(cell.modes)!r},
]
if {cell.hf_commit_sha!r}:
    cmd.extend(["--hf-commit-sha", {cell.hf_commit_sha!r}])
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print("__V3_JSON__:" + json.dumps({{"rc": rc, "cache_event": ev}}), flush=True)
"""
                        print(f"\n[v3-remote] === {block_key}: Running {tag} (tier_order={tier_ord}) ===", flush=True)
                        s_out, s_err, _ = _exec_remote_py(_rt_factory, step_code, idle_timeout_sec=600.0)
                        s_meta = _extract_marked_json(s_out) or {}
                        if s_meta.get("cache_event"):
                            manifest["hf_cache_events"].append(s_meta["cache_event"])
                        rc = s_meta.get("rc", 1 if s_err else 0)
                        if rc == 0:
                            manifest["blocks"][block_key]["completed"].append(tag)
                        else:
                            manifest["blocks"][block_key]["failed"].append({"tag": tag, "rc": rc})
                        _sync_and_mirror(tag)

        def _run_remote_profile_block(block_key: str, targets: Sequence[Any], *, suite: str, summary_name: str) -> None:
            for target in targets:
                t_json = oracle_dir / "profiles" / target.profile_id / "profile_result.json"
                if t_json.is_file():
                    try:
                        saved = json.loads(t_json.read_text(encoding="utf-8"))
                        if not saved.get("is_dry_run") and ((saved.get("primary_result") or {}).get("total_cuda_kernel_ms") or 0.0) > 0:
                            print(f"[v3-remote] SKIP already-completed profile {target.profile_id}", flush=True)
                            manifest["blocks"][block_key]["skipped"].append(target.profile_id)
                            continue
                    except Exception:
                        pass
                allowed, _ = _check_budget(f"profile:{target.profile_id}", est_cu=2.5)
                if not allowed:
                    break
                prof_code = f"""
import json, os, pathlib, subprocess, sys
sys.path.insert(0, {remote_repo!r})
from scripts._colab_v3_common import configure_hf_scratch
hf_dir = configure_hf_scratch()
env = os.environ.copy()
env["PATH"] = "/content/vllm_venv/bin:" + env.get("PATH", "")
env["PYTHONUNBUFFERED"] = "1"
if hf_dir is not None:
    env["HF_HOME"] = str(hf_dir)
cmd = [
    "/content/vllm_venv/bin/python", "-u", "-m", "bench.profile_kernels",
    "--output-dir", {remote_out!r},
    "--summary-out", "{remote_out}/reports/{summary_name}",
    "--backend", {args.profile_backend!r},
    "--profile-suite", {suite!r},
    "--hardware-target", {hw_target_label!r},
    "--targets", {target.profile_id!r},
    "--model-registry", "{remote_repo}/reports/model_registry.json",
]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
print("__V3_JSON__:" + json.dumps({{"rc": rc}}), flush=True)
"""
                print(f"\n[v3-remote] === {block_key}: Running {target.profile_id} ===", flush=True)
                p_out, p_err, _ = _exec_remote_py(_rt_factory, prof_code, idle_timeout_sec=600.0)
                p_meta = _extract_marked_json(p_out) or {}
                rc = p_meta.get("rc", 1 if p_err else 0)
                if rc == 0:
                    manifest["blocks"][block_key]["completed"].append(target.profile_id)
                else:
                    manifest["blocks"][block_key]["failed"].append({"target": target.profile_id, "rc": rc})
                _sync_and_mirror(f"profile:{target.profile_id}")

        if target_gpu == "G4":
            g4_jobs, _ = build_v3_g4_blackwell_schedule(shas)
            _run_remote_replicate_block("block4_g4_blackwell", g4_jobs)
            if not manifest["budget_stopped"]:
                _run_remote_profile_block(
                    "block4_g4_profile",
                    g4_profile_targets(shas),
                    suite="g4",
                    summary_name="kernel_profile_v3_g4.json",
                )
            has_prof = bool(manifest["blocks"]["block4_g4_profile"]["completed"])
        else:
            core_jobs, _ = build_v3_a100_80g_core_schedule(shas)
            b3_jobs, _ = build_v3_a100_80g_16k_gemma_schedule(shas)
            _run_remote_replicate_block("block1_core", core_jobs)
            if not manifest["budget_stopped"]:
                _run_remote_profile_block(
                    "block2_profile",
                    default_profile_targets(shas),
                    suite="a100",
                    summary_name="kernel_profile_v3.json",
                )
            if not manifest["budget_stopped"]:
                _run_remote_replicate_block("block3_16k_gemma", b3_jobs)
            if not manifest["budget_stopped"] and args.auto_k5_if_affordable:
                cu_now = float(_fetch_cu()["current_balance"])
                if cu_now >= K5_MIN_CU_TO_EXTEND:
                    print(f"[v3-remote] Live balance {cu_now:.2f} CU >= {K5_MIN_CU_TO_EXTEND:.2f} CU; running k=5 extension (r4, r5) on critical 8k contrasts...", flush=True)
                    _run_remote_replicate_block("k5_critical_8k", build_k5_extension_jobs(shas), only_r_ge=4)
                else:
                    print(f"[v3-remote] Skipping k=5 extension: {cu_now:.2f} CU < {K5_MIN_CU_TO_EXTEND:.2f} CU threshold.", flush=True)
            has_prof = bool(manifest["blocks"]["block2_profile"]["completed"])

        # Final pull including raw .nsys-rep / trace binaries into profiles_raw/
        if has_prof:
            try:
                raw_prof_dir = oracle_dir / "profiles_raw"
                raw_prof_dir.mkdir(parents=True, exist_ok=True)
                _pull_remote_artifacts(
                    _contents_factory,
                    _rt_factory,
                    remote_out,
                    raw_prof_dir,
                    include_heavy_profiles=True,
                )
            except Exception as exc:
                print(f"[v3-remote] WARNING: heavy profiler binary pull failed: {exc}", flush=True)

        has_any_fail = any(bool(v["failed"]) for v in manifest["blocks"].values())
        overall_rc = 0 if (not has_any_fail and not manifest["budget_stopped"]) else (2 if manifest["budget_stopped"] else 1)
        manifest["exit_code"] = overall_rc
        return overall_rc
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["exit_code"] = 1
        raise
    finally:
        if allocated_endpoint and not args.no_unassign:
            print(f"[v3-remote] Unassigning Colab endpoint {allocated_endpoint} ONCE in finally:...", flush=True)
            try:
                client.unassign(allocated_endpoint)
            except Exception as exc:
                print(f"[v3-remote] WARNING: unassign raised {type(exc).__name__}: {exc}", flush=True)
            try:
                colab_state.store.remove(session_name)
            except Exception:
                pass
        wall_min = round((time.monotonic() - t_vm_start) / 60.0, 3) if allocated_endpoint else 0.0
        try:
            cu_after_raw = _fetch_cu()
            cu_after = float(cu_after_raw["current_balance"])
        except Exception:
            cu_after = None
        try:
            active_after = len(client.list_assignments())
        except Exception:
            active_after = -1
        cu_consumed = round(cu_before - cu_after, 4) if cu_after is not None else None
        manifest["finished_at_utc"] = utc_now_iso()
        manifest["wall_minutes"] = wall_min
        manifest["cu_after"] = cu_after
        manifest["cu_consumed"] = cu_consumed
        manifest["active_runtimes_after"] = active_after
        write_execution_manifest(oracle_dir, manifest)
        if allocated_endpoint:
            _append_remote_accounting(
                oracle_dir,
                ResourceAccountingEntry(
                    job_id=job_label,
                    runtime_type=str((manifest.get("gpu_identity") or {}).get("gpu_name", hw_target_label)),
                    action="FAILED" if manifest.get("error") else "TERMINATED",
                    wall_minutes=wall_min,
                    cumulative_gpu_minutes=wall_min,
                    cu_balance_before=cu_before,
                    cu_balance_after=cu_after,
                    cu_consumed_observed=cu_consumed,
                    active_runtimes_after=max(0, active_after),
                    notes=manifest.get("error") or manifest.get("budget_stop_reason") or "Clean single teardown.",
                ),
            )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Unified V3 A100-80GB Runner (Blocks 1 -> 2 -> 3 in one runtime).")
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_OUT)
    p.add_argument("--drive-dir", type=Path, default=DEFAULT_DRIVE_DIR)
    p.add_argument("--venv-dir", type=Path, default=DEFAULT_VENV_DIR)
    p.add_argument("--hardware-target", default="A100-80GB")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--profile-backend", choices=["auto", "nsys", "torch_profiler", "both"], default="auto")
    p.add_argument("--min-reserve-cu", type=float, default=DEFAULT_MIN_RESERVE_CU)
    p.add_argument("--cu-status-file", type=Path, default=None)
    p.add_argument("--mount-drive", action="store_true")
    p.add_argument("--oracle-pull-mode", action="store_true")
    p.add_argument("--skip-bootstrap", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-requests-override", type=int, default=None)
    p.add_argument("--no-unassign", action="store_true")
    # Oracle remote controller mode flags
    p.add_argument("--remote-colab", action="store_true")
    p.add_argument("--remote-gpu", choices=["A100", "G4"], default="A100")
    p.add_argument("--oracle-output-dir", type=Path, default=Path("data/results_v3"))
    p.add_argument("--max-alloc-attempts", type=int, default=2)
    p.add_argument("--alloc-retry-delay-sec", type=float, default=45.0)
    p.add_argument("--auto-k5-if-affordable", action="store_true")
    p.add_argument("--skip-gdrive-mirror", action="store_true")
    p.add_argument("--authorize-stage2", action="store_true")
    args = p.parse_args(argv)

    if args.remote_colab:
        return run_remote_colab(args)
    return run_in_vm_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
