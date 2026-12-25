#!/usr/bin/env python3
"""100% Headless Autonomous 2-GPU Colab Hunter + Dual-Branch On-Catch Routing + Drive Uploader.

Cycles zero-hidden-retry CLI allocations (`COLAB_CLI_ASSIGN_RETRIES=0`, `COLAB_CLI_REQUEST_TIMEOUT=180`):
  - Try 1: `colab new -s hunt-g4-<ts> --gpu G4` (RTX PRO 6000 Blackwell, VRAM >= 90,000 MiB, SM == 12.0)
  - Try 2: `colab new -s hunt-a100-<ts> --gpu A100 --high-mem` (Ampere, VRAM >= 75,000 MiB, SM == 8.0)
  (H100 omitted: confirmed in `ineligibleGpus` on `subTier=1` via `/tun/m/ccu-info`.)

Dual-branch on-catch routing:
- G4_BLACKWELL -> Strict Stage 1 G4 Protocol ONLY (MAX_SESSION_CU=10.0, ABSOLUTE_FLOOR=135.00,
  HARD_STOP_BALANCE=max(135.00, B0-10.0), 9-point budget ledger, Level 1 probe + pinned vllm==0.35.0
  + VLLM_STRICT_QUANT_SCHEME=1 2-request W8A8 smoke + optional kv=fp8, verified SHA256SUMS,
  A-F report, Drive upload to `v3_g4_stage1_probe_<UTC_TS>/`, clean stop — NEVER launches Block 4).
- A100_80GB -> Full-balance Stage 2 A100-80GB pipeline (P0 -> P0.5 -> P1 -> P2 -> P3 -> P4) down to
  <= 2.0 CU drain buffer with continuous Drive upload after every completed unit.
- HARDWARE_MISMATCH (VRAM < 75,000 MiB or wrong SM/name) -> zero weight download, `colab stop -s <name>`,
  push mismatch log to Drive, enforce <= 2.0 CU mismatch fuse, sleep 600s, resume hunting.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.schemas import utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    G4_MIN_VRAM_MIB,
    G4_REQUIRED_COMPUTE_CAP,
    G4_TARGET_GPU_NAME,
)
from scripts.colab_v3_a100_stage2 import (  # noqa: E402
    A100_EXACT_COMPUTE_CAP,
    A100_MIN_VRAM_MIB,
    DEFAULT_REMOTE_OUT,
    DEFAULT_REMOTE_REPO,
    DEFAULT_REMOTE_VENV,
    DEFAULT_STAGE2_HF_HOME,
    DEFAULT_STAGE2_OUTPUT_DIR,
    _adopt_server_assignment_into_colab_cli,
    _build_repo_bundle,
    _extract_json_marker,
    _pull_remote_outputs,
    _remote_hw_probe_script,
    _run_colab,
    _write_sha256sums,
    build_g4_stage2_program,
    build_h100_stage2_program,
    build_remote_self_driving_supervisor_script,
    build_stage2_program,
    run_local_final_analysis,
    should_stop_runtime_on_exit,
)
from scripts.colab_v3_g4_probe import (  # noqa: E402
    parse_colab_sessions_output,
    parse_colab_usage_output,
)
from scripts.colab_v3_g4_stage1_on_catch import (  # noqa: E402
    STAGE1_G4_ABSOLUTE_FLOOR_CU,
    STAGE1_G4_MAX_SESSION_CU,
    run_g4_stage1_on_catch,
)
from scripts.drive_append_uploader import DriveAppendUploader  # noqa: E402

DEFAULT_G4_OUTPUT_DIR = Path("data/results_v3_g4_blackwell_20261225")
DEFAULT_H100_OUTPUT_DIR = Path("data/results_v3_h100_80g_20261225")
DEFAULT_HUNTER_STATE = Path("data/results_v3_a100_80g_20261225/hunter_state.json")
DEFAULT_HUNTER_LOG = Path(os.environ.get("BENCH_HUNTER_LOG", "data/hunter_logs/gpu-hunter.log"))

H100_MIN_VRAM_MIB = 75000.0
H100_EXACT_COMPUTE_CAP: tuple[int, int] = (9, 0)

BACKOFF_SCHEDULE_SEC: tuple[float, ...] = (300.0, 360.0, 420.0, 480.0, 540.0, 600.0)
MISMATCH_COOLDOWN_SEC = 600.0
MISMATCH_CU_FUSE_LIMIT = 2.0

GPU_ROUTES: dict[str, dict[str, str]] = {
    "G4_BLACKWELL": {
        "gpu_tag": "g4_blackwell",
        "drive_run_name": "v3_auto_g4_blackwell_20261225",
        "hw_label": "NVIDIA RTX PRO 6000 Blackwell (SM 12.0)",
        "hw_target": "G4-Blackwell-96GB",
        "probe_fname": "hardware_probe_g4.json",
        "hf_home": "/local-scratch/hf_cache_v3_g4_stage2",
    },
    "H100_HOPPER": {
        "gpu_tag": "h100_80g",
        "drive_run_name": "v3_auto_h100_80g_20261225",
        "hw_label": "NVIDIA H100 80GB Hopper (SM 9.0)",
        "hw_target": "H100-80GB",
        "probe_fname": "hardware_probe_h100.json",
        "hf_home": "/local-scratch/hf_cache_v3_h100_stage2",
    },
    "A100_80GB": {
        "gpu_tag": "a100_80g",
        "drive_run_name": "v3_auto_a100_80g_20261225",
        "hw_label": "NVIDIA A100-SXM4-80GB (SM 8.0)",
        "hw_target": "A100-80GB",
        "probe_fname": "hardware_probe_a100_80g.json",
        "hf_home": DEFAULT_STAGE2_HF_HOME,
    },
}


def select_hunter_target(
    cycle_idx: int,
    ts_tag: str,
    *,
    allow_g4: bool = True,
) -> tuple[str, str, list[str]]:
    """2-GPU eligible rotation: 0 -> G4 (when above 135 CU floor), 1 -> A100 --high-mem."""
    if not allow_g4:
        sid = f"hunt-a100-{ts_tag}"
        return "A100_HM", sid, ["new", "-s", sid, "--gpu", "A100", "--high-mem"]
    slot = cycle_idx % 2
    if slot == 0:
        sid = f"hunt-g4-{ts_tag}"
        return "G4", sid, ["new", "-s", sid, "--gpu", "G4"]
    sid = f"hunt-a100-{ts_tag}"
    return "A100_HM", sid, ["new", "-s", sid, "--gpu", "A100", "--high-mem"]


def classify_hunted_gpu(hw_info: dict[str, Any]) -> tuple[str, str]:
    """Classify allocated GPU into G4_BLACKWELL, H100_HOPPER, A100_80GB, or HARDWARE_MISMATCH."""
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

    if (
        G4_TARGET_GPU_NAME.upper() in gpu_name.upper()
        and vram_mib >= G4_MIN_VRAM_MIB
        and cc_tuple == G4_REQUIRED_COMPUTE_CAP
    ):
        return "G4_BLACKWELL", f"Verified G4 Blackwell: {gpu_name} ({vram_mib:.0f} MiB, SM {cc_str})"
    if vram_mib >= H100_MIN_VRAM_MIB and cc_tuple == H100_EXACT_COMPUTE_CAP:
        return "H100_HOPPER", f"Verified H100 Hopper: {gpu_name} ({vram_mib:.0f} MiB, SM {cc_str})"
    if "A100" in gpu_name.upper() and vram_mib >= A100_MIN_VRAM_MIB and cc_tuple == A100_EXACT_COMPUTE_CAP:
        return "A100_80GB", f"Verified A100-80GB: {gpu_name} ({vram_mib:.0f} MiB, SM {cc_str})"
    return (
        "HARDWARE_MISMATCH",
        f"Rejected GPU: {gpu_name!r} ({vram_mib:.0f} MiB, SM {cc_str}); requires {G4_TARGET_GPU_NAME} (>=90GiB SM12.0), H100 (>=75GiB SM9.0), or A100-80GB (>=75GiB SM8.0).",
    )


def next_backoff_seconds(
    consecutive_failures: int,
    *,
    jitter_min: float = 10.0,
    jitter_max: float = 30.0,
    rng: random.Random | None = None,
) -> float:
    """Compute conservative anti-denylist backoff escalating from 300s to 600s + 10-30s jitter."""
    idx = max(0, min(consecutive_failures - 1, len(BACKOFF_SCHEDULE_SEC) - 1))
    base = BACKOFF_SCHEDULE_SEC[idx]
    r = rng or random
    jitter = r.uniform(jitter_min, jitter_max) if jitter_max > jitter_min else jitter_min
    return round(base + jitter, 2)


def check_mismatch_fuse(mismatch_cu_burned: float, *, limit_cu: float = MISMATCH_CU_FUSE_LIMIT) -> bool:
    """Return True if cumulative CU burned on mismatched allocations exceeds safety fuse."""
    return mismatch_cu_burned > limit_cu


def _query_usage_fail_closed(colab_bin: str) -> tuple[bool, dict[str, Any]]:
    u = _run_colab(["usage"], colab_bin=colab_bin, timeout_sec=60.0)
    parsed = parse_colab_usage_output(u["stdout"] + "\n" + u["stderr"])
    ok = u["returncode"] == 0 and parsed.get("balance_cu") is not None
    parsed["returncode"] = u["returncode"]
    parsed["timestamp_utc"] = u["finished_at_utc"]
    return ok, parsed


def _run_self_driving_session(
    *,
    session_id: str,
    gpu_class: str,
    hw_info: dict[str, Any],
    repo_dir: Path,
    out_dir: Path,
    hunter_state_path: Path,
    hunter_log_path: Path,
    colab_bin: str,
    drain_buffer_cu: float,
    push_drive_incremental: bool,
) -> tuple[str, float | None]:
    """Launch ONE detached remote VM supervisor and monitor/sync/Drive-upload until terminal or preempted."""
    route = GPU_ROUTES[gpu_class]
    gpu_tag = route["gpu_tag"]
    hw_label = route["hw_label"]
    hw_target = route["hw_target"]
    hf_home = route["hf_home"]
    uploader = DriveAppendUploader(route["drive_run_name"])

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint_state.json"
    budget_path = out_dir / "budget_ledger_stage2.json"
    ckpt: dict[str, Any] = {
        "started_at_utc": utc_now_iso(),
        "gpu_class": gpu_class,
        "gpu_tag": gpu_tag,
        "drive_run_name": route["drive_run_name"],
        "completed_units": [],
        "failed_units": [],
        "status": "RUNNING",
    }
    if ckpt_path.is_file():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    atomic_write_json(out_dir / route["probe_fname"], hw_info)
    atomic_write_json(ckpt_path, ckpt)

    # Immediately push step_00 hardware probe snapshot to Google Drive
    step_idx = 0
    if push_drive_incremental:
        res0 = uploader.upload_step_snapshot(
            step_index=step_idx,
            step_tag="hw_probe",
            local_results_dir=out_dir,
            checkpoint_path=ckpt_path,
            hunter_state_path=hunter_state_path,
            log_path=hunter_log_path,
            push=True,
            async_push=True,
        )
        print(f"[hunter] Queued Drive snapshot {res0['step_prefix']} -> {res0['drive_prefix']}", flush=True)
    step_idx += 1

    reg = json.loads((repo_dir / "reports" / "model_registry.json").read_text(encoding="utf-8"))
    shas = {m["repo_id"]: m.get("sha") for m in reg.get("models", [])}
    if gpu_class == "G4_BLACKWELL":
        units = build_g4_stage2_program(shas)
    elif gpu_class == "H100_HOPPER":
        units = build_h100_stage2_program(shas)
    else:
        units = build_stage2_program(shas)

    with tempfile.TemporaryDirectory(prefix="hunter-up-") as td:
        bundle = Path(td) / "repo_stage2_bundle.tar.gz"
        _build_repo_bundle(repo_dir, bundle)
        up = _run_colab(["upload", "-s", session_id, str(bundle), "/content/repo_stage2_bundle.tar.gz"], colab_bin=colab_bin, timeout_sec=120.0)
        if up["returncode"] != 0:
            _adopt_server_assignment_into_colab_cli(session_id)
            up = _run_colab(["upload", "-s", session_id, str(bundle), "/content/repo_stage2_bundle.tar.gz"], colab_bin=colab_bin, timeout_sec=120.0)
            if up["returncode"] != 0:
                return "TRANSIENT_UPLOAD_ERROR", None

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
                for u in units
            ],
            completed_units=list(ckpt.get("completed_units") or []),
            remote_repo=DEFAULT_REMOTE_REPO,
            remote_out=DEFAULT_REMOTE_OUT,
            remote_venv=DEFAULT_REMOTE_VENV,
            hf_home=hf_home,
            hardware_target=hw_target,
        )
        sup_local = Path(td) / "stage2_vm_supervisor.py"
        sup_local.write_text(sup_code, encoding="utf-8")
        up_sup = _run_colab(["upload", "-s", session_id, str(sup_local), "/content/stage2_vm_supervisor.py"], colab_bin=colab_bin, timeout_sec=60.0)
        if up_sup["returncode"] != 0:
            return "TRANSIENT_UPLOAD_ERROR", None

    launch_py = (
        "import os, subprocess\n"
        "try: os.remove('/content/stage2_stop_signal')\n"
        "except FileNotFoundError: pass\n"
        "subprocess.Popen(['bash', '-c', 'nohup python3 -u /content/stage2_vm_supervisor.py > /content/stage2_vm_supervisor.log 2>&1 & echo $! > /content/stage2_vm_supervisor.pid'], "
        "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "print('LAUNCHED', flush=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(launch_py)
        lp = Path(tf.name)
    try:
        lr = _run_colab(["exec", "-s", session_id, "--timeout", "60", "-f", str(lp)], colab_bin=colab_bin, timeout_sec=90.0)
        if lr["returncode"] != 0:
            return "TRANSIENT_LAUNCH_ERROR", None
    finally:
        lp.unlink(missing_ok=True)
    print(f"[hunter] Self-driving VM supervisor launched for {gpu_class} on session {session_id}.", flush=True)

    t_session_start = time.monotonic()
    b0_session: float | None = None
    last_done = set(ckpt.get("completed_units") or [])
    consecutive_errs = 0
    stop_reason: str | None = None
    last_bal: float | None = None
    ledger_entries: list[dict[str, Any]] = []

    def _flush_budget_ledger(bal_now: float | None, label: str) -> None:
        nonlocal b0_session
        if b0_session is None and bal_now is not None:
            b0_session = bal_now
        delta = round(b0_session - bal_now, 4) if (b0_session is not None and bal_now is not None) else None
        wall_s = round(time.monotonic() - t_session_start, 2)
        emp_hr = round(delta / (wall_s / 3600.0), 3) if (wall_s >= 60.0 and delta is not None and delta >= 0.0) else None
        ledger_entries.append({
            "label": label,
            "timestamp_utc": utc_now_iso(),
            "balance_cu": bal_now,
            "delta_from_b0_cu": delta,
        })
        atomic_write_json(budget_path, {
            "session_id": session_id,
            "hardware_label": hw_label,
            "b0_cu": b0_session,
            "b_end_cu": bal_now,
            "cu_delta_total": delta,
            "wall_time_sec": wall_s,
            "empirical_a100_80g_cu_per_hr": emp_hr,
            "empirical_cu_per_hr": emp_hr,
            "entries": ledger_entries[-100:],
        })

    while True:
        u_ok, u_data = _query_usage_fail_closed(colab_bin)
        if not u_ok:
            consecutive_errs += 1
            print(f"[hunter] WARNING: colab usage unreadable (#{consecutive_errs}); retrying without stopping live VM...", flush=True)
            time.sleep(min(60.0, 10.0 * consecutive_errs))
            continue
        last_bal = float(u_data["balance_cu"])
        _flush_budget_ledger(last_bal, "poll")
        if last_bal <= drain_buffer_cu:
            stop_reason = "BUDGET_DRAIN"
            print(f"[hunter] BUDGET_DRAIN: balance {last_bal:.2f} CU <= {drain_buffer_cu:.2f} CU; signaling VM drain...", flush=True)
            with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as tf:
                tf.write("drain\n")
                sp = Path(tf.name)
            try:
                _run_colab(["upload", "-s", session_id, str(sp), "/content/stage2_stop_signal"], colab_bin=colab_bin, timeout_sec=30.0)
            finally:
                sp.unlink(missing_ok=True)
            _pull_remote_outputs(colab_bin, session_id, DEFAULT_REMOTE_OUT, out_dir)
            _write_sha256sums(out_dir)
            ckpt["status"] = "BUDGET_DRAIN"
            atomic_write_json(ckpt_path, ckpt)
            break

        poll_py = (
            "import json, pathlib\n"
            f"sp = pathlib.Path({DEFAULT_REMOTE_OUT!r}) / 'vm_supervisor_state.json'\n"
            "st = json.loads(sp.read_text()) if sp.is_file() else {'status': 'STARTING'}\n"
            "print('__STAGE2_JSON__:' + json.dumps(st), flush=True)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(poll_py)
            pp = Path(tf.name)
        try:
            pr = _run_colab(["exec", "-s", session_id, "--timeout", "45", "-f", str(pp)], colab_bin=colab_bin, timeout_sec=60.0)
        finally:
            pp.unlink(missing_ok=True)

        vm_state = _extract_json_marker(pr["stdout"])
        if vm_state is None:
            consecutive_errs += 1
            print(f"[hunter] Transient poll hiccup #{consecutive_errs}; refreshing proxy token (NEVER stopping VM)...", flush=True)
            ref = _adopt_server_assignment_into_colab_cli(session_id)
            if not ref.get("ok"):
                s_chk = _run_colab(["sessions"], colab_bin=colab_bin, timeout_sec=60.0)
                s_parsed = parse_colab_sessions_output(s_chk["stdout"] + "\n" + s_chk["stderr"])
                if s_parsed["active_count"] == 0:
                    print("[hunter] Server confirms VM vanished (PREEMPTED). Pushing checkpoint snapshot to Drive & re-entering hunt.", flush=True)
                    ckpt["status"] = "PREEMPTED"
                    atomic_write_json(ckpt_path, ckpt)
                    _flush_budget_ledger(last_bal, "preempted")
                    if push_drive_incremental:
                        uploader.upload_step_snapshot(
                            step_index=step_idx,
                            step_tag="preempted",
                            local_results_dir=out_dir,
                            checkpoint_path=ckpt_path,
                            budget_path=budget_path,
                            hunter_state_path=hunter_state_path,
                            log_path=hunter_log_path,
                            push=True,
                            async_push=False,
                        )
                    return "PREEMPTED", last_bal
            time.sleep(min(60.0, 5.0 * consecutive_errs))
            continue

        consecutive_errs = 0
        vm_done = set(vm_state.get("completed_units") or [])
        newly_done = sorted(vm_done - last_done)
        if newly_done:
            pulled = _pull_remote_outputs(colab_bin, session_id, DEFAULT_REMOTE_OUT, out_dir)
            _write_sha256sums(out_dir)
            last_done |= vm_done
            ckpt["completed_units"] = sorted(last_done)
            ckpt["failed_units"] = vm_state.get("failed_units") or []
            ckpt["current_unit"] = vm_state.get("current_unit")
            atomic_write_json(ckpt_path, ckpt)
            _flush_budget_ledger(last_bal, f"done:{newly_done[-1]}")
            if push_drive_incremental:
                uploader.upload_step_snapshot(
                    step_index=step_idx,
                    step_tag=newly_done[-1],
                    local_results_dir=out_dir,
                    checkpoint_path=ckpt_path,
                    budget_path=budget_path,
                    hunter_state_path=hunter_state_path,
                    log_path=hunter_log_path,
                    push=True,
                    async_push=True,
                )
            step_idx += 1
            print(f"[hunter] Synced {newly_done} (pulled={len(pulled)}, balance={last_bal:.2f} CU)", flush=True)

        if vm_state.get("status") == "ALL_DONE":
            stop_reason = "ALL_DONE"
            _pull_remote_outputs(colab_bin, session_id, DEFAULT_REMOTE_OUT, out_dir)
            _write_sha256sums(out_dir)
            ckpt["status"] = "ALL_DONE"
            atomic_write_json(ckpt_path, ckpt)
            _flush_budget_ledger(last_bal, "all_done")
            break

        time.sleep(25.0)

    if should_stop_runtime_on_exit(stop_reason):
        print(f"[hunter] Terminal stop ({stop_reason}): stopping ONLY session {session_id}...", flush=True)
        _run_colab(["stop", "-s", session_id], colab_bin=colab_bin, timeout_sec=90.0)
        s_end = _run_colab(["sessions"], colab_bin=colab_bin, timeout_sec=60.0)
        s_end_p = parse_colab_sessions_output(s_end["stdout"] + "\n" + s_end["stderr"])
        print(f"[hunter] Post-stop verification: active_sessions={s_end_p['active_count']}", flush=True)

        ana = run_local_final_analysis(out_dir, repo_dir, hardware_label=hw_label, gpu_tag=gpu_tag)
        atomic_write_json(out_dir / "local_final_analysis_status.json", ana)

        extra_files: dict[str, Path] = {
            "checkpoint_state.json": ckpt_path,
            "budget_ledger_stage2.json": budget_path,
            "hunter_state.json": hunter_state_path,
            "local_final_analysis_status.json": out_dir / "local_final_analysis_status.json",
        }
        for k in ("summary_path", "cost_json_path", "cost_md_path", "claim_register_path", "issue_draft_path"):
            val = ana.get(k)
            if val and Path(val).is_file():
                extra_files[Path(val).name] = Path(val)
        extra_dirs: dict[str, Path] = {}
        fig_dir = ana.get("figures_dir")
        if fig_dir and Path(fig_dir).is_dir():
            extra_dirs["figures"] = Path(fig_dir)

        if push_drive_incremental:
            pkg_res = uploader.upload_final_package(
                local_results_dir=out_dir,
                extra_files=extra_files,
                extra_dirs=extra_dirs,
                verify_ls=True,
            )
            atomic_write_json(out_dir / "final_drive_upload_verification.json", pkg_res)
            print(f"[hunter] Final Drive package uploaded: {pkg_res['drive_prefix']} (found_runs_dir={pkg_res['ls_verification'].get('found_runs_dir')})", flush=True)

    return stop_reason or "UNKNOWN", last_bal


def run_hunter_daemon(args: argparse.Namespace) -> int:
    state_path: Path = args.hunter_state
    state_path.parent.mkdir(parents=True, exist_ok=True)
    mismatch_uploader = DriveAppendUploader("v3_auto_mismatches_20261225")
    hstate: dict[str, Any] = {
        "started_at_utc": utc_now_iso(),
        "status": "HUNTING",
        "rotation": ["G4", "A100_HM"],
        "attempts": 0,
        "consecutive_failures": 0,
        "mismatch_cu_burned": 0.0,
        "mismatch_events": [],
        "last_attempt": None,
        "sessions_completed": [],
    }
    if state_path.is_file():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            hstate["mismatch_cu_burned"] = float(prev.get("mismatch_cu_burned", 0.0))
            hstate["mismatch_events"] = list(prev.get("mismatch_events") or [])
            hstate["sessions_completed"] = list(prev.get("sessions_completed") or [])
        except Exception:
            pass

    stop_requested = False

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"[hunter] Received signal {signum}; exiting cleanly.", flush=True)
        raise SystemExit(130)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    cycle_idx = 0
    while not stop_requested:
        # 1. Fail-closed live CU check before every attempt
        u_ok, u_data = _query_usage_fail_closed(args.colab_bin)
        if not u_ok:
            print("[hunter] FAIL-CLOSED: colab usage unreadable; sleeping 60s before re-check...", flush=True)
            hstate["status"] = "PAUSED_UNREADABLE_USAGE"
            atomic_write_json(state_path, hstate)
            time.sleep(60.0)
            continue
        bal = float(u_data["balance_cu"])
        if bal <= args.drain_buffer_cu:
            print(f"[hunter] STOP: live balance {bal:.2f} CU <= drain buffer {args.drain_buffer_cu:.2f} CU.", flush=True)
            hstate["status"] = "STOPPED_BUDGET_DRAIN"
            hstate["final_balance_cu"] = bal
            atomic_write_json(state_path, hstate)
            return 0
        if check_mismatch_fuse(hstate["mismatch_cu_burned"], limit_cu=args.mismatch_cu_fuse):
            print(f"[hunter] PAUSED: mismatch CU fuse tripped ({hstate['mismatch_cu_burned']:.3f} > {args.mismatch_cu_fuse:.2f} CU).", flush=True)
            hstate["status"] = "PAUSED_MISMATCH_CU_FUSE"
            atomic_write_json(state_path, hstate)
            return 4

        # 2. Check existing active sessions first (adopt if present; never leave orphans)
        sess_r = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
        sess_p = parse_colab_sessions_output(sess_r["stdout"] + "\n" + sess_r["stderr"])
        active_sid: str | None = None
        bal_before_alloc = bal
        b0_ts_utc = str(u_data.get("timestamp_utc") or utc_now_iso())
        t_alloc_start = time.monotonic()
        last_alloc_rec: dict[str, Any] | None = None

        if sess_p["active_count"] > 0:
            active_sid = f"hunt-adopted-{int(time.time())}"
            ad = _adopt_server_assignment_into_colab_cli(active_sid)
            print(f"[hunter] Adopted existing active session: {ad}", flush=True)
            if not ad.get("ok"):
                active_sid = None
        else:
            ts_tag = time.strftime("%H%M%S", time.gmtime())
            allow_g4 = bal > (STAGE1_G4_ABSOLUTE_FLOOR_CU + 1.0)
            target_kind, cand_sid, cmd = select_hunter_target(cycle_idx, ts_tag, allow_g4=allow_g4)
            cycle_idx += 1
            hstate["attempts"] += 1
            print(f"[hunter] Attempt #{hstate['attempts']} ({target_kind}, CU={bal:.2f}): colab {' '.join(cmd)}", flush=True)

            t_alloc_start = time.monotonic()
            al = _run_colab(cmd, colab_bin=args.colab_bin, timeout_sec=180.0)
            s_after = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
            s_after_p = parse_colab_sessions_output(s_after["stdout"] + "\n" + s_after["stderr"])
            _, u_after = _query_usage_fail_closed(args.colab_bin)
            cu_delta = round(bal_before_alloc - float(u_after["balance_cu"]), 4) if u_after.get("balance_cu") is not None else None

            last_alloc_rec = {
                "attempt": hstate["attempts"],
                "target": target_kind,
                "session_id": cand_sid,
                "timestamp_utc": al["finished_at_utc"],
                "elapsed_sec": al["elapsed_sec"],
                "rc": al["returncode"],
                "timed_out": al["timed_out"],
                "stderr_tail": al["stderr"][-400:],
                "reconciled_active_sessions": s_after_p["active_count"],
                "reconciled_balance_cu": u_after.get("balance_cu"),
                "reconciled_cu_delta": cu_delta,
            }
            hstate["last_attempt"] = last_alloc_rec

            if al["returncode"] == 0 or s_after_p["active_count"] > 0:
                active_sid = cand_sid
                if al["returncode"] != 0:
                    _adopt_server_assignment_into_colab_cli(active_sid)
                hstate["consecutive_failures"] = 0
                atomic_write_json(state_path, hstate)
            else:
                hstate["consecutive_failures"] += 1
                wait_s = next_backoff_seconds(hstate["consecutive_failures"])
                hstate["next_retry_sleep_sec"] = wait_s
                atomic_write_json(state_path, hstate)
                print(
                    f"[hunter] Attempt #{hstate['attempts']} ({target_kind}) failed rc={al['returncode']} in {al['elapsed_sec']}s "
                    f"(reconciled sessions={s_after_p['active_count']}, CU_delta={cu_delta}); sleeping {wait_s:.1f}s...",
                    flush=True,
                )
                if args.max_attempts and hstate["attempts"] >= args.max_attempts:
                    return 0
                time.sleep(wait_s)
                continue

        if active_sid is None:
            time.sleep(30.0)
            continue

        # 3. Strict Hardware Gate immediately after allocation
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(_remote_hw_probe_script())
            hp = Path(tf.name)
        try:
            hp_r = _run_colab(["exec", "-s", active_sid, "--timeout", "180", "-f", str(hp)], colab_bin=args.colab_bin, timeout_sec=240.0)
        finally:
            hp.unlink(missing_ok=True)
        hw_info = _extract_json_marker(hp_r["stdout"]) or {}
        gpu_cls, gpu_msg = classify_hunted_gpu(hw_info)
        print(f"[hunter] Hardware Gate -> {gpu_cls}: {gpu_msg}", flush=True)

        if gpu_cls == "HARDWARE_MISMATCH":
            print(f"[hunter] HARDWARE_MISMATCH: downloading ZERO weights, stopping ONLY {active_sid}...", flush=True)
            _run_colab(["stop", "-s", active_sid], colab_bin=args.colab_bin, timeout_sec=90.0)
            s_chk = _run_colab(["sessions"], colab_bin=args.colab_bin, timeout_sec=60.0)
            s_chk_p = parse_colab_sessions_output(s_chk["stdout"] + "\n" + s_chk["stderr"])
            _, u_mm = _query_usage_fail_closed(args.colab_bin)
            mm_delta = max(0.0, round(bal_before_alloc - float(u_mm["balance_cu"]), 4)) if u_mm.get("balance_cu") is not None else 0.0
            hstate["mismatch_cu_burned"] = round(hstate["mismatch_cu_burned"] + mm_delta, 4)
            hstate["mismatch_events"].append({
                "timestamp_utc": utc_now_iso(),
                "session_id": active_sid,
                "gpu_name": hw_info.get("gpu_name"),
                "vram_mib": hw_info.get("vram_total_mib"),
                "cc": hw_info.get("compute_cap_smi"),
                "cu_delta": mm_delta,
                "active_after_stop": s_chk_p["active_count"],
            })
            atomic_write_json(state_path, hstate)
            if args.push_drive_incremental:
                mismatch_uploader.upload_step_snapshot(
                    step_index=len(hstate["mismatch_events"]),
                    step_tag=f"mismatch_{active_sid}",
                    hunter_state_path=state_path,
                    log_path=args.hunter_log,
                    push=True,
                    async_push=True,
                )
            if check_mismatch_fuse(hstate["mismatch_cu_burned"], limit_cu=args.mismatch_cu_fuse):
                print(f"[hunter] PAUSED: mismatch CU fuse tripped ({hstate['mismatch_cu_burned']:.3f} > {args.mismatch_cu_fuse:.2f} CU).", flush=True)
                hstate["status"] = "PAUSED_MISMATCH_CU_FUSE"
                atomic_write_json(state_path, hstate)
                return 4
            print(f"[hunter] Sleeping {MISMATCH_COOLDOWN_SEC:.0f}s to avoid grabbing same mismatched pool...", flush=True)
            time.sleep(MISMATCH_COOLDOWN_SEC)
            continue

        # 4. Dual-branch routing:
        #    - G4_BLACKWELL -> Strict Stage 1 G4 Protocol ONLY (<= 10.0 CU, floor 135.00 CU, A-F report, Drive upload, clean exit).
        #    - A100_80GB / H100_HOPPER -> Full-balance Stage 2 pipeline down to <= 2.0 CU drain buffer.
        if gpu_cls == "G4_BLACKWELL":
            hstate["status"] = "RUNNING_STAGE1_G4_STRICT"
            hstate["active_session_id"] = active_sid
            atomic_write_json(state_path, hstate)
            print(
                f"[hunter] Routing G4 catch {active_sid} -> STRICT STAGE 1 G4 PROTOCOL "
                f"(MAX_SESSION_CU={STAGE1_G4_MAX_SESSION_CU}, ABSOLUTE_FLOOR={STAGE1_G4_ABSOLUTE_FLOOR_CU}; Block 4 disabled).",
                flush=True,
            )
            outcome, g4_summary = run_g4_stage1_on_catch(
                session_id=active_sid,
                b0_cu=bal_before_alloc,
                b0_timestamp_utc=b0_ts_utc,
                t_alloc_start=t_alloc_start,
                alloc_attempt_record=last_alloc_rec,
                repo_dir=args.repo_dir,
                hunter_state_path=state_path,
                hunter_log_path=args.hunter_log,
                colab_bin=args.colab_bin,
                push_drive_incremental=args.push_drive_incremental,
                max_session_cu=STAGE1_G4_MAX_SESSION_CU,
                min_reserve_cu=STAGE1_G4_ABSOLUTE_FLOOR_CU,
            )
            hstate["sessions_completed"].append({
                "session_id": active_sid,
                "gpu_class": gpu_cls,
                "outcome": outcome,
                "stage1_final_status": g4_summary.get("final_status"),
                "output_dir": g4_summary.get("output_dir"),
                "drive_run_name": g4_summary.get("drive_run_name"),
                "reports": g4_summary.get("reports"),
                "finished_at_utc": utc_now_iso(),
            })
            hstate["active_session_id"] = None
            hstate["status"] = outcome
            atomic_write_json(state_path, hstate)
            return 0

        hstate["status"] = f"RUNNING_{gpu_cls}"
        hstate["active_session_id"] = active_sid
        atomic_write_json(state_path, hstate)
        if gpu_cls == "H100_HOPPER":
            out_dir = args.h100_output_dir
        else:
            out_dir = args.a100_output_dir

        outcome, end_bal = _run_self_driving_session(
            session_id=active_sid,
            gpu_class=gpu_cls,
            hw_info=hw_info,
            repo_dir=args.repo_dir,
            out_dir=out_dir,
            hunter_state_path=state_path,
            hunter_log_path=args.hunter_log,
            colab_bin=args.colab_bin,
            drain_buffer_cu=args.drain_buffer_cu,
            push_drive_incremental=args.push_drive_incremental,
        )
        hstate["sessions_completed"].append({
            "session_id": active_sid,
            "gpu_class": gpu_cls,
            "outcome": outcome,
            "end_balance_cu": end_bal,
            "finished_at_utc": utc_now_iso(),
        })
        hstate["active_session_id"] = None
        atomic_write_json(state_path, hstate)

        if outcome in ("ALL_DONE", "BUDGET_DRAIN"):
            hstate["status"] = outcome
            atomic_write_json(state_path, hstate)
            return 0
        print(f"[hunter] Session ended with {outcome}; re-entering hunt loop to resume remaining units...", flush=True)
        time.sleep(30.0)

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="100% Headless Autonomous 3-GPU Colab Hunter (G4 Blackwell / H100 Hopper / A100-80GB).")
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--a100-output-dir", type=Path, default=DEFAULT_STAGE2_OUTPUT_DIR)
    p.add_argument("--h100-output-dir", type=Path, default=DEFAULT_H100_OUTPUT_DIR)
    p.add_argument("--g4-output-dir", type=Path, default=DEFAULT_G4_OUTPUT_DIR)
    p.add_argument("--hunter-state", type=Path, default=DEFAULT_HUNTER_STATE)
    p.add_argument("--hunter-log", type=Path, default=DEFAULT_HUNTER_LOG)
    p.add_argument("--drain-buffer-cu", type=float, default=2.0)
    p.add_argument("--mismatch-cu-fuse", type=float, default=MISMATCH_CU_FUSE_LIMIT)
    p.add_argument("--max-attempts", type=int, default=0, help="0 = hunt indefinitely until target GPU or drain/fuse.")
    p.add_argument("--colab-bin", default=os.environ.get("COLAB_BIN", "colab"))
    p.add_argument("--push-drive-incremental", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    return run_hunter_daemon(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
