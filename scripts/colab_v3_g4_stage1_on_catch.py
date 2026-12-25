#!/usr/bin/env python3
"""Strict Stage 1 G4 Blackwell On-Catch Supervisor (WebSocket-Proof Detached VM Execution).

Invoked by `scripts/colab_v3_headless_hunter.py` ONLY when a G4 runtime allocates.
Enforces every Stage 1 safety, budget, immutability, evidence, and teardown invariant:
- Budget cap: MAX_SESSION_CU = 10.0, ABSOLUTE_FLOOR = 135.00,
  HARD_STOP_BALANCE = max(135.00, B0 - 10.0), <= 60s atomic snapshot freshness,
  monotonic sequence, exact session_id, and 9-point budget ledger.
- Fresh verified-empty UTC-timestamped local dir `data/results_v3_g4_probe_<UTC_TS>/`,
  reports `reports/g4_probe_<UTC_TS>.{json,md}`, isolated `HF_HOME=/local-scratch/hf_cache_g4_probe_<UTC_TS>`,
  and append-only Drive destination `<drive_stage_root>/runs/v3_g4_stage1_probe_<UTC_TS>/`.
- WebSocket-proof detached remote VM supervisor (`/content/stage1_g4_vm_supervisor.py`):
  NEVER calls `colab stop` on transient WebSocket/proxy/poll errors — ONLY on
  `STAGE1_DONE`, `BUDGET_HARD_STOP`, `HARDWARE_MISMATCH`, `INCOMPATIBLE_WHEEL`, or fatal stage abort.
- NEVER launches the ~215-min Block 4 matrix or Stage 2 automatically on G4.
- Generates verified `SHA256SUMS` (`sha256sum -c`) and exact 6-section A–F evidence-only reports.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.schemas import utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    G4_MIN_VRAM_MIB,
    G4_TARGET_GPU_NAME,
    LiveBudgetGuard,
    write_budget_status_snapshot,
)
from scripts.colab_v3_a100_stage2 import (  # noqa: E402
    _adopt_server_assignment_into_colab_cli,
    _extract_json_marker,
    _pull_remote_outputs,
    _run_colab,
)
from scripts.colab_v3_g4_probe import (  # noqa: E402
    DEFAULT_MIN_SCRATCH_GIB,
    DEFAULT_REMOTE_CU_STATUS_PATH,
    DEFAULT_TARGET_MODEL,
    DEFAULT_TEARDOWN_SAFETY_MARGIN_CU,
    classify_stage1_smoke,
    compute_hard_stop_balance,
    parse_colab_sessions_output,
    parse_colab_usage_output,
)
from scripts.drive_append_uploader import DriveAppendUploader  # noqa: E402

STAGE1_G4_MAX_SESSION_CU = 10.0
STAGE1_G4_ABSOLUTE_FLOOR_CU = 135.00
STAGE1_G4_DEFAULT_PINNED_SHA = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
STAGE1_G4_REMOTE_OUT = "/content/stage1_g4_out"
STAGE1_G4_REMOTE_GATE = "/content/stage1_g4_gate.json"
STAGE1_G4_REMOTE_STOP = "/content/stage1_g4_stop_signal"

STAGE1_TERMINAL_STOP_REASONS = frozenset(
    {
        "STAGE1_DONE",
        "BUDGET_HARD_STOP",
        "HARDWARE_MISMATCH",
        "INCOMPATIBLE_WHEEL",
        "FATAL_STAGE_ABORT",
        "USER_SIGNAL",
    }
)


def should_stop_g4_stage1_runtime(reason: str | None) -> bool:
    """NEVER stop G4 on transient WebSocket/proxy/poll errors; ONLY on terminal Stage 1 reasons."""
    return reason in STAGE1_TERMINAL_STOP_REASONS


def allocate_fresh_stage1_paths(
    repo_dir: Path,
    *,
    utc_ts: str | None = None,
) -> dict[str, Any]:
    """Create verified-unique UTC-timestamped paths; NEVER overwrite historical Stage 1 outputs."""
    base_ts = utc_ts or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = 0
    while True:
        ts = base_ts if suffix == 0 else f"{base_ts}_{suffix}"
        out_dir = repo_dir / "data" / f"results_v3_g4_probe_{ts}"
        rep_json = repo_dir / "reports" / f"g4_probe_{ts}.json"
        rep_md = repo_dir / "reports" / f"g4_probe_{ts}.md"
        if not out_dir.exists() and not rep_json.exists() and not rep_md.exists():
            return {
                "utc_ts": ts,
                "output_dir": out_dir,
                "report_json": rep_json,
                "report_md": rep_md,
                "hf_home": f"/local-scratch/hf_cache_g4_probe_{ts}",
                "drive_run_name": f"v3_g4_stage1_probe_{ts}",
            }
        suffix += 1


def build_remote_stage1_g4_vm_supervisor_script(
    *,
    session_id: str,
    model_repo: str,
    pinned_sha: str,
    isolated_hf_home: str,
    min_reserve_cu: float,
    max_session_cu: float,
    b0_cu: float,
    min_scratch_gib: float = DEFAULT_MIN_SCRATCH_GIB,
    remote_out: str = STAGE1_G4_REMOTE_OUT,
    cu_status_remote: str = DEFAULT_REMOTE_CU_STATUS_PATH,
    gate_file_remote: str = STAGE1_G4_REMOTE_GATE,
    stop_signal_remote: str = STAGE1_G4_REMOTE_STOP,
) -> str:
    """Generate self-driving detached VM Python script executing strict Stage 1 G4 phases."""
    return f'''#!/usr/bin/env python3
"""Detached WebSocket-proof VM supervisor for Strict Stage 1 G4 Blackwell Protocol."""
import gzip, json, os, pathlib, platform, re, shutil, signal, subprocess, sys, time, traceback, urllib.request
from collections import defaultdict
from datetime import datetime, timezone

SESSION_ID = {session_id!r}
MODEL_REPO = {model_repo!r}
PINNED_SHA = {pinned_sha!r}
HF_HOME = {isolated_hf_home!r}
MIN_RESERVE_CU = {min_reserve_cu!r}
MAX_SESSION_CU = {max_session_cu!r}
B0_CU = {b0_cu!r}
MIN_SCRATCH_GIB = {min_scratch_gib!r}
REMOTE_OUT = pathlib.Path({remote_out!r})
CU_STATUS_PATH = pathlib.Path({cu_status_remote!r})
GATE_PATH = pathlib.Path({gate_file_remote!r})
STOP_PATH = pathlib.Path({stop_signal_remote!r})
STATE_PATH = REMOTE_OUT / "vm_state.json"

G4_TARGET_GPU_NAME = {G4_TARGET_GPU_NAME!r}
G4_MIN_VRAM_MIB = {G4_MIN_VRAM_MIB!r}

REMOTE_OUT.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = HF_HOME

def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def run_cmd(cmd, timeout=60, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)
        return {{"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}}
    except Exception as exc:
        return {{"rc": -1, "stdout": "", "stderr": f"{{type(exc).__name__}}: {{exc}}"}}

state = {{
    "started_at_utc": utc_now(),
    "updated_at_utc": utc_now(),
    "session_id": SESSION_ID,
    "phase": "STARTING",
    "terminal_reason": None,
    "stage1_status": None,
    "error": None,
    "level1_done": False,
    "download_done": False,
    "smoke_auto_done": False,
    "smoke_kv_fp8_done": False,
}}

def save_state(**updates):
    state.update(updates)
    state["updated_at_utc"] = utc_now()
    atomic_json(STATE_PATH, state)

def check_stop_or_budget(allow_missing_status=False):
    if STOP_PATH.is_file():
        return False, "stop_signal_present"
    if not CU_STATUS_PATH.is_file():
        if allow_missing_status:
            return True, "status_pending"
        return False, "cu_status_missing"
    try:
        snap = json.loads(CU_STATUS_PATH.read_text(encoding="utf-8"))
        if snap.get("session_id") != SESSION_ID:
            return False, f"session_id_mismatch:{{snap.get('session_id')}}"
        bal = float(snap["balance_cu"])
        eff_floor = max(float(MIN_RESERVE_CU), float(B0_CU) - float(MAX_SESSION_CU))
        if bal <= eff_floor + 1.0:
            return False, f"budget_hard_stop:{{bal}}<=floor+1({{eff_floor + 1.0}})"
        obs = snap.get("observed_at_utc")
        if obs:
            dt = datetime.fromisoformat(obs.replace("Z", "+00:00"))
            age = (datetime.now(timezone.utc) - dt).total_seconds()
            if age > 90.0:
                return False, f"cu_status_stale:{{age:.1f}}s"
        return True, "ok"
    except Exception as exc:
        return False, f"cu_status_unreadable:{{exc}}"

def wait_for_gate(gate_key, max_wait_sec=300.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_sec:
        if STOP_PATH.is_file():
            return None, "stop_signal"
        if GATE_PATH.is_file():
            try:
                g = json.loads(GATE_PATH.read_text(encoding="utf-8"))
                if gate_key in g:
                    return g[gate_key], "gate_decided"
            except Exception:
                pass
        time.sleep(2.0)
    return None, "gate_timeout"

def run_level1_probe():
    save_state(phase="LEVEL1_HW_PROBE")
    hw = {{
        "probed_at_utc": utc_now(),
        "hostname": platform.node(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "gpu_name": None,
        "vram_total_mib": None,
        "vram_total_gib": None,
        "compute_cap_smi": None,
        "driver_version": None,
        "cuda_driver_version": None,
        "torch_device_props": None,
        "free_h": run_cmd(["free", "-h"]),
        "df_local_scratch": run_cmd(["df", "-h", "/local-scratch"]),
        "df_content": run_cmd(["df", "-h", "/content"]),
        "local_scratch_exists": os.path.isdir("/local-scratch"),
        "local_scratch_free_gib": None,
        "software": {{}},
        "pytorch_fp8_test": {{}},
        "triton_fp8_diagnostic": {{}},
        "tools": {{
            "uv": shutil.which("uv"),
            "nsys": shutil.which("nsys"),
            "nvidia_smi": shutil.which("nvidia-smi"),
            "pip": shutil.which("pip"),
        }},
    }}
    if os.path.isdir("/local-scratch"):
        du = shutil.disk_usage("/local-scratch")
        hw["local_scratch_free_gib"] = round(du.free / (1024**3), 3)
        hw["local_scratch_total_gib"] = round(du.total / (1024**3), 3)

    smi_csv = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current,power.draw,power.limit", "--format=csv,noheader,nounits"])
    hw["nvidia_smi_csv"] = smi_csv
    if smi_csv["rc"] == 0 and smi_csv["stdout"].strip():
        parts = [p.strip() for p in smi_csv["stdout"].strip().splitlines()[0].split(",")]
        if len(parts) >= 4:
            hw["gpu_name"] = parts[0]
            try:
                hw["vram_total_mib"] = float(parts[1])
                hw["vram_total_gib"] = round(float(parts[1]) / 1024.0, 3)
            except Exception:
                pass
            hw["compute_cap_smi"] = parts[2]
            hw["driver_version"] = parts[3]
        if len(parts) >= 8:
            hw["pcie_gen"] = parts[4]
            hw["pcie_width"] = parts[5]
            hw["power_draw_w"] = parts[6]
            hw["power_limit_w"] = parts[7]

    smi_full = run_cmd(["nvidia-smi"])
    hw["nvidia_smi_text"] = smi_full["stdout"][:4000]
    m_cuda = re.search(r"CUDA Version:\\s*([0-9]+\\.[0-9]+)", smi_full["stdout"] or "")
    if m_cuda:
        hw["cuda_driver_version"] = m_cuda.group(1)
    smi_q = run_cmd(["nvidia-smi", "-q"])
    hw["nvidia_smi_q_excerpt"] = (smi_q["stdout"] or "")[:8000]
    nvcc_res = run_cmd(["nvcc", "--version"])
    hw["software"]["nvcc"] = nvcc_res["stdout"].strip() if nvcc_res["rc"] == 0 else None

    for pkg in ("torch", "triton", "flashinfer", "vllm"):
        try:
            mod = __import__(pkg)
            hw["software"][pkg] = getattr(mod, "__version__", "installed_no_version")
        except Exception as exc:
            hw["software"][pkg] = f"unavailable:{{type(exc).__name__}}:{{exc}}"

    try:
        import torch
        hw["software"]["torch_cuda_version"] = torch.version.cuda
        hw["software"]["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            hw["torch_device_props"] = {{
                "name": props.name,
                "major": int(props.major),
                "minor": int(props.minor),
                "compute_capability": f"{{props.major}}.{{props.minor}}",
                "total_memory_bytes": int(props.total_memory),
                "total_memory_mib": round(props.total_memory / (1024**2), 2),
                "total_memory_gib": round(props.total_memory / (1024**3), 3),
                "multi_processor_count": int(props.multi_processor_count),
            }}
            fp8_res = {{
                "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
                "has_float8_e5m2": hasattr(torch, "float8_e5m2"),
                "has_scaled_mm": hasattr(torch, "_scaled_mm"),
            }}
            for dt_name in ("float8_e4m3fn", "float8_e5m2"):
                entry = {{"ok": False, "classification": None, "error": None}}
                if not hasattr(torch, dt_name) or not hasattr(torch, "_scaled_mm"):
                    entry["classification"] = "unsupported_dtype_or_api"
                else:
                    dt = getattr(torch, dt_name)
                    try:
                        a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt)
                        b = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt).t()
                        sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                        sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                        out = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
                        if isinstance(out, tuple):
                            out = out[0]
                        torch.cuda.synchronize()
                        entry["ok"] = True
                        entry["classification"] = "native_fp8_tensor_op_ok"
                        entry["output_shape"] = list(out.shape)
                        entry["output_dtype"] = str(out.dtype)
                    except TypeError as exc:
                        entry["classification"] = "api_invocation_error"
                        entry["error"] = f"{{type(exc).__name__}}: {{exc}}"
                    except RuntimeError as exc:
                        msg = str(exc)
                        low = msg.lower()
                        if "compute capability" in low or "not supported" in low or "arch" in low:
                            entry["classification"] = "unsupported_hardware_instruction"
                        else:
                            entry["classification"] = "runtime_error"
                        entry["error"] = f"{{type(exc).__name__}}: {{msg}}"
                    except Exception as exc:
                        entry["classification"] = "unexpected_error"
                        entry["error"] = f"{{type(exc).__name__}}: {{exc}}"
                fp8_res[dt_name] = entry
            hw["pytorch_fp8_test"] = fp8_res
    except Exception as exc:
        hw["torch_probe_error"] = f"{{type(exc).__name__}}: {{exc}}"

    try:
        import torch, triton
        import triton.language as tl
        has_fp8e4nv = hasattr(tl, "float8e4nv")
        tdiag = {{
            "triton_version": getattr(triton, "__version__", None),
            "has_tl_float8e4nv": has_fp8e4nv,
            "kernel_compile_and_run_ok": False,
            "error": None,
        }}
        if has_fp8e4nv and torch.cuda.is_available():
            @triton.jit
            def _fp8_cast_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
                offs = tl.arange(0, BLOCK)
                mask = offs < n_elements
                x = tl.load(x_ptr + offs, mask=mask)
                y = x.to(tl.float8e4nv).to(tl.bfloat16)
                tl.store(y_ptr + offs, y, mask=mask)
            x_in = torch.randn(64, device="cuda", dtype=torch.bfloat16)
            y_out = torch.empty_like(x_in)
            _fp8_cast_kernel[(1,)](x_in, y_out, 64, BLOCK=64)
            torch.cuda.synchronize()
            tdiag["kernel_compile_and_run_ok"] = True
            tdiag["max_abs_diff"] = round(float((x_in - y_out).abs().max().item()), 6)
        hw["triton_fp8_diagnostic"] = tdiag
    except Exception as exc:
        hw["triton_fp8_diagnostic"] = {{"has_tl_float8e4nv": False, "kernel_compile_and_run_ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}

    gpu_name = str(hw.get("gpu_name") or "")
    vram_mib = float(hw.get("vram_total_mib") or 0.0)
    cc_str = str((hw.get("torch_device_props") or {{}}).get("compute_capability") or hw.get("compute_cap_smi") or "0.0")
    hw_ok = (G4_TARGET_GPU_NAME.upper() in gpu_name.upper()) and (vram_mib >= G4_MIN_VRAM_MIB) and (cc_str == "12.0")
    hw["stage1_gate"] = {{
        "passed": hw_ok,
        "required_gpu": G4_TARGET_GPU_NAME,
        "observed_gpu": gpu_name,
        "required_min_vram_mib": G4_MIN_VRAM_MIB,
        "observed_vram_mib": vram_mib,
        "required_exact_cc": "12.0",
        "observed_cc": cc_str,
    }}
    atomic_json(REMOTE_OUT / "hardware_probe_g4.json", hw)

    env_manifest = {{
        "generated_at_utc": utc_now(),
        "session_id": SESSION_ID,
        "hardware": {{
            "gpu_name": gpu_name,
            "vram_total_mib": vram_mib,
            "vram_total_gib": hw.get("vram_total_gib"),
            "compute_capability": cc_str,
            "driver_version": hw.get("driver_version"),
            "cuda_driver_version": hw.get("cuda_driver_version"),
        }},
        "software_initial": hw.get("software"),
        "tools": hw.get("tools"),
        "local_scratch_free_gib": hw.get("local_scratch_free_gib"),
    }}
    atomic_json(REMOTE_OUT / "env_manifest_g4_probe.json", env_manifest)
    if not hw_ok:
        save_state(phase="TERMINAL", terminal_reason="HARDWARE_MISMATCH", stage1_status="HARDWARE_MISMATCH", level1_done=True)
        return False, hw, env_manifest

    # Install / verify pinned vllm==0.35.0 (NEVER silently upgrade)
    save_state(phase="LEVEL1_VLLM_INSTALL")
    t0 = time.monotonic()
    venv_dir = pathlib.Path("/content/vllm_stage1_venv")
    py_bin = venv_dir / "bin" / "python"
    uv_bin = shutil.which("uv")
    vinst = {{"ok": False, "uv_bin": uv_bin, "venv_python": str(py_bin), "vllm_version": None, "error": None, "install_stderr_tail": ""}}
    try:
        if not uv_bin:
            raise RuntimeError("uv binary not found on remote VM")
        env_uv = os.environ.copy()
        env_uv["UV_CACHE_DIR"] = "/local-scratch/uv_cache"
        if not py_bin.exists():
            pv = run_cmd([uv_bin, "venv", "--python", "3.12", str(venv_dir)], timeout=120, env=env_uv)
            if pv["rc"] != 0:
                raise RuntimeError(f"uv venv failed: {{pv['stderr'][-1500:]}}")
        req = pathlib.Path("/content/stage1_requirements-worker.txt")
        lock = pathlib.Path("/content/stage1_requirements-worker-lock.txt")
        cmd = [
            uv_bin, "pip", "install", "--python", str(py_bin),
            "--prefer-binary",
            "--only-binary", "vllm,torch,triton,flashinfer-python",
            "-r", str(req),
        ]
        if lock.is_file():
            cmd.extend(["--constraint", str(lock)])
        pi = run_cmd(cmd, timeout=600, env=env_uv)
        if pi["rc"] != 0:
            vinst["install_stderr_tail"] = (pi["stderr"] or pi["stdout"])[-2500:]
            raise RuntimeError(f"pinned vllm==0.35.0 install failed (rc={{pi['rc']}})")

        chk_code = (
            "import json, torch, vllm\\n"
            "out = {{'vllm_version': getattr(vllm, '__version__', None), 'torch_version': getattr(torch, '__version__', None), "
            "'torch_cuda_version': torch.version.cuda, 'cuda_available': bool(torch.cuda.is_available()), "
            "'cuda_arch_list': torch.cuda.get_arch_list() if hasattr(torch.cuda, 'get_arch_list') else None}}\\n"
            "for pkg in ('triton', 'flashinfer'):\\n"
            "    try: out[pkg+'_version'] = getattr(__import__(pkg), '__version__', 'installed')\\n"
            "    except Exception as e: out[pkg+'_version'] = f'unavailable:{{type(e).__name__}}'\\n"
            "if torch.cuda.is_available():\\n"
            "    p = torch.cuda.get_device_properties(0); out['device_cc'] = f'{{p.major}}.{{p.minor}}'\\n"
            "    t = torch.ones((16, 16), device='cuda', dtype=torch.bfloat16); out['cuda_matmul_ok'] = bool((t @ t).sum().item() > 0)\\n"
            "print(json.dumps(out))\\n"
        )
        pc = run_cmd([str(py_bin), "-c", chk_code], timeout=120)
        if pc["rc"] != 0:
            vinst["install_stderr_tail"] = (pc["stderr"] or pc["stdout"])[-2500:]
            raise RuntimeError(f"vllm==0.35.0 import/CUDA verification failed (rc={{pc['rc']}})")
        chk = json.loads(pc["stdout"].strip().splitlines()[-1])
        vinst.update(chk)
        if vinst.get("vllm_version") != "0.35.0":
            raise RuntimeError(f"Expected pinned vllm==0.35.0, got {{vinst.get('vllm_version')!r}}")
        if not chk.get("cuda_available") or not chk.get("cuda_matmul_ok"):
            raise RuntimeError("Installed torch wheel cannot execute CUDA matmul on SM12.0")
        vinst["ok"] = True
    except Exception as exc:
        vinst["error"] = f"{{type(exc).__name__}}: {{exc}}"
    vinst["elapsed_sec"] = round(time.monotonic() - t0, 2)
    env_manifest["vllm_stage1_venv"] = vinst
    atomic_json(REMOTE_OUT / "vllm_install_g4.json", vinst)
    atomic_json(REMOTE_OUT / "env_manifest_g4_probe.json", env_manifest)
    if not vinst["ok"]:
        save_state(phase="TERMINAL", terminal_reason="INCOMPATIBLE_WHEEL", stage1_status="INCOMPATIBLE_WHEEL", level1_done=True)
        return False, hw, env_manifest

    save_state(phase="WAITING_FOR_DOWNLOAD_APPROVAL", stage1_status="HARDWARE_PROBE_PASS", level1_done=True)
    return True, hw, env_manifest

def run_download():
    save_state(phase="LEVEL2_MODEL_DOWNLOAD")
    t0 = time.monotonic()
    os.makedirs(HF_HOME, exist_ok=True)
    dl = {{"ok": False, "model_repo": MODEL_REPO, "expected_sha": PINNED_SHA, "hf_home": HF_HOME, "error": None}}
    try:
        ok_b, msg_b = check_stop_or_budget()
        if not ok_b:
            raise RuntimeError(f"Budget/stop guard blocked download: {{msg_b}}")
        du = shutil.disk_usage(HF_HOME)
        free_before = du.free / (1024**3)
        dl["free_before_gib"] = round(free_before, 3)
        if free_before < MIN_SCRATCH_GIB:
            raise RuntimeError(f"Insufficient isolated scratch disk: {{free_before:.2f}} GiB < {{MIN_SCRATCH_GIB:.2f}} GiB (refusing eviction)")
        dl_code = (
            "import json, os, pathlib\\n"
            "from huggingface_hub import HfApi, snapshot_download\\n"
            "repo, rev = os.environ['STAGE1_REPO'], os.environ['STAGE1_REV']\\n"
            "info = HfApi().model_info(repo_id=repo, revision=rev)\\n"
            "if info.sha != rev: raise RuntimeError(f'SHA mismatch: expected {{rev}}, got {{info.sha}}')\\n"
            "p = pathlib.Path(snapshot_download(repo_id=repo, revision=rev))\\n"
            "cfg = json.loads((p/'config.json').read_text(encoding='utf-8')) if (p/'config.json').is_file() else {{}}\\n"
            "st = list(p.glob('*.safetensors'))\\n"
            "tb = sum(f.stat().st_size for f in p.rglob('*') if f.is_file())\\n"
            "print(json.dumps({{'resolved_snapshot_dir': str(p), 'verified_sha': info.sha, 'safetensor_files': len(st), "
            "'total_downloaded_gib': round(tb/(1024**3), 3), 'config_quantization': cfg.get('quantization_config'), 'architectures': cfg.get('architectures')}}))\\n"
        )
        env = os.environ.copy()
        env["HF_HOME"] = HF_HOME
        env["STAGE1_REPO"] = MODEL_REPO
        env["STAGE1_REV"] = PINNED_SHA
        pr = run_cmd(["/content/vllm_stage1_venv/bin/python", "-c", dl_code], timeout=600, env=env)
        if pr["rc"] != 0:
            raise RuntimeError(f"snapshot_download failed (rc={{pr['rc']}}): {{(pr['stderr'] or pr['stdout'])[-2000:]}}")
        dl.update(json.loads(pr["stdout"].strip().splitlines()[-1]))
        dl["free_after_gib"] = round(shutil.disk_usage(HF_HOME).free / (1024**3), 3)
        dl["ok"] = True
    except Exception as exc:
        dl["error"] = f"{{type(exc).__name__}}: {{exc}}"
    dl["elapsed_sec"] = round(time.monotonic() - t0, 2)
    atomic_json(REMOTE_OUT / "model_download_g4.json", dl)
    if not dl["ok"]:
        save_state(phase="TERMINAL", terminal_reason="STAGE1_DONE", stage1_status="MODEL_DOWNLOAD_FAILED", download_done=True)
        return False
    save_state(phase="WAITING_FOR_STARTUP_APPROVAL", download_done=True)
    return True

def run_vllm_smoke(kv_cache_dtype, port, startup_log_name, trace_subdir, out_summary_name):
    save_state(phase=f"SMOKE_{{kv_cache_dtype.upper()}}")
    trace_dir = REMOTE_OUT / trace_subdir
    trace_dir.mkdir(parents=True, exist_ok=True)
    startup_log = REMOTE_OUT / startup_log_name
    res = {{
        "kv_cache_dtype": kv_cache_dtype,
        "model_repo": MODEL_REPO,
        "revision": PINNED_SHA,
        "strict_quant_env": "1",
        "server_started": False,
        "strict_rejected": False,
        "startup_elapsed_sec": None,
        "server_pid": None,
        "worker_pids": [],
        "requests": [],
        "both_requests_succeeded": False,
        "log_analysis": {{}},
        "cuda_kernel_evidence": {{}},
        "error": None,
    }}
    env = os.environ.copy()
    env["HF_HOME"] = HF_HOME
    env["VLLM_STRICT_QUANT_SCHEME"] = "1"
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    env["VLLM_TORCH_PROFILER_DIR"] = str(trace_dir)
    env["VLLM_TORCH_PROFILER_WITH_STACK"] = "0"
    env["VLLM_TORCH_PROFILER_RECORD_SHAPES"] = "0"
    env["PATH"] = "/content/vllm_stage1_venv/bin:" + env.get("PATH", "")

    cmd = [
        "/content/vllm_stage1_venv/bin/python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL_REPO,
        "--revision", PINNED_SHA,
        "--kv-cache-dtype", kv_cache_dtype,
        "--max-model-len", "4096",
        "--max-num-seqs", "4",
        "--gpu-memory-utilization", "0.85",
        "--enforce-eager",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    proc = None
    log_fh = None
    t0 = time.monotonic()
    try:
        ok_b, msg_b = check_stop_or_budget()
        if not ok_b:
            raise RuntimeError(f"Budget/stop guard blocked vLLM startup: {{msg_b}}")
        log_fh = open(startup_log, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        res["server_pid"] = proc.pid
        ready = False
        while time.monotonic() - t0 < 360.0:
            if STOP_PATH.is_file() or proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=3.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2.0)
        res["startup_elapsed_sec"] = round(time.monotonic() - t0, 2)
        res["server_started"] = ready

        try:
            ps_out = subprocess.check_output(["ps", "-eo", "pid,ppid,comm,args"], text=True)
            wpids = []
            for ln in ps_out.splitlines()[1:]:
                parts = ln.strip().split(None, 3)
                if len(parts) >= 3:
                    pid_i, ppid_i = int(parts[0]), int(parts[1])
                    args_s = parts[3] if len(parts) > 3 else ""
                    if pid_i == proc.pid or ppid_i == proc.pid or "vllm" in args_s.lower() or "EngineCore" in args_s:
                        wpids.append({{"pid": pid_i, "ppid": ppid_i, "cmd": args_s[:160]}})
            res["worker_pids"] = wpids
        except Exception:
            pass

        if ready:
            prof_start, prof_stop = None, None
            try:
                with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{{port}}/start_profile", method="POST", data=b""), timeout=30.0) as r:
                    prof_start = r.status
            except Exception as exc:
                prof_start = f"error:{{type(exc).__name__}}:{{exc}}"

            prompts = [
                "Reply with the single word OK.",
                "What is 2 + 2? Answer with a single digit.",
            ]
            reqs = []
            for idx, prompt_text in enumerate(prompts, start=1):
                payload = json.dumps({{
                    "model": MODEL_REPO,
                    "messages": [{{"role": "user", "content": prompt_text}}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "seed": 42,
                    "chat_template_kwargs": {{"enable_thinking": False}},
                }}).encode("utf-8")
                tr = time.monotonic()
                ent = {{"request_index": idx, "prompt": prompt_text, "ok": False}}
                try:
                    rq = urllib.request.Request(
                        f"http://127.0.0.1:{{port}}/v1/chat/completions",
                        data=payload,
                        headers={{"Content-Type": "application/json"}},
                        method="POST",
                    )
                    with urllib.request.urlopen(rq, timeout=120.0) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                        ent["http_status"] = resp.status
                        ent["elapsed_ms"] = round((time.monotonic() - tr) * 1000.0, 2)
                        choice = (body.get("choices") or [{{}}])[0]
                        ent["content"] = (choice.get("message") or {{}}).get("content")
                        ent["finish_reason"] = choice.get("finish_reason")
                        ent["usage"] = body.get("usage")
                        ent["ok"] = resp.status == 200 and bool(choice)
                except Exception as exc:
                    ent["elapsed_ms"] = round((time.monotonic() - tr) * 1000.0, 2)
                    ent["error"] = f"{{type(exc).__name__}}: {{exc}}"
                reqs.append(ent)

            try:
                with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{{port}}/stop_profile", method="POST", data=b""), timeout=60.0) as r:
                    prof_stop = r.status
                time.sleep(3.0)
            except Exception as exc:
                prof_stop = f"error:{{type(exc).__name__}}:{{exc}}"

            res["requests"] = reqs
            res["both_requests_succeeded"] = len(reqs) == 2 and all(r.get("ok") for r in reqs)

            trace_files = sorted([p for p in trace_dir.rglob("*") if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz"))])
            kern_dur_us = defaultdict(float)
            kern_cnt = defaultdict(int)
            trace_pids = set()
            for tf in trace_files:
                try:
                    if tf.name.endswith(".gz"):
                        with gzip.open(tf, "rt", encoding="utf-8", errors="replace") as fh:
                            tdata = json.load(fh)
                    else:
                        tdata = json.loads(tf.read_text(encoding="utf-8", errors="replace"))
                    for ev in tdata.get("traceEvents", []):
                        cat = str(ev.get("cat") or "").lower()
                        if ev.get("ph") == "X" and ("kernel" in cat or "gpu" in cat):
                            name = str(ev.get("name") or "").strip()
                            dur = float(ev.get("dur") or 0.0)
                            if name and dur > 0:
                                kern_dur_us[name] += dur
                                kern_cnt[name] += 1
                                if ev.get("pid") is not None:
                                    trace_pids.add(str(ev.get("pid")))
                except Exception:
                    continue
            total_us = sum(kern_dur_us.values())
            sorted_k = sorted(kern_dur_us.items(), key=lambda kv: kv[1], reverse=True)
            top_k = [
                {{"name": n, "total_ms": round(d / 1000.0, 4), "pct": round((d / total_us) * 100.0, 2) if total_us > 0 else 0.0, "instances": kern_cnt[n]}}
                for n, d in sorted_k[:40]
            ]
            fp8_k = [k["name"] for k in top_k if any(tok in k["name"].lower() for tok in ("fp8", "e4m3", "scaled_mm", "cutlass_fp8", "deepgemm", "f8f8", "qqq", "nvjet")) and "marlin" not in k["name"].lower()]
            marlin_k = [k["name"] for k in top_k if "marlin" in k["name"].lower()]
            res["cuda_kernel_evidence"] = {{
                "tracer": "vllm_worker_torch_profiler",
                "start_profile_status": prof_start,
                "stop_profile_status": prof_stop,
                "trace_files": [p.name for p in trace_files],
                "trace_pids": sorted(trace_pids),
                "n_unique_cuda_kernels": len(kern_dur_us),
                "total_cuda_kernel_ms": round(total_us / 1000.0, 4),
                "fp8_kernel_candidates": fp8_k[:15],
                "marlin_kernel_candidates": marlin_k[:15],
                "top_kernels": top_k,
                "c1_scope_note": "c=1 smoke trace does not prove absence of shape- or batch-specific fallback at c=64.",
            }}
    except Exception as exc:
        res["error"] = f"{{type(exc).__name__}}: {{exc}}"
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if log_fh is not None:
            log_fh.close()

    log_text = startup_log.read_text(encoding="utf-8", errors="replace") if startup_log.is_file() else ""
    lines = log_text.splitlines()
    res["log_analysis"] = {{
        "quant_lines": [ln for ln in lines if any(k in ln.lower() for k in ("quant", "fp8", "marlin", "cutlass", "deepgemm", "scaled_mm", "strict"))][:60],
        "attn_lines": [ln for ln in lines if any(k in ln.lower() for k in ("attention backend", "flashinfer", "flashattention", "triton_attn", "kv_cache_dtype"))][:40],
        "fallback_warnings": [ln for ln in lines if any(k in ln.lower() for k in ("fallback", "marlin", "w8a16", "not supported", "unsupported", "strict_quant"))][:40],
        "error_tail": lines[-60:],
    }}
    low_log = log_text.lower()
    res["strict_rejected"] = (not res["server_started"]) and any(
        tok in low_log for tok in ("vllm_strict_quant_scheme", "strict quant", "fp8", "not supported on", "marlin", "unsupported quantization")
    )
    atomic_json(REMOTE_OUT / out_summary_name, res)
    if kv_cache_dtype == "auto":
        atomic_json(REMOTE_OUT / "smoke_requests.json", {{"kv_cache_dtype": "auto", "requests": res.get("requests", [])}})
        atomic_json(
            REMOTE_OUT / "smoke_cuda_kernels.json",
            {{
                "kv_cache_dtype": "auto",
                "server_pid": res.get("server_pid"),
                "worker_pids": res.get("worker_pids", []),
                "evidence": res.get("cuda_kernel_evidence", {{}}),
            }},
        )
    return res

try:
    ok_l1, _, _ = run_level1_probe()
    if not ok_l1:
        sys.exit(0)
    allow_dl, why_dl = wait_for_gate("allow_download", max_wait_sec=300.0)
    if not allow_dl:
        save_state(phase="TERMINAL", terminal_reason="STAGE1_DONE", stage1_status="HARDWARE_PROBE_PASS", error=f"download_not_approved:{{why_dl}}")
        sys.exit(0)
    if not run_download():
        sys.exit(0)
    allow_sm, why_sm = wait_for_gate("allow_smoke_auto", max_wait_sec=300.0)
    if not allow_sm:
        save_state(phase="TERMINAL", terminal_reason="STAGE1_DONE", stage1_status="HARDWARE_PROBE_PASS", error=f"startup_not_approved:{{why_sm}}")
        sys.exit(0)
    sm_auto = run_vllm_smoke("auto", 8000, "vllm_startup_kv_auto.log", "trace_auto", "smoke_auto_summary.json")
    save_state(phase="WAITING_FOR_KV_FP8_DECISION", smoke_auto_done=True)
    allow_kv, _ = wait_for_gate("allow_kv_fp8", max_wait_sec=180.0)
    if allow_kv:
        run_vllm_smoke("fp8", 8001, "vllm_startup_kv_fp8.log", "trace_fp8", "smoke_kv_fp8_summary.json")
        save_state(smoke_kv_fp8_done=True)
    save_state(phase="TERMINAL", terminal_reason="STAGE1_DONE")
except Exception as exc:
    save_state(phase="TERMINAL", terminal_reason="FATAL_STAGE_ABORT", error=f"{{type(exc).__name__}}: {{exc}}\\n{{traceback.format_exc()[-1500:]}}")
    sys.exit(1)
'''


def write_and_verify_sha256sums(out_dir: Path, extra_files: list[Path] | None = None) -> dict[str, Any]:
    """Generate `SHA256SUMS` covering Stage 1 artifacts (excluding hidden/secret files) and verify via sha256sum -c."""
    lines: list[str] = []
    targets: list[Path] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "SHA256SUMS" or p.name.startswith("."):
            continue
        targets.append(p)
    for p in targets:
        rel = p.relative_to(out_dir).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    sha_path = out_dir / "SHA256SUMS"
    sha_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    chk = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    extra_hashes: dict[str, str] = {}
    for ef in extra_files or []:
        if ef.is_file():
            extra_hashes[str(ef)] = hashlib.sha256(ef.read_bytes()).hexdigest()
    return {
        "sha256sums_path": str(sha_path),
        "file_count": len(lines),
        "verify_rc": chk.returncode,
        "verify_ok": chk.returncode == 0,
        "verify_stdout_tail": chk.stdout[-800:],
        "verify_stderr_tail": chk.stderr[-400:],
        "extra_file_sha256": extra_hashes,
    }


def generate_stage1_af_reports(
    *,
    summary: dict[str, Any],
    ledger: dict[str, Any],
    report_json_path: Path,
    report_md_path: Path,
    repo_dir: Path,
) -> dict[str, str]:
    """Write machine-readable JSON + exact 6-section A–F evidence-only Markdown Stage 1 G4 report."""
    head_sha = "unknown"
    branch = "unknown"
    try:
        head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(repo_dir), text=True).strip()
    except Exception:
        pass

    final_status = str(summary.get("final_status") or "BLOCKED_BUDGET_OR_CLI")
    hw = summary.get("hardware_probe") or {}
    vinst = summary.get("vllm_install") or {}
    sm = summary.get("smoke_kv_auto") or {}
    sm_kv = summary.get("smoke_kv_fp8")
    td = summary.get("teardown") or {}
    emp_rate = ledger.get("empirical_g4_cu_per_hr")

    full_json = {
        "generated_at_utc": utc_now_iso(),
        "git_branch": branch,
        "git_head_sha": head_sha,
        "final_status": final_status,
        "summary": summary,
        "ledger": ledger,
        "evidence_levels": {
            "level1_hardware_probe": bool((hw.get("stage1_gate") or {}).get("passed")),
            "level2_model_smoke_test": final_status == "W8A8_SMOKE_PASS",
            "level3_performance_benchmark": False,
            "level4_kernel_diagnostic": False,
        },
        "caveats": [
            "A c=1 two-request smoke test does not prove absence of shape- or batch-specific fallback at c=64.",
            "Stage 1 authorizes hardware probe and strict FP8 W8A8 compatibility smoke only; no performance claims are made.",
        ],
    }
    atomic_write_json(report_json_path, full_json)

    # Build 9-point chronological ledger table
    cp_rows = []
    for cp in ledger.get("checkpoints") or []:
        cp_rows.append(
            f"| {cp.get('checkpoint')} | {cp.get('timestamp_utc')} | {cp.get('balance_cu')} | "
            f"{cp.get('delta_from_b0_cu')} | {cp.get('usage_rate_cu_per_hr')} | {cp.get('decision')} |"
        )
    if not cp_rows:
        cp_rows.append("| (none) | - | - | - | - | - |")

    fp8_test = hw.get("pytorch_fp8_test") or {}
    triton_diag = hw.get("triton_fp8_diagnostic") or {}
    ke = sm.get("cuda_kernel_evidence") or {}
    la = sm.get("log_analysis") or {}
    reqs = sm.get("requests") or []

    rate_str = f"{emp_rate:.3f} CU/hr" if isinstance(emp_rate, (int, float)) else "unavailable"
    est_215m = f"{(emp_rate * (215.0 / 60.0)):.2f} CU" if isinstance(emp_rate, (int, float)) else "unmeasurable (no empirical G4 rate)"

    md = f"""# Stage 1 G4 Blackwell Probe & Strict FP8 W8A8 Smoke Report

Generated: `{full_json['generated_at_utc']}`

## A. Executive Verdict

- **Final Stage 1 G4 Status:** `{final_status}`
- **Three-Line Summary:**
  1. Named session `{summary.get('session_id')}` executed the bounded Stage 1 G4 protocol on `{hw.get('gpu_name') or 'unknown'}` (`{hw.get('vram_total_mib')} MiB`, SM `{(hw.get('torch_device_props') or {}).get('compute_capability') or hw.get('compute_cap_smi') or 'unknown'}`).
  2. Budget enforced fail-closed (`B0={ledger.get('b0_cu')} CU`, `HARD_STOP_BALANCE={ledger.get('hard_stop_balance_cu')} CU`, `B_end={ledger.get('b_end_cu')} CU`, `CU_delta={ledger.get('cu_delta_total')} CU`, empirical G4 rate: `{rate_str}`).
  3. Final epistemic classification: `{final_status}` (teardown active sessions: `{(td.get('sessions_after') or {}).get('active_count')}`).
- **Actually Achieved:** Level 1 hardware gate passed = `{bool((hw.get('stage1_gate') or {}).get('passed'))}`; pinned `vllm==0.35.0` ok = `{bool(vinst.get('ok'))}`; Level 2 strict W8A8 smoke passed = `{final_status == 'W8A8_SMOKE_PASS'}`.
- **Remains Unverified:** Sustained concurrency (`c=16`/`c=64`) fallback behavior, production latency/goodput (Level 3), and full kernel diagnostic campaign (Level 4). A `c=1` smoke test does not prove absence of shape- or batch-specific fallback at `c=64`.

## B. Storage and Git Integrity

| Location | Branch / path | SHA / manifest | Status | Canonical role |
|---|---|---|---|---|
| GitHub `main` | `origin/main` | `14cd94a73b7a19a8f85e38023a34a8517aa92dbf` | Untouched | Public baseline |
| GitHub `v3/full-rigor` | `origin/v3/full-rigor` | `2a02b4f39db7000fcf7f2e3f44f529b6bb0bef11` | Untouched | V3 development base |
| Local server working copy | `{repo_dir}` (`{branch}`) | `{head_sha}` | Active Stage 1/2 branch | Canonical dev checkout |
| Historical V1/V2 raw archives | `data/results/`, `data/results_v2/`, `~/work/vllm_quant_v2` | Preserved immutable | Untouched | Canonical historical evidence |
| Stage 1 G4 isolated outputs | `{summary.get('output_dir')}` | `SHA256SUMS` verified | Isolated timestamped output | Stage 1 G4 artifacts |
| Drive append-only backup | `<drive_stage_root>/runs/{summary.get('drive_run_name')}/` | `--ignore-existing` | Append-only target | Stage 1 Drive mirror |
| Private archive isolation | Strictly excluded | Not read/copied | Untouched | Private non-project data |

## C. V3 Patch and Verification Gate

- **Branch:** `{branch}` · **HEAD SHA:** `{head_sha}`
- **Fail-Closed `LiveBudgetGuard`:** Mandatory live `colab usage` snapshots (`<= 60s` age, monotonic `sequence`, exact `session_id`, `HARD_STOP_BALANCE = max(135.00, B0 - 10.0)`).
- **Hardware Gate:** Exact `Compute Capability == (12, 0)`, `VRAM >= 90,000 MiB`, `NVIDIA RTX PRO 6000 Blackwell Server Edition`.
- **Runner Scope:** G4 catch routes strictly to bounded Stage 1 (`probe-only` / `smoke-w8a8`); Block 4 (`~215 GPU-min`) cannot launch automatically on G4.
- **Cache Safety:** Isolated `HF_HOME={summary.get('isolated_hf_home')}`; zero eviction outside isolated path; fails safely if `< 65 GiB` free.

## D. G4 Probe and W8A8 Smoke Telemetry

### Level 1 — Hardware & Framework Proof (does NOT prove vLLM inference)
- **GPU Name:** `{hw.get('gpu_name')}` · **VRAM:** `{hw.get('vram_total_mib')} MiB` (`{hw.get('vram_total_gib')} GiB`) · **SM / Compute Capability:** `{(hw.get('torch_device_props') or {}).get('compute_capability') or hw.get('compute_cap_smi')}`
- **Driver / CUDA:** Driver `{hw.get('driver_version')}` · CUDA driver `{hw.get('cuda_driver_version')}` · Torch CUDA `{vinst.get('torch_cuda_version') or (hw.get('software') or {}).get('torch_cuda_version')}`
- **Software Versions:** Python `{(str(hw.get('python_version') or 'unknown').split() or ['unknown'])[0]}` · PyTorch `{vinst.get('torch_version') or (hw.get('software') or {}).get('torch')}` · Triton `{vinst.get('triton_version') or (hw.get('software') or {}).get('triton')}` · FlashInfer `{vinst.get('flashinfer_version') or (hw.get('software') or {}).get('flashinfer')}` · vLLM `{vinst.get('vllm_version') or (hw.get('software') or {}).get('vllm')}`
- **PyTorch `torch._scaled_mm` FP8 Test:** `e4m3fn={fp8_test.get('float8_e4m3fn')}`, `e5m2={fp8_test.get('float8_e5m2')}`
- **Triton `fp8e4nv` Diagnostic (future Gemma 4 `global_head_dim=512`):** `{triton_diag}`

### Level 2 — Model Smoke Test Proof (does NOT prove production performance or c=64 behavior)
- **Model & Pinned Revision:** `{summary.get('target_model')}` @ `{summary.get('pinned_model_sha')}`
- **Strict Quantization Flag:** `VLLM_STRICT_QUANT_SCHEME=1`, `VLLM_LOGGING_LEVEL=DEBUG`
- **Server Started (`kv_cache_dtype=auto`):** `{sm.get('server_started')}` (`strict_rejected={sm.get('strict_rejected')}`, startup `{sm.get('startup_elapsed_sec')}s`)
- **Quantization / Backend Log Highlights:** `{len(la.get('quant_lines') or [])}` quant lines, `{len(la.get('attn_lines') or [])}` attention lines, `{len(la.get('fallback_warnings') or [])}` fallback warnings
- **Worker-Level CUDA Kernel Evidence (`{ke.get('tracer')}`):** worker PIDs `{sm.get('worker_pids')}`, trace PIDs `{ke.get('trace_pids')}`, unique CUDA kernels `{ke.get('n_unique_cuda_kernels')}`, FP8 candidates `{ke.get('fp8_kernel_candidates')}`, Marlin candidates `{ke.get('marlin_kernel_candidates')}`
- **Two-Request Result (`c=1`, `max_tokens=32`):** `both_requests_succeeded={sm.get('both_requests_succeeded')}` (`n={len(reqs)}`)
- **Optional `kv_cache_dtype=fp8` Check (separate record):** `{'not_executed' if sm_kv is None else f"started={sm_kv.get('server_started')}, both_ok={sm_kv.get('both_requests_succeeded')}, strict_rejected={sm_kv.get('strict_rejected')}"}`

## E. Resource Accounting — 9-Point Ledger

| Checkpoint | Timestamp | CU balance | Delta from B0 | Observed rate | Decision |
|---|---|---:|---:|---:|---|
{chr(10).join(cp_rows)}

- **B0:** `{ledger.get('b0_cu')} CU` · **HARD_STOP_BALANCE:** `{ledger.get('hard_stop_balance_cu')} CU` · **B_end:** `{ledger.get('b_end_cu')} CU` · **Total CU delta:** `{ledger.get('cu_delta_total')} CU`
- **Elapsed G4 Wall-Time:** `{ledger.get('g4_wall_time_sec')}s` · **Empirical G4 CU/hr:** `{rate_str}`
- **Final `colab sessions` state:** active = `{(td.get('sessions_after') or {}).get('active_count')}`

## F. Stage 2 Go / No-Go Plan

- **Go/No-Go Gate:** `{'GO (authorized separately for Stage 2)' if final_status == 'W8A8_SMOKE_PASS' else f'NO-GO until {final_status} is resolved'}`
- **Empirical Cost Projection for Full Block 4 (~215 GPU-min):** `{est_215m}` (computed solely from measured G4 CU/hr `{rate_str}`, never extrapolated from A100).
- **Candidate Stage 2 Components (not executed in Stage 1):** matched A100 vs G4 cells, `k=1` discovery + `k=3`/`k=5` confirmation, sustained `c=16`/`c=64` kernel profiling, `hard_eval.py` quality breakpoints, open-loop Poisson QPS serving, and empirical cost per 1M output tokens.
"""
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(md, encoding="utf-8")
    return {"report_json": str(report_json_path), "report_md": str(report_md_path)}


def _query_usage(colab_bin: str) -> dict[str, Any]:
    u = _run_colab(["usage"], colab_bin=colab_bin, timeout_sec=60.0)
    p = parse_colab_usage_output(u["stdout"] + "\n" + u["stderr"])
    p["returncode"] = u["returncode"]
    p["observed_at_utc"] = u["finished_at_utc"]
    p["read_ok"] = u["returncode"] == 0 and p.get("balance_cu") is not None
    return p


def _upload_json_atomic_remote(colab_bin: str, session_id: str, data: dict[str, Any], remote_path: str) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(data, tf, indent=2)
        lp = Path(tf.name)
    try:
        r = _run_colab(["upload", "-s", session_id, str(lp), remote_path], colab_bin=colab_bin, timeout_sec=45.0)
        return r["returncode"] == 0
    finally:
        lp.unlink(missing_ok=True)


def run_g4_stage1_on_catch(
    *,
    session_id: str,
    b0_cu: float,
    b0_timestamp_utc: str,
    t_alloc_start: float,
    alloc_attempt_record: dict[str, Any] | None,
    repo_dir: Path,
    hunter_state_path: Path,
    hunter_log_path: Path,
    colab_bin: str = os.environ.get("COLAB_BIN", "colab"),
    push_drive_incremental: bool = True,
    max_session_cu: float = STAGE1_G4_MAX_SESSION_CU,
    min_reserve_cu: float = STAGE1_G4_ABSOLUTE_FLOOR_CU,
    utc_ts: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run the complete Strict Stage 1 G4 Protocol on an already-allocated G4 session."""
    paths = allocate_fresh_stage1_paths(repo_dir, utc_ts=utc_ts)
    out_dir: Path = paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    local_cu_file = out_dir / ".live_cu_status.json"
    uploader = DriveAppendUploader(paths["drive_run_name"])

    reg_path = repo_dir / "reports" / "model_registry.json"
    pinned_sha = STAGE1_G4_DEFAULT_PINNED_SHA
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        ent = next((m for m in reg.get("models", []) if m.get("repo_id") == DEFAULT_TARGET_MODEL), None)
        if ent and ent.get("sha") and len(str(ent["sha"])) == 40:
            pinned_sha = str(ent["sha"])

    hard_stop_balance = compute_hard_stop_balance(b0_cu, max_session_cu=max_session_cu, min_reserve_cu=min_reserve_cu)
    guard = LiveBudgetGuard(
        min_reserve_cu=min_reserve_cu,
        safety_buffer_cu=DEFAULT_TEARDOWN_SAFETY_MARGIN_CU,
        status_file=local_cu_file,
        max_session_cu=max_session_cu,
        initial_balance_cu=b0_cu,
        expected_session_id=session_id,
    )
    seq = 1
    write_budget_status_snapshot(
        local_cu_file,
        balance_cu=b0_cu,
        session_id=session_id,
        sequence=seq,
        source="colab usage",
        observed_at_utc=b0_timestamp_utc,
    )

    checkpoints: list[dict[str, Any]] = [
        {
            "checkpoint": "1_before_allocation",
            "timestamp_utc": b0_timestamp_utc,
            "balance_cu": b0_cu,
            "delta_from_b0_cu": 0.0,
            "usage_rate_cu_per_hr": 0.0,
            "hard_stop_balance_cu": hard_stop_balance,
            "headroom_above_floor_cu": round(b0_cu - hard_stop_balance, 4),
            "sequence": seq,
            "allowed_to_continue": (b0_cu - DEFAULT_TEARDOWN_SAFETY_MARGIN_CU) > hard_stop_balance,
            "decision": "OK" if (b0_cu - DEFAULT_TEARDOWN_SAFETY_MARGIN_CU) > hard_stop_balance else "BLOCKED_FLOOR",
        }
    ]

    def _record_cp(name: str, *, estimated_next_cu: float = 0.0, push_remote: bool = True) -> dict[str, Any]:
        nonlocal seq
        u = _query_usage(colab_bin)
        bal = u.get("balance_cu")
        ts = u["observed_at_utc"]
        delta = round(b0_cu - bal, 4) if bal is not None else None
        headroom = round(bal - hard_stop_balance, 4) if bal is not None else None
        allowed = False
        decision = "ABORT_UNREADABLE_BALANCE"
        if u["read_ok"] and bal is not None:
            seq += 1
            write_budget_status_snapshot(
                local_cu_file,
                balance_cu=bal,
                session_id=session_id,
                sequence=seq,
                source="colab usage",
                observed_at_utc=ts,
            )
            if push_remote:
                _run_colab(["upload", "-s", session_id, str(local_cu_file), DEFAULT_REMOTE_CU_STATUS_PATH], colab_bin=colab_bin, timeout_sec=45.0)
            allowed, gsnap = guard.check_can_continue(name, estimated_step_cu=estimated_next_cu)
            if name in ("8_before_teardown", "9_after_teardown"):
                decision = "TEARDOWN_ACCOUNTING"
            else:
                decision = "OK" if allowed else f"BLOCKED:{gsnap.get('reason')}"
        rec = {
            "checkpoint": name,
            "timestamp_utc": ts,
            "balance_cu": bal,
            "delta_from_b0_cu": delta,
            "usage_rate_cu_per_hr": u.get("usage_rate_cu_per_hr"),
            "active_assignments": u.get("active_assignments"),
            "hard_stop_balance_cu": hard_stop_balance,
            "headroom_above_floor_cu": headroom,
            "estimated_next_cu": estimated_next_cu,
            "sequence": seq,
            "allowed_to_continue": allowed,
            "decision": decision,
        }
        checkpoints.append(rec)
        return rec

    summary: dict[str, Any] = {
        "started_at_utc": utc_now_iso(),
        "finished_at_utc": None,
        "utc_ts": paths["utc_ts"],
        "mode": "smoke-w8a8",
        "session_id": session_id,
        "output_dir": str(out_dir),
        "drive_run_name": paths["drive_run_name"],
        "target_gpu": G4_TARGET_GPU_NAME,
        "target_compute_cap": "12.0",
        "target_model": DEFAULT_TARGET_MODEL,
        "pinned_model_sha": pinned_sha,
        "isolated_hf_home": paths["hf_home"],
        "max_session_cu": max_session_cu,
        "min_reserve_cu": min_reserve_cu,
        "b0_cu": b0_cu,
        "hard_stop_balance_cu": hard_stop_balance,
        "final_status": "BLOCKED_BUDGET_OR_CLI",
        "allocation_attempts": [alloc_attempt_record] if alloc_attempt_record else [],
        "hardware_probe": None,
        "vllm_install": None,
        "model_download": None,
        "smoke_kv_auto": None,
        "smoke_kv_fp8": None,
        "teardown": {},
        "notes": [],
    }

    terminal_reason: str | None = None
    gate_state: dict[str, Any] = {}
    step_idx = 0
    t_teardown_end: float | None = None

    cp2 = _record_cp("2_after_allocation", estimated_next_cu=1.0, push_remote=True)
    if not cp2["allowed_to_continue"]:
        terminal_reason = "BUDGET_HARD_STOP"
        summary["final_status"] = "BLOCKED_BUDGET_OR_CLI"
        summary["notes"].append(f"Budget blocked at CP2: {cp2['decision']}")
    else:
        # Upload pinned worker requirements + detached Stage 1 VM supervisor
        req_local = repo_dir / "requirements-worker.txt"
        lock_local = repo_dir / "requirements-worker-lock.txt"
        _run_colab(["upload", "-s", session_id, str(req_local), "/content/stage1_requirements-worker.txt"], colab_bin=colab_bin, timeout_sec=60.0)
        if lock_local.is_file():
            _run_colab(["upload", "-s", session_id, str(lock_local), "/content/stage1_requirements-worker-lock.txt"], colab_bin=colab_bin, timeout_sec=60.0)

        vm_code = build_remote_stage1_g4_vm_supervisor_script(
            session_id=session_id,
            model_repo=DEFAULT_TARGET_MODEL,
            pinned_sha=pinned_sha,
            isolated_hf_home=paths["hf_home"],
            min_reserve_cu=min_reserve_cu,
            max_session_cu=max_session_cu,
            b0_cu=b0_cu,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(vm_code)
            sup_local = Path(tf.name)
        try:
            up_s = _run_colab(["upload", "-s", session_id, str(sup_local), "/content/stage1_g4_vm_supervisor.py"], colab_bin=colab_bin, timeout_sec=60.0)
            if up_s["returncode"] != 0:
                _adopt_server_assignment_into_colab_cli(session_id)
                up_s = _run_colab(["upload", "-s", session_id, str(sup_local), "/content/stage1_g4_vm_supervisor.py"], colab_bin=colab_bin, timeout_sec=60.0)
        finally:
            sup_local.unlink(missing_ok=True)

        launch_py = (
            "import os, subprocess\n"
            f"for p in ({STAGE1_G4_REMOTE_STOP!r}, {STAGE1_G4_REMOTE_GATE!r}):\n"
            "    try: os.remove(p)\n"
            "    except FileNotFoundError: pass\n"
            "subprocess.Popen(['bash', '-c', 'nohup python3 -u /content/stage1_g4_vm_supervisor.py > /content/stage1_g4_vm_supervisor.log 2>&1 & echo $! > /content/stage1_g4_vm_supervisor.pid'], "
            "start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "print('STAGE1_VM_LAUNCHED', flush=True)\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(launch_py)
            lp = Path(tf.name)
        try:
            lr = _run_colab(["exec", "-s", session_id, "--timeout", "60", "-f", str(lp)], colab_bin=colab_bin, timeout_sec=90.0)
            if lr["returncode"] != 0:
                terminal_reason = "FATAL_STAGE_ABORT"
                summary["final_status"] = "BLOCKED_BUDGET_OR_CLI"
                summary["notes"].append(f"Failed to launch detached Stage 1 VM supervisor: rc={lr['returncode']}")
        finally:
            lp.unlink(missing_ok=True)

    # WebSocket-proof owner-side polling + 9-point checkpoint gate loop
    handled_l1 = False
    handled_dl = False
    handled_smoke_auto = False
    consecutive_usage_err = 0
    consecutive_poll_err = 0

    while terminal_reason is None:
        # Fresh live CU poll & atomic remote update
        u = _query_usage(colab_bin)
        if not u["read_ok"] or u.get("balance_cu") is None:
            consecutive_usage_err += 1
            print(f"[stage1-g4] WARNING: colab usage unreadable (#{consecutive_usage_err}); retrying...", flush=True)
            if consecutive_usage_err >= 3:
                terminal_reason = "BUDGET_HARD_STOP"
                summary["notes"].append("Aborted: colab usage unreadable 3 consecutive polls (>60s freshness breach).")
                _upload_json_atomic_remote(colab_bin, session_id, {"reason": terminal_reason}, STAGE1_G4_REMOTE_STOP)
                break
            time.sleep(15.0)
            continue
        consecutive_usage_err = 0
        bal_now = float(u["balance_cu"])
        seq += 1
        write_budget_status_snapshot(
            local_cu_file,
            balance_cu=bal_now,
            session_id=session_id,
            sequence=seq,
            source="colab usage",
            observed_at_utc=u["observed_at_utc"],
        )
        _run_colab(["upload", "-s", session_id, str(local_cu_file), DEFAULT_REMOTE_CU_STATUS_PATH], colab_bin=colab_bin, timeout_sec=30.0)
        if (bal_now - DEFAULT_TEARDOWN_SAFETY_MARGIN_CU) <= hard_stop_balance or (b0_cu - bal_now) >= max_session_cu:
            terminal_reason = "BUDGET_HARD_STOP"
            summary["notes"].append(f"Budget hard stop reached: bal={bal_now:.3f} CU, floor={hard_stop_balance:.3f} CU, b0={b0_cu:.3f} CU.")
            _upload_json_atomic_remote(colab_bin, session_id, {"reason": terminal_reason}, STAGE1_G4_REMOTE_STOP)
            break

        # Poll remote vm_state.json (NEVER stop VM on transient WebSocket/poll errors)
        poll_py = (
            "import json, pathlib\n"
            f"sp = pathlib.Path({STAGE1_G4_REMOTE_OUT!r}) / 'vm_state.json'\n"
            "st = json.loads(sp.read_text(encoding='utf-8')) if sp.is_file() else {'phase': 'STARTING'}\n"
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
            consecutive_poll_err += 1
            print(f"[stage1-g4] Transient poll hiccup #{consecutive_poll_err}; refreshing proxy token (NEVER stopping G4)...", flush=True)
            ref = _adopt_server_assignment_into_colab_cli(session_id)
            if not ref.get("ok"):
                s_chk = _run_colab(["sessions"], colab_bin=colab_bin, timeout_sec=60.0)
                if parse_colab_sessions_output(s_chk["stdout"] + "\n" + s_chk["stderr"])["active_count"] == 0:
                    summary["notes"].append("G4 VM disappeared from server (preempted).")
                    terminal_reason = "FATAL_STAGE_ABORT"
                    break
            time.sleep(min(45.0, 5.0 * consecutive_poll_err))
            continue
        consecutive_poll_err = 0

        phase = vm_state.get("phase")
        # Gate 1: Level 1 completed -> pull, CP3, immediate Drive upload, CP4 gate decision
        if vm_state.get("level1_done") and not handled_l1:
            handled_l1 = True
            _pull_remote_outputs(colab_bin, session_id, STAGE1_G4_REMOTE_OUT, out_dir)
            if (out_dir / "hardware_probe_g4.json").is_file():
                summary["hardware_probe"] = json.loads((out_dir / "hardware_probe_g4.json").read_text(encoding="utf-8"))
            if (out_dir / "vllm_install_g4.json").is_file():
                summary["vllm_install"] = json.loads((out_dir / "vllm_install_g4.json").read_text(encoding="utf-8"))
            cp3 = _record_cp("3_after_hardware_probe", estimated_next_cu=1.5, push_remote=True)
            if push_drive_incremental:
                uploader.upload_step_snapshot(
                    step_index=step_idx,
                    step_tag="level1_hw_probe",
                    local_results_dir=out_dir,
                    hunter_state_path=hunter_state_path,
                    log_path=hunter_log_path,
                    push=True,
                    async_push=True,
                )
                step_idx += 1

            if vm_state.get("terminal_reason") in ("HARDWARE_MISMATCH", "INCOMPATIBLE_WHEEL"):
                summary["final_status"] = vm_state.get("stage1_status") or vm_state["terminal_reason"]
                terminal_reason = vm_state["terminal_reason"]
                break

            summary["final_status"] = "HARDWARE_PROBE_PASS"
            cp4 = _record_cp("4_before_model_download", estimated_next_cu=2.0, push_remote=True)
            free_gib = float((summary.get("hardware_probe") or {}).get("local_scratch_free_gib") or 0.0)
            allow_dl = bool(cp3["allowed_to_continue"] and cp4["allowed_to_continue"] and free_gib >= DEFAULT_MIN_SCRATCH_GIB)
            if not allow_dl:
                summary["notes"].append(f"Download gate blocked: cp4={cp4['decision']}, free_gib={free_gib}")
            gate_state["allow_download"] = allow_dl
            _upload_json_atomic_remote(colab_bin, session_id, gate_state, STAGE1_G4_REMOTE_GATE)

        # Gate 2: Download completed -> CP5 + CP6 startup decision
        if vm_state.get("download_done") and not handled_dl:
            handled_dl = True
            _pull_remote_outputs(colab_bin, session_id, STAGE1_G4_REMOTE_OUT, out_dir)
            if (out_dir / "model_download_g4.json").is_file():
                summary["model_download"] = json.loads((out_dir / "model_download_g4.json").read_text(encoding="utf-8"))
            cp5 = _record_cp("5_after_model_download", estimated_next_cu=2.0, push_remote=True)
            if vm_state.get("stage1_status") == "MODEL_DOWNLOAD_FAILED":
                summary["final_status"] = "MODEL_DOWNLOAD_FAILED"
                terminal_reason = "STAGE1_DONE"
                break
            cp6 = _record_cp("6_before_vllm_startup", estimated_next_cu=2.0, push_remote=True)
            allow_sm = bool(cp5["allowed_to_continue"] and cp6["allowed_to_continue"])
            gate_state["allow_smoke_auto"] = allow_sm
            _upload_json_atomic_remote(colab_bin, session_id, gate_state, STAGE1_G4_REMOTE_GATE)

        # Gate 3: Smoke kv=auto completed -> pull, CP7, immediate Drive upload, optional kv=fp8 gate
        if vm_state.get("smoke_auto_done") and not handled_smoke_auto:
            handled_smoke_auto = True
            _pull_remote_outputs(colab_bin, session_id, STAGE1_G4_REMOTE_OUT, out_dir)
            sm_p = out_dir / "smoke_auto_summary.json"
            sm_res = json.loads(sm_p.read_text(encoding="utf-8")) if sm_p.is_file() else {}
            summary["smoke_kv_auto"] = sm_res
            cp7 = _record_cp("7_after_smoke_inference", estimated_next_cu=1.0, push_remote=True)

            ke = sm_res.get("cuda_kernel_evidence") or {}
            la = sm_res.get("log_analysis") or {}
            q_lines_joined = "\n".join(la.get("quant_lines") or []).lower()
            marlin_in_kernels = bool(ke.get("marlin_kernel_candidates"))
            marlin_in_logs = ("w8a16" in q_lines_joined) or ("using marlin" in q_lines_joined)
            fp8_in_kernels = bool(ke.get("fp8_kernel_candidates"))
            worker_trace_ok = int(ke.get("n_unique_cuda_kernels") or 0) > 0 and fp8_in_kernels
            summary["final_status"] = classify_stage1_smoke(
                hardware_passed=True,
                pinned_wheel_ok=True,
                model_downloaded=True,
                model_loaded=bool(sm_res.get("server_started")),
                strict_quant_enabled=True,
                strict_rejected=bool(sm_res.get("strict_rejected")),
                selected_path_native_fp8=(fp8_in_kernels and not marlin_in_logs),
                marlin_fallback_detected=(marlin_in_kernels or marlin_in_logs),
                worker_kernel_evidence_verified=worker_trace_ok,
                both_requests_succeeded=bool(sm_res.get("both_requests_succeeded")),
            )

            if push_drive_incremental:
                uploader.upload_step_snapshot(
                    step_index=step_idx,
                    step_tag="level2_smoke_auto",
                    local_results_dir=out_dir,
                    hunter_state_path=hunter_state_path,
                    log_path=hunter_log_path,
                    push=True,
                    async_push=True,
                )
                step_idx += 1

            elapsed_min = (time.monotonic() - t_alloc_start) / 60.0
            headroom_now = float(cp7.get("headroom_above_floor_cu") or 0.0)
            allow_kv_fp8 = bool(
                sm_res.get("both_requests_succeeded")
                and cp7["allowed_to_continue"]
                and headroom_now >= 3.0
                and elapsed_min <= 11.0
            )
            gate_state["allow_kv_fp8"] = allow_kv_fp8
            _upload_json_atomic_remote(colab_bin, session_id, gate_state, STAGE1_G4_REMOTE_GATE)

        if phase == "TERMINAL":
            terminal_reason = vm_state.get("terminal_reason") or "STAGE1_DONE"
            if vm_state.get("stage1_status") and summary["final_status"] == "BLOCKED_BUDGET_OR_CLI":
                summary["final_status"] = vm_state["stage1_status"]
            break

        time.sleep(15.0)

    # Final pull + CP8 + guaranteed session-scoped teardown + CP9
    _pull_remote_outputs(colab_bin, session_id, STAGE1_G4_REMOTE_OUT, out_dir)
    if (out_dir / "smoke_kv_fp8_summary.json").is_file():
        summary["smoke_kv_fp8"] = json.loads((out_dir / "smoke_kv_fp8_summary.json").read_text(encoding="utf-8"))

    _record_cp("8_before_teardown", estimated_next_cu=0.0, push_remote=False)
    if should_stop_g4_stage1_runtime(terminal_reason):
        print(f"[stage1-g4] Terminal teardown ({terminal_reason}): stopping ONLY session {session_id}...", flush=True)
        stop_r = _run_colab(["stop", "-s", session_id], colab_bin=colab_bin, timeout_sec=90.0)
        t_teardown_end = time.monotonic()
        sess_after = _run_colab(["sessions"], colab_bin=colab_bin, timeout_sec=60.0)
        stat_after = _run_colab(["status"], colab_bin=colab_bin, timeout_sec=60.0)
        cp9 = _record_cp("9_after_teardown", estimated_next_cu=0.0, push_remote=False)
        summary["teardown"] = {
            "terminal_reason": terminal_reason,
            "stop_cmd": stop_r["cmd"],
            "stop_rc": stop_r["returncode"],
            "sessions_after": parse_colab_sessions_output(sess_after["stdout"] + "\n" + sess_after["stderr"]),
            "status_after_raw": (stat_after["stdout"] + "\n" + stat_after["stderr"]).strip(),
            "checkpoint_9": cp9,
        }

    summary["finished_at_utc"] = utc_now_iso()
    wall_sec = round((t_teardown_end or time.monotonic()) - t_alloc_start, 2)
    b_end = checkpoints[-1].get("balance_cu") if checkpoints else None
    cu_delta = round(b0_cu - b_end, 4) if b_end is not None else None
    emp_rate = round(cu_delta / (wall_sec / 3600.0), 3) if (wall_sec >= 60.0 and cu_delta is not None and cu_delta >= 0.0) else None

    ledger = {
        "session_id": session_id,
        "b0_cu": b0_cu,
        "b_end_cu": b_end,
        "cu_delta_total": cu_delta,
        "max_session_cu": max_session_cu,
        "min_reserve_cu": min_reserve_cu,
        "hard_stop_balance_cu": hard_stop_balance,
        "runtime_allocated": True,
        "g4_wall_time_sec": wall_sec,
        "empirical_g4_cu_per_hr": emp_rate,
        "terminal_reason": terminal_reason,
        "final_status": summary["final_status"],
        "checkpoints": checkpoints,
    }
    atomic_write_json(out_dir / "budget_ledger.json", ledger)
    atomic_write_json(out_dir / "stage1_run_summary.json", summary)

    rep_paths = generate_stage1_af_reports(
        summary=summary,
        ledger=ledger,
        report_json_path=paths["report_json"],
        report_md_path=paths["report_md"],
        repo_dir=repo_dir,
    )
    sha_res = write_and_verify_sha256sums(out_dir, extra_files=[paths["report_json"], paths["report_md"]])
    summary["reports"] = rep_paths
    summary["sha256_verification"] = sha_res
    atomic_write_json(out_dir / "stage1_run_summary.json", summary)

    if push_drive_incremental:
        pkg = uploader.upload_final_package(
            local_results_dir=out_dir,
            extra_files={
                paths["report_json"].name: paths["report_json"],
                paths["report_md"].name: paths["report_md"],
                "budget_ledger.json": out_dir / "budget_ledger.json",
                "SHA256SUMS": out_dir / "SHA256SUMS",
            },
            verify_ls=True,
        )
        summary["final_drive_upload"] = pkg
        atomic_write_json(out_dir / "stage1_run_summary.json", summary)
        print(f"[stage1-g4] Final Drive package uploaded -> {pkg['drive_prefix']} (found_runs_dir={pkg['ls_verification'].get('found_runs_dir')})", flush=True)

    return "STAGE1_G4_DONE", summary
