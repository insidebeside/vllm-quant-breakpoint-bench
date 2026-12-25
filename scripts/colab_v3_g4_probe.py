#!/usr/bin/env python3
"""Stage 1 Bounded G4 Blackwell Probe & Strict FP8 W8A8 Smoke Runner + Owner-Side Colab Controller.

Implements:
- Fail-closed LiveBudgetGuard (no budget_guard=None, 60s max snapshot age, exact session_id,
  monotonic sequence, effective_floor = max(min_reserve_cu, B0 - max_session_cu)).
- Exact Blackwell SM 12.0 hardware gate (compute_cap == (12, 0), VRAM >= 90,000 MiB,
  NVIDIA RTX PRO 6000 Blackwell Server Edition).
- Explicit bounded modes: `probe-only`, `smoke-w8a8` (rejects `partial-bench` during Stage 1).
- Isolated HF_HOME cache safety (never evicts caches outside dedicated HF_HOME; fails safely on low disk).
- Owner-side Colab CLI controller (`--controller`) with COLAB_CLI_ASSIGN_RETRIES=0,
  COLAB_CLI_REQUEST_TIMEOUT=180, max 1 retry after 45s upon confirmed 0-session / 0-CU-delta failure,
  live background CU polling + atomic remote status updates, 9-point budget ledger, and guaranteed
  session-scoped `colab stop -s <session_id>` teardown.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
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
    HardwareVerificationError,
    LiveBudgetGuard,
    ensure_hf_disk_headroom,
    probe_and_verify_gpu,
    write_budget_status_snapshot,
)

ALLOWED_MODES = ("probe-only", "smoke-w8a8", "partial-bench")
STAGE1_ALLOWED_MODES = ("probe-only", "smoke-w8a8")

VALID_G4_STATUSES = (
    "BLOCKED_BUDGET_OR_CLI",
    "UNAVAILABLE_503",
    "HARDWARE_MISMATCH",
    "HARDWARE_PROBE_PASS",
    "INCOMPATIBLE_WHEEL",
    "MODEL_DOWNLOAD_FAILED",
    "MODEL_LOAD_FAILED",
    "STRICT_FP8_UNSUPPORTED",
    "W8A8_PATH_UNVERIFIED",
    "W8A8_SMOKE_PASS",
)

DEFAULT_TARGET_MODEL = "Qwen/Qwen3.8-27B-FP8"
DEFAULT_ISOLATED_HF_HOME = "/local-scratch/hf_cache_g4_probe_20261225"
DEFAULT_REMOTE_CU_STATUS_PATH = "/content/stage1_cu_status.json"
DEFAULT_MIN_SCRATCH_GIB = 65.0
DEFAULT_TEARDOWN_SAFETY_MARGIN_CU = 1.0


def compute_hard_stop_balance(b0: float, *, max_session_cu: float, min_reserve_cu: float) -> float:
    """Compute Stage 1 effective floor: max(min_reserve_cu, B0 - max_session_cu)."""
    return round(max(float(min_reserve_cu), float(b0) - float(max_session_cu)), 4)


def parse_colab_usage_output(text: str) -> dict[str, Any]:
    """Parse `colab usage` stdout into structured fields without guessing missing values."""
    bal_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text, re.IGNORECASE)
    rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", text, re.IGNORECASE)
    act_m = re.search(r"Active assignments:\s*([0-9]+)", text, re.IGNORECASE)
    return {
        "balance_cu": float(bal_m.group(1)) if bal_m else None,
        "usage_rate_cu_per_hr": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(act_m.group(1)) if act_m else None,
        "raw": text.strip(),
    }


def parse_colab_sessions_output(text: str) -> dict[str, Any]:
    """Parse `colab sessions` stdout into active session records."""
    stripped = text.strip()
    if not stripped or "no active sessions" in stripped.lower():
        return {"active_count": 0, "sessions": [], "raw": stripped}
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    sessions: list[str] = []
    for ln in lines:
        low = ln.lower()
        if low.startswith("[colab]") and "no active sessions" in low:
            return {"active_count": 0, "sessions": [], "raw": stripped}
        if set(ln) <= {"-", "=", "─", "━", " ", "|", "+", "╭", "╮", "╰", "╯", "│", "├", "┤", "┬", "┴", "┼"}:
            continue
        if low.startswith(("name ", "session ", "endpoint ")) or ("accelerator" in low and "endpoint" in low):
            continue
        sessions.append(ln)
    return {"active_count": len(sessions), "sessions": sessions, "raw": stripped}


def validate_stage1_args(args: argparse.Namespace) -> tuple[bool, str | None]:
    """Fail-closed validation of Stage 1 bounded runner arguments."""
    if not args.mode or args.mode not in ALLOWED_MODES:
        return (
            False,
            "REFUSED: explicit --mode is required (Stage 1 permits only: probe-only, smoke-w8a8).",
        )
    if args.mode == "partial-bench":
        return (
            False,
            "REFUSED: --mode partial-bench is rejected during Stage 1 and requires separate Stage 2 authorization.",
        )
    if args.output_dir is None:
        return False, "REFUSED: explicit --output-dir is required."
    if args.max_session_cu is None or args.max_session_cu <= 0 or args.max_session_cu > 10.0:
        return False, "REFUSED: --max-session-cu must be > 0 and <= 10.0 for Stage 1."
    if args.min_reserve_cu is None or args.min_reserve_cu < 135.0:
        return False, "REFUSED: --min-reserve-cu must be >= 135.0 for Stage 1."
    if not args.dry_run:
        if not args.session_id:
            return False, "REFUSED: explicit --session-id is required for live execution."
        if not args.controller and args.cu_status_file is None:
            return False, "REFUSED: --cu-status-file is required for live non-controller execution."
    return True, None


def classify_stage1_smoke(
    *,
    hardware_passed: bool,
    pinned_wheel_ok: bool,
    model_downloaded: bool,
    model_loaded: bool,
    strict_quant_enabled: bool,
    strict_rejected: bool,
    selected_path_native_fp8: bool,
    marlin_fallback_detected: bool,
    worker_kernel_evidence_verified: bool,
    both_requests_succeeded: bool,
) -> str:
    """Strict epistemic classification into the exact allowed Stage 1 G4 status enum."""
    if not hardware_passed:
        return "HARDWARE_MISMATCH"
    if not pinned_wheel_ok:
        return "INCOMPATIBLE_WHEEL"
    if not model_downloaded:
        return "MODEL_DOWNLOAD_FAILED"
    if strict_rejected:
        return "STRICT_FP8_UNSUPPORTED"
    if not model_loaded:
        return "MODEL_LOAD_FAILED"
    if not strict_quant_enabled or marlin_fallback_detected:
        return "STRICT_FP8_UNSUPPORTED"
    if (
        both_requests_succeeded
        and selected_path_native_fp8
        and worker_kernel_evidence_verified
    ):
        return "W8A8_SMOKE_PASS"
    return "W8A8_PATH_UNVERIFIED"


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "180"
    return env


def _run_colab_cmd(
    args: list[str],
    *,
    timeout_sec: float = 180.0,
    colab_bin: str = "colab",
    abort_event: threading.Event | None = None,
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
    timed_out = False
    aborted = False
    while True:
        if proc.poll() is not None:
            break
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
    out, err = proc.communicate()
    return {
        "cmd": [colab_bin, *args],
        "started_at_utc": started,
        "finished_at_utc": utc_now_iso(),
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "returncode": -1 if (timed_out or aborted) else int(proc.returncode or 0),
        "timed_out": timed_out,
        "aborted_by_budget_guard": aborted,
        "stdout": out or "",
        "stderr": err or "",
    }


def _extract_marked_json(stdout_text: str, marker: str = "__STAGE1_JSON__:") -> dict[str, Any] | None:
    for line in reversed(stdout_text.splitlines()):
        idx = line.find(marker)
        if idx >= 0:
            raw = line[idx + len(marker) :].strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                continue
    return None


def _build_remote_level1_probe_script() -> str:
    return r'''
import json, os, pathlib, platform, re, shutil, subprocess, sys, traceback

def _run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"rc": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}

result = {
    "probed_at_utc": None,
    "hostname": platform.node(),
    "python_version": sys.version,
    "python_executable": sys.executable,
    "nvidia_smi_csv": None,
    "nvidia_smi_text": None,
    "nvidia_smi_q_excerpt": None,
    "gpu_name": None,
    "vram_total_mib": None,
    "vram_total_gib": None,
    "compute_cap_smi": None,
    "driver_version": None,
    "cuda_driver_version": None,
    "torch_device_props": None,
    "free_h": _run(["free", "-h"]),
    "df_local_scratch": _run(["df", "-h", "/local-scratch"]),
    "df_content": _run(["df", "-h", "/content"]),
    "local_scratch_exists": os.path.isdir("/local-scratch"),
    "local_scratch_free_gib": None,
    "software": {},
    "pytorch_fp8_test": {},
    "triton_fp8_diagnostic": {},
    "tools": {
        "uv": shutil.which("uv"),
        "nsys": shutil.which("nsys"),
        "nvidia_smi": shutil.which("nvidia-smi"),
        "pip": shutil.which("pip"),
    },
}

from datetime import datetime, timezone
result["probed_at_utc"] = datetime.now(timezone.utc).isoformat()

if os.path.isdir("/local-scratch"):
    du = shutil.disk_usage("/local-scratch")
    result["local_scratch_free_gib"] = round(du.free / (1024**3), 3)
    result["local_scratch_total_gib"] = round(du.total / (1024**3), 3)

smi_csv = _run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current,power.draw,power.limit", "--format=csv,noheader,nounits"])
result["nvidia_smi_csv"] = smi_csv
if smi_csv["rc"] == 0 and smi_csv["stdout"].strip():
    parts = [p.strip() for p in smi_csv["stdout"].strip().splitlines()[0].split(",")]
    if len(parts) >= 4:
        result["gpu_name"] = parts[0]
        try:
            result["vram_total_mib"] = float(parts[1])
            result["vram_total_gib"] = round(float(parts[1]) / 1024.0, 3)
        except Exception:
            pass
        result["compute_cap_smi"] = parts[2]
        result["driver_version"] = parts[3]
    if len(parts) >= 8:
        result["pcie_gen"] = parts[4]
        result["pcie_width"] = parts[5]
        result["power_draw_w"] = parts[6]
        result["power_limit_w"] = parts[7]

smi_full = _run(["nvidia-smi"])
result["nvidia_smi_text"] = smi_full["stdout"][:4000]
m_cuda = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi_full["stdout"] or "")
if m_cuda:
    result["cuda_driver_version"] = m_cuda.group(1)

smi_q = _run(["nvidia-smi", "-q"])
result["nvidia_smi_q_excerpt"] = (smi_q["stdout"] or "")[:8000]

nvcc_res = _run(["nvcc", "--version"])
result["software"]["nvcc"] = nvcc_res["stdout"].strip() if nvcc_res["rc"] == 0 else None

for pkg in ("torch", "triton", "flashinfer", "vllm"):
    try:
        mod = __import__(pkg)
        result["software"][pkg] = getattr(mod, "__version__", "installed_no_version")
    except Exception as exc:
        result["software"][pkg] = f"unavailable:{type(exc).__name__}:{exc}"

try:
    import torch
    result["software"]["torch_cuda_version"] = torch.version.cuda
    result["software"]["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        result["torch_device_props"] = {
            "name": props.name,
            "major": int(props.major),
            "minor": int(props.minor),
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": int(props.total_memory),
            "total_memory_mib": round(props.total_memory / (1024**2), 2),
            "total_memory_gib": round(props.total_memory / (1024**3), 3),
            "multi_processor_count": int(props.multi_processor_count),
        }
        # Direct PyTorch FP8 capability tests
        fp8_res = {
            "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
            "has_float8_e5m2": hasattr(torch, "float8_e5m2"),
            "has_scaled_mm": hasattr(torch, "_scaled_mm"),
        }
        for dt_name in ("float8_e4m3fn", "float8_e5m2"):
            entry = {"ok": False, "classification": None, "error": None}
            if not hasattr(torch, dt_name) or not hasattr(torch, "_scaled_mm"):
                entry["classification"] = "unsupported_dtype_or_api"
            else:
                dt = getattr(torch, dt_name)
                try:
                    a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt)
                    # Column-major B required by cublasLt scaled_mm: shape (64, 32) with stride (1, 64)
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
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                except RuntimeError as exc:
                    msg = str(exc)
                    low = msg.lower()
                    if "compute capability" in low or "not supported" in low or "arch" in low:
                        entry["classification"] = "unsupported_hardware_instruction"
                    else:
                        entry["classification"] = "runtime_error"
                    entry["error"] = f"{type(exc).__name__}: {msg}"
                except Exception as exc:
                    entry["classification"] = "unexpected_error"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
            fp8_res[dt_name] = entry
        result["pytorch_fp8_test"] = fp8_res
except Exception as exc:
    result["torch_probe_error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1000:]}"

# Triton fp8e4nv diagnostic (for future Gemma 4 global_head_dim=512 work)
try:
    import torch
    import triton
    import triton.language as tl

    has_fp8e4nv = hasattr(tl, "float8e4nv")
    tdiag = {
        "triton_version": getattr(triton, "__version__", None),
        "has_tl_float8e4nv": has_fp8e4nv,
        "kernel_compile_and_run_ok": False,
        "error": None,
    }
    if has_fp8e4nv and torch.cuda.is_available():
        @triton.jit
        def _fp8_cast_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
            offs = tl.arange(0, BLOCK)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask)
            x_fp8 = x.to(tl.float8e4nv)
            y = x_fp8.to(tl.bfloat16)
            tl.store(y_ptr + offs, y, mask=mask)

        x_in = torch.randn(64, device="cuda", dtype=torch.bfloat16)
        y_out = torch.empty_like(x_in)
        _fp8_cast_kernel[(1,)](x_in, y_out, 64, BLOCK=64)
        torch.cuda.synchronize()
        tdiag["kernel_compile_and_run_ok"] = True
        tdiag["max_abs_diff"] = round(float((x_in - y_out).abs().max().item()), 6)
    result["triton_fp8_diagnostic"] = tdiag
except Exception as exc:
    result["triton_fp8_diagnostic"] = {
        "has_tl_float8e4nv": False,
        "kernel_compile_and_run_ok": False,
        "error": f"{type(exc).__name__}: {exc}",
    }

print("__STAGE1_JSON__:" + json.dumps(result), flush=True)
'''


def _build_remote_vllm_install_script() -> str:
    return r'''
import json, os, pathlib, shutil, subprocess, sys, time

t0 = time.monotonic()
venv_dir = pathlib.Path("/content/vllm_stage1_venv")
py_bin = venv_dir / "bin" / "python"
uv_bin = shutil.which("uv")
res = {
    "ok": False,
    "uv_bin": uv_bin,
    "venv_python": str(py_bin),
    "vllm_version": None,
    "torch_version": None,
    "torch_cuda_version": None,
    "triton_version": None,
    "flashinfer_version": None,
    "cuda_arch_list": None,
    "elapsed_sec": None,
    "error": None,
    "install_stderr_tail": "",
}
try:
    if not uv_bin:
        raise RuntimeError("uv binary not found on remote VM")
    if not py_bin.exists():
        p_venv = subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_dir)], capture_output=True, text=True, check=False)
        if p_venv.returncode != 0:
            raise RuntimeError(f"uv venv failed: {p_venv.stderr[-1500:]}")
    req = pathlib.Path("/content/stage1_requirements-worker.txt")
    lock = pathlib.Path("/content/stage1_requirements-worker-lock.txt")
    cmd = [
        uv_bin, "pip", "install", "--python", str(py_bin),
        "--only-binary", "vllm,torch,triton,flashinfer-python",
        "-r", str(req),
    ]
    if lock.is_file():
        cmd.extend(["--constraint", str(lock)])
    p_inst = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if p_inst.returncode != 0:
        res["install_stderr_tail"] = (p_inst.stderr or p_inst.stdout)[-2500:]
        raise RuntimeError(f"pinned vllm==0.35.0 install failed (rc={p_inst.returncode})")

    check_code = r"""
import json, torch, vllm
out = {
    "vllm_version": getattr(vllm, "__version__", None),
    "torch_version": getattr(torch, "__version__", None),
    "torch_cuda_version": torch.version.cuda,
    "cuda_available": bool(torch.cuda.is_available()),
    "cuda_arch_list": torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else None,
}
for pkg in ("triton", "flashinfer"):
    try:
        m = __import__(pkg)
        out[f"{pkg}_version"] = getattr(m, "__version__", "installed")
    except Exception as exc:
        out[f"{pkg}_version"] = f"unavailable:{type(exc).__name__}"
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    out["device_cc"] = f"{props.major}.{props.minor}"
    # Verify basic CUDA tensor allocation works on this SM12.0 GPU with the installed PyTorch wheel
    t = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    out["cuda_matmul_ok"] = bool((t @ t).sum().item() > 0)
print(json.dumps(out))
"""
    p_chk = subprocess.run([str(py_bin), "-c", check_code], capture_output=True, text=True, timeout=120, check=False)
    if p_chk.returncode != 0:
        res["install_stderr_tail"] = (p_chk.stderr or p_chk.stdout)[-2500:]
        raise RuntimeError(f"vllm==0.35.0 import/CUDA verification failed (rc={p_chk.returncode})")
    chk = json.loads(p_chk.stdout.strip().splitlines()[-1])
    res.update(chk)
    if res.get("vllm_version") != "0.35.0":
        raise RuntimeError(f"Expected pinned vllm==0.35.0, got {res.get('vllm_version')!r}")
    if not chk.get("cuda_available") or not chk.get("cuda_matmul_ok"):
        raise RuntimeError("Installed torch wheel cannot execute CUDA matmul on SM12.0")
    res["ok"] = True
except Exception as exc:
    res["error"] = f"{type(exc).__name__}: {exc}"
res["elapsed_sec"] = round(time.monotonic() - t0, 2)
print("__STAGE1_JSON__:" + json.dumps(res), flush=True)
'''


def _build_remote_download_script(
    model_repo: str,
    expected_sha: str,
    isolated_hf_home: str,
    min_free_gib: float,
    cu_status_remote: str,
    session_id: str,
    min_reserve_cu: float,
    max_session_cu: float,
    b0: float,
) -> str:
    return f'''
import json, os, pathlib, shutil, subprocess, sys, time

os.environ["HF_HOME"] = {isolated_hf_home!r}
os.makedirs({isolated_hf_home!r}, exist_ok=True)

res = {{
    "ok": False,
    "model_repo": {model_repo!r},
    "expected_sha": {expected_sha!r},
    "hf_home": {isolated_hf_home!r},
    "free_before_gib": None,
    "free_after_gib": None,
    "resolved_snapshot_dir": None,
    "config_quantization": None,
    "safetensor_files": 0,
    "total_downloaded_gib": None,
    "elapsed_sec": None,
    "error": None,
}}
t0 = time.monotonic()
try:
    # Verify remote live budget status file first (fail-closed)
    cu_p = pathlib.Path({cu_status_remote!r})
    if not cu_p.is_file():
        raise RuntimeError("Remote live CU status file missing; refusing model download")
    snap = json.loads(cu_p.read_text(encoding="utf-8"))
    if snap.get("session_id") != {session_id!r}:
        raise RuntimeError(f"Session ID mismatch in CU status file: {{snap.get('session_id')!r}}")
    bal = float(snap["balance_cu"])
    eff_floor = max({min_reserve_cu!r}, {b0!r} - {max_session_cu!r})
    if bal <= eff_floor + 1.0:
        raise RuntimeError(f"Insufficient CU balance {{bal}} vs floor {{eff_floor}}")

    du = shutil.disk_usage({isolated_hf_home!r})
    free_before = du.free / (1024**3)
    res["free_before_gib"] = round(free_before, 3)
    if free_before < {min_free_gib!r}:
        raise RuntimeError(f"Insufficient scratch disk: free {{free_before:.2f}} GiB < required {min_free_gib:.2f} GiB (isolated cache; refusing eviction)")

    py_bin = "/content/vllm_stage1_venv/bin/python"
    dl_code = r"""
import json, os, pathlib
from huggingface_hub import HfApi, snapshot_download

repo = os.environ["STAGE1_REPO"]
rev = os.environ["STAGE1_REV"]
api = HfApi()
info = api.model_info(repo_id=repo, revision=rev)
if info.sha != rev:
    raise RuntimeError(f"Revision SHA mismatch: expected {{rev}}, got {{info.sha}}")
local_dir = snapshot_download(repo_id=repo, revision=rev)
p = pathlib.Path(local_dir)
cfg_path = p / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {{}}
st_files = list(p.glob("*.safetensors"))
total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
print(json.dumps({{
    "resolved_snapshot_dir": str(p),
    "verified_sha": info.sha,
    "safetensor_files": len(st_files),
    "total_downloaded_gib": round(total_bytes / (1024**3), 3),
    "config_quantization": cfg.get("quantization_config"),
    "architectures": cfg.get("architectures"),
}}))
"""
    env = os.environ.copy()
    env["HF_HOME"] = {isolated_hf_home!r}
    env["STAGE1_REPO"] = {model_repo!r}
    env["STAGE1_REV"] = {expected_sha!r}
    proc = subprocess.run([py_bin, "-c", dl_code], env=env, capture_output=True, text=True, timeout=600, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"snapshot_download failed (rc={{proc.returncode}}): {{(proc.stderr or proc.stdout)[-2000:]}}")
    meta = json.loads(proc.stdout.strip().splitlines()[-1])
    res.update(meta)
    du_after = shutil.disk_usage({isolated_hf_home!r})
    res["free_after_gib"] = round(du_after.free / (1024**3), 3)
    res["ok"] = True
except Exception as exc:
    res["error"] = f"{{type(exc).__name__}}: {{exc}}"
res["elapsed_sec"] = round(time.monotonic() - t0, 2)
print("__STAGE1_JSON__:" + json.dumps(res), flush=True)
'''


def _build_remote_smoke_script(
    model_repo: str,
    expected_sha: str,
    isolated_hf_home: str,
    kv_cache_dtype: str,
    startup_log_remote: str,
    trace_dir_remote: str,
    cu_status_remote: str,
    session_id: str,
    min_reserve_cu: float,
    max_session_cu: float,
    b0: float,
    port: int = 8000,
) -> str:
    return f'''
import gzip, json, os, pathlib, re, shutil, signal, subprocess, sys, time
from collections import defaultdict

os.environ["HF_HOME"] = {isolated_hf_home!r}
os.makedirs({trace_dir_remote!r}, exist_ok=True)

res = {{
    "kv_cache_dtype": {kv_cache_dtype!r},
    "model_repo": {model_repo!r},
    "revision": {expected_sha!r},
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

def _check_remote_cu():
    cu_p = pathlib.Path({cu_status_remote!r})
    if not cu_p.is_file():
        raise RuntimeError("Remote live CU status file missing")
    snap = json.loads(cu_p.read_text(encoding="utf-8"))
    if snap.get("session_id") != {session_id!r}:
        raise RuntimeError("Session ID mismatch in remote CU status file")
    bal = float(snap["balance_cu"])
    eff_floor = max({min_reserve_cu!r}, {b0!r} - {max_session_cu!r})
    if bal <= eff_floor + 1.0:
        raise RuntimeError(f"Budget floor approached: {{bal}} <= {{eff_floor + 1.0}}")
    return bal

py_bin = "/content/vllm_stage1_venv/bin/python"
env = os.environ.copy()
env["HF_HOME"] = {isolated_hf_home!r}
env["VLLM_STRICT_QUANT_SCHEME"] = "1"
env["VLLM_LOGGING_LEVEL"] = "DEBUG"
env["VLLM_TORCH_PROFILER_DIR"] = {trace_dir_remote!r}
env["VLLM_TORCH_PROFILER_WITH_STACK"] = "0"
env["VLLM_TORCH_PROFILER_RECORD_SHAPES"] = "0"
env["PATH"] = "/content/vllm_stage1_venv/bin:" + env.get("PATH", "")

vllm_cmd = [
    py_bin, "-m", "vllm.entrypoints.openai.api_server",
    "--model", {model_repo!r},
    "--revision", {expected_sha!r},
    "--kv-cache-dtype", {kv_cache_dtype!r},
    "--max-model-len", "4096",
    "--max-num-seqs", "4",
    "--gpu-memory-utilization", "0.85",
    "--enforce-eager",
    "--host", "127.0.0.1",
    "--port", str({port!r}),
]

proc = None
log_fh = None
t_start = time.monotonic()
try:
    _check_remote_cu()
    log_fh = open({startup_log_remote!r}, "w", encoding="utf-8")
    proc = subprocess.Popen(
        vllm_cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    res["server_pid"] = proc.pid

    # Poll /health up to 360s
    import urllib.request
    ready = False
    while time.monotonic() - t_start < 360.0:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3.0) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2.0)

    res["startup_elapsed_sec"] = round(time.monotonic() - t_start, 2)
    res["server_started"] = ready

    # Discover worker process tree PIDs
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
        # Start worker-process PyTorch profiler via vLLM HTTP endpoint
        prof_start_status = None
        prof_stop_status = None
        try:
            req_s = urllib.request.Request(f"http://127.0.0.1:{port}/start_profile", method="POST", data=b"")
            with urllib.request.urlopen(req_s, timeout=30.0) as r:
                prof_start_status = r.status
        except Exception as exc:
            prof_start_status = f"error:{{type(exc).__name__}}:{{exc}}"

        prompts = [
            "Reply with the single word OK.",
            "What is 2 + 2? Answer with a single digit.",
        ]
        req_results = []
        for idx, prompt_text in enumerate(prompts, start=1):
            payload = json.dumps({{
                "model": {model_repo!r},
                "messages": [{{"role": "user", "content": prompt_text}}],
                "max_tokens": 32,
                "temperature": 0.0,
                "seed": 42,
                "chat_template_kwargs": {{"enable_thinking": False}},
            }}).encode("utf-8")
            t_req = time.monotonic()
            r_entry = {{"request_index": idx, "prompt": prompt_text, "ok": False}}
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=payload,
                    headers={{"Content-Type": "application/json"}},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    r_entry["http_status"] = resp.status
                    r_entry["elapsed_ms"] = round((time.monotonic() - t_req) * 1000.0, 2)
                    choice = (body.get("choices") or [{{}}])[0]
                    r_entry["content"] = (choice.get("message") or {{}}).get("content")
                    r_entry["finish_reason"] = choice.get("finish_reason")
                    r_entry["usage"] = body.get("usage")
                    r_entry["ok"] = resp.status == 200 and bool(choice)
            except Exception as exc:
                r_entry["elapsed_ms"] = round((time.monotonic() - t_req) * 1000.0, 2)
                r_entry["error"] = f"{{type(exc).__name__}}: {{exc}}"
            req_results.append(r_entry)

        try:
            req_e = urllib.request.Request(f"http://127.0.0.1:{port}/stop_profile", method="POST", data=b"")
            with urllib.request.urlopen(req_e, timeout=60.0) as r:
                prof_stop_status = r.status
            time.sleep(3.0)
        except Exception as exc:
            prof_stop_status = f"error:{{type(exc).__name__}}:{{exc}}"

        res["requests"] = req_results
        res["both_requests_succeeded"] = len(req_results) == 2 and all(r.get("ok") for r in req_results)

        # Parse worker-level CUDA kernel trace files emitted by vLLM GPU worker
        trace_files = sorted(
            [p for p in pathlib.Path({trace_dir_remote!r}).rglob("*") if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz"))]
        )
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
                    ph = ev.get("ph")
                    if ph == "X" and ("kernel" in cat or "gpu" in cat):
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
            {{
                "name": name,
                "total_ms": round(dur / 1000.0, 4),
                "pct": round((dur / total_us) * 100.0, 2) if total_us > 0 else 0.0,
                "instances": kern_cnt[name],
            }}
            for name, dur in sorted_k[:40]
        ]
        fp8_gemm_kernels = [
            k["name"] for k in top_k
            if any(tok in k["name"].lower() for tok in ("fp8", "e4m3", "scaled_mm", "cutlass_fp8", "deepgemm", "f8f8", "qqq", "nvjet"))
            and "marlin" not in k["name"].lower()
        ]
        marlin_kernels = [k["name"] for k in top_k if "marlin" in k["name"].lower()]
        res["cuda_kernel_evidence"] = {{
            "tracer": "vllm_worker_torch_profiler",
            "start_profile_status": prof_start_status,
            "stop_profile_status": prof_stop_status,
            "trace_files": [str(p.name) for p in trace_files],
            "trace_pids": sorted(trace_pids),
            "n_unique_cuda_kernels": len(kern_dur_us),
            "total_cuda_kernel_ms": round(total_us / 1000.0, 4),
            "fp8_kernel_candidates": fp8_gemm_kernels[:15],
            "marlin_kernel_candidates": marlin_kernels[:15],
            "top_kernels": top_k,
        }}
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

# Analyze startup log
log_text = ""
if pathlib.Path({startup_log_remote!r}).is_file():
    log_text = pathlib.Path({startup_log_remote!r}).read_text(encoding="utf-8", errors="replace")

lines = log_text.splitlines()
matched_lines = {{
    "quant_lines": [ln for ln in lines if any(k in ln.lower() for k in ("quant", "fp8", "marlin", "cutlass", "deepgemm", "scaled_mm", "strict"))][:60],
    "attn_lines": [ln for ln in lines if any(k in ln.lower() for k in ("attention backend", "flashinfer", "flashattention", "triton_attn", "kv_cache_dtype"))][:40],
    "fallback_warnings": [ln for ln in lines if any(k in ln.lower() for k in ("fallback", "marlin", "w8a16", "not supported", "unsupported", "strict_quant"))][:40],
    "error_tail": lines[-60:],
}}
low_log = log_text.lower()
strict_rejected = (not res["server_started"]) and any(
    tok in low_log for tok in ("vllm_strict_quant_scheme", "strict quant", "fp8", "not supported on", "marlin", "unsupported quantization")
)
res["strict_rejected"] = strict_rejected
res["log_analysis"] = matched_lines
print("__STAGE1_JSON__:" + json.dumps(res), flush=True)
'''


class OwnerLiveBudgetController:
    """Owner-side controller querying `colab usage`, enforcing Stage 1 limits, and pushing atomic snapshots."""

    def __init__(
        self,
        *,
        session_id: str,
        max_session_cu: float,
        min_reserve_cu: float,
        local_status_file: Path,
        remote_status_path: str = DEFAULT_REMOTE_CU_STATUS_PATH,
        colab_bin: str = "colab",
        poll_interval_sec: float = 25.0,
        teardown_margin_cu: float = DEFAULT_TEARDOWN_SAFETY_MARGIN_CU,
    ) -> None:
        self.session_id = session_id
        self.max_session_cu = max_session_cu
        self.min_reserve_cu = min_reserve_cu
        self.local_status_file = local_status_file
        self.remote_status_path = remote_status_path
        self.colab_bin = colab_bin
        self.poll_interval_sec = poll_interval_sec
        self.teardown_margin_cu = teardown_margin_cu

        self.b0: float | None = None
        self.hard_stop_balance: float | None = None
        self.sequence: int = 0
        self.checkpoints: list[dict[str, Any]] = []
        self.abort_event = threading.Event()
        self.abort_reason: str | None = None
        self._stop_monitor = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._runtime_active = False
        self._guard: LiveBudgetGuard | None = None

    def query_live_usage(self) -> dict[str, Any]:
        res = _run_colab_cmd(["usage"], timeout_sec=60.0, colab_bin=self.colab_bin)
        parsed = parse_colab_usage_output(res["stdout"] + "\n" + res["stderr"])
        parsed["returncode"] = res["returncode"]
        parsed["observed_at_utc"] = res["finished_at_utc"]
        parsed["read_ok"] = res["returncode"] == 0 and parsed["balance_cu"] is not None
        return parsed

    def record_checkpoint(
        self,
        name: str,
        *,
        estimated_next_cu: float = 0.0,
        push_to_remote: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            u = self.query_live_usage()
            bal = u.get("balance_cu")
            ts = u["observed_at_utc"]
            if self.b0 is None and bal is not None:
                self.b0 = bal
                self.hard_stop_balance = compute_hard_stop_balance(
                    self.b0,
                    max_session_cu=self.max_session_cu,
                    min_reserve_cu=self.min_reserve_cu,
                )
                self._guard = LiveBudgetGuard(
                    min_reserve_cu=self.min_reserve_cu,
                    safety_buffer_cu=self.teardown_margin_cu,
                    status_file=self.local_status_file,
                    max_session_cu=self.max_session_cu,
                    initial_balance_cu=self.b0,
                    expected_session_id=self.session_id,
                )

            delta = round(self.b0 - bal, 4) if (self.b0 is not None and bal is not None) else None
            headroom_floor = (
                round(bal - self.hard_stop_balance, 4)
                if (bal is not None and self.hard_stop_balance is not None)
                else None
            )
            headroom_cap = (
                round(self.max_session_cu - delta, 4)
                if delta is not None
                else None
            )

            decision = "OK"
            allowed = False
            if not u["read_ok"] or bal is None:
                decision = "ABORT_UNREADABLE_BALANCE"
                self.abort_reason = f"checkpoint={name}: unreadable balance (rc={u['returncode']})"
                self.abort_event.set()
            else:
                self.sequence += 1
                write_budget_status_snapshot(
                    self.local_status_file,
                    balance_cu=bal,
                    session_id=self.session_id,
                    sequence=self.sequence,
                    source="colab usage",
                    observed_at_utc=ts,
                )
                if push_to_remote and self._runtime_active:
                    up = _run_colab_cmd(
                        ["upload", "-s", self.session_id, str(self.local_status_file), self.remote_status_path],
                        timeout_sec=45.0,
                        colab_bin=self.colab_bin,
                    )
                    if up["returncode"] != 0:
                        note = (note + f" | remote_status_upload_failed(rc={up['returncode']})").strip(" |")

                assert self._guard is not None
                allowed, guard_snap = self._guard.check_can_continue(name, estimated_step_cu=estimated_next_cu)
                if not allowed and name not in ("before_teardown", "after_teardown"):
                    decision = f"BLOCKED:{guard_snap.get('reason')}"
                elif name in ("before_teardown", "after_teardown"):
                    decision = "TEARDOWN_ACCOUNTING"

            entry = {
                "checkpoint": name,
                "timestamp_utc": ts,
                "balance_cu": bal,
                "delta_from_b0_cu": delta,
                "usage_rate_cu_per_hr": u.get("usage_rate_cu_per_hr"),
                "active_assignments": u.get("active_assignments"),
                "hard_stop_balance_cu": self.hard_stop_balance,
                "headroom_above_floor_cu": headroom_floor,
                "headroom_under_session_cap_cu": headroom_cap,
                "estimated_next_cu": estimated_next_cu,
                "sequence": self.sequence,
                "cli_returncode": u["returncode"],
                "allowed_to_continue": allowed,
                "decision": decision,
                "note": note,
            }
            self.checkpoints.append(entry)
            return entry

    def start_background_monitor(self) -> None:
        self._runtime_active = True
        self._stop_monitor.clear()

        def _loop() -> None:
            while not self._stop_monitor.wait(self.poll_interval_sec):
                if not self._runtime_active:
                    break
                with self._lock:
                    u = self.query_live_usage()
                    bal = u.get("balance_cu")
                    if not u["read_ok"] or bal is None:
                        self.abort_reason = "background_monitor: unreadable CU balance"
                        self.abort_event.set()
                        break
                    self.sequence += 1
                    write_budget_status_snapshot(
                        self.local_status_file,
                        balance_cu=bal,
                        session_id=self.session_id,
                        sequence=self.sequence,
                        source="colab usage",
                        observed_at_utc=u["observed_at_utc"],
                    )
                    _run_colab_cmd(
                        ["upload", "-s", self.session_id, str(self.local_status_file), self.remote_status_path],
                        timeout_sec=30.0,
                        colab_bin=self.colab_bin,
                    )
                    if self.hard_stop_balance is not None and (bal - self.teardown_margin_cu) <= self.hard_stop_balance:
                        self.abort_reason = (
                            f"background_monitor: balance {bal:.3f} CU approaching hard stop {self.hard_stop_balance:.3f} CU"
                        )
                        self.abort_event.set()
                        break

        self._monitor_thread = threading.Thread(target=_loop, name="stage1-cu-monitor", daemon=True)
        self._monitor_thread.start()

    def stop_background_monitor(self) -> None:
        self._runtime_active = False
        self._stop_monitor.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=5.0)


def run_stage1_controller(args: argparse.Namespace) -> int:
    """Execute Phases 3 & 4 under strict Stage 1 safety, budget, and teardown invariants."""
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    local_status_file = args.cu_status_file or (out_dir / ".live_cu_status.json")

    # Resolve exact pinned SHA from reports/model_registry.json
    reg_path = args.repo_dir / "reports" / "model_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    model_entry = next((m for m in reg.get("models", []) if m.get("repo_id") == args.model_repo), None)
    pinned_sha = model_entry.get("sha") if model_entry else None
    if not pinned_sha or len(pinned_sha) != 40:
        print(f"[stage1] ERROR: missing 40-char pinned SHA for {args.model_repo} in {reg_path}", file=sys.stderr)
        return 2

    controller = OwnerLiveBudgetController(
        session_id=args.session_id,
        max_session_cu=args.max_session_cu,
        min_reserve_cu=args.min_reserve_cu,
        local_status_file=local_status_file,
        colab_bin=args.colab_bin,
    )

    result_summary: dict[str, Any] = {
        "started_at_utc": utc_now_iso(),
        "finished_at_utc": None,
        "mode": args.mode,
        "session_id": args.session_id,
        "target_gpu": G4_TARGET_GPU_NAME,
        "target_compute_cap": "12.0",
        "target_model": args.model_repo,
        "pinned_model_sha": pinned_sha,
        "isolated_hf_home": args.isolated_hf_home,
        "max_session_cu": args.max_session_cu,
        "min_reserve_cu": args.min_reserve_cu,
        "b0_cu": None,
        "hard_stop_balance_cu": None,
        "final_status": "BLOCKED_BUDGET_OR_CLI",
        "preflight": {},
        "allocation_attempts": [],
        "hardware_probe": None,
        "vllm_install": None,
        "model_download": None,
        "smoke_kv_auto": None,
        "smoke_kv_fp8": None,
        "teardown": {},
        "notes": [],
    }

    runtime_allocated = False
    t_alloc_start: float | None = None
    t_teardown_end: float | None = None

    def _safe_stop_named_session() -> dict[str, Any]:
        """Session-scoped teardown ONLY (`colab stop -s <session_id>`, NEVER `--all`)."""
        stop_res = _run_colab_cmd(["stop", "-s", args.session_id], timeout_sec=90.0, colab_bin=args.colab_bin)
        sess_after = _run_colab_cmd(["sessions"], timeout_sec=60.0, colab_bin=args.colab_bin)
        stat_after = _run_colab_cmd(["status"], timeout_sec=60.0, colab_bin=args.colab_bin)
        return {
            "stop_cmd": stop_res["cmd"],
            "stop_rc": stop_res["returncode"],
            "stop_stdout": stop_res["stdout"].strip(),
            "stop_stderr": stop_res["stderr"].strip(),
            "sessions_after": parse_colab_sessions_output(sess_after["stdout"] + "\n" + sess_after["stderr"]),
            "status_after_raw": (stat_after["stdout"] + "\n" + stat_after["stderr"]).strip(),
        }

    def _handle_signal(signum: int, _frame: Any) -> None:
        controller.abort_reason = f"signal:{signum}"
        controller.abort_event.set()
        if runtime_allocated:
            _safe_stop_named_session()
        raise SystemExit(130)

    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    try:
        # 3.1 + 3.3 Preflight
        sess_pre = _run_colab_cmd(["sessions"], timeout_sec=60.0, colab_bin=args.colab_bin)
        stat_pre = _run_colab_cmd(["status"], timeout_sec=60.0, colab_bin=args.colab_bin)
        sess_parsed = parse_colab_sessions_output(sess_pre["stdout"] + "\n" + sess_pre["stderr"])
        cp1 = controller.record_checkpoint("1_before_allocation", estimated_next_cu=1.0)
        result_summary["b0_cu"] = controller.b0
        result_summary["hard_stop_balance_cu"] = controller.hard_stop_balance
        result_summary["preflight"] = {
            "colab_sessions": sess_parsed,
            "colab_sessions_rc": sess_pre["returncode"],
            "colab_status_raw": (stat_pre["stdout"] + "\n" + stat_pre["stderr"]).strip(),
            "colab_status_rc": stat_pre["returncode"],
            "checkpoint_1": cp1,
        }

        if sess_pre["returncode"] != 0:
            result_summary["final_status"] = "BLOCKED_BUDGET_OR_CLI"
            result_summary["notes"].append(f"colab sessions failed rc={sess_pre['returncode']}")
            return 2
        if sess_parsed["active_count"] > 0:
            result_summary["final_status"] = "BLOCKED_BUDGET_OR_CLI"
            result_summary["notes"].append(
                f"Preflight blocked: {sess_parsed['active_count']} active server-side session(s) already exist; refusing to disturb or allocate."
            )
            return 2
        if not cp1["allowed_to_continue"]:
            result_summary["final_status"] = "BLOCKED_BUDGET_OR_CLI"
            result_summary["notes"].append(f"Preflight budget blocked: {cp1['decision']}")
            return 2

        # 3.4 Controlled allocation (1 initial attempt + at most 1 explicit retry after 45s)
        for attempt_idx in (1, 2):
            print(f"[stage1] Allocation attempt {attempt_idx} for {args.session_id} (--gpu G4)...", flush=True)
            alloc = _run_colab_cmd(
                ["new", "-s", args.session_id, "--gpu", "G4"],
                timeout_sec=180.0,
                colab_bin=args.colab_bin,
            )
            sess_chk = _run_colab_cmd(["sessions"], timeout_sec=60.0, colab_bin=args.colab_bin)
            sess_chk_parsed = parse_colab_sessions_output(sess_chk["stdout"] + "\n" + sess_chk["stderr"])
            usage_chk = controller.query_live_usage()
            cu_delta = (
                round(controller.b0 - usage_chk["balance_cu"], 4)
                if (controller.b0 is not None and usage_chk.get("balance_cu") is not None)
                else None
            )
            combined_out = (alloc["stdout"] + "\n" + alloc["stderr"]).strip()
            http_m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", combined_out)
            attempt_rec = {
                "attempt": attempt_idx,
                "cmd": alloc["cmd"],
                "started_at_utc": alloc["started_at_utc"],
                "finished_at_utc": alloc["finished_at_utc"],
                "elapsed_sec": alloc["elapsed_sec"],
                "returncode": alloc["returncode"],
                "timed_out": alloc["timed_out"],
                "http_status_detected": http_m.group(1) if http_m else None,
                "stdout_tail": alloc["stdout"][-1500:],
                "stderr_tail": alloc["stderr"][-1500:],
                "sessions_reconciled": sess_chk_parsed,
                "usage_reconciled": {
                    "balance_cu": usage_chk.get("balance_cu"),
                    "delta_from_b0_cu": cu_delta,
                    "active_assignments": usage_chk.get("active_assignments"),
                },
            }
            result_summary["allocation_attempts"].append(attempt_rec)

            # Did the named session actually allocate (even after a timeout)?
            named_present = any(args.session_id in ln for ln in sess_chk_parsed["sessions"])
            if alloc["returncode"] == 0 or named_present:
                runtime_allocated = True
                t_alloc_start = time.monotonic()
                break

            # Evaluate whether one explicit retry is permitted
            if attempt_idx == 1:
                zero_sessions = sess_chk_parsed["active_count"] == 0
                zero_delta = cu_delta is not None and abs(cu_delta) <= 0.005
                live_ok = (
                    usage_chk["read_ok"]
                    and usage_chk["balance_cu"] is not None
                    and controller.hard_stop_balance is not None
                    and (usage_chk["balance_cu"] - controller.teardown_margin_cu) > controller.hard_stop_balance
                )
                if zero_sessions and zero_delta and live_ok:
                    result_summary["notes"].append(
                        f"Attempt 1 failed (rc={alloc['returncode']}, timed_out={alloc['timed_out']}, http={attempt_rec['http_status_detected']}); "
                        f"reconciled 0 sessions and 0.00 CU delta; waiting {args.retry_delay_sec:.0f}s before 1 permitted retry."
                    )
                    time.sleep(args.retry_delay_sec)
                    continue
                else:
                    result_summary["notes"].append(
                        f"Retry prohibited after attempt 1: zero_sessions={zero_sessions}, zero_delta={zero_delta}, live_ok={live_ok}."
                    )
                    break

        if not runtime_allocated:
            # Final reconciliation
            sess_fin = _run_colab_cmd(["sessions"], timeout_sec=60.0, colab_bin=args.colab_bin)
            cp_end = controller.record_checkpoint("9_after_teardown", estimated_next_cu=0.0, note="allocation_not_acquired")
            result_summary["teardown"] = {
                "runtime_allocated": False,
                "sessions_after": parse_colab_sessions_output(sess_fin["stdout"] + "\n" + sess_fin["stderr"]),
                "checkpoint_final": cp_end,
            }
            result_summary["final_status"] = "UNAVAILABLE_503"
            return 3

        # Allocation succeeded -> start background live CU monitor & record Checkpoint 2
        controller.start_background_monitor()
        cp2 = controller.record_checkpoint("2_after_allocation", estimated_next_cu=1.0, push_to_remote=True)
        if not cp2["allowed_to_continue"]:
            result_summary["final_status"] = "BLOCKED_BUDGET_OR_CLI"
            result_summary["notes"].append(f"Stopped after allocation: {cp2['decision']}")
            return 2

        # 4.1 Level 1 Hardware & Framework Probe
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(_build_remote_level1_probe_script())
            probe_script = Path(tf.name)
        try:
            print("[stage1] Running Level 1 hardware & framework probe...", flush=True)
            p_exec = _run_colab_cmd(
                ["exec", "-s", args.session_id, "--timeout", "180", "-f", str(probe_script)],
                timeout_sec=240.0,
                colab_bin=args.colab_bin,
                abort_event=controller.abort_event,
            )
        finally:
            probe_script.unlink(missing_ok=True)

        hw_probe = _extract_marked_json(p_exec["stdout"]) or {
            "parse_error": "missing_stage1_json",
            "stdout_tail": p_exec["stdout"][-2000:],
            "stderr_tail": p_exec["stderr"][-2000:],
        }
        result_summary["hardware_probe"] = hw_probe

        gpu_name = str(hw_probe.get("gpu_name") or "")
        vram_mib = float(hw_probe.get("vram_total_mib") or 0.0)
        torch_props = hw_probe.get("torch_device_props") or {}
        cc_str = str(torch_props.get("compute_capability") or hw_probe.get("compute_cap_smi") or "0.0")
        try:
            maj_s, mn_s = cc_str.split(".", 1)
            cc_tuple = (int(maj_s), int(mn_s))
        except Exception:
            cc_tuple = (0, 0)

        hw_ok = (
            G4_TARGET_GPU_NAME.upper() in gpu_name.upper()
            and vram_mib >= G4_MIN_VRAM_MIB
            and cc_tuple == G4_REQUIRED_COMPUTE_CAP
        )
        hw_probe["stage1_gate"] = {
            "passed": hw_ok,
            "required_gpu": G4_TARGET_GPU_NAME,
            "observed_gpu": gpu_name,
            "required_min_vram_mib": G4_MIN_VRAM_MIB,
            "observed_vram_mib": vram_mib,
            "required_exact_cc": "12.0",
            "observed_cc": cc_str,
        }
        atomic_write_json(out_dir / "hardware_probe_g4.json", hw_probe)

        env_manifest = {
            "generated_at_utc": utc_now_iso(),
            "session_id": args.session_id,
            "hardware": {
                "gpu_name": gpu_name,
                "vram_total_mib": vram_mib,
                "vram_total_gib": hw_probe.get("vram_total_gib"),
                "compute_capability": cc_str,
                "driver_version": hw_probe.get("driver_version"),
                "cuda_driver_version": hw_probe.get("cuda_driver_version"),
            },
            "software_initial": hw_probe.get("software"),
            "tools": hw_probe.get("tools"),
            "local_scratch_free_gib": hw_probe.get("local_scratch_free_gib"),
        }
        atomic_write_json(out_dir / "env_manifest_g4_probe.json", env_manifest)

        cp3 = controller.record_checkpoint("3_after_hardware_probe", estimated_next_cu=1.5, push_to_remote=True)
        if not hw_ok:
            result_summary["final_status"] = "HARDWARE_MISMATCH"
            return 4

        result_summary["final_status"] = "HARDWARE_PROBE_PASS"
        if args.mode == "probe-only":
            return 0
        if not cp3["allowed_to_continue"] or controller.abort_event.is_set():
            result_summary["notes"].append(f"Stopping after HARDWARE_PROBE_PASS due to budget: {cp3['decision']}")
            return 0

        # Upload pinned worker requirements & install vllm==0.35.0
        req_local = args.repo_dir / "requirements-worker.txt"
        lock_local = args.repo_dir / "requirements-worker-lock.txt"
        _run_colab_cmd(["upload", "-s", args.session_id, str(req_local), "/content/stage1_requirements-worker.txt"], timeout_sec=60.0, colab_bin=args.colab_bin)
        if lock_local.is_file():
            _run_colab_cmd(["upload", "-s", args.session_id, str(lock_local), "/content/stage1_requirements-worker-lock.txt"], timeout_sec=60.0, colab_bin=args.colab_bin)

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(_build_remote_vllm_install_script())
            inst_script = Path(tf.name)
        try:
            print("[stage1] Installing/verifying pinned vllm==0.35.0 environment...", flush=True)
            i_exec = _run_colab_cmd(
                ["exec", "-s", args.session_id, "--timeout", "600", "-f", str(inst_script)],
                timeout_sec=660.0,
                colab_bin=args.colab_bin,
                abort_event=controller.abort_event,
            )
        finally:
            inst_script.unlink(missing_ok=True)

        vllm_inst = _extract_marked_json(i_exec["stdout"]) or {
            "ok": False,
            "error": f"install_script_no_json:rc={i_exec['returncode']}",
            "stderr_tail": i_exec["stderr"][-2000:],
        }
        result_summary["vllm_install"] = vllm_inst
        env_manifest["vllm_stage1_venv"] = vllm_inst
        atomic_write_json(out_dir / "env_manifest_g4_probe.json", env_manifest)

        if not vllm_inst.get("ok"):
            result_summary["final_status"] = "INCOMPATIBLE_WHEEL"
            return 1

        # 4.2 + 4.3 Checkpoint 4 before model download
        cp4 = controller.record_checkpoint("4_before_model_download", estimated_next_cu=2.0, push_to_remote=True)
        if not cp4["allowed_to_continue"] or controller.abort_event.is_set():
            result_summary["notes"].append(f"Skipping model download due to budget: {cp4['decision']}")
            return 0

        assert controller.b0 is not None
        dl_code = _build_remote_download_script(
            model_repo=args.model_repo,
            expected_sha=pinned_sha,
            isolated_hf_home=args.isolated_hf_home,
            min_free_gib=DEFAULT_MIN_SCRATCH_GIB,
            cu_status_remote=DEFAULT_REMOTE_CU_STATUS_PATH,
            session_id=args.session_id,
            min_reserve_cu=args.min_reserve_cu,
            max_session_cu=args.max_session_cu,
            b0=controller.b0,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(dl_code)
            dl_script = Path(tf.name)
        try:
            print(f"[stage1] Downloading pinned {args.model_repo}@{pinned_sha[:12]} into isolated HF_HOME...", flush=True)
            d_exec = _run_colab_cmd(
                ["exec", "-s", args.session_id, "--timeout", "600", "-f", str(dl_script)],
                timeout_sec=660.0,
                colab_bin=args.colab_bin,
                abort_event=controller.abort_event,
            )
        finally:
            dl_script.unlink(missing_ok=True)

        dl_res = _extract_marked_json(d_exec["stdout"]) or {
            "ok": False,
            "error": f"download_no_json:rc={d_exec['returncode']}",
            "stderr_tail": d_exec["stderr"][-2000:],
        }
        result_summary["model_download"] = dl_res
        cp5 = controller.record_checkpoint("5_after_model_download", estimated_next_cu=2.0, push_to_remote=True)
        if not dl_res.get("ok"):
            result_summary["final_status"] = "MODEL_DOWNLOAD_FAILED"
            return 1
        if not cp5["allowed_to_continue"] or controller.abort_event.is_set():
            result_summary["notes"].append(f"Skipping vLLM startup after download due to budget: {cp5['decision']}")
            return 0

        # 4.4 - 4.7 Strict FP8 W8A8 startup & 2-request smoke test (kv_cache_dtype=auto)
        cp6 = controller.record_checkpoint("6_before_vllm_startup", estimated_next_cu=2.0, push_to_remote=True)
        if not cp6["allowed_to_continue"] or controller.abort_event.is_set():
            result_summary["notes"].append(f"Skipping vLLM startup due to budget: {cp6['decision']}")
            return 0

        smoke_code = _build_remote_smoke_script(
            model_repo=args.model_repo,
            expected_sha=pinned_sha,
            isolated_hf_home=args.isolated_hf_home,
            kv_cache_dtype="auto",
            startup_log_remote="/content/vllm_startup_kv_auto.log",
            trace_dir_remote="/content/stage1_vllm_trace_auto",
            cu_status_remote=DEFAULT_REMOTE_CU_STATUS_PATH,
            session_id=args.session_id,
            min_reserve_cu=args.min_reserve_cu,
            max_session_cu=args.max_session_cu,
            b0=controller.b0,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(smoke_code)
            sm_script = Path(tf.name)
        try:
            print("[stage1] Starting pinned vLLM 0.35.0 strict FP8 W8A8 smoke test (kv_cache_dtype=auto)...", flush=True)
            s_exec = _run_colab_cmd(
                ["exec", "-s", args.session_id, "--timeout", "480", "-f", str(sm_script)],
                timeout_sec=540.0,
                colab_bin=args.colab_bin,
                abort_event=controller.abort_event,
            )
        finally:
            sm_script.unlink(missing_ok=True)

        # Pull startup log
        _run_colab_cmd(
            ["download", "-s", args.session_id, "/content/vllm_startup_kv_auto.log", str(out_dir / "vllm_startup_kv_auto.log")],
            timeout_sec=60.0,
            colab_bin=args.colab_bin,
        )
        sm_res = _extract_marked_json(s_exec["stdout"]) or {
            "server_started": False,
            "error": f"smoke_no_json:rc={s_exec['returncode']}",
            "stderr_tail": s_exec["stderr"][-2000:],
        }
        result_summary["smoke_kv_auto"] = sm_res
        atomic_write_json(out_dir / "smoke_requests.json", {"kv_cache_dtype": "auto", "requests": sm_res.get("requests", [])})
        atomic_write_json(
            out_dir / "smoke_cuda_kernels.json",
            {
                "kv_cache_dtype": "auto",
                "server_pid": sm_res.get("server_pid"),
                "worker_pids": sm_res.get("worker_pids", []),
                "evidence": sm_res.get("cuda_kernel_evidence", {}),
            },
        )

        cp7 = controller.record_checkpoint("7_after_smoke_inference", estimated_next_cu=1.0, push_to_remote=True)

        # Strict epistemic classification
        ke = sm_res.get("cuda_kernel_evidence") or {}
        la = sm_res.get("log_analysis") or {}
        q_lines_joined = "\n".join(la.get("quant_lines") or []).lower()
        marlin_in_kernels = bool(ke.get("marlin_kernel_candidates"))
        marlin_in_logs = ("w8a16" in q_lines_joined) or ("using marlin" in q_lines_joined)
        fp8_in_kernels = bool(ke.get("fp8_kernel_candidates"))
        worker_trace_ok = int(ke.get("n_unique_cuda_kernels") or 0) > 0 and fp8_in_kernels

        final_cls = classify_stage1_smoke(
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
        result_summary["final_status"] = final_cls

        # 4.8 Optional FP8 KV-cache check ONLY if main smoke completed cleanly AND comfortable headroom remains
        elapsed_min = (time.monotonic() - t_alloc_start) / 60.0 if t_alloc_start else 999.0
        headroom_now = cp7.get("headroom_above_floor_cu") or 0.0
        if (
            args.run_optional_kv_fp8
            and sm_res.get("both_requests_succeeded")
            and cp7["allowed_to_continue"]
            and headroom_now >= 4.0
            and elapsed_min <= 10.0
            and not controller.abort_event.is_set()
        ):
            kv_code = _build_remote_smoke_script(
                model_repo=args.model_repo,
                expected_sha=pinned_sha,
                isolated_hf_home=args.isolated_hf_home,
                kv_cache_dtype="fp8",
                startup_log_remote="/content/vllm_startup_kv_fp8.log",
                trace_dir_remote="/content/stage1_vllm_trace_fp8",
                cu_status_remote=DEFAULT_REMOTE_CU_STATUS_PATH,
                session_id=args.session_id,
                min_reserve_cu=args.min_reserve_cu,
                max_session_cu=args.max_session_cu,
                b0=controller.b0,
                port=8001,
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(kv_code)
                kv_script = Path(tf.name)
            try:
                print("[stage1] Running optional kv_cache_dtype=fp8 smoke check...", flush=True)
                kv_exec = _run_colab_cmd(
                    ["exec", "-s", args.session_id, "--timeout", "360", "-f", str(kv_script)],
                    timeout_sec=420.0,
                    colab_bin=args.colab_bin,
                    abort_event=controller.abort_event,
                )
            finally:
                kv_script.unlink(missing_ok=True)
            _run_colab_cmd(
                ["download", "-s", args.session_id, "/content/vllm_startup_kv_fp8.log", str(out_dir / "vllm_startup_kv_fp8.log")],
                timeout_sec=60.0,
                colab_bin=args.colab_bin,
            )
            result_summary["smoke_kv_fp8"] = _extract_marked_json(kv_exec["stdout"]) or {
                "server_started": False,
                "error": f"kv_fp8_no_json:rc={kv_exec['returncode']}",
            }

        return 0 if final_cls in ("HARDWARE_PROBE_PASS", "W8A8_SMOKE_PASS") else 1
    finally:
        controller.stop_background_monitor()
        if runtime_allocated:
            controller.record_checkpoint("8_before_teardown", estimated_next_cu=0.0)
            td = _safe_stop_named_session()
            t_teardown_end = time.monotonic()
            cp9 = controller.record_checkpoint("9_after_teardown", estimated_next_cu=0.0)
            td["runtime_allocated"] = True
            td["checkpoint_9"] = cp9
            result_summary["teardown"] = td

        # Restore signals
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

        result_summary["finished_at_utc"] = utc_now_iso()
        wall_sec = round(t_teardown_end - t_alloc_start, 2) if (t_alloc_start and t_teardown_end) else 0.0
        b_end = controller.checkpoints[-1]["balance_cu"] if controller.checkpoints else None
        cu_delta_total = (
            round(controller.b0 - b_end, 4)
            if (controller.b0 is not None and b_end is not None)
            else None
        )
        # Empirical CU/hr ONLY if runtime allocated, only active runtime, wall_sec >= 60s, valid balances
        emp_rate = None
        if runtime_allocated and wall_sec >= 60.0 and cu_delta_total is not None and cu_delta_total >= 0.0:
            emp_rate = round(cu_delta_total / (wall_sec / 3600.0), 3)

        ledger = {
            "session_id": args.session_id,
            "b0_cu": controller.b0,
            "b_end_cu": b_end,
            "cu_delta_total": cu_delta_total,
            "max_session_cu": args.max_session_cu,
            "min_reserve_cu": args.min_reserve_cu,
            "hard_stop_balance_cu": controller.hard_stop_balance,
            "runtime_allocated": runtime_allocated,
            "g4_wall_time_sec": wall_sec,
            "empirical_g4_cu_per_hr": emp_rate,
            "abort_reason": controller.abort_reason,
            "final_status": result_summary["final_status"],
            "checkpoints": controller.checkpoints,
        }
        atomic_write_json(out_dir / "budget_ledger.json", ledger)
        atomic_write_json(out_dir / "stage1_run_summary.json", result_summary)
        print(json.dumps({"final_status": result_summary["final_status"], "b0_cu": controller.b0, "b_end_cu": b_end, "cu_delta_total": cu_delta_total, "output_dir": str(out_dir)}, indent=2), flush=True)


def run_local_bounded_mode(args: argparse.Namespace) -> int:
    """Bounded local / dry-run / in-VM execution path (never invokes full Block 4)."""
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    guard: LiveBudgetGuard | None = None
    if not args.dry_run:
        assert args.cu_status_file is not None
        guard = LiveBudgetGuard(
            min_reserve_cu=args.min_reserve_cu,
            max_session_cu=args.max_session_cu,
            status_file=args.cu_status_file,
            expected_session_id=args.session_id,
        )
        allowed, snap = guard.check_can_continue(f"pre_{args.mode}", estimated_step_cu=1.0)
        if not allowed:
            print(f"[stage1-probe] BUDGET BLOCKED: {snap.get('reason')}", file=sys.stderr, flush=True)
            return 2

    try:
        gpu_info = probe_and_verify_gpu(
            required_gpu_substr=G4_TARGET_GPU_NAME,
            min_vram_mib=G4_MIN_VRAM_MIB,
            min_compute_cap=G4_REQUIRED_COMPUTE_CAP,
            exact_compute_cap=G4_REQUIRED_COMPUTE_CAP,
            dry_run=args.dry_run,
        )
    except HardwareVerificationError as exc:
        atomic_write_json(
            out_dir / "hardware_probe_g4.json",
            {"status": "HARDWARE_MISMATCH", "error": str(exc), "recorded_at_utc": utc_now_iso()},
        )
        print(f"[stage1-probe] HARDWARE_MISMATCH: {exc}", file=sys.stderr, flush=True)
        return 4

    if args.mode == "probe-only":
        rec = {
            "status": "HARDWARE_PROBE_PASS",
            "mode": "probe-only",
            "gpu_info": gpu_info,
            "model_weights_downloaded": False,
            "full_block4_invoked": False,
            "recorded_at_utc": utc_now_iso(),
        }
        atomic_write_json(out_dir / "hardware_probe_g4.json", rec)
        print(json.dumps(rec, indent=2), flush=True)
        return 0

    # smoke-w8a8 local/dry-run check: verifies isolated cache headroom only, never runs Block 4 schedule
    hf_home = Path(args.isolated_hf_home)
    if not args.dry_run:
        ensure_hf_disk_headroom(
            args.model_repo,
            None,
            28.75,
            hf_home=hf_home,
            min_headroom_gib=35.0,
            isolated=True,
        )
    rec = {
        "status": "DRY_RUN_SMOKE_OK" if args.dry_run else "USE_CONTROLLER_MODE",
        "mode": "smoke-w8a8",
        "gpu_info": gpu_info,
        "isolated_hf_home": str(hf_home),
        "full_block4_invoked": False,
        "recorded_at_utc": utc_now_iso(),
    }
    atomic_write_json(out_dir / "smoke_local_check.json", rec)
    print(json.dumps(rec, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 bounded G4 Blackwell SM12.0 probe & strict FP8 W8A8 smoke runner.")
    p.add_argument("--mode", choices=list(ALLOWED_MODES), default=None, help="Explicit mode (Stage 1: probe-only or smoke-w8a8).")
    p.add_argument("--controller", action="store_true", help="Run owner-side Colab CLI controller (Phases 3 & 4).")
    p.add_argument("--session-id", default=None, help="Exact named Colab session (e.g., g4-probe-20261225).")
    p.add_argument("--output-dir", type=Path, default=None, help="Isolated Stage 1 output directory.")
    p.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--model-repo", default=DEFAULT_TARGET_MODEL)
    p.add_argument("--isolated-hf-home", default=DEFAULT_ISOLATED_HF_HOME)
    p.add_argument("--max-session-cu", type=float, default=None)
    p.add_argument("--min-reserve-cu", type=float, default=None)
    p.add_argument("--cu-status-file", type=Path, default=None)
    p.add_argument("--colab-bin", default="colab")
    p.add_argument("--retry-delay-sec", type=float, default=45.0)
    p.add_argument("--run-optional-kv-fp8", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    # Explicit scope arguments accepted for CLI contract consistency (rejected in Stage 1 partial-bench)
    p.add_argument("--jobs", nargs="+", default=None)
    p.add_argument("--replicates", type=int, default=None)
    p.add_argument("--context-buckets", nargs="+", default=None)
    p.add_argument("--concurrency", nargs="+", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ok, err = validate_stage1_args(args)
    if not ok:
        print(f"[stage1-probe] {err}", file=sys.stderr, flush=True)
        return 2
    if args.controller and not args.dry_run:
        return run_stage1_controller(args)
    return run_local_bounded_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
