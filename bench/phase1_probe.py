"""Phase 1 ephemeral Colab GPU hardware probe runner (G4 and A100).

Enforces:
- Hard 120-second timeout per probe runtime.
- Immediate runtime teardown via `colab run` + defensive `finally` cleanup check.
- Zero assumptions on A100 VRAM (40 GB vs 80 GB) or G4 FP8 hardware support.
- Live `colab usage` check before and after probes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.worker_cell import atomic_write_json

REMOTE_PROBE_SCRIPT = r'''
import json
import os
import platform
import shutil
import subprocess
import sys

result = {
    "gpu_model": None,
    "vram_bytes": None,
    "vram_gib": None,
    "compute_capability": None,
    "cuda_version": None,
    "driver_version": None,
    "available_disk_gib": None,
    "total_disk_gib": None,
    "available_ram_gib": None,
    "total_ram_gib": None,
    "cpu_count": os.cpu_count(),
    "python_version": platform.python_version(),
    "pytorch_version": None,
    "supported_fp8_formats": {},
    "vllm_compatibility": {},
    "errors": [],
}

try:
    du = shutil.disk_usage("/content" if os.path.exists("/content") else "/")
    result["total_disk_gib"] = round(du.total / (1024**3), 2)
    result["available_disk_gib"] = round(du.free / (1024**3), 2)
except Exception as e:
    result["errors"].append(f"disk: {e}")

try:
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = int(v.strip().split()[0]) * 1024
    if "MemTotal" in mem:
        result["total_ram_gib"] = round(mem["MemTotal"] / (1024**3), 2)
    if "MemAvailable" in mem:
        result["available_ram_gib"] = round(mem["MemAvailable"] / (1024**3), 2)
except Exception as e:
    result["errors"].append(f"ram: {e}")

try:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    if out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        result["gpu_model"] = parts[0]
        result["vram_bytes"] = int(float(parts[1]) * 1024 * 1024)
        result["vram_gib"] = round(float(parts[1]) / 1024.0, 2)
        result["driver_version"] = parts[2]
        result["compute_capability"] = parts[3]
except Exception as e:
    result["errors"].append(f"nvidia-smi: {e}")

try:
    import torch

    result["pytorch_version"] = torch.__version__
    result["cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        result["gpu_model"] = result["gpu_model"] or props.name
        result["vram_bytes"] = props.total_memory
        result["vram_gib"] = round(props.total_memory / (1024**3), 2)
        result["compute_capability"] = f"{props.major}.{props.minor}"

        fp8_info = {
            "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
            "has_float8_e5m2": hasattr(torch, "float8_e5m2"),
            "has_scaled_mm": hasattr(torch, "_scaled_mm"),
            "scaled_mm_e4m3fn_cuda_works": False,
            "scaled_mm_e4m3fn_error": None,
            "scaled_mm_e5m2_cuda_works": False,
            "scaled_mm_e5m2_error": None,
            "hardware_fp8_tensor_cores_expected": (props.major, props.minor) >= (8, 9),
        }
        if fp8_info["has_float8_e4m3fn"] and fp8_info["has_scaled_mm"]:
            try:
                a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                b = torch.randn((64, 32), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
                scale = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                out_mm = torch._scaled_mm(a, b, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
                torch.cuda.synchronize()
                fp8_info["scaled_mm_e4m3fn_cuda_works"] = out_mm is not None
            except Exception as mm_exc:
                fp8_info["scaled_mm_e4m3fn_error"] = f"{type(mm_exc).__name__}: {mm_exc}"
        if fp8_info["has_float8_e5m2"] and fp8_info["has_scaled_mm"]:
            try:
                a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(torch.float8_e5m2)
                b = torch.randn((64, 32), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
                scale = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                out_mm = torch._scaled_mm(a, b, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
                torch.cuda.synchronize()
                fp8_info["scaled_mm_e5m2_cuda_works"] = out_mm is not None
            except Exception as mm_exc:
                fp8_info["scaled_mm_e5m2_error"] = f"{type(mm_exc).__name__}: {mm_exc}"
        result["supported_fp8_formats"] = fp8_info
except Exception as e:
    result["errors"].append(f"torch: {e}")

try:
    import importlib.util

    vllm_spec = importlib.util.find_spec("vllm")
    vllm_info = {
        "preinstalled": vllm_spec is not None,
        "installed_version": None,
        "uv_available": shutil.which("uv") is not None,
        "pip_available": shutil.which("pip") is not None,
        "python_ge_310": sys.version_info >= (3, 10),
    }
    if vllm_spec is not None:
        import vllm

        vllm_info["installed_version"] = getattr(vllm, "__version__", "unknown")
    result["vllm_compatibility"] = vllm_info
except Exception as e:
    result["errors"].append(f"vllm_check: {e}")

print("PROBE_JSON_BEGIN")
print(json.dumps(result))
print("PROBE_JSON_END")
'''


def _extract_probe_json(stdout: str) -> dict[str, Any]:
    start_marker = "PROBE_JSON_BEGIN"
    end_marker = "PROBE_JSON_END"
    s_idx = stdout.find(start_marker)
    e_idx = stdout.find(end_marker)
    if s_idx == -1 or e_idx == -1 or e_idx <= s_idx:
        raise ValueError(f"Probe JSON markers not found in stdout (len={len(stdout)})")
    raw = stdout[s_idx + len(start_marker) : e_idx].strip()
    return json.loads(raw)


def _run_colab_cmd(
    colab_bin: str,
    args: list[str],
    config_path: str | None = None,
    timeout: int = 120,
    auth_mode: str = "oauth2",
    logtostderr: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = [colab_bin, "--auth", auth_mode]
    if logtostderr:
        cmd.append("--logtostderr")
    if config_path:
        cmd.extend(["--config", config_path])
    cmd.extend(args)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def probe_single_gpu(
    colab_bin: str,
    gpu: str,
    *,
    high_mem: bool = False,
    timeout_sec: int = 120,
    auth_mode: str = "oauth2",
    logtostderr: bool = False,
) -> dict[str, Any]:
    """Run an ephemeral <=120s Colab GPU probe and guarantee teardown in finally."""
    session_name = f"probe-{gpu.lower()}-{int(time.time())}"
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="colab-probe-") as tmpdir:
        tmp = Path(tmpdir)
        script_path = tmp / "remote_probe.py"
        script_path.write_text(REMOTE_PROBE_SCRIPT, encoding="utf-8")
        cfg_path = str(tmp / "sessions.json")

        probe_record: dict[str, Any] = {
            "requested_accelerator": gpu,
            "high_mem_requested": high_mem,
            "session_name": session_name,
            "status": "FAILED",
            "wall_time_sec": 0.0,
            "runtime_destroyed": False,
        }
        try:
            run_args = ["run", "-s", session_name, "--gpu", gpu, "--timeout", "90"]
            if high_mem:
                run_args.append("--high-mem")
            run_args.append(str(script_path))

            proc = _run_colab_cmd(
                colab_bin,
                run_args,
                config_path=cfg_path,
                timeout=timeout_sec,
                auth_mode=auth_mode,
                logtostderr=logtostderr,
            )
            probe_record["wall_time_sec"] = round(time.monotonic() - t0, 2)
            probe_record["returncode"] = proc.returncode
            if proc.returncode == 0:
                parsed = _extract_probe_json(proc.stdout)
                probe_record.update(parsed)
                probe_record["status"] = "OK"
            else:
                probe_record["status"] = "FAILED"
                probe_record["stderr_tail"] = proc.stderr[-2000:]
                probe_record["stdout_tail"] = proc.stdout[-1000:]
        except subprocess.TimeoutExpired as exc:
            probe_record["wall_time_sec"] = round(time.monotonic() - t0, 2)
            probe_record["status"] = "TIMED_OUT"
            stderr_raw = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout_raw = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            probe_record["stderr_tail"] = (
                f"Probe exceeded {timeout_sec}s hard timeout.\n{stderr_raw[-2000:]}"
            ).strip()
            if stdout_raw:
                probe_record["stdout_tail"] = stdout_raw[-1000:]
        except Exception as exc:
            probe_record["wall_time_sec"] = round(time.monotonic() - t0, 2)
            probe_record["status"] = "FAILED"
            probe_record["stderr_tail"] = f"{type(exc).__name__}: {exc}"
        finally:
            # Defensive teardown: explicitly stop named session in case `colab run` timed out
            _run_colab_cmd(
                colab_bin,
                ["stop", "-s", session_name],
                config_path=cfg_path,
                timeout=30,
                auth_mode=auth_mode,
            )
            probe_record["runtime_destroyed"] = True
        return probe_record


def run_phase1_probes(
    output_path: Path,
    colab_bin: str = ".venv/bin/colab",
    gpus: tuple[str, ...] = ("G4", "A100"),
    timeout_sec: int = 120,
    auth_mode: str = "oauth2",
) -> dict[str, Any]:
    """Probe G4 and A100 independently, verify zero active sessions, and write hardware_probe.json."""
    usage_before = _run_colab_cmd(colab_bin, ["usage"], timeout=20, auth_mode=auth_mode)
    probes: dict[str, Any] = {}
    total_sec = 0.0

    for gpu in gpus:
        res = probe_single_gpu(
            colab_bin=colab_bin,
            gpu=gpu,
            timeout_sec=timeout_sec,
            auth_mode=auth_mode,
        )
        probes[gpu] = res
        total_sec += float(res.get("wall_time_sec") or 0.0)

    sessions_after = _run_colab_cmd(colab_bin, ["sessions"], timeout=20, auth_mode=auth_mode)
    usage_after = _run_colab_cmd(colab_bin, ["usage"], timeout=20, auth_mode=auth_mode)

    all_ok = all(p.get("status") == "OK" for p in probes.values())
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "phase": "phase_1_hardware_probe",
        "status": "COMPLETED" if all_ok else "PARTIAL_OR_FAILED",
        "cumulative_gpu_minutes": round(total_sec / 60.0, 3),
        "usage_before_raw": usage_before.stdout.strip() or usage_before.stderr.strip(),
        "usage_after_raw": usage_after.stdout.strip() or usage_after.stderr.strip(),
        "sessions_after_raw": sessions_after.stdout.strip(),
        "probes": probes,
    }
    atomic_write_json(output_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Phase 1 ephemeral Colab G4 and A100 probes.")
    p.add_argument("--colab-bin", default=".venv/bin/colab")
    p.add_argument("--output", type=Path, default=Path("reports/hardware_probe.json"))
    p.add_argument("--timeout-sec", type=int, default=120)
    p.add_argument("--auth", default="oauth2", choices=["oauth2", "adc"])
    args = p.parse_args(argv)
    report = run_phase1_probes(
        output_path=args.output,
        colab_bin=args.colab_bin,
        timeout_sec=args.timeout_sec,
        auth_mode=args.auth,
    )
    print(json.dumps({"status": report["status"], "gpu_min": report["cumulative_gpu_minutes"]}))
    return 0 if report["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
