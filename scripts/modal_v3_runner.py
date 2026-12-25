#!/usr/bin/env python3
"""Ephemeral Modal Serverless GPU worker app for vllm-quant-breakpoint-bench V3.

Design invariants:
- ONLY ephemeral `modal run` invocations with explicit per-function timeouts (NEVER `modal deploy`).
- Persistent Modal Volumes:
    * `vllm-quant-hf-cache` mounted at `/hf_cache` (`HF_HOME=/hf_cache`)
    * `vllm-quant-results-v3` mounted at `/results`
- Commits both volumes on completion and in `finally:` blocks so artifacts are never lost.
- Reuses battle-tested `bench/` modules verbatim (worker_cell, profile_kernels, open_loop_bench, hard_eval).
- Reports exact in-container wall time (`time.monotonic()`) for auditable Modal cost accounting.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "vllm-quant-v3-modal"
HF_CACHE_VOL_NAME = "vllm-quant-hf-cache"
RESULTS_VOL_NAME = "vllm-quant-results-v3"

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True)

# Lightweight CPU image for near-$0 HF model prefetching into persistent volume
cpu_prefetch_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub>=0.25.0", "hf-xet>=1.0.0")
    .env({"HF_HOME": "/hf_cache", "PYTHONUNBUFFERED": "1"})
)

# Pinned vLLM 0.35.0 GPU worker image (CUDA 12.8 devel base + bundled CUDA 13.0 PyTorch/vLLM wheels)
gpu_worker_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "pciutils", "procps", "ca-certificates")
    .run_commands(
        # Best-effort Nsight Systems CLI installation for CUPTI-only profiling (graceful if unavailable)
        "apt-get update && (apt-get install -y --no-install-recommends nsight-systems-cli "
        "|| apt-get install -y --no-install-recommends cuda-nsight-systems-12-8 || true) "
        "&& rm -rf /var/lib/apt/lists/*"
    )
    .add_local_file(
        REPO_ROOT / "requirements-worker.txt",
        "/opt/vllm-bench/requirements-worker.txt",
        copy=True,
    )
    .add_local_file(
        REPO_ROOT / "requirements-worker-lock.txt",
        "/opt/vllm-bench/requirements-worker-lock.txt",
        copy=True,
    )
    .run_commands(
        "pip install --no-cache-dir uv && "
        "uv pip install --system --only-binary vllm,torch,triton,flashinfer-python "
        "-r /opt/vllm-bench/requirements-worker.txt "
        "--constraint /opt/vllm-bench/requirements-worker-lock.txt && "
        "uv pip install --system 'scipy>=1.13.0'"
    )
    .env(
        {
            "HF_HOME": "/hf_cache",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": "/app",
            "VLLM_USAGE_STATS_DISABLED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(REPO_ROOT / "bench", "/app/bench", copy=False)
    .add_local_file(
        REPO_ROOT / "reports" / "model_registry.json",
        "/app/reports/model_registry.json",
        copy=False,
    )
    .add_local_file(
        REPO_ROOT / "requirements-worker-lock.txt",
        "/app/requirements-worker-lock.txt",
        copy=False,
    )
)


def _utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_cmd(cmd: list[str], timeout: int = 60, env: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)
        return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"rc": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_registry_shas(registry_path: Path = Path("/app/reports/model_registry.json")) -> dict[str, str]:
    if not registry_path.is_file():
        return {}
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    return {m["repo_id"]: m["sha"] for m in reg.get("models", []) if m.get("repo_id") and m.get("sha")}


def _extract_worker_dispatch_evidence(log_text: str) -> dict[str, Any]:
    """Parse DEBUG startup & worker dispatch lines from vLLM logs."""
    lines = log_text.splitlines()
    worker_pids = sorted(
        {
            int(m.group(1))
            for ln in lines
            for m in re.finditer(r"(?:EngineCore_DP\d+|Worker|GPUWorker|pid=)(\d+)", ln)
            if m.group(1).isdigit()
        }
    )
    attn_lines = [
        ln.strip()[:260]
        for ln in lines
        if any(
            k in ln.lower()
            for k in (
                "using backend",
                "attention backend",
                "flash_attn",
                "flashinfer",
                "triton_attn",
                "kv_cache_dtype",
                "kv cache",
                "fp8",
                "marlin",
                "cutlass",
                "scaled_mm",
                "w8a8",
                "w8a16",
                "quantization",
                "strict_quant",
                "fallback",
            )
        )
    ]
    marlin_fallback = any(
        ("marlin" in ln.lower() and ("fp8" in ln.lower() or "w8a16" in ln.lower() or "fallback" in ln.lower()))
        for ln in attn_lines
    )
    strict_rejected = any(
        ("strict" in ln.lower() and ("unsupported" in ln.lower() or "error" in ln.lower() or "not supported" in ln.lower()))
        or ("vllm_strict_quant_scheme" in ln.lower() and "error" in ln.lower())
        for ln in lines
    )
    native_fp8_hint = any(
        any(tok in ln.lower() for tok in ("cutlassfp8", "fp8_w8a8", "w8a8", "flashinfer", "fp8linear", "scaled_mm"))
        for ln in attn_lines
    ) and not marlin_fallback
    return {
        "worker_pids_seen": worker_pids[:16],
        "marlin_fallback_detected": marlin_fallback,
        "strict_rejected_in_log": strict_rejected,
        "native_fp8_dispatch_hint": native_fp8_hint,
        "dispatch_log_excerpts": attn_lines[:80],
    }


def _find_torch_profiler_traces(trace_dir: Path) -> list[Path]:
    if not trace_dir.is_dir():
        return []
    return sorted(
        [
            p
            for p in (*trace_dir.rglob("*.json"), *trace_dir.rglob("*.json.gz"))
            if p.name != "profile_result.json" and p.stat().st_size > 100
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )


def _vllm_profiler_flags_and_env(torch_trace_dir: Path, help_text: str) -> tuple[list[str], dict[str, str]]:
    """Configure vLLM 0.35.0 server-side PyTorch CUDA profiler via both CLI flag (if supported) and env."""
    extra_args: list[str] = []
    extra_env: dict[str, str] = {
        "VLLM_TORCH_PROFILER_DIR": str(torch_trace_dir),
        "VLLM_TORCH_PROFILER_WITH_STACK": "0",
        "VLLM_TORCH_PROFILER_RECORD_SHAPES": "0",
    }
    if "--profiler-config" in help_text:
        prof_cfg = {
            "profiler": "torch",
            "torch_profiler_dir": str(torch_trace_dir),
            "torch_profiler_with_stack": False,
            "torch_profiler_record_shapes": False,
        }
        extra_args.extend(["--profiler-config", json.dumps(prof_cfg)])
    return extra_args, extra_env


# ---------------------------------------------------------------------------
# 1. CPU-Only HF Prefetch Function (~$0.01 total, avoids GPU download burn)
# ---------------------------------------------------------------------------


@app.function(
    image=cpu_prefetch_image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    volumes={"/hf_cache": hf_cache_vol},
)
def prefetch_hf_models(models_spec_json: str) -> dict[str, Any]:
    """Download pinned HF model revisions on CPU into persistent `/hf_cache` volume."""
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    specs = json.loads(models_spec_json)
    results: list[dict[str, Any]] = []
    try:
        for item in specs:
            repo_id = item["repo_id"]
            revision = item["revision"]
            t_m0 = time.monotonic()
            print(f"[prefetch] Downloading {repo_id} @ {revision} into /hf_cache ...", flush=True)
            try:
                local_dir = snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    cache_dir="/hf_cache/hub",
                )
                results.append(
                    {
                        "repo_id": repo_id,
                        "revision": revision,
                        "ok": True,
                        "local_dir": local_dir,
                        "elapsed_sec": round(time.monotonic() - t_m0, 2),
                    }
                )
                hf_cache_vol.commit()
                print(
                    f"[prefetch] DONE {repo_id} in {time.monotonic() - t_m0:.1f}s -> committed /hf_cache",
                    flush=True,
                )
            except Exception as exc:
                results.append(
                    {
                        "repo_id": repo_id,
                        "revision": revision,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_sec": round(time.monotonic() - t_m0, 2),
                    }
                )
    finally:
        hf_cache_vol.commit()

    return {
        "task": "prefetch_hf_models",
        "gpu": None,
        "container_wall_sec": round(time.monotonic() - t0, 3),
        "finished_at_utc": _utc_now(),
        "models": results,
        "all_ok": all(r["ok"] for r in results),
    }


# ---------------------------------------------------------------------------
# 2. Level 1 Hardware Probe (GPU)
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_worker_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=32768,
    timeout=900,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_hardware_probe(gpu_label: str, run_subdir: str, out_prefix: str) -> dict[str, Any]:
    """Level 1 hardware, CUDA, PyTorch FP8 (`_scaled_mm`), Triton `fp8e4nv`, and wheel provenance probe."""
    t0 = time.monotonic()
    out_root = Path("/results") / run_subdir
    out_root.mkdir(parents=True, exist_ok=True)

    probe: dict[str, Any] = {
        "evidence_level": "LEVEL_1_HARDWARE_PROBE",
        "probed_at_utc": _utc_now(),
        "requested_gpu": gpu_label,
        "hostname": platform.node(),
        "python_version": sys.version,
        "gpu_name": None,
        "vram_total_mib": None,
        "vram_total_gib": None,
        "compute_capability": None,
        "driver_version": None,
        "cuda_driver_version": None,
        "torch_device_props": None,
        "software": {},
        "pytorch_fp8_test": {},
        "triton_fp8_diagnostic": {},
        "vllm_profiler_support": {},
        "tools": {
            "nsys": shutil.which("nsys"),
            "nvidia_smi": shutil.which("nvidia-smi"),
            "nvcc": shutil.which("nvcc"),
            "vllm": shutil.which("vllm"),
        },
        "hf_cache_df": _run_cmd(["df", "-h", "/hf_cache"]),
        "results_df": _run_cmd(["df", "-h", "/results"]),
    }

    try:
        smi_csv = _run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit",
                "--format=csv,noheader,nounits",
            ]
        )
        probe["nvidia_smi_csv"] = smi_csv
        if smi_csv["rc"] == 0 and smi_csv["stdout"].strip():
            parts = [p.strip() for p in smi_csv["stdout"].strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                probe["gpu_name"] = parts[0]
                try:
                    probe["vram_total_mib"] = float(parts[1])
                    probe["vram_total_gib"] = round(float(parts[1]) / 1024.0, 3)
                except ValueError:
                    pass
                probe["compute_capability"] = parts[2]
                probe["driver_version"] = parts[3]
            if len(parts) >= 7:
                probe["pcie_gen"] = parts[4]
                probe["pcie_width"] = parts[5]
                probe["power_limit_w"] = parts[6]

        smi_full = _run_cmd(["nvidia-smi"])
        m_cuda = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", smi_full["stdout"] or "")
        if m_cuda:
            probe["cuda_driver_version"] = m_cuda.group(1)

        if probe["tools"]["nsys"]:
            probe["tools"]["nsys_version"] = _run_cmd(["nsys", "--version"])["stdout"].strip()

        for pkg in ("torch", "triton", "flashinfer", "vllm", "transformers", "compressed_tensors", "scipy"):
            try:
                mod = __import__(pkg)
                probe["software"][pkg] = str(getattr(mod, "__version__", "installed"))
            except Exception as exc:
                probe["software"][pkg] = f"unavailable:{type(exc).__name__}:{exc}"

        import torch

        probe["software"]["torch_cuda_version"] = torch.version.cuda
        probe["software"]["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            probe["torch_device_props"] = {
                "name": props.name,
                "major": int(props.major),
                "minor": int(props.minor),
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_mib": round(props.total_memory / (1024**2), 2),
                "total_memory_gib": round(props.total_memory / (1024**3), 3),
                "multi_processor_count": int(props.multi_processor_count),
            }
            probe["compute_capability"] = f"{props.major}.{props.minor}"

            # Test torch._scaled_mm on float8_e4m3fn & float8_e5m2
            fp8_res: dict[str, Any] = {
                "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
                "has_float8_e5m2": hasattr(torch, "float8_e5m2"),
                "has_scaled_mm": hasattr(torch, "_scaled_mm"),
            }
            for dt_name in ("float8_e4m3fn", "float8_e5m2"):
                entry: dict[str, Any] = {"ok": False, "error": None}
                try:
                    dt = getattr(torch, dt_name)
                    a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt)
                    b = torch.randn((64, 32), device="cuda", dtype=torch.bfloat16).to(dt).t()
                    sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    out = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
                    torch.cuda.synchronize()
                    entry["ok"] = True
                    entry["output_shape"] = list(out.shape)
                    entry["output_dtype"] = str(out.dtype)
                except Exception as exc:
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                fp8_res[dt_name] = entry
            probe["pytorch_fp8_test"] = fp8_res

            # Test Triton fp8e4nv support (critical for Gemma 4 triton_attn.py global_head_dim=512)
            triton_diag: dict[str, Any] = {"ok": False, "error": None}
            try:
                import triton
                import triton.language as tl

                @triton.jit
                def _fp8_copy_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
                    pid = tl.program_id(0)
                    offs = pid * BLOCK + tl.arange(0, BLOCK)
                    mask = offs < n_elements
                    val = tl.load(x_ptr + offs, mask=mask)
                    fp8_val = val.to(tl.float8e4nv)
                    tl.store(y_ptr + offs, fp8_val.to(tl.bfloat16), mask=mask)

                x = torch.randn(128, device="cuda", dtype=torch.bfloat16)
                y = torch.empty_like(x)
                _fp8_copy_kernel[(1,)](x, y, 128, BLOCK=128)
                torch.cuda.synchronize()
                triton_diag["ok"] = True
                triton_diag["max_abs_err"] = round(float((x - y).abs().max().item()), 5)
            except Exception as exc:
                triton_diag["error"] = f"{type(exc).__name__}: {exc}"
            probe["triton_fp8_diagnostic"] = triton_diag

        # Check vllm serve --help for profiler flags & strict quant support
        vhelp = _run_cmd(["vllm", "serve", "--help"], timeout=60)
        htxt = (vhelp["stdout"] or "") + "\n" + (vhelp["stderr"] or "")
        probe["vllm_profiler_support"] = {
            "has_profiler_config_flag": "--profiler-config" in htxt,
            "has_kv_cache_dtype_flag": "--kv-cache-dtype" in htxt,
            "has_enable_prefix_caching_flag": "--enable-prefix-caching" in htxt,
            "has_revision_flag": "--revision" in htxt,
        }

        # Freeze exact environment lockfile
        freeze_res = _run_cmd([sys.executable, "-m", "pip", "freeze"], timeout=60)
        lock_text = freeze_res["stdout"] if freeze_res["rc"] == 0 else ""
        (out_root / f"requirements-worker-lock-{out_prefix}.txt").write_text(lock_text, encoding="utf-8")
        # Also write canonical requirements-worker-lock-actual.txt for audit_v3.py
        if not (out_root / "requirements-worker-lock-actual.txt").exists():
            (out_root / "requirements-worker-lock-actual.txt").write_text(lock_text, encoding="utf-8")

        from bench.worker_cell import capture_environment_manifest

        env_manifest = capture_environment_manifest(gpu_label, dry_run=False)
        _atomic_json(out_root / f"env_manifest_{out_prefix}.json", env_manifest.model_dump())

        probe["container_wall_sec"] = round(time.monotonic() - t0, 3)
        _atomic_json(out_root / f"hardware_probe_{out_prefix}.json", probe)
    finally:
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_hardware_probe",
                "gpu": gpu_label,
                "out_prefix": out_prefix,
                "gpu_name": probe["gpu_name"],
                "vram_total_mib": probe["vram_total_mib"],
                "compute_capability": probe["compute_capability"],
                "vllm_version": str(probe["software"].get("vllm") or ""),
                "torch_version": str(probe["software"].get("torch") or ""),
                "scaled_mm_e4m3_ok": (probe["pytorch_fp8_test"].get("float8_e4m3fn") or {}).get("ok"),
                "triton_fp8e4nv_ok": probe["triton_fp8_diagnostic"].get("ok"),
                "nsys_available": bool(probe["tools"].get("nsys")),
                "container_wall_sec": round(time.monotonic() - t0, 3),
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# 3. Level 2 Strict FP8 W8A8 Smoke + Worker CUDA Kernel Evidence
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_worker_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=49152,
    timeout=1500,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_strict_fp8_smoke(gpu_label: str, run_subdir: str, spec_json: str) -> dict[str, Any]:
    """Level 2 Strict FP8 W8A8 smoke test with VLLM_STRICT_QUANT_SCHEME=1, DEBUG logs, and worker CUDA kernels."""
    import httpx

    from bench.profile_kernels import parse_torch_profiler_trace
    from bench.worker_cell import (
        GracefulCancellation,
        WorkerConfig,
        _probe_vllm_supported_flags,
        _terminate_process,
        _wait_for_vllm_health,
        build_vllm_serve_command,
        verify_hf_cache_snapshot,
    )

    t0 = time.monotonic()
    spec = json.loads(spec_json)
    smoke_id = spec["smoke_id"]
    model_repo = spec["model_repo"]
    shas = _load_registry_shas()
    hf_sha = spec.get("hf_commit_sha") or shas.get(model_repo)
    kv_cache_dtype = spec.get("kv_cache_dtype", "auto")
    strict_quant = bool(spec.get("strict_quant", True))
    expect_sm80_rejection = bool(spec.get("expect_sm80_rejection", False))
    profile_worker_kernels = bool(spec.get("profile_worker_kernels", True))
    gpu_mem_util = float(spec.get("gpu_memory_utilization", 0.90))
    max_model_len = int(spec.get("max_model_len", 20480))
    port = int(spec.get("port", 8000))

    smoke_dir = Path("/results") / run_subdir / "level2_smoke" / smoke_id
    smoke_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = smoke_dir / "torch_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    log_path = smoke_dir / "vllm_strict_smoke.log"

    cfg = WorkerConfig(
        experiment_id=smoke_id,
        job_id="level2_smoke",
        model_repo=model_repo,
        model_family="gemma_4" if "gemma" in model_repo.lower() else "qwen3_8",
        hardware_target=gpu_label,
        quant_format="fp8",
        kv_cache_dtype=kv_cache_dtype,
        output_dir=smoke_dir,
        hf_commit_sha=hf_sha,
        max_tokens=32,
        max_model_len=max_model_len,
        port=port,
        gpu_memory_utilization=gpu_mem_util,
        dry_run=False,
    )

    help_text = _probe_vllm_supported_flags()
    extra_prof_args: list[str] = []
    extra_prof_env: dict[str, str] = {}
    if profile_worker_kernels:
        extra_prof_args, extra_prof_env = _vllm_profiler_flags_and_env(trace_dir, help_text)
        cfg.extra_vllm_args = extra_prof_args

    vllm_cmd = build_vllm_serve_command(
        cfg,
        enable_prefix_caching=False,
        supported_help_text=help_text,
    )
    env = os.environ.copy()
    env["HF_HOME"] = "/hf_cache"
    env["VLLM_LOGGING_LEVEL"] = "DEBUG"
    if strict_quant:
        env["VLLM_STRICT_QUANT_SCHEME"] = "1"
    else:
        env.pop("VLLM_STRICT_QUANT_SCHEME", None)
    env.update(extra_prof_env)

    cancel = GracefulCancellation()
    base_url = f"http://127.0.0.1:{port}"
    proc: subprocess.Popen[Any] | None = None
    healthy = False
    startup_err: str | None = None
    req_results: list[dict[str, Any]] = []
    snap_info: dict[str, Any] = {}
    profile_endpoints: dict[str, Any] = {}
    kernel_trace_summary: dict[str, Any] | None = None

    try:
        with open(log_path, "w", encoding="utf-8") as log_fh:
            print(f"[smoke:{smoke_id}] Launching: {' '.join(vllm_cmd)} strict={strict_quant}", flush=True)
            proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            healthy, startup_err = asyncio.run(_wait_for_vllm_health(proc, log_path, base_url, 480.0, cancel))
            if healthy:
                snap_info = verify_hf_cache_snapshot(model_repo, hf_sha, hf_home=Path("/hf_cache"))
                prompts = [
                    "Return JSON {\"status\": \"ok\", \"step\": 1}. No other text.",
                    "Return JSON {\"status\": \"ok\", \"step\": 2}. No other text.",
                ]

                async def _run_reqs() -> None:
                    async with httpx.AsyncClient(timeout=180.0) as client:
                        if profile_worker_kernels:
                            try:
                                r_st = await client.post(f"{base_url}/start_profile")
                                profile_endpoints["start_profile_status"] = r_st.status_code
                            except Exception as exc:
                                profile_endpoints["start_profile_error"] = str(exc)

                        for idx, prompt_txt in enumerate(prompts, start=1):
                            pl = {
                                "model": model_repo,
                                "messages": [{"role": "user", "content": prompt_txt}],
                                "temperature": 0.0,
                                "max_tokens": 32,
                                "seed": 42,
                                "chat_template_kwargs": {"enable_thinking": False},
                            }
                            t_r0 = time.perf_counter()
                            try:
                                resp = await client.post(f"{base_url}/v1/chat/completions", json=pl)
                                lat_ms = round((time.perf_counter() - t_r0) * 1000.0, 2)
                                if resp.status_code == 200:
                                    body = resp.json()
                                    ch = (body.get("choices") or [{}])[0]
                                    req_results.append(
                                        {
                                            "req_index": idx,
                                            "ok": True,
                                            "http_status": 200,
                                            "latency_ms": lat_ms,
                                            "content": (ch.get("message") or {}).get("content"),
                                            "usage": body.get("usage"),
                                        }
                                    )
                                else:
                                    req_results.append(
                                        {
                                            "req_index": idx,
                                            "ok": False,
                                            "http_status": resp.status_code,
                                            "latency_ms": lat_ms,
                                            "error": resp.text[:400],
                                        }
                                    )
                            except Exception as exc:
                                req_results.append(
                                    {
                                        "req_index": idx,
                                        "ok": False,
                                        "error": f"{type(exc).__name__}: {exc}",
                                    }
                                )

                        if profile_worker_kernels:
                            try:
                                r_sp = await client.post(f"{base_url}/stop_profile")
                                profile_endpoints["stop_profile_status"] = r_sp.status_code
                                await asyncio.sleep(3.0)
                            except Exception as exc:
                                profile_endpoints["stop_profile_error"] = str(exc)

                asyncio.run(_run_reqs())
    finally:
        if proc is not None:
            _terminate_process(proc)
        time.sleep(2.0)

        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        dispatch = _extract_worker_dispatch_evidence(log_text)

        traces = _find_torch_profiler_traces(trace_dir)
        if traces:
            kernel_trace_summary = parse_torch_profiler_trace(traces[0], top_k=25)

        top_k_names = [k["kernel_name"].lower() for k in (kernel_trace_summary or {}).get("top_kernels", [])]
        kernel_has_marlin = any("marlin" in n for n in top_k_names)
        kernel_has_native_fp8 = any(
            any(tok in n for tok in ("fp8", "e4m3", "cutlass", "nvjet", "scaled", "sm90", "sm120", "sm100"))
            for n in top_k_names
        ) and not kernel_has_marlin
        worker_kernel_verified = bool(
            kernel_trace_summary and kernel_trace_summary.get("total_cuda_kernel_ms", 0.0) > 0
        )

        both_ok = len(req_results) == 2 and all(r.get("ok") for r in req_results)
        if expect_sm80_rejection:
            if not healthy:
                classification = "SM80_STRICT_W8A8_REJECTED_AS_EXPECTED"
            else:
                classification = "UNEXPECTED_SM80_STRICT_ACCEPT"
        elif not strict_quant:
            if healthy and both_ok and (dispatch["marlin_fallback_detected"] or kernel_has_marlin):
                classification = "SM80_SW_FP8_W8A16_MARLIN"
            elif healthy and both_ok:
                classification = "NON_STRICT_SMOKE_PASS"
            else:
                classification = "MODEL_LOAD_FAILED"
        else:
            if not healthy:
                classification = "STRICT_FP8_UNSUPPORTED"
            elif dispatch["marlin_fallback_detected"] or kernel_has_marlin:
                classification = "STRICT_FP8_UNSUPPORTED"
            elif both_ok and worker_kernel_verified and (kernel_has_native_fp8 or dispatch["native_fp8_dispatch_hint"]):
                classification = "W8A8_SMOKE_PASS"
            else:
                classification = "W8A8_PATH_UNVERIFIED"

        result_payload = {
            "evidence_level": "LEVEL_2_MODEL_SMOKE_TEST",
            "smoke_id": smoke_id,
            "gpu": gpu_label,
            "model_repo": model_repo,
            "hf_commit_sha": hf_sha,
            "kv_cache_dtype": kv_cache_dtype,
            "strict_quant_enabled": strict_quant,
            "classification": classification,
            "server_healthy": healthy,
            "startup_error": startup_err,
            "snapshot_provenance": snap_info,
            "requests": req_results,
            "both_requests_succeeded": both_ok,
            "dispatch_evidence": dispatch,
            "profile_endpoints": profile_endpoints,
            "worker_kernel_evidence_verified": worker_kernel_verified,
            "kernel_has_marlin": kernel_has_marlin,
            "kernel_has_native_fp8": kernel_has_native_fp8,
            "worker_kernel_summary": kernel_trace_summary,
            "log_tail": log_text[-3000:],
            "container_wall_sec": round(time.monotonic() - t0, 3),
            "finished_at_utc": _utc_now(),
        }
        _atomic_json(smoke_dir / "smoke_result.json", result_payload)
        hf_cache_vol.commit()
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_strict_fp8_smoke",
                "smoke_id": smoke_id,
                "gpu": gpu_label,
                "classification": result_payload["classification"],
                "server_healthy": healthy,
                "both_requests_succeeded": both_ok,
                "worker_kernel_evidence_verified": worker_kernel_verified,
                "kernel_has_marlin": kernel_has_marlin,
                "kernel_has_native_fp8": kernel_has_native_fp8,
                "container_wall_sec": result_payload["container_wall_sec"],
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# 4. Level 4 Sustained Worker-Level CUDA Kernel Profiling
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_worker_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=49152,
    timeout=3000,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_kernel_profile(gpu_label: str, run_subdir: str, spec_json: str) -> dict[str, Any]:
    """Level 4 sustained worker-level CUDA kernel profiling (separate from unprofiled benchmarks)."""
    from bench.profile_kernels import (
        ProfileTarget,
        _fire_profile_workload,
        build_nsys_profile_command,
        parse_nsys_cuda_gpu_kern_sum_csv,
        parse_torch_profiler_trace,
        write_kernel_profile_csv,
    )
    from bench.worker_cell import (
        GracefulCancellation,
        WorkerConfig,
        _probe_vllm_supported_flags,
        _terminate_process,
        _wait_for_vllm_health,
        build_vllm_serve_command,
        capture_environment_manifest,
        verify_hf_cache_snapshot,
    )

    t0 = time.monotonic()
    spec = json.loads(spec_json)
    out_root = Path("/results") / run_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    summary_name = spec.get("summary_filename", f"kernel_profile_{gpu_label.lower().replace('-', '_')}.json")
    summary_out = out_root / "profiles" / summary_name
    csv_out = summary_out.with_suffix(".csv")
    shas = _load_registry_shas()
    help_text = _probe_vllm_supported_flags()
    has_nsys = shutil.which("nsys") is not None

    targets = [
        ProfileTarget(
            profile_id=t["profile_id"],
            label=t["label"],
            model_repo=t["model_repo"],
            model_family=t.get("model_family", "qwen3_8"),
            quant_format=t["quant_format"],
            kv_cache_dtype=t["kv_cache_dtype"],
            mode=t.get("mode", "warm_shared_prefix_rag"),
            context_bucket=t.get("context_bucket", "8k"),
            concurrency=int(t["concurrency"]),
            n_requests=int(t.get("n_requests", 64)),
            max_tokens=int(t.get("max_tokens", 64)),
            hf_commit_sha=t.get("hf_commit_sha") or shas.get(t["model_repo"]),
        )
        for t in spec["targets"]
    ]

    # Load any prior profiles in summary_out so we accumulate cleanly across batches
    existing_by_id: dict[str, dict[str, Any]] = {}
    if summary_out.is_file():
        try:
            prev = json.loads(summary_out.read_text(encoding="utf-8"))
            for p in prev.get("profiles", []):
                existing_by_id[p["profile_id"]] = p
        except Exception:
            pass

    completed_ids: list[str] = []
    try:
        for target in targets:
            prof_dir = out_root / "profiles" / target.profile_id
            per_target_json = prof_dir / "profile_result.json"
            if spec.get("resume", True) and per_target_json.is_file():
                try:
                    saved = json.loads(per_target_json.read_text(encoding="utf-8"))
                    if ((saved.get("primary_result") or {}).get("total_cuda_kernel_ms") or 0.0) > 0:
                        existing_by_id[target.profile_id] = saved
                        completed_ids.append(target.profile_id)
                        print(f"[profile] SKIP already-completed {target.profile_id}", flush=True)
                        continue
                except Exception:
                    pass

            prof_dir.mkdir(parents=True, exist_ok=True)
            torch_trace_dir = prof_dir / "torch_traces"
            torch_trace_dir.mkdir(parents=True, exist_ok=True)
            log_path = prof_dir / "vllm_profile_server.log"

            # First attempt: clean vLLM server-side PyTorch CUDA profiler (zero CUPTI contention,
            # strictly scoped to sustained c=16 / c=64 burst after warmup!)
            extra_prof_args, extra_prof_env = _vllm_profiler_flags_and_env(torch_trace_dir, help_text)
            cfg = WorkerConfig(
                experiment_id=target.profile_id,
                job_id="v3_modal_kernel_profile",
                model_repo=target.model_repo,
                model_family=target.model_family,
                hardware_target=gpu_label,
                quant_format=target.quant_format,
                kv_cache_dtype=target.kv_cache_dtype,
                output_dir=out_root,
                hf_commit_sha=target.hf_commit_sha,
                max_tokens=target.max_tokens,
                port=8000,
                gpu_memory_utilization=float(spec.get("gpu_memory_utilization", 0.90)),
                extra_vllm_args=extra_prof_args,
                dry_run=False,
            )
            vllm_cmd = build_vllm_serve_command(
                cfg,
                enable_prefix_caching=(target.mode == "warm_shared_prefix_rag"),
                supported_help_text=help_text,
            )
            env = os.environ.copy()
            env["HF_HOME"] = "/hf_cache"
            env["VLLM_LOGGING_LEVEL"] = "DEBUG"
            env.update(extra_prof_env)

            started_at = _utc_now()
            cancel = GracefulCancellation()
            base_url = "http://127.0.0.1:8000"
            workload_summary: dict[str, Any] = {}
            snap_info: dict[str, Any] = {}
            server_error: str | None = None
            proc: subprocess.Popen[Any] | None = None

            with open(log_path, "w", encoding="utf-8") as log_fh:
                try:
                    print(f"[profile:{target.profile_id}] Launching torch_profiler: {' '.join(vllm_cmd)}", flush=True)
                    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                    healthy, err = asyncio.run(_wait_for_vllm_health(proc, log_path, base_url, 600.0, cancel))
                    if not healthy:
                        server_error = err
                    else:
                        snap_info = verify_hf_cache_snapshot(
                            target.model_repo, target.hf_commit_sha, hf_home=Path("/hf_cache")
                        )
                        workload_summary = asyncio.run(
                            _fire_profile_workload(base_url, cfg, target, use_torch_profiler_endpoints=True)
                        )
                finally:
                    if proc is not None:
                        _terminate_process(proc)
                    time.sleep(3.0)

            torch_result: dict[str, Any] | None = None
            traces = _find_torch_profiler_traces(torch_trace_dir)
            if traces:
                torch_result = parse_torch_profiler_trace(traces[0], top_k=25)

            # Fallback to nsys CUPTI-only if torch_profiler produced 0 CUDA kernels and nsys is installed
            nsys_result: dict[str, Any] | None = None
            if (not torch_result or torch_result.get("total_cuda_kernel_ms", 0.0) <= 0) and has_nsys:
                nsys_prefix = prof_dir / f"{target.profile_id}_nsys"
                cfg_nsys = WorkerConfig(
                    experiment_id=target.profile_id,
                    job_id="v3_modal_kernel_profile_nsys",
                    model_repo=target.model_repo,
                    model_family=target.model_family,
                    hardware_target=gpu_label,
                    quant_format=target.quant_format,
                    kv_cache_dtype=target.kv_cache_dtype,
                    output_dir=out_root,
                    hf_commit_sha=target.hf_commit_sha,
                    max_tokens=target.max_tokens,
                    port=8000,
                    gpu_memory_utilization=float(spec.get("gpu_memory_utilization", 0.90)),
                    dry_run=False,
                )
                vllm_cmd_nsys = build_vllm_serve_command(
                    cfg_nsys,
                    enable_prefix_caching=(target.mode == "warm_shared_prefix_rag"),
                    supported_help_text=help_text,
                )
                launch_nsys = build_nsys_profile_command(vllm_cmd_nsys, nsys_prefix)
                env_nsys = os.environ.copy()
                env_nsys["HF_HOME"] = "/hf_cache"
                env_nsys["VLLM_LOGGING_LEVEL"] = "DEBUG"
                nsys_log = prof_dir / "vllm_nsys_server.log"
                proc_n: subprocess.Popen[Any] | None = None
                with open(nsys_log, "w", encoding="utf-8") as nfh:
                    try:
                        print(f"[profile:{target.profile_id}] Fallback nsys: {' '.join(launch_nsys)}", flush=True)
                        proc_n = subprocess.Popen(launch_nsys, stdout=nfh, stderr=subprocess.STDOUT, env=env_nsys)
                        h2, err2 = asyncio.run(_wait_for_vllm_health(proc_n, nsys_log, base_url, 600.0, cancel))
                        if h2:
                            workload_summary = asyncio.run(
                                _fire_profile_workload(base_url, cfg_nsys, target, use_torch_profiler_endpoints=False)
                            )
                        else:
                            server_error = err2
                    finally:
                        if proc_n is not None and proc_n.poll() is None:
                            import signal

                            try:
                                proc_n.send_signal(signal.SIGINT)
                                proc_n.wait(timeout=45)
                            except Exception:
                                _terminate_process(proc_n)
                        time.sleep(3.0)
                nsys_rep = nsys_prefix.with_suffix(".nsys-rep")
                if nsys_rep.exists():
                    csv_prefix = prof_dir / f"{target.profile_id}_stats"
                    sp = subprocess.run(
                        [
                            "nsys",
                            "stats",
                            "--report",
                            "cuda_gpu_kern_sum",
                            "--format",
                            "csv",
                            "--output",
                            str(csv_prefix),
                            str(nsys_rep),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    csv_files = sorted(prof_dir.glob("*cuda_gpu_kern_sum*.csv"))
                    if csv_files:
                        nsys_result = parse_nsys_cuda_gpu_kern_sum_csv(
                            csv_files[0].read_text(encoding="utf-8", errors="replace"), top_k=25
                        )
                    elif sp.stdout:
                        nsys_result = parse_nsys_cuda_gpu_kern_sum_csv(sp.stdout, top_k=25)

            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            dispatch = _extract_worker_dispatch_evidence(log_text)
            primary = (
                torch_result
                if (torch_result and torch_result.get("total_cuda_kernel_ms", 0.0) > 0)
                else nsys_result
            )

            # Remove huge raw trace JSONs after parsing to keep volume lean? Keep small summary + compressed trace!
            for tr in traces:
                if tr.suffix == ".json" and tr.stat().st_size > 25 * 1024 * 1024:
                    import gzip

                    gz_path = tr.with_suffix(".json.gz")
                    with open(tr, "rb") as fin, gzip.open(gz_path, "wb", compresslevel=6) as fout:
                        shutil.copyfileobj(fin, fout)
                    tr.unlink()

            rec = {
                "evidence_level": "LEVEL_4_KERNEL_DIAGNOSTIC",
                "profile_id": target.profile_id,
                "label": target.label,
                "gpu": gpu_label,
                "model_repo": target.model_repo,
                "hf_commit_sha": target.hf_commit_sha,
                "quant_format": target.quant_format,
                "kv_cache_dtype": target.kv_cache_dtype,
                "mode": target.mode,
                "context_bucket": target.context_bucket,
                "concurrency": target.concurrency,
                "n_requests": target.n_requests,
                "started_at_utc": started_at,
                "finished_at_utc": _utc_now(),
                "is_dry_run": False,
                "server_error": server_error,
                "snapshot_provenance": snap_info,
                "workload_summary": workload_summary,
                "dispatch_evidence": dispatch,
                "primary_result": primary,
                "torch_profiler_result": torch_result,
                "nsys_result": nsys_result,
            }
            _atomic_json(per_target_json, rec)
            existing_by_id[target.profile_id] = rec
            completed_ids.append(target.profile_id)

            env_manifest = capture_environment_manifest(gpu_label, dry_run=False)
            payload = {
                "generated_at_utc": _utc_now(),
                "is_dry_run": False,
                "hardware_target": gpu_label,
                "environment": env_manifest.model_dump(),
                "profiles": list(existing_by_id.values()),
            }
            _atomic_json(summary_out, payload)
            write_kernel_profile_csv(payload, csv_out)
            results_vol.commit()
    finally:
        hf_cache_vol.commit()
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_kernel_profile",
                "gpu": gpu_label,
                "completed_ids": completed_ids,
                "summary_out": str(summary_out),
                "n_profiles_total": len(existing_by_id),
                "n_with_kernels": sum(
                    1
                    for p in existing_by_id.values()
                    if ((p.get("primary_result") or {}).get("total_cuda_kernel_ms") or 0.0) > 0
                ),
                "container_wall_sec": round(time.monotonic() - t0, 3),
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# 5. Level 3 Unprofiled V3 Benchmark Unit (worker_cell.py)
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_worker_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=49152,
    timeout=3000,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_benchmark_unit(gpu_label: str, run_subdir: str, spec_json: str) -> dict[str, Any]:
    """Level 3 unprofiled V3 benchmark cell via `bench/worker_cell.py`."""
    from bench.worker_cell import WorkerConfig, run_worker_cell, tier_order_for_replicate

    t0 = time.monotonic()
    spec = json.loads(spec_json)
    out_root = Path("/results") / run_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    shas = _load_registry_shas()

    model_repo = spec["model_repo"]
    hf_sha = spec.get("hf_commit_sha") or shas.get(model_repo)
    run_index = int(spec.get("run_index", 1))
    tier_order = spec.get("tier_order") or tier_order_for_replicate(run_index)

    cfg = WorkerConfig(
        experiment_id=spec["experiment_id"],
        job_id=spec.get("job_id", "v3_modal"),
        model_repo=model_repo,
        model_family=spec["model_family"],
        hardware_target=spec.get("hardware_target", gpu_label),
        quant_format=spec["quant_format"],
        kv_cache_dtype=spec["kv_cache_dtype"],
        output_dir=out_root,
        hf_commit_sha=hf_sha,
        seed=int(spec.get("seed", 42)),
        max_tokens=int(spec.get("max_tokens", 256)),
        max_model_len=int(spec.get("max_model_len", 20480)),
        cold_buckets=tuple(spec.get("cold_buckets", ["8k"])),
        warm_buckets=tuple(spec.get("warm_buckets", ["8k"])),
        modes=tuple(spec.get("modes", ["cold_prefill", "warm_shared_prefix_rag"])),
        cold_concurrencies=tuple(spec.get("cold_concurrencies", [1, 4, 16, 64])),
        warm_concurrencies=tuple(spec.get("warm_concurrencies", [1, 16, 64])),
        gpu_memory_utilization=float(spec.get("gpu_memory_utilization", 0.90)),
        max_num_seqs=int(spec.get("max_num_seqs", 64)),
        cell_timeout_sec=float(spec.get("cell_timeout_sec", 2600.0)),
        run_index=run_index,
        tier_order=tier_order,
        model_registry_path=Path("/app/reports/model_registry.json"),
        resume=bool(spec.get("resume", True)),
        dry_run=False,
    )

    try:
        rec = run_worker_cell(cfg)
    finally:
        hf_cache_vol.commit()
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_benchmark_unit",
                "gpu": gpu_label,
                "experiment_id": rec.experiment_id,
                "run_index": rec.run_index,
                "tier_order": rec.tier_order,
                "outcome": rec.outcome,
                "exact_error": rec.exact_error,
                "completed_tiers": rec.completed_tiers,
                "cell_wall_sec": rec.wall_time_sec,
                "container_wall_sec": round(time.monotonic() - t0, 3),
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# 6. Open-Loop Poisson QPS + 72-Prompt Hard Quality Breakpoint Suite
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_worker_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=49152,
    timeout=3000,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_open_loop_and_hard_eval(gpu_label: str, run_subdir: str, spec_json: str) -> dict[str, Any]:
    """Boot vLLM once for a config and run Open-Loop Poisson QPS and/or 72-prompt Hard Eval."""
    from bench.hard_eval import run_hard_eval_async
    from bench.open_loop_bench import run_open_loop_sweep_async
    from bench.worker_cell import (
        GracefulCancellation,
        WorkerConfig,
        _probe_vllm_supported_flags,
        _terminate_process,
        _wait_for_vllm_health,
        build_vllm_serve_command,
        verify_hf_cache_snapshot,
    )

    t0 = time.monotonic()
    spec = json.loads(spec_json)
    out_root = Path("/results") / run_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    shas = _load_registry_shas()

    exp_id = spec["experiment_id"]
    model_repo = spec["model_repo"]
    hf_sha = spec.get("hf_commit_sha") or shas.get(model_repo)
    do_open_loop = bool(spec.get("run_open_loop", True))
    do_hard_eval = bool(spec.get("run_hard_eval", True))
    port = int(spec.get("port", 8000))

    cfg = WorkerConfig(
        experiment_id=exp_id,
        job_id="v3_modal_ext_validity",
        model_repo=model_repo,
        model_family=spec.get("model_family", "qwen3_8"),
        hardware_target=gpu_label,
        quant_format=spec["quant_format"],
        kv_cache_dtype=spec["kv_cache_dtype"],
        output_dir=out_root,
        hf_commit_sha=hf_sha,
        max_model_len=int(spec.get("max_model_len", 20480)),
        port=port,
        gpu_memory_utilization=float(spec.get("gpu_memory_utilization", 0.90)),
        dry_run=False,
    )

    help_text = _probe_vllm_supported_flags()
    vllm_cmd = build_vllm_serve_command(
        cfg,
        enable_prefix_caching=True,
        supported_help_text=help_text,
    )
    env = os.environ.copy()
    env["HF_HOME"] = "/hf_cache"
    log_dir = out_root / "ext_validity_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{exp_id}_vllm.log"

    cancel = GracefulCancellation()
    base_url = f"http://127.0.0.1:{port}"
    proc: subprocess.Popen[Any] | None = None
    open_loop_res: dict[str, Any] | None = None
    hard_eval_res: dict[str, Any] | None = None
    server_error: str | None = None
    snap_info: dict[str, Any] = {}

    try:
        with open(log_path, "w", encoding="utf-8") as log_fh:
            print(f"[ext:{exp_id}] Launching: {' '.join(vllm_cmd)}", flush=True)
            proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
            healthy, err = asyncio.run(_wait_for_vllm_health(proc, log_path, base_url, 600.0, cancel))
            if not healthy:
                server_error = err
            else:
                snap_info = verify_hf_cache_snapshot(model_repo, hf_sha, hf_home=Path("/hf_cache"))
                if do_open_loop:
                    qps_levels = tuple(float(x) for x in spec.get("qps_levels", [0.5, 1.0, 2.0, 4.0, 8.0]))
                    open_loop_res = asyncio.run(
                        run_open_loop_sweep_async(
                            experiment_id=exp_id,
                            model_repo=model_repo,
                            base_url=base_url,
                            output_dir=out_root,
                            qps_levels=qps_levels,
                            requests_per_qps=int(spec.get("requests_per_qps", 24)),
                            max_tokens=int(spec.get("open_loop_max_tokens", 128)),
                            seed=int(spec.get("seed", 42)),
                            dry_run=False,
                        )
                    )
                    results_vol.commit()
                if do_hard_eval:
                    hard_eval_res = asyncio.run(
                        run_hard_eval_async(
                            experiment_id=exp_id,
                            model_repo=model_repo,
                            base_url=base_url,
                            output_dir=out_root,
                            concurrency=int(spec.get("hard_eval_concurrency", 8)),
                            max_tokens=int(spec.get("hard_eval_max_tokens", 384)),
                            dry_run=False,
                        )
                    )
                    results_vol.commit()
    finally:
        if proc is not None:
            _terminate_process(proc)
        hf_cache_vol.commit()
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_open_loop_and_hard_eval",
                "gpu": gpu_label,
                "experiment_id": exp_id,
                "server_error": server_error,
                "snapshot_verified": snap_info.get("cache_verified"),
                "open_loop_tiers": len((open_loop_res or {}).get("tiers", [])),
                "hard_eval_overall": (hard_eval_res or {}).get("overall"),
                "container_wall_sec": round(time.monotonic() - t0, 3),
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# 7. Combined Track B / Track C Level 1 Probe + Level 2 Strict W8A8 Smoke
#    (Single container to eliminate redundant cold-start burn on B200/H200/RTX)
# ---------------------------------------------------------------------------


def _check_gpu_gate_in_container(
    gpu_label: str, vram_mib: float | None, cc: str | None
) -> tuple[bool, str]:
    vram = float(vram_mib or 0.0)
    try:
        sm_parts = tuple(int(x) for x in str(cc or "").split(".")[:2])
    except ValueError:
        sm_parts = (0, 0)
    if gpu_label == "B200":
        if vram < 170000.0:
            return False, f"b200_vram_below_170000:{vram}"
        if sm_parts != (10, 0):
            return False, f"b200_sm_mismatch:{cc}!=10.0"
        return True, "ok"
    if gpu_label == "H200":
        if vram < 135000.0:
            return False, f"h200_vram_below_135000:{vram}"
        if sm_parts != (9, 0):
            return False, f"h200_sm_mismatch:{cc}!=9.0"
        return True, "ok"
    if gpu_label == "RTX-PRO-6000":
        if vram < 90000.0:
            return False, f"rtx_pro_6000_vram_below_90000:{vram}"
        if sm_parts != (12, 0):
            return False, f"rtx_pro_6000_sm_mismatch:{cc}!=12.0"
        return True, "ok"
    return (vram >= 75000.0 and sm_parts >= (8, 9)), f"generic_gate:vram={vram},sm={cc}"


def _detect_sm_wheel_incompatibility(text: str) -> bool:
    low = (text or "").lower()
    patterns = (
        "no kernel image is available",
        "not compatible with the current pytorch installation",
        "unsupported gpu architecture",
        "ptxas fatal",
        "sm_100",
        "sm_120",
        "invalid device function",
        "illegal instruction",
        "cudaerrornokernelimagefordevice",
        "arch=compute_100",
    )
    return any(p in low for p in patterns)


@app.function(
    image=gpu_worker_image,
    gpu="B200",
    cpu=4.0,
    memory=65536,
    timeout=1800,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_b1_probe_and_strict_smoke(gpu_label: str, run_subdir: str, spec_json: str) -> dict[str, Any]:
    """Combined Level 1 HW probe + Level 2 VLLM_STRICT_QUANT_SCHEME=1 W8A8 smoke (kv=auto & kv=fp8)."""
    import httpx

    from bench.profile_kernels import parse_torch_profiler_trace
    from bench.worker_cell import (
        GracefulCancellation,
        WorkerConfig,
        _probe_vllm_supported_flags,
        _terminate_process,
        _wait_for_vllm_health,
        build_vllm_serve_command,
        capture_environment_manifest,
        verify_hf_cache_snapshot,
    )

    t0 = time.monotonic()
    spec = json.loads(spec_json)
    out_prefix = spec.get("out_prefix", "track_b")
    smoke_prefix = spec.get("smoke_prefix", out_prefix)
    model_repo = spec.get("model_repo", "Qwen/Qwen3.8-27B-FP8")
    shas = _load_registry_shas()
    hf_sha = spec.get("hf_commit_sha") or shas.get(model_repo)
    kv_dtypes = list(spec.get("kv_dtypes", ["auto", "fp8"]))
    out_root = Path("/results") / run_subdir
    out_root.mkdir(parents=True, exist_ok=True)

    probe: dict[str, Any] = {
        "evidence_level": "LEVEL_1_HARDWARE_PROBE",
        "probed_at_utc": _utc_now(),
        "requested_gpu": gpu_label,
        "hostname": platform.node(),
        "python_version": sys.version,
        "gpu_name": None,
        "vram_total_mib": None,
        "vram_total_gib": None,
        "compute_capability": None,
        "driver_version": None,
        "torch_device_props": None,
        "software": {},
        "pytorch_fp8_test": {},
        "triton_fp8_diagnostic": {},
        "tools": {
            "nsys": shutil.which("nsys"),
            "nvidia_smi": shutil.which("nvidia-smi"),
            "nvcc": shutil.which("nvcc"),
            "vllm": shutil.which("vllm"),
        },
    }
    smoke_summaries: dict[str, Any] = {}
    wheel_incompatible = False
    wheel_error_excerpt = ""
    gate_ok = False
    gate_reason = "not_checked"

    try:
        smi_csv = _run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit",
                "--format=csv,noheader,nounits",
            ]
        )
        probe["nvidia_smi_csv"] = smi_csv
        if smi_csv["rc"] == 0 and smi_csv["stdout"].strip():
            parts = [p.strip() for p in smi_csv["stdout"].strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                probe["gpu_name"] = parts[0]
                try:
                    probe["vram_total_mib"] = float(parts[1])
                    probe["vram_total_gib"] = round(float(parts[1]) / 1024.0, 3)
                except ValueError:
                    pass
                probe["compute_capability"] = parts[2]
                probe["driver_version"] = parts[3]

        for pkg in ("torch", "triton", "flashinfer", "vllm", "transformers", "compressed_tensors", "scipy"):
            try:
                mod = __import__(pkg)
                probe["software"][pkg] = str(getattr(mod, "__version__", "installed"))
            except Exception as exc:
                probe["software"][pkg] = f"unavailable:{type(exc).__name__}:{exc}"

        import torch

        probe["software"]["torch_cuda_version"] = str(torch.version.cuda)
        probe["software"]["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            probe["torch_device_props"] = {
                "name": props.name,
                "major": int(props.major),
                "minor": int(props.minor),
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_mib": round(props.total_memory / (1024**2), 2),
                "total_memory_gib": round(props.total_memory / (1024**3), 3),
                "multi_processor_count": int(props.multi_processor_count),
            }
            probe["compute_capability"] = f"{props.major}.{props.minor}"

            # Hardware gate check (fail fast before heavy work)
            gate_ok, gate_reason = _check_gpu_gate_in_container(
                gpu_label, probe["vram_total_mib"], probe["compute_capability"]
            )
            probe["hardware_gate"] = {"passed": gate_ok, "reason": gate_reason}

            # PyTorch _scaled_mm test
            fp8_res: dict[str, Any] = {
                "has_float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
                "has_float8_e5m2": hasattr(torch, "float8_e5m2"),
                "has_scaled_mm": hasattr(torch, "_scaled_mm"),
            }
            for dt_name in ("float8_e4m3fn", "float8_e5m2"):
                entry: dict[str, Any] = {"ok": False, "error": None}
                try:
                    dt = getattr(torch, dt_name)
                    a = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16).to(dt)
                    b = torch.randn((64, 32), device="cuda", dtype=torch.bfloat16).to(dt).t()
                    sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    out = torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
                    torch.cuda.synchronize()
                    entry["ok"] = True
                    entry["output_shape"] = list(out.shape)
                except Exception as exc:
                    err_s = f"{type(exc).__name__}: {exc}"
                    entry["error"] = err_s
                    if _detect_sm_wheel_incompatibility(err_s):
                        wheel_incompatible = True
                        wheel_error_excerpt = err_s[:500]
                fp8_res[dt_name] = entry
            probe["pytorch_fp8_test"] = fp8_res

            # Triton fp8e4nv test
            triton_diag: dict[str, Any] = {"ok": False, "error": None}
            try:
                import triton
                import triton.language as tl

                @triton.jit
                def _fp8_copy_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
                    pid = tl.program_id(0)
                    offs = pid * BLOCK + tl.arange(0, BLOCK)
                    mask = offs < n_elements
                    val = tl.load(x_ptr + offs, mask=mask)
                    fp8_val = val.to(tl.float8e4nv)
                    tl.store(y_ptr + offs, fp8_val.to(tl.bfloat16), mask=mask)

                x = torch.randn(128, device="cuda", dtype=torch.bfloat16)
                y = torch.empty_like(x)
                _fp8_copy_kernel[(1,)](x, y, 128, BLOCK=128)
                torch.cuda.synchronize()
                triton_diag["ok"] = True
                triton_diag["max_abs_err"] = round(float((x - y).abs().max().item()), 5)
            except Exception as exc:
                err_s = f"{type(exc).__name__}: {exc}"
                triton_diag["error"] = err_s
                if _detect_sm_wheel_incompatibility(err_s):
                    wheel_incompatible = True
                    wheel_error_excerpt = err_s[:500]
            probe["triton_fp8_diagnostic"] = triton_diag

        # Freeze lockfile & env manifest
        freeze_res = _run_cmd([sys.executable, "-m", "pip", "freeze"], timeout=60)
        lock_text = freeze_res["stdout"] if freeze_res["rc"] == 0 else ""
        (out_root / f"requirements-worker-lock-{out_prefix}.txt").write_text(lock_text, encoding="utf-8")
        env_manifest = capture_environment_manifest(gpu_label, dry_run=False)
        _atomic_json(out_root / f"env_manifest_{out_prefix}.json", env_manifest.model_dump())
        _atomic_json(out_root / f"hardware_probe_{out_prefix}.json", probe)
        results_vol.commit()

        # Run Level 2 strict W8A8 smoke ONLY if hardware gate passed & PyTorch/Triton wheel ok
        if gate_ok and not wheel_incompatible:
            help_text = _probe_vllm_supported_flags()
            for kv in kv_dtypes:
                smoke_id = f"{smoke_prefix}_strict_fp8_w8a8_kv_{kv}"
                smoke_dir = out_root / "level2_smoke" / smoke_id
                smoke_dir.mkdir(parents=True, exist_ok=True)
                trace_dir = smoke_dir / "torch_traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                log_path = smoke_dir / "vllm_strict_smoke.log"

                extra_prof_args, extra_prof_env = _vllm_profiler_flags_and_env(trace_dir, help_text)
                cfg = WorkerConfig(
                    experiment_id=smoke_id,
                    job_id="level2_smoke",
                    model_repo=model_repo,
                    model_family="qwen3_8",
                    hardware_target=gpu_label,
                    quant_format="fp8",
                    kv_cache_dtype=kv,
                    output_dir=smoke_dir,
                    hf_commit_sha=hf_sha,
                    max_tokens=32,
                    max_model_len=20480,
                    port=8000,
                    gpu_memory_utilization=0.90,
                    extra_vllm_args=extra_prof_args,
                    dry_run=False,
                )
                vllm_cmd = build_vllm_serve_command(
                    cfg, enable_prefix_caching=False, supported_help_text=help_text
                )
                env = os.environ.copy()
                env["HF_HOME"] = "/hf_cache"
                env["VLLM_LOGGING_LEVEL"] = "DEBUG"
                env["VLLM_STRICT_QUANT_SCHEME"] = "1"
                env.update(extra_prof_env)

                cancel = GracefulCancellation()
                base_url = "http://127.0.0.1:8000"
                proc: subprocess.Popen[Any] | None = None
                healthy = False
                startup_err: str | None = None
                req_results: list[dict[str, Any]] = []
                snap_info: dict[str, Any] = {}
                profile_endpoints: dict[str, Any] = {}
                kernel_trace_summary: dict[str, Any] | None = None

                with open(log_path, "w", encoding="utf-8") as log_fh:
                    try:
                        print(f"[b1-smoke:{smoke_id}] Launching strict W8A8 kv={kv}", flush=True)
                        proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                        healthy, startup_err = asyncio.run(_wait_for_vllm_health(proc, log_path, base_url, 480.0, cancel))
                        if healthy:
                            snap_info = verify_hf_cache_snapshot(model_repo, hf_sha, hf_home=Path("/hf_cache"))
                            prompts = [
                                'Return JSON {"status": "ok", "step": 1}. No other text.',
                                'Return JSON {"status": "ok", "step": 2}. No other text.',
                            ]

                            async def _run_reqs(
                                _url: str = base_url,
                                _prompts: list[str] = prompts,
                                _pe: dict[str, Any] = profile_endpoints,
                                _rr: list[dict[str, Any]] = req_results,
                            ) -> None:
                                async with httpx.AsyncClient(timeout=180.0) as client:
                                    try:
                                        r_st = await client.post(f"{_url}/start_profile")
                                        _pe["start_profile_status"] = r_st.status_code
                                    except Exception as exc:
                                        _pe["start_profile_error"] = str(exc)
                                    for idx, pt in enumerate(_prompts, start=1):
                                        pl = {
                                            "model": model_repo,
                                            "messages": [{"role": "user", "content": pt}],
                                            "temperature": 0.0,
                                            "max_tokens": 32,
                                            "seed": 42,
                                            "chat_template_kwargs": {"enable_thinking": False},
                                        }
                                        tr0 = time.perf_counter()
                                        try:
                                            resp = await client.post(f"{_url}/v1/chat/completions", json=pl)
                                            lat_ms = round((time.perf_counter() - tr0) * 1000.0, 2)
                                            if resp.status_code == 200:
                                                body = resp.json()
                                                ch = (body.get("choices") or [{}])[0]
                                                _rr.append(
                                                    {
                                                        "req_index": idx,
                                                        "ok": True,
                                                        "http_status": 200,
                                                        "latency_ms": lat_ms,
                                                        "content": (ch.get("message") or {}).get("content"),
                                                        "usage": body.get("usage"),
                                                    }
                                                )
                                            else:
                                                _rr.append(
                                                    {
                                                        "req_index": idx,
                                                        "ok": False,
                                                        "http_status": resp.status_code,
                                                        "error": resp.text[:400],
                                                    }
                                                )
                                        except Exception as exc:
                                            _rr.append({"req_index": idx, "ok": False, "error": str(exc)})
                                    try:
                                        r_sp = await client.post(f"{_url}/stop_profile")
                                        _pe["stop_profile_status"] = r_sp.status_code
                                        await asyncio.sleep(3.0)
                                    except Exception as exc:
                                        _pe["stop_profile_error"] = str(exc)

                            asyncio.run(_run_reqs())
                    finally:
                        if proc is not None:
                            _terminate_process(proc)
                        time.sleep(2.5)

                log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
                dispatch = _extract_worker_dispatch_evidence(log_text)
                traces = _find_torch_profiler_traces(trace_dir)
                if traces:
                    kernel_trace_summary = parse_torch_profiler_trace(traces[0], top_k=25)

                top_k_names = [k["kernel_name"].lower() for k in (kernel_trace_summary or {}).get("top_kernels", [])]
                kernel_has_marlin = any("marlin" in n for n in top_k_names)
                kernel_has_native_fp8 = any(
                    any(tok in n for tok in ("fp8", "e4m3", "cutlass", "nvjet", "scaled", "sm90", "sm100", "sm120", "w8a8", "triton"))
                    for n in top_k_names
                ) and not kernel_has_marlin
                worker_kernel_verified = bool(
                    kernel_trace_summary and kernel_trace_summary.get("total_cuda_kernel_ms", 0.0) > 0
                )
                both_ok = len(req_results) == 2 and all(r.get("ok") for r in req_results)

                if not healthy:
                    if _detect_sm_wheel_incompatibility((startup_err or "") + "\n" + log_text[-4000:]):
                        classification = "INCOMPATIBLE_WHEEL"
                        wheel_incompatible = True
                        wheel_error_excerpt = (startup_err or log_text[-1200:])[:1000]
                    else:
                        classification = "STRICT_FP8_UNSUPPORTED"
                elif dispatch["marlin_fallback_detected"] or kernel_has_marlin:
                    classification = "STRICT_FP8_UNSUPPORTED"
                elif both_ok and worker_kernel_verified and (kernel_has_native_fp8 or dispatch["native_fp8_dispatch_hint"]):
                    classification = "W8A8_SMOKE_PASS"
                else:
                    classification = "W8A8_PATH_UNVERIFIED"

                payload = {
                    "evidence_level": "LEVEL_2_MODEL_SMOKE_TEST",
                    "smoke_id": smoke_id,
                    "gpu": gpu_label,
                    "model_repo": model_repo,
                    "hf_commit_sha": hf_sha,
                    "kv_cache_dtype": kv,
                    "strict_quant_enabled": True,
                    "classification": classification,
                    "server_healthy": healthy,
                    "startup_error": startup_err,
                    "snapshot_provenance": snap_info,
                    "requests": req_results,
                    "both_requests_succeeded": both_ok,
                    "dispatch_evidence": dispatch,
                    "profile_endpoints": profile_endpoints,
                    "worker_kernel_evidence_verified": worker_kernel_verified,
                    "kernel_has_marlin": kernel_has_marlin,
                    "kernel_has_native_fp8": kernel_has_native_fp8,
                    "worker_kernel_summary": kernel_trace_summary,
                    "log_tail": log_text[-3000:],
                    "finished_at_utc": _utc_now(),
                }
                _atomic_json(smoke_dir / "smoke_result.json", payload)
                smoke_summaries[kv] = {
                    "classification": classification,
                    "server_healthy": healthy,
                    "both_requests_succeeded": both_ok,
                    "worker_kernel_evidence_verified": worker_kernel_verified,
                    "kernel_has_marlin": kernel_has_marlin,
                    "kernel_has_native_fp8": kernel_has_native_fp8,
                }
                results_vol.commit()
                if wheel_incompatible:
                    # Fail fast — do not spend extra GPU seconds on kv=fp8 if SM wheel is broken
                    break
    finally:
        hf_cache_vol.commit()
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_b1_probe_and_strict_smoke",
                "gpu": gpu_label,
                "out_prefix": out_prefix,
                "gpu_name": probe["gpu_name"],
                "vram_total_mib": probe["vram_total_mib"],
                "compute_capability": probe["compute_capability"],
                "hardware_gate_passed": gate_ok,
                "hardware_gate_reason": gate_reason,
                "wheel_incompatible": wheel_incompatible,
                "wheel_error_excerpt": wheel_error_excerpt,
                "scaled_mm_e4m3_ok": (probe["pytorch_fp8_test"].get("float8_e4m3fn") or {}).get("ok"),
                "triton_fp8e4nv_ok": probe["triton_fp8_diagnostic"].get("ok"),
                "smoke_summaries": smoke_summaries,
                "container_wall_sec": round(time.monotonic() - t0, 3),
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# 8. Track C1: Exact 1,600-Token Prefix-Alignment Causal Ablation (A100-80GB)
# ---------------------------------------------------------------------------


@app.function(
    image=gpu_worker_image,
    gpu="A100-80GB",
    cpu=4.0,
    memory=49152,
    timeout=1800,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_prefix_alignment_ablation(gpu_label: str, run_subdir: str, spec_json: str) -> dict[str, Any]:
    """2x2 Causal Crossover Ablation: prefix_tokens in (7488 = 9*832, 8000 = 5*1600) x kv in (auto, fp8)."""
    import httpx
    import numpy as np
    from transformers import AutoTokenizer

    from bench.worker_cell import (
        GracefulCancellation,
        WorkerConfig,
        _probe_vllm_supported_flags,
        _terminate_process,
        _wait_for_vllm_health,
        build_vllm_serve_command,
        verify_hf_cache_snapshot,
    )

    t0 = time.monotonic()
    spec = json.loads(spec_json)
    model_repo = spec.get("model_repo", "nicosuter/Qwen3.8-27B-AWQ")
    shas = _load_registry_shas()
    hf_sha = spec.get("hf_commit_sha") or shas.get(model_repo)
    target_prefixes = [int(x) for x in spec.get("target_prefix_tokens", [7488, 8000])]
    concurrency = int(spec.get("concurrency", 64))
    n_requests = int(spec.get("n_requests", 64))
    max_tokens = int(spec.get("max_tokens", 128))

    out_dir = Path("/results") / run_subdir / "causal_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use real pinned tokenizer to craft exact-token-count shared prefixes
    tok = AutoTokenizer.from_pretrained(model_repo, revision=hf_sha, cache_dir="/hf_cache/hub")

    def _build_exact_prefix_system_prompt(target_sys_tokens: int, tag: str) -> tuple[str, int]:
        # Chat template adds a small fixed header around system prompt; align total prefix tokens before
        # the unique user query so the shared prefix boundary lands EXACTLY on `target_sys_tokens`.
        base_header = (
            f"You are an enterprise SRE telemetry analyst (ablation_tag={tag}). "
            "Read the shared corpus below and answer the user query concisely in valid JSON.\n"
        )
        unit = " [NODE-LOG] service=inference-gateway region=us-east-1 status=NOMINAL latency_p99=18ms."
        # Binary search over number of filler words to hit exact token count for the prefix
        probe_user = "QUERY_BOUNDARY_MARKER"

        def _prefix_len(text: str) -> int:
            msgs = [{"role": "system", "content": text}, {"role": "user", "content": probe_user}]
            rendered = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            before_marker = rendered.split(probe_user, 1)[0]
            return len(tok.encode(before_marker, add_special_tokens=False))

        lo, hi = 1, 1200
        while lo < hi:
            mid = (lo + hi + 1) // 2
            cand = base_header + (unit * mid)
            if _prefix_len(cand) <= target_sys_tokens:
                lo = mid
            else:
                hi = mid - 1
        cur_text = base_header + (unit * lo)
        # Fine-tune single tokens with neutral filler words to hit exact target
        cur_len = _prefix_len(cur_text)
        pad_idx = 0
        while cur_len < target_sys_tokens and pad_idx < 512:
            nxt = cur_text + " ok"
            nxt_len = _prefix_len(nxt)
            if nxt_len > target_sys_tokens:
                break
            cur_text = nxt
            cur_len = nxt_len
            pad_idx += 1
        return cur_text, cur_len

    built_prefixes: dict[int, tuple[str, int]] = {}
    for tp in target_prefixes:
        built_prefixes[tp] = _build_exact_prefix_system_prompt(tp, f"align_{tp}")
        print(f"[ablation] Built prefix target={tp} -> exact_prefix_tokens={built_prefixes[tp][1]}", flush=True)

    help_text = _probe_vllm_supported_flags()
    cells_summary: list[dict[str, Any]] = []

    try:
        for kv in ("auto", "fp8"):
            exp_id = f"c1_ablation_ct48_kv_{kv}"
            cfg = WorkerConfig(
                experiment_id=exp_id,
                job_id="v3_modal_c1_causal_ablation",
                model_repo=model_repo,
                model_family="qwen3_8",
                hardware_target=gpu_label,
                quant_format="awq_compressed_tensors",
                kv_cache_dtype=kv,
                output_dir=out_dir,
                hf_commit_sha=hf_sha,
                max_tokens=max_tokens,
                max_model_len=20480,
                port=8000,
                gpu_memory_utilization=0.90,
                dry_run=False,
            )
            vllm_cmd = build_vllm_serve_command(
                cfg, enable_prefix_caching=True, supported_help_text=help_text
            )
            env = os.environ.copy()
            env["HF_HOME"] = "/hf_cache"
            env["VLLM_LOGGING_LEVEL"] = "DEBUG"
            log_path = out_dir / f"{exp_id}_vllm.log"
            cancel = GracefulCancellation()
            base_url = "http://127.0.0.1:8000"
            proc: subprocess.Popen[Any] | None = None

            with open(log_path, "w", encoding="utf-8") as log_fh:
                try:
                    print(f"[ablation] Launching {exp_id}: {' '.join(vllm_cmd)}", flush=True)
                    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                    healthy, err = asyncio.run(_wait_for_vllm_health(proc, log_path, base_url, 600.0, cancel))
                    if not healthy:
                        cells_summary.append({"kv_cache_dtype": kv, "error": err})
                        continue
                    snap_info = verify_hf_cache_snapshot(model_repo, hf_sha, hf_home=Path("/hf_cache"))

                    for tp in target_prefixes:
                        sys_prompt, exact_prefix_toks = built_prefixes[tp]
                        log_offset = log_path.stat().st_size if log_path.is_file() else 0

                        async def _run_cell(
                            _sys: str = sys_prompt,
                            _tp: int = tp,
                            _url: str = base_url,
                        ) -> tuple[list[dict[str, Any]], float]:
                            async with httpx.AsyncClient(
                                limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
                                timeout=300.0,
                            ) as client:
                                # 1 excluded warmup request to prime the shared prefix cache
                                w_pl = {
                                    "model": model_repo,
                                    "messages": [
                                        {"role": "system", "content": _sys},
                                        {
                                            "role": "user",
                                            "content": f"Warmup unique query #{_tp}-0: return JSON {{\"ok\": true, \"id\": 0}}.",
                                        },
                                    ],
                                    "temperature": 0.0,
                                    "top_p": 1.0,
                                    "seed": 42,
                                    "max_tokens": 32,
                                    "chat_template_kwargs": {"enable_thinking": False},
                                }
                                await client.post(f"{_url}/v1/chat/completions", json=w_pl)

                                sem = asyncio.Semaphore(concurrency)

                                async def _one(i: int) -> dict[str, Any]:
                                    async with sem:
                                        pl = {
                                            "model": model_repo,
                                            "messages": [
                                                {"role": "system", "content": _sys},
                                                {
                                                    "role": "user",
                                                    "content": (
                                                        f"Unique incident ticket #{_tp}-{i:04d} (nonce={i*7919}): "
                                                        "Summarize system health and emit JSON with keys "
                                                        "ticket_id, status, region, action, notes (approx 80-100 tokens)."
                                                    ),
                                                },
                                            ],
                                            "temperature": 0.0,
                                            "top_p": 1.0,
                                            "seed": 42,
                                            "max_tokens": max_tokens,
                                            "stream": True,
                                            "stream_options": {"include_usage": True},
                                            "chat_template_kwargs": {"enable_thinking": False},
                                        }
                                        tr0 = time.perf_counter()
                                        first_t: float | None = None
                                        comp_toks = 0
                                        prompt_toks = 0
                                        try:
                                            async with client.stream(
                                                "POST", f"{_url}/v1/chat/completions", json=pl
                                            ) as resp:
                                                if resp.status_code != 200:
                                                    return {"ok": False, "error": f"HTTP {resp.status_code}"}
                                                async for line in resp.aiter_lines():
                                                    if not line or not line.startswith("data:"):
                                                        continue
                                                    ds = line[5:].strip()
                                                    if ds == "[DONE]":
                                                        break
                                                    try:
                                                        ev = json.loads(ds)
                                                    except json.JSONDecodeError:
                                                        continue
                                                    u = ev.get("usage")
                                                    if isinstance(u, dict):
                                                        comp_toks = int(u.get("completion_tokens") or comp_toks)
                                                        prompt_toks = int(u.get("prompt_tokens") or prompt_toks)
                                                    ch = ev.get("choices") or []
                                                    if ch and (ch[0].get("delta") or {}).get("content"):
                                                        if first_t is None:
                                                            first_t = time.perf_counter()
                                            t_end = time.perf_counter()
                                            e2e_ms = (t_end - tr0) * 1000.0
                                            ttft_ms = (first_t - tr0) * 1000.0 if first_t is not None else e2e_ms
                                            tpot_ms = (
                                                (t_end - first_t) * 1000.0 / max(1, comp_toks - 1)
                                                if first_t is not None and comp_toks > 1
                                                else 0.0
                                            )
                                            return {
                                                "ok": True,
                                                "req_index": i,
                                                "prompt_tokens": prompt_toks,
                                                "completion_tokens": comp_toks,
                                                "ttft_ms": round(ttft_ms, 2),
                                                "tpot_ms": round(tpot_ms, 2),
                                                "e2e_ms": round(e2e_ms, 2),
                                            }
                                        except Exception as exc:
                                            return {"ok": False, "error": str(exc)}

                                t_batch0 = time.perf_counter()
                                rows = list(await asyncio.gather(*[_one(i) for i in range(1, n_requests + 1)]))
                                wall_s = max(1e-6, time.perf_counter() - t_batch0)
                                return rows, wall_s

                        rows, wall_s = asyncio.run(_run_cell())
                        # Sleep briefly so vLLM 10s metrics logger flushes Prefix cache hit rate
                        time.sleep(11.0)
                        log_chunk = log_path.read_text(encoding="utf-8", errors="replace")[log_offset:]
                        hit_rates = [
                            float(m.group(1))
                            for m in re.finditer(r"Prefix cache hit rate:\s*([0-9]+(?:\.[0-9]+)?)%", log_chunk)
                        ]
                        full_log = log_path.read_text(encoding="utf-8", errors="replace")
                        m_blk = re.search(r"Setting attention block size to\s+(\d+)\s+tokens", full_log)
                        block_size = int(m_blk.group(1)) if m_blk else None
                        m_attn = re.search(r"Using\s+(FLASH_ATTN|FLASHINFER|TRITON_ATTN)\s+attention backend", full_log)
                        attn_backend = m_attn.group(1) if m_attn else None

                        ok_rows = [r for r in rows if r.get("ok")]
                        tot_out = sum(int(r.get("completion_tokens") or 0) for r in ok_rows)
                        ttfts = [r["ttft_ms"] for r in ok_rows]
                        tpots = [r["tpot_ms"] for r in ok_rows]
                        prompt_tok_med = int(np.median([r["prompt_tokens"] for r in ok_rows])) if ok_rows else None

                        cell_rec = {
                            "kv_cache_dtype": kv,
                            "target_prefix_tokens": tp,
                            "exact_prefix_tokens": exact_prefix_toks,
                            "median_total_prompt_tokens": prompt_tok_med,
                            "attention_block_size_tokens": block_size,
                            "attention_backend": attn_backend,
                            "observed_prefix_cache_hit_rates_pct": hit_rates,
                            "final_prefix_cache_hit_rate_pct": hit_rates[-1] if hit_rates else None,
                            "concurrency": concurrency,
                            "n_requests": n_requests,
                            "n_ok": len(ok_rows),
                            "wall_time_sec": round(wall_s, 3),
                            "total_output_tokens": tot_out,
                            "direct_goodput_tok_s": round(tot_out / wall_s, 2),
                            "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2) if ttfts else None,
                            "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else None,
                            "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2) if tpots else None,
                            "snapshot_verified": snap_info.get("cache_verified"),
                        }
                        cells_summary.append(cell_rec)
                        (out_dir / f"ablation_{kv}_prefix{tp}.jsonl").write_text(
                            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
                        )
                        print(
                            f"[ablation] kv={kv} prefix={exact_prefix_toks} blk={block_size} "
                            f"hit={cell_rec['final_prefix_cache_hit_rate_pct']}% "
                            f"goodput={cell_rec['direct_goodput_tok_s']} tok/s TTFT_p50={cell_rec['ttft_p50_ms']}ms",
                            flush=True,
                        )
                finally:
                    if proc is not None:
                        _terminate_process(proc)
                    time.sleep(3.0)

        ablation_report = {
            "experiment": "C1_prefix_alignment_causal_ablation_2x2",
            "gpu": gpu_label,
            "model_repo": model_repo,
            "hf_commit_sha": hf_sha,
            "generated_at_utc": _utc_now(),
            "cells": cells_summary,
            "container_wall_sec": round(time.monotonic() - t0, 3),
        }
        _atomic_json(out_dir / "causal_ablation_summary.json", ablation_report)
    finally:
        hf_cache_vol.commit()
        results_vol.commit()

    return json.loads(
        json.dumps(
            {
                "task": "run_prefix_alignment_ablation",
                "gpu": gpu_label,
                "n_cells": len(cells_summary),
                "cells": cells_summary,
                "container_wall_sec": round(time.monotonic() - t0, 3),
            },
            default=str,
        )
    )


# ---------------------------------------------------------------------------
# Ephemeral Local Entrypoint (`modal run scripts/modal_v3_runner.py ...`)
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    task: str,
    gpu: str = "A100-80GB",
    run_subdir: str = "v3_modal_20261225",
    spec_json: str = "{}",
    spec_file: str = "",
    out_prefix: str = "a100_80g",
    timeout_sec: int = 2400,
    result_out: str = "",
) -> None:
    """Dispatch a single ephemeral Modal call with dynamic GPU & timeout."""
    # Zero-cost safe handoff sentinel: blocks legacy Track A p2 replicates & old Track B
    handoff_sentinel = REPO_ROOT / "data" / f"results_{run_subdir}" / ".handoff_to_b200_trackc"
    if handoff_sentinel.is_file():
        if task == "hardware_probe" and out_prefix == "track_b":
            print("[handoff] Sentinel active: deferring Track B to rebalanced B200/H200 + Track C orchestrator.", flush=True)
            sys.exit(42)
        if task == "benchmark" and spec_file and "a100" in Path(spec_file).name and "_r2" in Path(spec_file).name or (
            task == "benchmark" and spec_file and "a100" in Path(spec_file).name and "_r3" in Path(spec_file).name
        ):
            print("[handoff] Sentinel active: stopping further Track A p2 replicates ($0.00).", flush=True)
            sys.exit(42)

    if spec_file:
        spec_json = Path(spec_file).read_text(encoding="utf-8")

    if task == "prefetch":
        res = prefetch_hf_models.with_options(timeout=timeout_sec).remote(spec_json)
    elif task == "hardware_probe":
        res = run_hardware_probe.with_options(gpu=gpu, timeout=timeout_sec).remote(gpu, run_subdir, out_prefix)
    elif task == "b1_probe_and_smoke":
        res = run_b1_probe_and_strict_smoke.with_options(gpu=gpu, timeout=timeout_sec).remote(
            gpu, run_subdir, spec_json
        )
    elif task == "strict_fp8_smoke":
        res = run_strict_fp8_smoke.with_options(gpu=gpu, timeout=timeout_sec).remote(gpu, run_subdir, spec_json)
    elif task == "kernel_profile":
        res = run_kernel_profile.with_options(gpu=gpu, timeout=timeout_sec).remote(gpu, run_subdir, spec_json)
    elif task == "benchmark":
        res = run_benchmark_unit.with_options(gpu=gpu, timeout=timeout_sec).remote(gpu, run_subdir, spec_json)
    elif task == "ext_validity":
        res = run_open_loop_and_hard_eval.with_options(gpu=gpu, timeout=timeout_sec).remote(
            gpu, run_subdir, spec_json
        )
    elif task == "causal_ablation":
        res = run_prefix_alignment_ablation.with_options(gpu=gpu, timeout=timeout_sec).remote(
            gpu, run_subdir, spec_json
        )
    else:
        raise ValueError(f"Unknown task: {task!r}")

    payload = json.dumps(res, indent=2)
    print(f"__MODAL_RESULT_JSON__:{json.dumps(res)}", flush=True)
    if result_out:
        out_p = Path(result_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
