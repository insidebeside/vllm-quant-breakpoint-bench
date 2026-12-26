#!/usr/bin/env python3
"""Ephemeral Modal B200 compatibility probe for vLLM 0.36.0 (4 isolated C1 cells).

Verifies whether hybrid Mamba/Attention `block_size` inflation (`832 -> 1,600`)
under `--kv-cache-dtype fp8` reproduces on `vllm==0.36.0` with:
  1. Default hybrid prefix caching (`#50991`) — `--enable-prefix-caching` is NOT passed on CLI.
  2. `OMP_NUM_THREADS=1` set in the `vllm serve` environment.
  3. Strict per-cell server isolation (fresh `vllm serve` process + separate log per cell)
     inside a single B200 container, with GPU memory release verified between cells.
  4. Hard 22-minute container timeout guard (`1320s`).

Run via:
  .venv/bin/modal run bench/modal_v036_compat_probe.py
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "vllm-quant-v036-compat-probe"
HF_CACHE_VOL_NAME = "vllm-quant-hf-cache"
RESULTS_VOL_NAME = "vllm-quant-results-v3"
RUN_SUBDIR = "v3_6_compat_b200"

MODEL_REPO = "Qwen/Qwen3.8-27B-FP8"
HF_COMMIT_SHA = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"

HARD_TIMEOUT_SEC = 1320  # 22-minute hard cap
SOFT_ABORT_SEC = 1140  # Stop before starting a new cell if elapsed > 19 min

CELLS: tuple[dict[str, Any], ...] = (
    {"cell_id": "auto_7488", "kv_cache_dtype": "auto", "target_prefix_tokens": 7488},
    {"cell_id": "fp8_7488", "kv_cache_dtype": "fp8", "target_prefix_tokens": 7488},
    {"cell_id": "auto_8000", "kv_cache_dtype": "auto", "target_prefix_tokens": 8000},
    {"cell_id": "fp8_8000", "kv_cache_dtype": "fp8", "target_prefix_tokens": 8000},
)

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True)

v036_b200_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "curl", "pciutils", "procps", "ca-certificates")
    .run_commands(
        "pip install --no-cache-dir uv && "
        "uv pip install --system --only-binary vllm,torch,triton,flashinfer-python "
        "vllm==0.36.0 'ninja>=1.11.1' 'nvidia-ml-py>=12.535.133' "
        "'httpx>=0.27.0' 'numpy>=1.26.0' 'huggingface_hub>=0.25.0' 'hf-xet>=1.0.0'"
    )
    .env(
        {
            "HF_HOME": "/hf_cache",
            "PYTHONUNBUFFERED": "1",
            "VLLM_USAGE_STATS_DISABLED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _gpu_mem_used_mib() -> int:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return -1
    vals = [int(x.strip()) for x in proc.stdout.splitlines() if x.strip().isdigit()]
    return max(vals) if vals else -1


def _terminate_server_group(proc: subprocess.Popen[Any]) -> dict[str, Any]:
    """Terminate vllm serve process group cleanly and verify GPU VRAM release."""
    t_term0 = time.monotonic()
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        pgid = None

    if proc.poll() is None:
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)

    # Wait up to 30s for GPU memory to drop below 2000 MiB
    mem_mib = _gpu_mem_used_mib()
    deadline = time.monotonic() + 30.0
    while mem_mib > 2000 and time.monotonic() < deadline:
        time.sleep(1.0)
        mem_mib = _gpu_mem_used_mib()

    return {
        "terminate_wall_sec": round(time.monotonic() - t_term0, 2),
        "post_terminate_gpu_mem_mib": mem_mib,
    }


def _collect_hardware_probe() -> dict[str, Any]:
    import torch
    import transformers
    import vllm

    def _ver(mod_name: str) -> str | None:
        try:
            mod = __import__(mod_name)
            return getattr(mod, "__version__", None)
        except Exception:
            return None

    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap,power.limit",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    gpu_row = smi.stdout.strip().splitlines()[0] if smi.returncode == 0 and smi.stdout.strip() else ""
    parts = [p.strip() for p in gpu_row.split(",")] if gpu_row else []

    return {
        "probed_at_utc": _utc_now(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "vllm_version": getattr(vllm, "__version__", None),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "triton_version": _ver("triton"),
        "flashinfer_version": _ver("flashinfer"),
        "transformers_version": transformers.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": (
            list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
        ),
        "nvidia_smi": {
            "name": parts[0] if len(parts) > 0 else None,
            "driver_version": parts[1] if len(parts) > 1 else None,
            "memory_total": parts[2] if len(parts) > 2 else None,
            "compute_cap": parts[3] if len(parts) > 3 else None,
            "power_limit": parts[4] if len(parts) > 4 else None,
        },
    }


def _build_exact_prefix(tok: Any, target_sys_tokens: int, tag: str) -> tuple[str, int]:
    """Build shared system prefix so post-template prefix before user query equals target exactly."""
    base_header = (
        f"You are an enterprise SRE telemetry analyst (ablation_tag={tag}). "
        "Read the shared corpus below and answer the user query concisely in valid JSON.\n"
    )
    unit = " [NODE-LOG] service=inference-gateway region=us-east-1 status=NOMINAL latency_p99=18ms."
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
        if _prefix_len(base_header + unit * mid) <= target_sys_tokens:
            lo = mid
        else:
            hi = mid - 1
    cur_text = base_header + unit * lo
    cur_len = _prefix_len(cur_text)
    pad_idx = 0
    while cur_len < target_sys_tokens and pad_idx < 512:
        progressed = False
        for pad in (" ok", " .", " a"):
            nxt = cur_text + pad
            nxt_len = _prefix_len(nxt)
            if cur_len < nxt_len <= target_sys_tokens:
                cur_text = nxt
                cur_len = nxt_len
                progressed = True
                break
        if not progressed:
            break
        pad_idx += 1
    if cur_len != target_sys_tokens:
        raise RuntimeError(f"Failed exact prefix alignment: target={target_sys_tokens}, got={cur_len}")
    return cur_text, cur_len


async def _wait_for_health(
    proc: subprocess.Popen[Any],
    base_url: str,
    timeout_s: float = 420.0,
) -> tuple[bool, str | None]:
    import httpx

    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False, f"vllm serve exited prematurely with rc={proc.returncode}"
            try:
                resp = await client.get(f"{base_url}/health")
                if resp.status_code == 200:
                    return True, None
            except Exception:
                pass
            await asyncio.sleep(2.0)
    return False, f"vllm serve did not become healthy within {timeout_s:.0f}s"


async def _run_c1_cell(
    base_url: str,
    model_repo: str,
    sys_prompt: str,
    target_prefix: int,
    concurrency: int = 64,
    n_requests: int = 64,
    max_tokens: int = 128,
) -> tuple[list[dict[str, Any]], float]:
    import httpx

    async with httpx.AsyncClient(
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        timeout=300.0,
    ) as client:
        # 1 excluded warmup request to prime the shared prefix cache
        w_pl = {
            "model": model_repo,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Warmup unique query #{target_prefix}-0: "
                        'return JSON {"ok": true, "id": 0}.'
                    ),
                },
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        w_resp = await client.post(f"{base_url}/v1/chat/completions", json=w_pl)
        w_resp.raise_for_status()

        sem = asyncio.Semaphore(concurrency)

        async def _one(i: int) -> dict[str, Any]:
            async with sem:
                pl = {
                    "model": model_repo,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"Unique incident ticket #{target_prefix}-{i:04d} (nonce={i * 7919}): "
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
                        "POST", f"{base_url}/v1/chat/completions", json=pl
                    ) as resp:
                        if resp.status_code != 200:
                            return {"ok": False, "req_index": i, "error": f"HTTP {resp.status_code}"}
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
                    return {"ok": False, "req_index": i, "error": f"{type(exc).__name__}: {exc}"}

        t_batch0 = time.perf_counter()
        rows = list(await asyncio.gather(*[_one(i) for i in range(1, n_requests + 1)]))
        wall_s = max(1e-6, time.perf_counter() - t_batch0)
        return rows, wall_s


def _parse_server_log_diagnostics(log_text: str) -> dict[str, Any]:
    hit_rates = [
        float(m.group(1))
        for m in re.finditer(r"Prefix cache hit rate:\s*([0-9]+(?:\.[0-9]+)?)%", log_text)
    ]
    m_blk = re.search(r"Setting attention block size to\s+(\d+)\s+tokens", log_text)
    block_size = int(m_blk.group(1)) if m_blk else None
    m_attn = re.search(
        r"Using\s+(FLASH_ATTN|FLASHINFER|TRITON_ATTN|FLEX_ATTENTION)\s+attention backend",
        log_text,
    )
    attn_backend = m_attn.group(1) if m_attn else None

    key_lines: list[str] = []
    for ln in log_text.splitlines():
        if any(
            pat in ln
            for pat in (
                "Setting attention block size to",
                "Padding mamba page size",
                "kv cache group sizes",
                "mamba_cache_mode",
                "align",
                "enable_prefix_caching",
                "Prefix cache hit rate",
                "OMP_NUM_THREADS",
                "attention backend",
                "vLLM API server version",
            )
        ):
            if len(key_lines) < 40:
                key_lines.append(ln.strip())

    return {
        "attention_block_size_tokens": block_size,
        "attention_backend": attn_backend,
        "observed_prefix_cache_hit_rates_pct": hit_rates,
        "final_prefix_cache_hit_rate_pct": hit_rates[-1] if hit_rates else None,
        "omp_warning_present": "OMP_NUM_THREADS is not set" in log_text,
        "key_log_lines": key_lines,
    }


@app.function(
    image=v036_b200_image,
    gpu="B200",
    timeout=HARD_TIMEOUT_SEC,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_v036_b200_compat_probe() -> dict[str, Any]:
    import numpy as np
    from transformers import AutoTokenizer

    t0 = time.monotonic()
    started_at = _utc_now()
    out_dir = Path("/results") / RUN_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hardware probe + pip freeze lock
    hw_probe = _collect_hardware_probe()
    _atomic_json(out_dir / "hardware_probe_b200_v036.json", hw_probe)

    freeze = subprocess.run(["pip", "freeze"], capture_output=True, text=True, timeout=60, check=False)
    (out_dir / "requirements-worker-lock-v036.txt").write_text(freeze.stdout, encoding="utf-8")

    print(
        f"[v036-probe] GPU={hw_probe.get('device_name')} vLLM={hw_probe.get('vllm_version')} "
        f"torch={hw_probe.get('torch_version')} flashinfer={hw_probe.get('flashinfer_version')}",
        flush=True,
    )

    # 2. Build exact 7,488 and 8,000 shared prefixes from cached HF snapshot
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=HF_COMMIT_SHA, cache_dir="/hf_cache/hub")
    prefixes: dict[int, tuple[str, int]] = {}
    for tp in (7488, 8000):
        prefixes[tp] = _build_exact_prefix(tok, tp, f"v036_align_{tp}")
        print(f"[v036-probe] Built exact prefix target={tp} -> {prefixes[tp][1]} tokens", flush=True)

    # 3. Run all 4 cells sequentially with strict per-cell server isolation
    cells_out: list[dict[str, Any]] = []
    aborted_early = False

    try:
        for spec in CELLS:
            elapsed = time.monotonic() - t0
            if elapsed > SOFT_ABORT_SEC:
                aborted_early = True
                print(f"[v036-probe] Soft budget guard reached at {elapsed:.1f}s; aborting remaining cells.", flush=True)
                break

            cell_id = spec["cell_id"]
            kv = spec["kv_cache_dtype"]
            tp = int(spec["target_prefix_tokens"])
            sys_prompt, exact_prefix_toks = prefixes[tp]

            # CRITICAL: DO NOT pass --enable-prefix-caching; test v0.36.0 #50991 default!
            vllm_cmd = [
                "vllm",
                "serve",
                MODEL_REPO,
                "--revision",
                HF_COMMIT_SHA,
                "--max-model-len",
                "20480",
                "--gpu-memory-utilization",
                "0.90",
                "--max-num-seqs",
                "64",
                "--seed",
                "42",
                "--limit-mm-per-prompt",
                '{"image": 0, "video": 0}',
                "--kv-cache-dtype",
                kv,
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
            env = os.environ.copy()
            env["HF_HOME"] = "/hf_cache"
            env["OMP_NUM_THREADS"] = "1"
            env["VLLM_LOGGING_LEVEL"] = "DEBUG"
            env["VLLM_USAGE_STATS_DISABLED"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"

            log_path = out_dir / f"vllm_server_{cell_id}.log"
            jsonl_path = out_dir / f"c1_b200_v036_{cell_id}.jsonl"
            cell_t0 = time.monotonic()
            proc: subprocess.Popen[Any] | None = None

            with open(log_path, "w", encoding="utf-8") as log_fh:
                log_fh.write(f"# CMD: {' '.join(vllm_cmd)}\n")
                log_fh.write("# ENV: OMP_NUM_THREADS=1 VLLM_LOGGING_LEVEL=DEBUG (no --enable-prefix-caching)\n")
                log_fh.flush()
                print(f"[v036-probe] Launching {cell_id}: {' '.join(vllm_cmd)}", flush=True)
                try:
                    proc = subprocess.Popen(
                        vllm_cmd,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                    )
                    healthy, err = asyncio.run(_wait_for_health(proc, "http://127.0.0.1:8000", 420.0))
                    if not healthy:
                        cells_out.append({"cell_id": cell_id, "kv_cache_dtype": kv, "error": err})
                        continue

                    rows, wall_s = asyncio.run(
                        _run_c1_cell(
                            base_url="http://127.0.0.1:8000",
                            model_repo=MODEL_REPO,
                            sys_prompt=sys_prompt,
                            target_prefix=tp,
                            concurrency=64,
                            n_requests=64,
                            max_tokens=128,
                        )
                    )
                    # Sleep 11s so vLLM 10s metrics logger flushes Prefix cache hit rate
                    time.sleep(11.0)
                    jsonl_path.write_text(
                        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
                    )
                finally:
                    term_info = _terminate_server_group(proc) if proc is not None else {}

            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            diag = _parse_server_log_diagnostics(log_text)
            ok_rows = [r for r in rows if r.get("ok")]
            err_rows = [r for r in rows if not r.get("ok")]
            tot_out = sum(int(r.get("completion_tokens") or 0) for r in ok_rows)
            ttfts = [float(r["ttft_ms"]) for r in ok_rows]
            tpots = [float(r["tpot_ms"]) for r in ok_rows]
            prompt_med = int(np.median([int(r["prompt_tokens"]) for r in ok_rows])) if ok_rows else None

            rec = {
                "cell_id": cell_id,
                "kv_cache_dtype": kv,
                "target_prefix_tokens": tp,
                "exact_prefix_tokens": exact_prefix_toks,
                "median_total_prompt_tokens": prompt_med,
                "cli_enable_prefix_caching_passed": False,
                "omp_num_threads": "1",
                "omp_warning_present": diag["omp_warning_present"],
                "attention_block_size_tokens": diag["attention_block_size_tokens"],
                "attention_backend": diag["attention_backend"],
                "observed_prefix_cache_hit_rates_pct": diag["observed_prefix_cache_hit_rates_pct"],
                "final_prefix_cache_hit_rate_pct": diag["final_prefix_cache_hit_rate_pct"],
                "concurrency": 64,
                "n_requests": 64,
                "n_ok": len(ok_rows),
                "n_errors": len(err_rows),
                "wall_time_sec": round(wall_s, 3),
                "cell_total_sec": round(time.monotonic() - cell_t0, 2),
                "total_output_tokens": tot_out,
                "direct_goodput_tok_s": round(tot_out / wall_s, 2),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2) if ttfts else None,
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else None,
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2) if tpots else None,
                "terminate_info": term_info,
                "key_log_lines": diag["key_log_lines"],
            }
            cells_out.append(rec)
            print(
                f"[v036-probe] DONE {cell_id}: blk={rec['attention_block_size_tokens']} "
                f"backend={rec['attention_backend']} hit={rec['final_prefix_cache_hit_rate_pct']}% "
                f"goodput={rec['direct_goodput_tok_s']} tok/s TTFT_p50={rec['ttft_p50_ms']}ms "
                f"n_ok={rec['n_ok']}/64 post_mem={term_info.get('post_terminate_gpu_mem_mib')}MiB",
                flush=True,
            )

        by_id = {c["cell_id"]: c for c in cells_out if "direct_goodput_tok_s" in c}
        ratios: dict[str, Any] = {}
        if {"auto_7488", "fp8_7488", "auto_8000", "fp8_8000"}.issubset(by_id):
            a7 = by_id["auto_7488"]["direct_goodput_tok_s"]
            f7 = by_id["fp8_7488"]["direct_goodput_tok_s"]
            a8 = by_id["auto_8000"]["direct_goodput_tok_s"]
            f8 = by_id["fp8_8000"]["direct_goodput_tok_s"]
            ratios = {
                "fp8_8000_over_7488": round(f8 / f7, 4),
                "auto_8000_over_7488": round(a8 / a7, 4),
                "auto_over_fp8_at_7488": round(a7 / f7, 4),
                "fp8_over_auto_at_8000": round(f8 / a8, 4),
                "fp8_8000_over_auto_7488": round(f8 / a7, 4),
            }

        container_wall_sec = round(time.monotonic() - t0, 2)
        summary = {
            "experiment": "v036_b200_c1_isolated_compat_probe",
            "vllm_version": hw_probe.get("vllm_version"),
            "gpu": hw_probe.get("device_name"),
            "model_repo": MODEL_REPO,
            "hf_commit_sha": HF_COMMIT_SHA,
            "cli_enable_prefix_caching_passed": False,
            "omp_num_threads": "1",
            "isolated_server_per_cell": True,
            "started_at_utc": started_at,
            "completed_at_utc": _utc_now(),
            "container_wall_sec": container_wall_sec,
            "aborted_early": aborted_early,
            "cells": cells_out,
            "crossover_ratios": ratios,
        }
        _atomic_json(out_dir / "v036_compat_summary.json", summary)

        manifest = {
            "run_subdir": RUN_SUBDIR,
            "platform": "modal_serverless_b200",
            "vllm_version": hw_probe.get("vllm_version"),
            "model_repo": MODEL_REPO,
            "hf_commit_sha": HF_COMMIT_SHA,
            "started_at_utc": started_at,
            "completed_at_utc": _utc_now(),
            "container_wall_sec": container_wall_sec,
            "completed_cells": [c["cell_id"] for c in cells_out if c.get("n_ok") == 64],
            "failed_cells": [c["cell_id"] for c in cells_out if c.get("n_ok") != 64],
            "sanitized_for_public_release": True,
            "redacted_fields": ["cloud_billing_telemetry", "local_host_paths"],
        }
        _atomic_json(out_dir / "v036_execution_manifest.json", manifest)
    finally:
        hf_cache_vol.commit()
        results_vol.commit()

    return summary


@app.local_entrypoint()
def main() -> None:
    res = run_v036_b200_compat_probe.remote()
    print(json.dumps(res, indent=2))
