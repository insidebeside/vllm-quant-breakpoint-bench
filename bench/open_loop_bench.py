"""Open-loop Poisson serving benchmark wrapper for Stage 2 A100-80GB.

Keeps open-loop Poisson QPS strictly separate from closed-loop concurrency measurements.
Probes `vllm bench serve --help` (for vllm==0.35.0 provenance) and executes a deterministic
Poisson-arrival streaming OpenAI-compatible sweep across QPS = [0.5, 1.0, 2.0, 4.0, 8.0] on
Warm Shared-Prefix 8k prompts, recording TTFT, TPOT, ITL percentiles, and SLO goodput
(`TTFT <= 2000ms AND TPOT <= 50ms`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from bench.dataset import generate_bucket_prompts
from bench.schemas import utc_now_iso
from bench.worker_cell import atomic_write_json

DEFAULT_QPS_LEVELS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
SLO_TTFT_MAX_MS = 2000.0
SLO_TPOT_MAX_MS = 50.0
# Tail percentiles are only reported when the tier has enough samples to resolve them.
P99_MIN_SAMPLES = 50


def probe_vllm_bench_serve_cli() -> dict[str, Any]:
    """Check whether `vllm bench serve --help` is available and record supported flags."""
    vllm_bin = shutil.which("vllm")
    if not vllm_bin:
        return {"available": False, "vllm_bin": None, "help_excerpt": None}
    try:
        proc = subprocess.run(
            [vllm_bin, "bench", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return {
            "available": proc.returncode == 0,
            "returncode": proc.returncode,
            "vllm_bin": vllm_bin,
            "help_excerpt": txt[:1500],
        }
    except Exception as exc:
        return {"available": False, "vllm_bin": vllm_bin, "error": f"{type(exc).__name__}: {exc}"}


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    return round(float(np.percentile(vals, q)), 3)


def summarize_open_loop_tier(
    *,
    qps_target: float,
    records: list[dict[str, Any]],
    wall_time_sec: float,
    ttft_slo_ms: float = SLO_TTFT_MAX_MS,
    tpot_slo_ms: float = SLO_TPOT_MAX_MS,
) -> dict[str, Any]:
    """Summarize one open-loop Poisson QPS tier with TTFT/TPOT/ITL percentiles and SLO goodput."""
    n_total = len(records)
    ok_rows = [r for r in records if r.get("ok")]
    n_ok = len(ok_rows)
    ttfts = [float(r["ttft_ms"]) for r in ok_rows if r.get("ttft_ms") is not None]
    tpots = [float(r["tpot_ms"]) for r in ok_rows if r.get("tpot_ms") is not None]
    e2es = [float(r["e2e_ms"]) for r in ok_rows if r.get("e2e_ms") is not None]
    itls: list[float] = []
    for r in ok_rows:
        itls.extend(float(x) for x in (r.get("itl_ms_list") or []))

    slo_ok_rows = [
        r
        for r in ok_rows
        if r.get("ttft_ms") is not None
        and r.get("tpot_ms") is not None
        and float(r["ttft_ms"]) <= ttft_slo_ms
        and float(r["tpot_ms"]) <= tpot_slo_ms
    ]
    total_out_toks = sum(int(r.get("completion_tokens") or 0) for r in ok_rows)
    slo_out_toks = sum(int(r.get("completion_tokens") or 0) for r in slo_ok_rows)

    return {
        "regime": "open_loop_poisson_qps",
        "qps_target": qps_target,
        "n_requests": n_total,
        "n_ok": n_ok,
        "n_error": n_total - n_ok,
        "wall_time_sec": round(wall_time_sec, 4),
        "achieved_qps": round(n_ok / wall_time_sec, 4) if wall_time_sec > 0 else 0.0,
        "output_tok_per_sec": round(total_out_toks / wall_time_sec, 3) if wall_time_sec > 0 else 0.0,
        "slo_thresholds": {"ttft_max_ms": ttft_slo_ms, "tpot_max_ms": tpot_slo_ms},
        "slo_compliant_requests": len(slo_ok_rows),
        "slo_attainment_rate": round(len(slo_ok_rows) / n_total, 4) if n_total > 0 else 0.0,
        "slo_goodput_req_per_sec": round(len(slo_ok_rows) / wall_time_sec, 4) if wall_time_sec > 0 else 0.0,
        "slo_goodput_tok_per_sec": round(slo_out_toks / wall_time_sec, 3) if wall_time_sec > 0 else 0.0,
        "ttft_p50_ms": _pct(ttfts, 50),
        "ttft_p95_ms": _pct(ttfts, 95),
        "ttft_p99_ms": _pct(ttfts, 99) if len(ttfts) >= P99_MIN_SAMPLES else None,
        "tpot_p50_ms": _pct(tpots, 50),
        "tpot_p95_ms": _pct(tpots, 95),
        "tpot_p99_ms": _pct(tpots, 99) if len(tpots) >= P99_MIN_SAMPLES else None,
        "itl_p50_ms": _pct(itls, 50),
        "itl_p95_ms": _pct(itls, 95),
        "itl_p99_ms": _pct(itls, 99) if len(itls) >= P99_MIN_SAMPLES else None,
        "p99_min_samples": P99_MIN_SAMPLES,
        "e2e_p50_ms": _pct(e2es, 50),
        "e2e_p95_ms": _pct(e2es, 95),
    }


async def _stream_single_request(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    model_repo: str,
    prompt_id: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    scheduled_offset_sec: float,
) -> dict[str, Any]:
    payload = {
        "model": model_repo,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itl_list: list[float] = []
    comp_tokens = 0
    prompt_tokens = 0
    try:
        async with client.stream("POST", f"{base_url.rstrip('/')}/v1/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                return {
                    "prompt_id": prompt_id,
                    "scheduled_offset_sec": round(scheduled_offset_sec, 4),
                    "ok": False,
                    "error": f"HTTP {resp.status_code}: {body}",
                }
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_s)
                except json.JSONDecodeError:
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    comp_tokens = int(usage.get("completion_tokens") or comp_tokens)
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                choices = chunk.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        elif prev_tok_t is not None:
                            itl_list.append(round((now - prev_tok_t) * 1000.0, 3))
                        prev_tok_t = now
        t_end = time.perf_counter()
        e2e_ms = (t_end - t0) * 1000.0
        ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else e2e_ms
        decode_toks = max(1, comp_tokens - 1) if comp_tokens > 1 else max(1, len(itl_list))
        tpot_ms = ((t_end - first_tok_t) * 1000.0 / decode_toks) if first_tok_t is not None else 0.0
        return {
            "prompt_id": prompt_id,
            "scheduled_offset_sec": round(scheduled_offset_sec, 4),
            "ok": True,
            "ttft_ms": round(ttft_ms, 3),
            "tpot_ms": round(tpot_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
            "itl_ms_list": itl_list,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens if comp_tokens > 0 else (len(itl_list) + 1),
        }
    except Exception as exc:
        return {
            "prompt_id": prompt_id,
            "scheduled_offset_sec": round(scheduled_offset_sec, 4),
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def run_open_loop_sweep_async(
    *,
    experiment_id: str,
    model_repo: str,
    base_url: str,
    output_dir: Path,
    qps_levels: tuple[float, ...] = DEFAULT_QPS_LEVELS,
    requests_per_qps: int = 32,
    max_tokens: int = 128,
    seed: int = 42,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute open-loop Poisson QPS sweep on Warm Shared-Prefix 8k prompts."""
    out_dir = output_dir / "open_loop"
    out_dir.mkdir(parents=True, exist_ok=True)
    cli_probe = probe_vllm_bench_serve_cli()

    # Build 1 warmup + strictly disjoint Warm Shared-Prefix 8k prompts across all QPS levels
    total_needed = requests_per_qps * len(qps_levels)
    warmup = generate_bucket_prompts(
        mode="warm_shared_prefix_rag",
        context_bucket="8k",
        count=1,
        seed=seed,
        index_offset=0,
        run_index=77,
        id_tag="openloop_warmup",
    )[0]
    all_prompts = generate_bucket_prompts(
        mode="warm_shared_prefix_rag",
        context_bucket="8k",
        count=total_needed,
        seed=seed,
        index_offset=1,
        run_index=77,
        id_tag="openloop",
    )

    tiers_out: list[dict[str, Any]] = []
    all_raw_rows: list[dict[str, Any]] = []

    if dry_run:
        rng = np.random.default_rng(seed)
        offset = 0
        for qps in qps_levels:
            batch = all_prompts[offset : offset + requests_per_qps]
            offset += requests_per_qps
            inter = rng.exponential(1.0 / qps, size=len(batch))
            sched = np.cumsum(inter)
            rows = []
            for idx, pr in enumerate(batch):
                ttft = float(180.0 + qps * 120.0 + rng.normal(0, 15.0))
                tpot = float(14.0 + qps * 3.5 + rng.normal(0, 1.0))
                rows.append(
                    {
                        "qps_target": qps,
                        "prompt_id": pr.prompt_id,
                        "scheduled_offset_sec": round(float(sched[idx]), 4),
                        "ok": True,
                        "ttft_ms": round(max(20.0, ttft), 3),
                        "tpot_ms": round(max(5.0, tpot), 3),
                        "e2e_ms": round(max(100.0, ttft + tpot * max_tokens), 3),
                        "itl_ms_list": [round(max(5.0, tpot), 3)] * 8,
                        "completion_tokens": max_tokens,
                        "is_dry_run": True,
                    }
                )
            wall = float(sched[-1]) + 2.0 if len(sched) else 1.0
            all_raw_rows.extend(rows)
            tiers_out.append(summarize_open_loop_tier(qps_target=qps, records=rows, wall_time_sec=wall))
    else:
        async with httpx.AsyncClient(
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
            timeout=300.0,
        ) as client:
            # 1 excluded warmup request to prime prefix cache
            await _stream_single_request(
                client,
                base_url=base_url,
                model_repo=model_repo,
                prompt_id=warmup.prompt_id,
                system_prompt=warmup.system_prompt,
                user_prompt=warmup.user_prompt,
                max_tokens=32,
                scheduled_offset_sec=0.0,
            )

            offset = 0
            for qps_idx, qps in enumerate(qps_levels):
                batch = all_prompts[offset : offset + requests_per_qps]
                offset += requests_per_qps
                rng = np.random.default_rng(seed + qps_idx * 1009)
                inter_arrivals = rng.exponential(1.0 / qps, size=len(batch))
                offsets = np.cumsum(inter_arrivals)
                offsets = offsets - offsets[0]  # fire first request at t=0

                t_tier0 = time.perf_counter()

                async def _delayed_fire(pr: Any, delay_s: float) -> dict[str, Any]:
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
                    return await _stream_single_request(
                        client,
                        base_url=base_url,
                        model_repo=model_repo,
                        prompt_id=pr.prompt_id,
                        system_prompt=pr.system_prompt,
                        user_prompt=pr.user_prompt,
                        max_tokens=max_tokens,
                        scheduled_offset_sec=delay_s,
                    )

                rows = list(
                    await asyncio.gather(*[_delayed_fire(pr, float(offsets[i])) for i, pr in enumerate(batch)])
                )
                wall = max(1e-6, time.perf_counter() - t_tier0)
                for r in rows:
                    r["qps_target"] = qps
                    r["is_dry_run"] = False
                all_raw_rows.extend(rows)
                tier_sum = summarize_open_loop_tier(qps_target=qps, records=rows, wall_time_sec=wall)
                tiers_out.append(tier_sum)
                print(
                    f"[open-loop] {experiment_id} QPS={qps}: ok={tier_sum['n_ok']}/{tier_sum['n_requests']} "
                    f"TTFT_p50={tier_sum['ttft_p50_ms']}ms TPOT_p50={tier_sum['tpot_p50_ms']}ms "
                    f"SLO={tier_sum['slo_attainment_rate']*100:.1f}% goodput={tier_sum['slo_goodput_tok_per_sec']} tok/s",
                    flush=True,
                )

    raw_path = out_dir / f"{experiment_id}_open_loop.jsonl"
    with open(raw_path, "w", encoding="utf-8") as fh:
        for r in all_raw_rows:
            fh.write(json.dumps(r) + "\n")

    summary = {
        "experiment_id": experiment_id,
        "model_repo": model_repo,
        "regime": "open_loop_poisson_qps",
        "context_bucket": "8k_warm_shared_prefix",
        "evaluated_at_utc": utc_now_iso(),
        "is_dry_run": dry_run,
        "vllm_bench_serve_cli": cli_probe,
        "driver": "async_poisson_openai_streaming",
        "qps_levels": list(qps_levels),
        "requests_per_qps": requests_per_qps,
        "max_tokens": max_tokens,
        "tiers": tiers_out,
        "raw_jsonl_path": str(raw_path),
    }
    atomic_write_json(out_dir / f"{experiment_id}_open_loop_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Stage 2 open-loop Poisson QPS serving benchmark.")
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model-repo", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--qps", nargs="+", type=float, default=list(DEFAULT_QPS_LEVELS))
    p.add_argument("--requests-per-qps", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    summary = asyncio.run(
        run_open_loop_sweep_async(
            experiment_id=args.experiment_id,
            model_repo=args.model_repo,
            base_url=args.base_url,
            output_dir=args.output_dir,
            qps_levels=tuple(args.qps),
            requests_per_qps=args.requests_per_qps,
            max_tokens=args.max_tokens,
            seed=args.seed,
            dry_run=args.dry_run,
        )
    )
    print(json.dumps({"experiment_id": summary["experiment_id"], "tiers": len(summary["tiers"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
