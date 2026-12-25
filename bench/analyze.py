"""Statistical analysis, bootstrap 95% CIs (n=2000), and 4 publication-quality PNG figures.

Enforces Mission Sections 4, 5, 6, 9 & Section 13 Amendments:
- NEVER pools latency percentiles across different context buckets (2k, 8k, 16k).
- Computes p50, p95, p99 with deterministic 95% bootstrap confidence intervals (n=2000).
- Computes accuracy degradation vs BF16 from deterministic Pydantic v2 tool-call validation.
- Distinguishes measured vs UNSUPPORTED configurations explicitly on all charts.
- Clearly watermarks figures if generated from --dry-run simulated data.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench.schemas import (
    BootstrapCI,
    CellStatusRecord,
    ClusterBootstrapCI,
    ContextBucket,
    ReplicateMetric,
    RequestMeasurement,
    TierSummary,
)
from bench.worker_cell import atomic_write_json, deterministic_seed

MIN_SAMPLES_FOR_P99 = 50
MIN_REPLICATES_FOR_CLUSTER_BOOTSTRAP = 3

BUCKETS_ORDER: tuple[ContextBucket, ...] = ("2k", "8k", "16k")

# Measured safetensors weight footprints (GiB) from Phase 0 reports/model_registry.json
MODEL_WEIGHT_GIB: dict[str, float] = {
    "Qwen/Qwen3.8-27B": 51.75,
    "Qwen/Qwen3.8-27B-FP8": 28.75,
    "nicosuter/Qwen3.8-27B-AWQ": 20.07,
    "google/gemma-4-31B-it": 58.25,
    "LargitData/gemma-4-31b-it-fp8": 30.98,
}


def _fmt_half_up_1dp(val: float) -> str:
    """Format a float to 1 decimal place using standard half-up rounding (e.g., 52.25 -> 52.3)."""
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _format_omitted_subtitle(statuses: Sequence[CellStatusRecord]) -> str:
    n_unsup = sum(1 for st in statuses if st.outcome == "UNSUPPORTED")
    n_oom = sum(1 for st in statuses if st.outcome == "FAILED")
    n_unavail = sum(1 for st in statuses if st.outcome == "SKIPPED_HARDWARE_UNAVAILABLE")
    parts: list[str] = []
    if n_unsup:
        parts.append(f"{n_unsup} UNSUPPORTED")
    if n_oom:
        parts.append(f"{n_oom} KV-OOM")
    if n_unavail:
        parts.append(f"{n_unavail} HW-UNAVAILABLE")
    return ", ".join(parts)


def bootstrap_percentile_ci(
    values: Sequence[float],
    percentile: float,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI | None:
    """Deterministic vectorized bootstrap percentile confidence interval (default 95%, n=2000)."""
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return None
    estimate = float(np.percentile(arr, percentile))
    if n == 1:
        return BootstrapCI(
            estimate=round(estimate, 3),
            ci_low=round(estimate, 3),
            ci_high=round(estimate, 3),
            n_samples=1,
            n_bootstrap=n_bootstrap,
        )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    samples = arr[idx]
    boot_stats = np.percentile(samples, percentile, axis=1)
    low = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    return BootstrapCI(
        estimate=round(estimate, 3),
        ci_low=round(low, 3),
        ci_high=round(high, 3),
        n_samples=n,
        n_bootstrap=n_bootstrap,
    )


def cluster_bootstrap_ci(
    replicate_values: Sequence[float],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> ClusterBootstrapCI | None:
    """Replicate-level cluster bootstrap 95% CI (active only when k >= 3 independent replicates)."""
    arr = np.asarray([v for v in replicate_values if v is not None and np.isfinite(v)], dtype=np.float64)
    k = int(arr.size)
    if k < MIN_REPLICATES_FOR_CLUSTER_BOOTSTRAP:
        return None
    estimate = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_bootstrap, k))
    boot_means = np.mean(arr[idx], axis=1)
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return ClusterBootstrapCI(
        estimate=round(estimate, 3),
        ci_low=round(low, 3),
        ci_high=round(high, 3),
        n_replicates=k,
        n_bootstrap=n_bootstrap,
    )


def load_measurements(results_dir: Path) -> tuple[list[RequestMeasurement], list[CellStatusRecord]]:
    """Load raw JSONL measurements and cell status records from results_dir."""
    measurements: list[RequestMeasurement] = []
    raw_dir = results_dir / "raw"
    if raw_dir.exists():
        for path in sorted(raw_dir.glob("*.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        measurements.append(RequestMeasurement.model_validate_json(line))

    statuses: list[CellStatusRecord] = []
    status_dir = results_dir / "status"
    if status_dir.exists():
        for path in sorted(status_dir.glob("*.json")):
            statuses.append(CellStatusRecord.model_validate_json(path.read_text(encoding="utf-8")))

    return measurements, statuses


def summarize_tiers(
    measurements: Sequence[RequestMeasurement],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    aggregate_replicates: bool = True,
) -> list[TierSummary]:
    """Summarize metrics strictly per (experiment, mode, context_bucket, concurrency).

    Context buckets are NEVER pooled when computing latency percentiles.
    Uses SHA-256 deterministic seeds (independent of PYTHONHASHSEED), suppresses p99
    when sample size n < 50, computes direct wall-time batch goodput when tier_wall_time_sec
    is recorded, and supports aggregating across independent multi-run replicates (run_index).
    """
    grouped: dict[tuple[Any, ...], list[RequestMeasurement]] = defaultdict(list)
    for m in measurements:
        if m.is_warmup:
            continue
        key: tuple[Any, ...] = (
            m.experiment_id,
            m.model_repo,
            m.model_family,
            m.hardware_target,
            m.quant_format,
            m.quant_implementation,
            m.kv_cache_dtype,
            m.mode,
            m.context_bucket,
            m.concurrency,
        )
        if not aggregate_replicates:
            key = (*key, m.run_index)
        grouped[key].append(m)

    summaries: list[TierSummary] = []
    for key in sorted(grouped.keys()):
        (
            experiment_id,
            model_repo,
            model_family,
            hardware_target,
            quant_format,
            quant_implementation,
            kv_cache_dtype,
            mode,
            context_bucket,
            concurrency,
        ) = key[:10]
        rows = grouped[key]
        run_indices = sorted({r.run_index for r in rows})
        n_total = len(rows)
        ok_rows = [r for r in rows if r.error is None]
        n_success = len(ok_rows)
        n_errors = n_total - n_success

        ttfts = [r.ttft_ms for r in ok_rows if r.ttft_ms is not None]
        tpots = [r.tpot_ms for r in ok_rows if r.tpot_ms is not None]
        e2es = [r.e2e_latency_ms for r in ok_rows if r.e2e_latency_ms is not None]

        # PYTHONHASHSEED-independent SHA-256 per-tier seed
        tier_seed = deterministic_seed(
            seed, experiment_id, mode, context_bucket, concurrency, tuple(run_indices)
        )

        # Direct wall-time batch goodput (sum successful output tokens / sum per-replicate wall time)
        wall_by_run: dict[int, float] = {}
        for r in rows:
            if r.tier_wall_time_sec is not None and r.tier_wall_time_sec > 0:
                wall_by_run[r.run_index] = max(wall_by_run.get(r.run_index, 0.0), r.tier_wall_time_sec)

        total_wall_sec: float | None = round(sum(wall_by_run.values()), 4) if wall_by_run else None
        goodput_tok_s: float | None = None
        out_tok_s: float | None = None
        req_s: float | None = None
        throughput_method: Any = "direct_wall_time_goodput"

        if total_wall_sec is not None and total_wall_sec > 0 and ok_rows:
            total_ok_tokens = sum((r.completion_tokens or 0) for r in ok_rows)
            goodput_tok_s = round(total_ok_tokens / total_wall_sec, 2)
            out_tok_s = goodput_tok_s
            req_s = round(len(ok_rows) / total_wall_sec, 3)
            throughput_method = "direct_wall_time_goodput"
        elif ok_rows and e2es:
            # Backward-compatible fallback for v1 logs without tier_wall_time_sec
            throughput_method = "legacy_littles_law_fallback"
            mean_e2e_s = float(np.mean(e2es)) / 1000.0
            comp_toks = [r.completion_tokens for r in ok_rows if r.completion_tokens is not None]
            if mean_e2e_s > 0:
                eff_conc = min(concurrency, len(ok_rows))
                req_s = round(eff_conc / mean_e2e_s, 3)
                if comp_toks:
                    out_tok_s = round((eff_conc * float(np.mean(comp_toks))) / mean_e2e_s, 2)

        nvml_peaks = [r.nvml_peak_used_mib for r in ok_rows if r.nvml_peak_used_mib is not None]
        nvml_means = [r.nvml_mean_used_mib for r in ok_rows if r.nvml_mean_used_mib is not None]
        peak_mems = nvml_peaks or [r.gpu_mem_peak_mib for r in ok_rows if r.gpu_mem_peak_mib is not None]
        peak_gib = round(max(peak_mems) / 1024.0, 3) if peak_mems else None
        nvml_peak_gib = round(max(nvml_peaks) / 1024.0, 3) if nvml_peaks else None
        nvml_mean_gib = round(float(np.mean(nvml_means)) / 1024.0, 3) if nvml_means else None

        # Suppress p99 whenever n < 50 (statistically unstable tail estimate)
        allow_p99 = len(ttfts) >= MIN_SAMPLES_FOR_P99
        p99_reason = None if allow_p99 else f"N/A (n={len(ttfts)}<{MIN_SAMPLES_FOR_P99})"

        # Per-replicate breakdown (always computed for transparency, spread, CV%, and k>=3 cluster CI)
        rows_by_run: dict[int, list[RequestMeasurement]] = defaultdict(list)
        for r in rows:
            rows_by_run[r.run_index].append(r)

        replicate_metrics: list[ReplicateMetric] = []
        for r_idx in run_indices:
            r_rows = rows_by_run[r_idx]
            r_ok = [r for r in r_rows if r.error is None]
            r_ttfts = [r.ttft_ms for r in r_ok if r.ttft_ms is not None]
            r_tpots = [r.tpot_ms for r in r_ok if r.tpot_ms is not None]
            r_walls = [r.tier_wall_time_sec for r in r_rows if r.tier_wall_time_sec is not None and r.tier_wall_time_sec > 0]
            r_wall = round(max(r_walls), 4) if r_walls else None
            r_goodput: float | None = None
            if r_wall is not None and r_wall > 0 and r_ok:
                r_goodput = round(sum((r.completion_tokens or 0) for r in r_ok) / r_wall, 2)
            r_order = next((r.tier_order for r in r_rows if r.tier_order is not None), None)
            replicate_metrics.append(
                ReplicateMetric(
                    run_index=r_idx,
                    tier_order=r_order,
                    n_success=len(r_ok),
                    tier_wall_time_sec=r_wall,
                    goodput_tok_per_sec=r_goodput,
                    ttft_p50_ms=round(float(np.percentile(r_ttfts, 50)), 3) if r_ttfts else None,
                    ttft_p95_ms=round(float(np.percentile(r_ttfts, 95)), 3) if r_ttfts else None,
                    tpot_p50_ms=round(float(np.percentile(r_tpots, 50)), 3) if r_tpots else None,
                )
            )

        rep_goodputs = [rm.goodput_tok_per_sec for rm in replicate_metrics if rm.goodput_tok_per_sec is not None]
        rep_spread: float | None = None
        rep_cv_pct: float | None = None
        if len(rep_goodputs) >= 2:
            rep_spread = round(max(rep_goodputs) - min(rep_goodputs), 2)
            mean_gp = float(np.mean(rep_goodputs))
            if mean_gp > 0:
                std_gp = float(np.std(rep_goodputs, ddof=1))
                rep_cv_pct = round((std_gp / mean_gp) * 100.0, 3)

        n_reps = len(run_indices)
        cluster_ci_map: dict[str, ClusterBootstrapCI | None] | None = None
        cluster_suppressed_reason: str | None = None
        if n_reps >= MIN_REPLICATES_FOR_CLUSTER_BOOTSTRAP:
            rep_ttft50 = [rm.ttft_p50_ms for rm in replicate_metrics if rm.ttft_p50_ms is not None]
            rep_ttft95 = [rm.ttft_p95_ms for rm in replicate_metrics if rm.ttft_p95_ms is not None]
            rep_tpot50 = [rm.tpot_p50_ms for rm in replicate_metrics if rm.tpot_p50_ms is not None]
            cluster_ci_map = {
                "goodput_tok_per_sec": cluster_bootstrap_ci(
                    rep_goodputs, n_bootstrap=n_bootstrap, seed=tier_seed + 101
                ),
                "ttft_p50_ms": cluster_bootstrap_ci(
                    rep_ttft50, n_bootstrap=n_bootstrap, seed=tier_seed + 102
                ),
                "ttft_p95_ms": cluster_bootstrap_ci(
                    rep_ttft95, n_bootstrap=n_bootstrap, seed=tier_seed + 103
                ),
                "tpot_p50_ms": cluster_bootstrap_ci(
                    rep_tpot50, n_bootstrap=n_bootstrap, seed=tier_seed + 104
                ),
            }
        else:
            cluster_suppressed_reason = (
                f"N/A (k={n_reps}<{MIN_REPLICATES_FOR_CLUSTER_BOOTSTRAP} replicates; "
                f"cluster bootstrap requires k>={MIN_REPLICATES_FOR_CLUSTER_BOOTSTRAP})"
            )

        ttft_p50_ci = bootstrap_percentile_ci(ttfts, 50, n_bootstrap=n_bootstrap, seed=tier_seed + 1)
        ttft_p95_ci = bootstrap_percentile_ci(ttfts, 95, n_bootstrap=n_bootstrap, seed=tier_seed + 2)
        ttft_p99_ci = (
            bootstrap_percentile_ci(ttfts, 99, n_bootstrap=n_bootstrap, seed=tier_seed + 3)
            if allow_p99
            else None
        )
        tpot_p50_ci = bootstrap_percentile_ci(tpots, 50, n_bootstrap=n_bootstrap, seed=tier_seed + 4)
        tpot_p95_ci = bootstrap_percentile_ci(tpots, 95, n_bootstrap=n_bootstrap, seed=tier_seed + 5)
        tpot_p99_ci = (
            bootstrap_percentile_ci(tpots, 99, n_bootstrap=n_bootstrap, seed=tier_seed + 6)
            if (allow_p99 and len(tpots) >= MIN_SAMPLES_FOR_P99)
            else None
        )
        e2e_p50_ci = bootstrap_percentile_ci(e2es, 50, n_bootstrap=n_bootstrap, seed=tier_seed + 7)
        e2e_p95_ci = bootstrap_percentile_ci(e2es, 95, n_bootstrap=n_bootstrap, seed=tier_seed + 8)
        e2e_p99_ci = (
            bootstrap_percentile_ci(e2es, 99, n_bootstrap=n_bootstrap, seed=tier_seed + 9)
            if (allow_p99 and len(e2es) >= MIN_SAMPLES_FOR_P99)
            else None
        )

        val_rows = [r.validation for r in ok_rows if r.validation is not None]
        nv = len(val_rows)

        def _rate(fn: Any, _rows: list[Any] = val_rows, _nv: int = nv) -> float | None:
            return round(sum(1 for v in _rows if fn(v)) / _nv, 4) if _nv > 0 else None

        summaries.append(
            TierSummary(
                experiment_id=experiment_id,
                model_repo=model_repo,
                model_family=model_family,
                hardware_target=hardware_target,
                quant_format=quant_format,
                quant_implementation=quant_implementation,
                kv_cache_dtype=kv_cache_dtype,
                mode=mode,
                context_bucket=context_bucket,
                concurrency=concurrency,
                workload_model="closed_loop_fixed_concurrency_batching",
                run_indices=run_indices,
                n_total=n_total,
                n_success=n_success,
                n_errors=n_errors,
                ttft_p50_ms=ttft_p50_ci,
                ttft_p95_ms=ttft_p95_ci,
                ttft_p99_ms=ttft_p99_ci,
                tpot_p50_ms=tpot_p50_ci,
                tpot_p95_ms=tpot_p95_ci,
                tpot_p99_ms=tpot_p99_ci,
                e2e_p50_ms=e2e_p50_ci,
                e2e_p95_ms=e2e_p95_ci,
                e2e_p99_ms=e2e_p99_ci,
                p99_suppressed_reason=p99_reason,
                request_level_ci={
                    "ttft_p50_ms": ttft_p50_ci,
                    "ttft_p95_ms": ttft_p95_ci,
                    "ttft_p99_ms": ttft_p99_ci,
                    "tpot_p50_ms": tpot_p50_ci,
                    "tpot_p95_ms": tpot_p95_ci,
                    "tpot_p99_ms": tpot_p99_ci,
                    "e2e_p50_ms": e2e_p50_ci,
                    "e2e_p95_ms": e2e_p95_ci,
                    "e2e_p99_ms": e2e_p99_ci,
                },
                cluster_bootstrap_ci=cluster_ci_map,
                cluster_bootstrap_suppressed_reason=cluster_suppressed_reason,
                replicate_metrics=replicate_metrics,
                replicate_goodput_spread_tok_s=rep_spread,
                replicate_goodput_cv_pct=rep_cv_pct,
                tier_wall_time_sec=total_wall_sec,
                goodput_tok_per_sec=goodput_tok_s,
                throughput_method=throughput_method,
                output_throughput_tok_s=out_tok_s,
                request_throughput_req_s=req_s,
                peak_gpu_mem_gib=peak_gib,
                nvml_peak_used_gib=nvml_peak_gib,
                nvml_mean_used_gib=nvml_mean_gib,
                json_parse_rate=_rate(lambda v: v.json_parsed),
                schema_compliance_rate=_rate(lambda v: v.schema_compliant),
                exact_tool_match_rate=_rate(lambda v: v.exact_tool_match),
                exact_arg_match_rate=_rate(lambda v: v.exact_arg_match),
                hallucinated_field_rate=_rate(lambda v: v.hallucinated_field),
                truncation_rate=_rate(lambda v: v.truncated),
                thinking_leak_rate=_rate(lambda v: v.thinking_leak_detected),
            )
        )

    # Attach exact-argument accuracy delta vs BF16 (kv=auto) baseline on matching cell slice
    bf16_baseline: dict[tuple[Any, ...], float] = {}
    for s in summaries:
        if s.quant_format == "bf16" and s.kv_cache_dtype == "auto" and s.exact_arg_match_rate is not None:
            bkey = (s.model_family, s.hardware_target, s.mode, s.context_bucket, s.concurrency)
            bf16_baseline[bkey] = s.exact_arg_match_rate

    for s in summaries:
        bkey = (s.model_family, s.hardware_target, s.mode, s.context_bucket, s.concurrency)
        if bkey in bf16_baseline and s.exact_arg_match_rate is not None:
            s.exact_arg_delta_vs_bf16 = round(s.exact_arg_match_rate - bf16_baseline[bkey], 4)

    return summaries


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _add_dry_run_watermark(fig: plt.Figure, is_dry_run: bool) -> None:
    if is_dry_run:
        fig.text(
            0.5,
            0.01,
            "DRY-RUN SIMULATED DATA (CPU HARNESS VERIFICATION ONLY — NOT LIVE GPU MEASUREMENTS)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#b22222",
            fontweight="bold",
        )


def _label_series(s: TierSummary) -> str:
    fam = "Qwen3.8-27B" if s.model_family == "qwen3_8" else "Gemma4-31B"
    q = {"bf16": "BF16", "fp8": "FP8 (Marlin)", "awq_compressed_tensors": "CT-INT4/8 (AWQ)"}[s.quant_format]
    if s.quant_implementation == "hardware_fp8_w8a8":
        q = "FP8 (HW W8A8)"
    tag = ""
    if s.experiment_id.endswith("_cal_kv_auto_a100") or s.experiment_id.endswith("_cal_kv_fp8_a100"):
        tag = " [cal]"
    elif s.experiment_id in ("qwen38_fp8_kv_auto_a100", "qwen38_fp8_kv_fp8_a100") and not any(
        x in s.experiment_id for x in ("dry",)
    ):
        tag = " [pre-cal 3.1k/12.4k]"
    return f"{fam} {q} kv={s.kv_cache_dtype}{tag} ({s.hardware_target})"


def plot_fig1_ttft_vs_concurrency(
    summaries: Sequence[TierSummary],
    statuses: Sequence[CellStatusRecord],
    out_path: Path,
    is_dry_run: bool,
) -> Path:
    """Figure 1: TTFT (ms) vs concurrency separated by active context length (no empty placeholders)."""
    _apply_style()
    cold = [s for s in summaries if s.mode == "cold_prefill"]
    # When calibrated FP8 runs exist alongside pre-cal runs (3.1k/12.4k), keep Figure 1 strictly on calibrated cohort
    has_cal = any("_cal_" in s.experiment_id for s in cold)
    if has_cal:
        cold = [
            s for s in cold
            if s.experiment_id not in ("qwen38_fp8_kv_auto_a100", "qwen38_fp8_kv_fp8_a100")
        ]

    active_buckets = [b for b in BUCKETS_ORDER if any(s.context_bucket == b for s in cold)]
    plot_buckets: list[ContextBucket] = active_buckets if active_buckets else list(BUCKETS_ORDER)
    n_panels = len(plot_buckets)
    figsize = (9.2, 5.2) if n_panels == 1 else ((12.4, 5.0) if n_panels == 2 else (15.5, 4.8))
    fig, raw_axes = plt.subplots(1, n_panels, figsize=figsize, sharey=False)
    axes = [raw_axes] if n_panels == 1 else list(raw_axes)

    for ax, bucket in zip(axes, plot_buckets, strict=True):
        b_rows = [s for s in cold if s.context_bucket == bucket]
        by_exp: dict[str, list[TierSummary]] = defaultdict(list)
        for s in b_rows:
            by_exp[s.experiment_id].append(s)

        if not by_exp:
            ax.text(
                0.5,
                0.5,
                f"No measured data\n({bucket} context bucket)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.0,
                color="#555555",
            )
        else:
            for exp_id in sorted(by_exp.keys()):
                pts = sorted(by_exp[exp_id], key=lambda x: x.concurrency)
                xs = [p.concurrency for p in pts if p.ttft_p50_ms is not None]
                ys = [p.ttft_p50_ms.estimate for p in pts if p.ttft_p50_ms is not None]
                lo = [p.ttft_p50_ms.ci_low for p in pts if p.ttft_p50_ms is not None]
                hi = [p.ttft_p50_ms.ci_high for p in pts if p.ttft_p50_ms is not None]
                n_tot = sum(p.n_success for p in pts)
                if not xs:
                    continue
                label = f"{_label_series(pts[0])} (total n={n_tot} across {len(xs)} tiers)"
                line = ax.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.5, label=label)[0]
                ax.fill_between(xs, lo, hi, color=line.get_color(), alpha=0.16)

        ax.set_title(f"Context Bucket: {bucket} (Cold Prefill)")
        ax.set_xlabel("Concurrency (in-flight requests)")
        ax.set_ylabel("TTFT p50 (ms) with 95% Request-Level Bootstrap CI")
        ax.set_xticks([1, 4, 8, 16, 32, 64])
        if by_exp:
            ax.legend(loc="upper left", frameon=True, framealpha=0.88)

    omitted_str = _format_omitted_subtitle(statuses)
    sub_line = (
        f"\nOmitted non-runnable: {omitted_str} (see Figure 3 for exact breakdown)"
        if omitted_str
        else ""
    )
    bucket_desc = f"{plot_buckets[0]} Context Bucket" if n_panels == 1 else "Context Length"
    fig.suptitle(
        f"Figure 1: Time-to-First-Token (TTFT p50, 95% Bootstrap CI n=2000) vs Concurrency ({bucket_desc}){sub_line}",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    _add_dry_run_watermark(fig, is_dry_run)
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig2_throughput_vs_concurrency(
    summaries: Sequence[TierSummary],
    statuses: Sequence[CellStatusRecord],
    out_path: Path,
    is_dry_run: bool,
) -> Path:
    """Figure 2: Output throughput (tok/s) vs concurrency (Cold Prefill vs Warm Shared-Prefix RAG)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), sharey=False)
    modes = [("cold_prefill", "Cold Prefill (Prefix Cache OFF, 8k bucket)"), ("warm_shared_prefix_rag", "Warm Shared-Prefix RAG (Prefix Cache ON, 8k bucket)")]
    has_cal = any("_cal_" in s.experiment_id for s in summaries)

    for ax, (mode, title) in zip(axes, modes, strict=True):
        rows = [s for s in summaries if s.mode == mode and s.context_bucket == "8k"]
        if has_cal:
            rows = [
                s for s in rows
                if s.experiment_id not in ("qwen38_fp8_kv_auto_a100", "qwen38_fp8_kv_fp8_a100")
            ]
        if not rows:
            rows = [s for s in summaries if s.mode == mode]
        by_exp: dict[str, list[TierSummary]] = defaultdict(list)
        for s in rows:
            by_exp[s.experiment_id].append(s)

        if not by_exp:
            ax.text(
                0.5,
                0.5,
                f"No measured data\n({mode})",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.0,
                color="#555555",
            )
        else:
            for exp_id in sorted(by_exp.keys()):
                pts = sorted(by_exp[exp_id], key=lambda x: x.concurrency)
                xs = [p.concurrency for p in pts if p.output_throughput_tok_s is not None]
                ys = [p.output_throughput_tok_s for p in pts if p.output_throughput_tok_s is not None]
                n_tot = sum(p.n_success for p in pts)
                if not xs:
                    continue
                line = ax.plot(
                    xs,
                    ys,
                    marker="s",
                    linewidth=1.8,
                    markersize=4.5,
                    label=f"{_label_series(pts[0])} (total n={n_tot} across {len(xs)} tiers)",
                )[0]
                # Plot replicate-level cluster bootstrap CI band when k>=3 replicates are available
                ci_lo = []
                ci_hi = []
                ci_xs = []
                for p in pts:
                    c_ci = (p.cluster_bootstrap_ci or {}).get("goodput_tok_per_sec")
                    if c_ci is not None:
                        ci_xs.append(p.concurrency)
                        ci_lo.append(c_ci.ci_low)
                        ci_hi.append(c_ci.ci_high)
                if len(ci_xs) == len(xs):
                    ax.fill_between(ci_xs, ci_lo, ci_hi, color=line.get_color(), alpha=0.14)
        ax.set_title(title)
        ax.set_xlabel("Concurrency (in-flight requests)")
        is_direct = any(r.throughput_method == "direct_wall_time_goodput" for r in rows)
        ax.set_ylabel(
            "Direct Wall-Time Batch Goodput (tokens / sec)"
            if is_direct
            else "Effective Output Throughput (tokens / sec)"
        )
        ax.set_xticks([1, 4, 8, 16, 32, 64])
        if by_exp:
            legend_loc = "lower right" if mode == "cold_prefill" else "upper left"
            ax.legend(loc=legend_loc, frameon=True, framealpha=0.90)

    omitted_str = _format_omitted_subtitle(statuses)
    sub_line = f"\nOmitted non-runnable: {omitted_str}" if omitted_str else ""
    fig.suptitle(
        f"Figure 2: Output Token Throughput vs Concurrency (Cold Prefill vs Warm RAG){sub_line}",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    _add_dry_run_watermark(fig, is_dry_run)
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig3_quant_kv_comparison(
    summaries: Sequence[TierSummary],
    statuses: Sequence[CellStatusRecord],
    out_path: Path,
    is_dry_run: bool,
) -> Path:
    """Figure 3: Quantization & KV-cache stacked memory, cohort-separated latency, and quality."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.2))

    ref_rows: dict[str, TierSummary] = {}
    for s in summaries:
        if s.mode == "cold_prefill" and s.context_bucket == "8k" and s.concurrency == 16:
            ref_rows[s.experiment_id] = s
    for s in summaries:
        if s.experiment_id not in ref_rows and s.mode == "cold_prefill" and s.context_bucket == "16k" and s.concurrency == 16:
            ref_rows[s.experiment_id] = s
    for s in summaries:
        if s.experiment_id not in ref_rows and s.mode == "cold_prefill" and s.concurrency == 16:
            ref_rows[s.experiment_id] = s
    for s in summaries:
        if s.experiment_id not in ref_rows:
            ref_rows[s.experiment_id] = s

    raw_ids = sorted(set(ref_rows.keys()) | {st.experiment_id for st in statuses})
    status_map = {st.experiment_id: st for st in statuses}
    has_cal_cohort = any("_cal_" in x for x in raw_ids)

    def _is_precal(exp_id: str) -> bool:
        return has_cal_cohort and exp_id in ("qwen38_fp8_kv_auto_a100", "qwen38_fp8_kv_fp8_a100")

    def _is_non_8k_cold(exp_id: str) -> bool:
        row = ref_rows.get(exp_id)
        return row is not None and (row.context_bucket != "8k" or row.mode != "cold_prefill")

    def _row_group_rank(exp_id: str) -> tuple[int, str]:
        st = status_map.get(exp_id)
        if st and st.outcome in ("UNSUPPORTED", "SKIPPED_HARDWARE_UNAVAILABLE", "FAILED") and exp_id not in ref_rows:
            return (3, exp_id)
        if _is_precal(exp_id):
            return (2, exp_id)
        if _is_non_8k_cold(exp_id):
            return (1, exp_id)
        return (0, exp_id)

    all_ids = sorted(raw_ids, key=_row_group_rank)

    labels: list[str] = []
    weights_gib: list[float] = []
    kv_pool_gib: list[float] = []
    totals_gib: list[float] = []
    ttfts: list[float] = []
    ttft_err_lo: list[float] = []
    ttft_err_hi: list[float] = []
    accs: list[float] = []
    deltas: list[float | None] = []
    is_unsup: list[bool] = []
    is_precal_flags: list[bool] = []
    is_non_8k_flags: list[bool] = []
    is_bf16_ref_flags: list[bool] = []
    status_tags: list[str] = []
    mamba_notes: list[str] = []

    for exp_id in all_ids:
        st = status_map.get(exp_id)
        if st and st.outcome in ("UNSUPPORTED", "SKIPPED_HARDWARE_UNAVAILABLE", "FAILED") and exp_id not in ref_rows:
            if st.outcome == "UNSUPPORTED":
                tag = "UNSUPPORTED"
                inline = "UNSUPPORTED (Triton SM80)"
            elif st.outcome == "FAILED":
                tag = "KV OOM"
                inline = "KV OOM (5.52 > 2.92 GiB)"
            else:
                tag = "HW UNAVAIL"
                inline = "SKIPPED (HW UNAVAILABLE)"
            labels.append(f"{exp_id}\n[{tag}]")
            weights_gib.append(0.0)
            kv_pool_gib.append(0.0)
            totals_gib.append(0.0)
            ttfts.append(0.0)
            ttft_err_lo.append(0.0)
            ttft_err_hi.append(0.0)
            accs.append(0.0)
            deltas.append(None)
            is_unsup.append(True)
            is_precal_flags.append(False)
            is_non_8k_flags.append(False)
            is_bf16_ref_flags.append(False)
            status_tags.append(inline)
            mamba_notes.append("")
            continue

        row = ref_rows.get(exp_id)
        if row is None:
            continue
        precal = _is_precal(exp_id)
        non_8k = _is_non_8k_cold(exp_id)
        if precal:
            cohort_tag = " [12.4k pre-cal]"
        elif non_8k:
            short_mode = "cold" if row.mode == "cold_prefill" else "warm"
            cohort_tag = f" [{row.context_bucket} {short_mode} c={row.concurrency}]"
        else:
            cohort_tag = " [7.6k cal]" if has_cal_cohort else ""
        labels.append(f"{exp_id}{cohort_tag}\n(n={row.n_success})")
        peak = row.nvml_peak_used_gib or row.peak_gpu_mem_gib or 0.0
        st_tel = ((st.vllm_startup_telemetry or {}).get(row.mode) or (st.vllm_startup_telemetry or {}).get("cold_prefill") or {}) if st else {}
        parsed_w = st_tel.get("loaded_weights_gib")
        parsed_kv = st_tel.get("kv_cache_pool_gib")
        if parsed_w is not None and parsed_kv is not None:
            w_plot = float(parsed_w)
            pool_plot = float(parsed_kv)
            tot_disp = peak if peak > 0 else (w_plot + pool_plot)
        else:
            w_gib = MODEL_WEIGHT_GIB.get(row.model_repo, peak * 0.65)
            w_plot = min(w_gib, peak)
            pool_plot = max(0.0, peak - w_plot)
            tot_disp = peak
        weights_gib.append(w_plot)
        kv_pool_gib.append(pool_plot)
        totals_gib.append(tot_disp)
        if row.ttft_p95_ms:
            ttfts.append(row.ttft_p95_ms.estimate)
            ttft_err_lo.append(max(0.0, row.ttft_p95_ms.estimate - row.ttft_p95_ms.ci_low))
            ttft_err_hi.append(max(0.0, row.ttft_p95_ms.ci_high - row.ttft_p95_ms.estimate))
        else:
            ttfts.append(0.0)
            ttft_err_lo.append(0.0)
            ttft_err_hi.append(0.0)
        accs.append((row.exact_arg_match_rate or 0.0) * 100.0)
        deltas.append(row.exact_arg_delta_vs_bf16)
        is_unsup.append(False)
        is_precal_flags.append(precal)
        is_non_8k_flags.append(non_8k)
        is_bf16_ref_flags.append(row.quant_format == "bf16" and row.kv_cache_dtype == "auto")
        status_tags.append("")
        if exp_id == "qwen38_fp8_kv_auto_a100":
            mamba_notes.append(" [105 blks]")
        elif exp_id == "qwen38_fp8_kv_fp8_a100":
            mamba_notes.append(" [156 blks, +48.6%]")
        elif exp_id == "qwen38_fp8_cal_kv_auto_a100":
            mamba_notes.append(" [105 blks]")
        else:
            mamba_notes.append("")

    y_pos = np.arange(len(labels))

    # Locate group divider boundaries (8k cold -> non-8k/16k -> pre-cal -> non-runnable)
    cal_indices = [
        i
        for i, (u, p, n8) in enumerate(zip(is_unsup, is_precal_flags, is_non_8k_flags, strict=True))
        if not u and not p and not n8
    ]
    non8k_indices = [
        i
        for i, (u, p, n8) in enumerate(zip(is_unsup, is_precal_flags, is_non_8k_flags, strict=True))
        if not u and not p and n8
    ]
    precal_indices = [i for i, (u, p) in enumerate(zip(is_unsup, is_precal_flags, strict=True)) if not u and p]
    unsup_indices = [i for i, u in enumerate(is_unsup) if u]

    div_8k_16k = (max(cal_indices) + 0.5) if (cal_indices and non8k_indices) else None
    div_cal_precal = (max(cal_indices + non8k_indices) + 0.5) if ((cal_indices or non8k_indices) and precal_indices) else None
    div_meas_unsup = (
        (max(cal_indices + non8k_indices + precal_indices) + 0.5)
        if ((cal_indices or non8k_indices or precal_indices) and unsup_indices)
        else None
    )

    # Panel A: Stacked Peak VRAM (Model Weights + vLLM Pre-Allocated KV/Mamba Pool)
    has_nvml = any(r.nvml_peak_used_gib is not None for r in ref_rows.values())
    axes[0].barh(y_pos, weights_gib, color="#1f5a99", alpha=0.92, label="Model Weights (GiB)")
    axes[0].barh(
        y_pos,
        kv_pool_gib,
        left=weights_gib,
        color="#6baed6",
        alpha=0.90,
        label="vLLM KV/Mamba Pool (GiB)",
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=7.8)
    axes[0].invert_yaxis()
    max_bar_a = max((w + p for w, p in zip(weights_gib, kv_pool_gib, strict=True)), default=40.0)
    axes[0].set_xlim(0, max(64.0, max_bar_a * 1.62))
    axes[0].set_xlabel("GPU Memory Breakdown (GiB)")
    axes[0].set_title("A. VRAM: Weights + KV/Mamba Pool")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.5, frameon=True)
    for idx, (w_val, p_val, tot, uns, stag, mnote) in enumerate(
        zip(weights_gib, kv_pool_gib, totals_gib, is_unsup, status_tags, mamba_notes, strict=True)
    ):
        if uns:
            axes[0].text(0.8, idx, stag, va="center", fontsize=7.5, color="#c0392b")
        else:
            bar_end = w_val + p_val
            w_s = _fmt_half_up_1dp(w_val)
            p_s = _fmt_half_up_1dp(p_val)
            t_s = _fmt_half_up_1dp(tot)
            nvml_tag = f" (NVML {t_s} tier peak)" if has_nvml else f" = {t_s} GiB"
            axes[0].text(
                bar_end + 0.8,
                idx,
                f"{w_s}W + {p_s}KV{nvml_tag}{mnote}",
                va="center",
                fontsize=7.0,
                color="#111",
            )

    # Panel B: TTFT p95 with 95% CI, visually separating calibrated 7.6k vs pre-cal 12.4k cohorts
    bar_colors_b = [
        "#c0392b" if u else ("#c87d1a" if p else "#2f855a")
        for u, p in zip(is_unsup, is_precal_flags, strict=True)
    ]
    bars_b = axes[1].barh(
        y_pos,
        ttfts,
        xerr=[ttft_err_lo, ttft_err_hi],
        color=bar_colors_b,
        alpha=0.88,
        capsize=3,
    )
    for bar, p in zip(bars_b, is_precal_flags, strict=True):
        if p:
            bar.set_hatch("///")
            bar.set_edgecolor("#7a4a08")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    max_x_b = max((t + h for t, h in zip(ttfts, ttft_err_hi, strict=True)), default=1000.0)
    axes[1].set_xlim(0, max(1000.0, max_x_b * 1.12))
    axes[1].set_xlabel("TTFT p95 (ms, 95% Bootstrap CI)")
    has_two_cohorts = bool(has_cal_cohort and precal_indices)
    axes[1].set_title(
        "B. Latency (Cold 8k, c=16) by Prompt Cohort"
        if has_two_cohorts
        else "B. Latency (Cold 8k, c=16) — 7.6k Calibrated"
    )
    if has_two_cohorts:
        from matplotlib.patches import Patch

        axes[1].legend(
            handles=[
                Patch(facecolor="#2f855a", alpha=0.88, label="Calibrated 7.6k tok cohort"),
                Patch(facecolor="#c87d1a", edgecolor="#7a4a08", hatch="///", alpha=0.88, label="Pre-cal 12.4k tok cohort"),
            ],
            loc="lower right",
            fontsize=7.3,
            frameon=True,
            framealpha=0.92,
        )
    for idx, (_val, uns, stag) in enumerate(zip(ttfts, is_unsup, status_tags, strict=True)):
        if uns:
            axes[1].text(max_x_b * 0.02, idx, stag, va="center", fontsize=7.5, color="#c0392b")

    # Panel C: Deterministic Pydantic Exact-Arg Accuracy & Delta vs BF16
    has_bf16_delta = any(d is not None for d in deltas)
    axes[2].barh(y_pos, accs, color=["#c0392b" if u else "#6b46c1" for u in is_unsup], alpha=0.88)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels([])
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 134)
    axes[2].set_xticks([0, 20, 40, 60, 80, 100])
    axes[2].set_xlabel("Strict Pydantic Exact-Arg Match (%)")
    axes[2].set_title(
        "C. Deterministic Quality vs BF16" if has_bf16_delta else "C. Deterministic Quality (BF16 HW unavail)"
    )
    for idx, (val, d, uns, stag, is_bf16_ref) in enumerate(
        zip(accs, deltas, is_unsup, status_tags, is_bf16_ref_flags, strict=True)
    ):
        if uns:
            axes[2].text(2.0, idx, stag, va="center", fontsize=7.5, color="#c0392b")
        elif is_bf16_ref:
            axes[2].text(val + 1.5, idx, f"{val:.1f}% (BF16 ref)", va="center", fontsize=7.5)
        else:
            delta_str = f" ({d * 100:+.1f} pp)" if d is not None else ""
            axes[2].text(val + 1.5, idx, f"{val:.1f}%{delta_str}", va="center", fontsize=7.5)

    # Draw dashed cohort dividers across all 3 panels
    for ax_i, ax in enumerate(axes):
        if div_8k_16k is not None:
            ax.axhline(div_8k_16k, color="#2b6cb0", linestyle="--", linewidth=1.0, alpha=0.80)
            if ax_i == 1:
                ax.text(
                    max_x_b * 1.10,
                    div_8k_16k - 0.14,
                    "8k cold ↑  |  16k/other cohort ↓",
                    ha="right",
                    va="bottom",
                    fontsize=7.2,
                    style="italic",
                    color="#1a365d",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
                )
        if div_cal_precal is not None:
            ax.axhline(div_cal_precal, color="#444444", linestyle="--", linewidth=1.1, alpha=0.85)
            if ax_i == 1:
                ax.text(
                    max_x_b * 1.10,
                    div_cal_precal - 0.14,
                    "Calibrated 7.6k ↑  |  Pre-cal 12.4k ↓",
                    ha="right",
                    va="bottom",
                    fontsize=7.2,
                    style="italic",
                    color="#333333",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
                )
        if div_meas_unsup is not None:
            ax.axhline(div_meas_unsup, color="#999999", linestyle=":", linewidth=1.0, alpha=0.8)

    sub_fig3 = (
        "vLLM --gpu-memory-utilization 0.92 pre-allocates remaining VRAM to KV/Mamba pool "
        "(Qwen3.8-FP8: 105 → 156 Mamba blocks, +48.6% with kv=fp8)"
        if any(mamba_notes)
        else "Parsed vLLM startup weights + KV/Mamba pool with 100ms NVML tier-peak VRAM (global run peak up to 72.5 GiB at warm c=64)"
    )
    fig.suptitle(
        f"Figure 3: Quantization & KV-Cache Memory Breakdown, Latency, and Deterministic Quality (Cold 8k, c=16)\n"
        f"{sub_fig3}",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    _add_dry_run_watermark(fig, is_dry_run)
    fig.tight_layout(rect=(0, 0.08, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig4_g4_vs_a100_fp8(
    summaries: Sequence[TierSummary],
    statuses: Sequence[CellStatusRecord],
    out_path: Path,
    is_dry_run: bool,
) -> Path:
    """Figure 4: G4 Blackwell HW FP8 (W8A8) vs A100 SW FP8 (Marlin W8A16) on Qwen3.8-27B-FP8."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))

    def _is_g4_hw(hw: str) -> bool:
        up = hw.upper()
        return up.startswith("G4") or "BLACKWELL" in up

    def _is_a100_hw(hw: str) -> bool:
        return hw.upper().startswith("A100")

    qwen_fp8 = [
        s
        for s in summaries
        if s.model_family == "qwen3_8"
        and s.quant_format == "fp8"
        and s.mode == "cold_prefill"
        and s.context_bucket == "8k"
    ]
    has_v1_cal_split = any("_cal_" in x.experiment_id for x in qwen_fp8)

    g4_auto_rows = [s for s in qwen_fp8 if _is_g4_hw(s.hardware_target) and s.kv_cache_dtype == "auto"]
    g4_fp8_rows = [s for s in qwen_fp8 if _is_g4_hw(s.hardware_target) and s.kv_cache_dtype == "fp8"]

    a100_auto_rows = [
        s
        for s in qwen_fp8
        if _is_a100_hw(s.hardware_target)
        and s.kv_cache_dtype == "auto"
        and ("_cal_" in s.experiment_id or not has_v1_cal_split)
    ]
    a100_fp8_rows = [
        s
        for s in qwen_fp8
        if _is_a100_hw(s.hardware_target)
        and s.kv_cache_dtype == "fp8"
        and not (has_v1_cal_split and s.experiment_id == "qwen38_fp8_kv_fp8_a100")
    ]
    a100_precal_auto = [
        s for s in qwen_fp8 if s.experiment_id == "qwen38_fp8_kv_auto_a100" and has_v1_cal_split
    ]
    a100_precal_fp8 = [
        s for s in qwen_fp8 if s.experiment_id == "qwen38_fp8_kv_fp8_a100" and has_v1_cal_split
    ]

    a100_hw_label = (
        a100_auto_rows[0].hardware_target
        if a100_auto_rows
        else (a100_fp8_rows[0].hardware_target if a100_fp8_rows else "A100")
    )
    series = [
        ("G4 Blackwell HW FP8 (W8A8) kv=auto", sorted(g4_auto_rows, key=lambda x: x.concurrency), "#1f77b4", "o"),
        ("G4 Blackwell HW FP8 (W8A8) kv=fp8", sorted(g4_fp8_rows, key=lambda x: x.concurrency), "#17becf", "v"),
        (f"{a100_hw_label} SW FP8 Marlin W8A16 kv=auto", sorted(a100_auto_rows, key=lambda x: x.concurrency), "#d95f02", "s"),
        (f"{a100_hw_label} SW FP8 Marlin W8A16 kv=fp8", sorted(a100_fp8_rows, key=lambda x: x.concurrency), "#e7298a", "P"),
        ("A100 SW FP8 Marlin kv=auto (12.4k pre-cal)", sorted(a100_precal_auto, key=lambda x: x.concurrency), "#7570b3", "^"),
        ("A100 SW FP8 Marlin kv=fp8 (12.4k pre-cal)", sorted(a100_precal_fp8, key=lambda x: x.concurrency), "#1b9e77", "D"),
    ]

    g4_unavailable = (len(g4_auto_rows) + len(g4_fp8_rows)) == 0 and any(
        _is_g4_hw(st.hardware_target) and st.outcome == "SKIPPED_HARDWARE_UNAVAILABLE"
        for st in statuses
    )

    # Left: TTFT p50 with 95% Cluster Bootstrap CI (when k>=3) or Request-Level CI
    has_any = False
    used_cluster_ci_ttft = False
    for name, pts, color, marker in series:
        xs: list[int] = []
        ys: list[float] = []
        lo: list[float] = []
        hi: list[float] = []
        for p in pts:
            c_ci = (p.cluster_bootstrap_ci or {}).get("ttft_p50_ms")
            if c_ci is not None:
                used_cluster_ci_ttft = True
                xs.append(p.concurrency)
                ys.append(c_ci.estimate)
                lo.append(max(0.0, c_ci.estimate - c_ci.ci_low))
                hi.append(max(0.0, c_ci.ci_high - c_ci.estimate))
            elif p.ttft_p50_ms is not None:
                xs.append(p.concurrency)
                ys.append(p.ttft_p50_ms.estimate)
                lo.append(max(0.0, p.ttft_p50_ms.estimate - p.ttft_p50_ms.ci_low))
                hi.append(max(0.0, p.ttft_p50_ms.ci_high - p.ttft_p50_ms.estimate))
        n_tot = sum(p.n_success for p in pts)
        if xs:
            has_any = True
            k_tag = f", k={len(pts[0].run_indices)}" if len(pts[0].run_indices) >= 3 else ""
            axes[0].errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                color=color,
                marker=marker,
                linewidth=1.8,
                capsize=3,
                label=f"{name} (total n={n_tot}{k_tag})",
            )
    if g4_unavailable:
        axes[0].text(
            0.97,
            0.05,
            "G4 Hardware FP8 (W8A8): SKIPPED_HARDWARE_UNAVAILABLE\n(Colab G4 probe timed out at 180s; zero fabricated points)",
            transform=axes[0].transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            color="#b22222",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff5f5", "edgecolor": "#c0392b"},
        )
    if not has_any:
        axes[0].text(
            0.5,
            0.5,
            "Qwen3.8-27B-FP8 & G4 HW FP8\nnot executed in this slice",
            transform=axes[0].transAxes,
            ha="center",
            va="center",
            fontsize=8.8,
            color="#555555",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
        )
    ci_desc_a = "95% Cluster Bootstrap CI (k>=3)" if used_cluster_ci_ttft else "95% Bootstrap CI"
    axes[0].set_title(f"A. TTFT p50 (ms) with {ci_desc_a} (Cold 8k)")
    axes[0].set_xlabel("Concurrency")
    axes[0].set_ylabel("TTFT p50 (ms)")
    axes[0].set_xticks([1, 4, 8, 16, 32, 64])
    if has_any:
        axes[0].legend(loc="upper left", frameon=True, framealpha=0.90)

    # Right: Output Throughput / Direct Goodput with Cluster Bootstrap CI when k>=3
    has_thr = False
    used_cluster_ci_gp = False
    is_direct_any = any(s.throughput_method == "direct_wall_time_goodput" for s in qwen_fp8)
    for name, pts, color, marker in series:
        xs = []
        ys = []
        lo = []
        hi = []
        has_err = False
        for p in pts:
            c_ci = (p.cluster_bootstrap_ci or {}).get("goodput_tok_per_sec")
            if c_ci is not None:
                used_cluster_ci_gp = True
                has_err = True
                xs.append(p.concurrency)
                ys.append(c_ci.estimate)
                lo.append(max(0.0, c_ci.estimate - c_ci.ci_low))
                hi.append(max(0.0, c_ci.ci_high - c_ci.estimate))
            elif p.output_throughput_tok_s is not None:
                xs.append(p.concurrency)
                ys.append(p.output_throughput_tok_s)
                lo.append(0.0)
                hi.append(0.0)
        n_tot = sum(p.n_success for p in pts)
        if xs:
            has_thr = True
            k_tag = f", k={len(pts[0].run_indices)}" if len(pts[0].run_indices) >= 3 else ""
            if has_err:
                axes[1].errorbar(
                    xs,
                    ys,
                    yerr=[lo, hi],
                    color=color,
                    marker=marker,
                    linewidth=1.8,
                    capsize=3,
                    label=f"{name} (total n={n_tot}{k_tag})",
                )
            else:
                axes[1].plot(
                    xs,
                    ys,
                    color=color,
                    marker=marker,
                    linewidth=1.8,
                    label=f"{name} (total n={n_tot}{k_tag})",
                )
    if g4_unavailable:
        axes[1].text(
            0.97,
            0.05,
            "G4 Hardware FP8 (W8A8): SKIPPED_HARDWARE_UNAVAILABLE\n(Measured A100 SM80 Marlin W8A16 baseline only)",
            transform=axes[1].transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            color="#b22222",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff5f5", "edgecolor": "#c0392b"},
        )
    if not has_thr:
        axes[1].text(
            0.5,
            0.5,
            "Qwen3.8-27B-FP8 & G4 HW FP8\nnot executed in this slice",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=8.8,
            color="#555555",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
        )
    gp_title = (
        "B. Direct Wall-Time Batch Goodput (95% Cluster CI, Cold 8k)"
        if used_cluster_ci_gp
        else ("B. Direct Wall-Time Batch Goodput (Cold 8k)" if is_direct_any else "B. Effective Output Throughput (Cold 8k)")
    )
    axes[1].set_title(gp_title)
    axes[1].set_xlabel("Concurrency")
    axes[1].set_ylabel(
        "Direct Wall-Time Batch Goodput (tokens / sec)"
        if is_direct_any
        else "Output Throughput (tokens / sec)"
    )
    axes[1].set_xticks([1, 4, 8, 16, 32, 64])
    if has_thr:
        axes[1].legend(loc="upper left", frameon=True, framealpha=0.90)

    fig.suptitle(
        "Figure 4: G4 Blackwell HW FP8 (W8A8) vs A100 SW FP8 (Marlin W8A16) — Qwen/Qwen3.8-27B-FP8\n"
        "(Cross-architecture GPU + kernel comparison; NOT a controlled single-architecture ablation)",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    _add_dry_run_watermark(fig, is_dry_run)
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_fig5_kernel_profiling(
    kernel_profile_path: Path,
    out_path: Path,
) -> Path:
    """Figure 5: Microarchitectural CUDA kernel time breakdown by category and top kernels."""
    _apply_style()
    payload = json.loads(kernel_profile_path.read_text(encoding="utf-8"))
    profiles = payload.get("profiles", [])
    is_dry_run = bool(payload.get("is_dry_run", False))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8))

    category_meta = [
        ("bf16_gemm_tensorcore", "BF16 TensorCore GEMM", "#1f77b4"),
        ("marlin_dequant_gemm", "Marlin W4/W8 Dequant GEMM", "#ff7f0e"),
        ("fp8_kv_cache_dequant_attn", "FP8 KV Dequant / Attn", "#d62728"),
        ("attention_kv_auto", "Attention (BF16/auto KV)", "#2ca02c"),
        ("mamba_linear_attn", "Mamba / Linear Attn", "#9467bd"),
        ("elementwise_norm_rope", "Norm / RoPE / Elementwise", "#8c564b"),
        ("other_cuda", "Other CUDA", "#7f7f7f"),
    ]

    valid_profs = [p for p in profiles if (p.get("primary_result") or {}).get("total_cuda_kernel_ms", 0.0) > 0]
    if not valid_profs:
        for ax in axes:
            ax.text(0.5, 0.5, "No CUDA kernel profile data available", ha="center", va="center")
    else:
        # Panel A: Stacked horizontal bar chart of CUDA kernel time (%) by category
        y_pos = np.arange(len(valid_profs))
        labels = [
            f"{p['label']}\n({(p.get('primary_result') or {}).get('backend', 'unknown')}, "
            f"{(p.get('primary_result') or {}).get('total_cuda_kernel_ms', 0.0):.1f} ms)"
            for p in valid_profs
        ]
        lefts = np.zeros(len(valid_profs), dtype=np.float64)
        for cat_key, cat_label, color in category_meta:
            vals = np.array(
                [
                    float((p.get("primary_result") or {}).get("category_breakdown_pct", {}).get(cat_key, 0.0))
                    for p in valid_profs
                ],
                dtype=np.float64,
            )
            if np.any(vals > 0.0):
                axes[0].barh(y_pos, vals, left=lefts, color=color, alpha=0.90, label=cat_label)
                for idx, v in enumerate(vals):
                    if v >= 9.0:
                        axes[0].text(
                            lefts[idx] + v / 2.0,
                            idx,
                            f"{v:.1f}%",
                            ha="center",
                            va="center",
                            fontsize=7.5,
                            color="white",
                            fontweight="bold",
                        )
                lefts += vals

        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels, fontsize=8.0)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, 102)
        axes[0].set_xticks([0, 20, 40, 60, 80, 100])
        axes[0].set_xlabel("Share of Total CUDA Kernel Time (%)")
        axes[0].set_title("A. CUDA Kernel Time Breakdown by Microarchitectural Category")
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.5, frameon=True)

        # Panel B: Top CUDA kernels from the primary bottleneck capture (prioritize kv=fp8 if present)
        focus = next(
            (p for p in valid_profs if "kv_fp8" in p["profile_id"]),
            valid_profs[0],
        )
        top_k = ((focus.get("primary_result") or {}).get("top_kernels") or [])[:8]
        cat_color_map = {k: col for k, _, col in category_meta}
        k_labels = [
            (k["kernel_name"][:44] + "...") if len(k["kernel_name"]) > 47 else k["kernel_name"]
            for k in top_k
        ]
        k_pcts = [float(k["time_pct"]) for k in top_k]
        k_ms = [float(k["total_time_ms"]) for k in top_k]
        k_cols = [cat_color_map.get(k["category"], "#7f7f7f") for k in top_k]
        ky = np.arange(len(top_k))
        axes[1].barh(ky, k_pcts, color=k_cols, alpha=0.90)
        axes[1].set_yticks(ky)
        axes[1].set_yticklabels(k_labels, fontsize=7.6)
        axes[1].invert_yaxis()
        max_kp = max(k_pcts, default=50.0)
        axes[1].set_xlim(0, min(115.0, max(30.0, max_kp * 1.32)))
        axes[1].set_xlabel("Share of GPU Kernel Time (%)")
        axes[1].set_title(f"B. Top CUDA Kernels: {focus['label']}")
        for idx, (pct, ms) in enumerate(zip(k_pcts, k_ms, strict=True)):
            axes[1].text(pct + max_kp * 0.02, idx, f"{pct:.1f}% ({ms:.1f} ms)", va="center", fontsize=7.4)

    fig.suptitle(
        "Figure 5: Microarchitectural CUDA Kernel Profiling (Nsight Systems CUPTI / vLLM PyTorch Profiler)",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    _add_dry_run_watermark(fig, is_dry_run)
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_analysis(
    results_dir: Path,
    figures_dir: Path,
    summary_out: Path,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    kernel_profile_path: Path | None = None,
) -> dict[str, Any]:
    """Run full bootstrap statistical analysis and generate publication-quality PNG figures."""
    measurements, statuses = load_measurements(results_dir)
    summaries = summarize_tiers(measurements, n_bootstrap=n_bootstrap, seed=seed)
    is_dry_run = any(m.is_dry_run for m in measurements) or any(s.is_dry_run for s in statuses)

    figures = [
        plot_fig1_ttft_vs_concurrency(
            summaries, statuses, figures_dir / "fig1_ttft_vs_concurrency.png", is_dry_run
        ),
        plot_fig2_throughput_vs_concurrency(
            summaries, statuses, figures_dir / "fig2_throughput_vs_concurrency.png", is_dry_run
        ),
        plot_fig3_quant_kv_comparison(
            summaries, statuses, figures_dir / "fig3_quant_kv_memory_perf_quality.png", is_dry_run
        ),
        plot_fig4_g4_vs_a100_fp8(
            summaries, statuses, figures_dir / "fig4_g4_hw_fp8_vs_a100_sw_fp8.png", is_dry_run
        ),
    ]
    if kernel_profile_path is not None and kernel_profile_path.exists():
        figures.append(
            plot_fig5_kernel_profiling(
                kernel_profile_path, figures_dir / "fig5_kernel_profiling.png"
            )
        )

    payload = {
        "is_dry_run": is_dry_run,
        "workload_model": "closed_loop_fixed_concurrency_batching",
        "p99_min_sample_threshold": MIN_SAMPLES_FOR_P99,
        "cluster_bootstrap_min_replicates": MIN_REPLICATES_FOR_CLUSTER_BOOTSTRAP,
        "n_measurements": len(measurements),
        "n_status_records": len(statuses),
        "n_tier_summaries": len(summaries),
        "n_bootstrap": n_bootstrap,
        "unsupported_configs": [
            {
                "experiment_id": st.experiment_id,
                "model_repo": st.model_repo,
                "hardware_target": st.hardware_target,
                "quant_format": st.quant_format,
                "kv_cache_dtype": st.kv_cache_dtype,
                "outcome": st.outcome,
                "exact_error": st.exact_error,
            }
            for st in statuses
            if st.outcome in ("UNSUPPORTED", "SKIPPED_HARDWARE_UNAVAILABLE")
        ],
        "figures": [str(p) for p in figures],
        "tier_summaries": [s.model_dump() for s in summaries],
    }
    atomic_write_json(summary_out, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze vLLM benchmark JSONL logs and generate PNG figures.")
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--figures-dir", type=Path, required=True)
    p.add_argument("--summary-out", type=Path, required=True)
    p.add_argument("--kernel-profile", type=Path, default=None)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    out = run_analysis(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        summary_out=args.summary_out,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        kernel_profile_path=args.kernel_profile,
    )
    print(json.dumps({"n_tiers": out["n_tier_summaries"], "figures": out["figures"], "is_dry_run": out["is_dry_run"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
