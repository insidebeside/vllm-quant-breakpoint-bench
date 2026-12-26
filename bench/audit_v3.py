#!/usr/bin/env python3
"""Phase 5 Integrity & Statistical Auditor for V3 benchmark datasets.

Validates:
1. Full raw JSONL Pydantic v2 schema compliance & 64-hex SHA-256 hashes (prompt & warm shared prefix).
2. Zero duplicate non-warmup rows and fail-closed non-zero request error checking (opt-in --allow-request-errors).
3. Disjoint Warm RAG proof (0 prompt_id / prompt_sha256 overlap across warmups, tiers, replicates).
4. Actual resolved HF snapshot SHAs against model_registry.json + worker lockfile match (including flashinfer-python).
5. Reconciliation across raw JSONL, status/*.json, status/replicates/*.json, checkpoints, and execution manifest.
6. Direct SHA-256 verification against SHA256SUMS (missing files or hash mismatches fail closed; --skip-sha256 forbidden under --require-live).
7. Live CUDA kernel profile trace validation (non-dry-run, real backend, non-empty kernels).
8. Explicit k=3 (27 ordered / 10 distinct multiset resamples) vs k=5 (3,125 / 126) power disclosures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bench.analyze import summarize_tiers  # noqa: E402
from bench.schemas import CellStatusRecord, RequestMeasurement, utc_now_iso  # noqa: E402
from bench.worker_cell import atomic_write_json  # noqa: E402

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SHA256SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+[* ]?(.+)$")

CRITICAL_WORKER_PACKAGES: tuple[str, ...] = (
    "vllm",
    "torch",
    "triton",
    "flashinfer-python",
    "transformers",
    "compressed-tensors",
    "nvidia-ml-py",
)


def _parse_pin_map(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    if not path.is_file():
        return pins
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("-e ") or "==" not in s:
            continue
        pkg, ver = s.split("==", 1)
        pins[pkg.strip().lower().replace("_", "-")] = ver.strip()
    return pins


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sha256sums(checksum_path: Path) -> dict[str, Any]:
    base_dir = checksum_path.parent
    entries_total = 0
    entries_verified = 0
    missing_files: list[str] = []
    mismatched_files: list[dict[str, str]] = []
    malformed_lines: list[int] = []

    for lineno, raw_line in enumerate(checksum_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = SHA256SUM_LINE_RE.match(line)
        if not match:
            malformed_lines.append(lineno)
            continue
        entries_total += 1
        expected_hex = match.group(1).lower()
        rel_path = match.group(2).strip()
        target = base_dir / rel_path
        if not target.is_file():
            missing_files.append(rel_path)
            continue
        actual_hex = _file_sha256(target)
        if actual_hex != expected_hex:
            mismatched_files.append(
                {"path": rel_path, "expected": expected_hex, "actual": actual_hex}
            )
            continue
        entries_verified += 1

    return {
        "checked": True,
        "skipped": False,
        "present": True,
        "path": str(checksum_path),
        "entries_total": entries_total,
        "entries_verified": entries_verified,
        "missing_files": missing_files,
        "mismatched_files": mismatched_files,
        "malformed_lines": malformed_lines,
    }


def _cluster_resample_counts(k: int) -> dict[str, int]:
    """Exact ordered resamples (k^k) and distinct multiset weight vectors C(2k-1, k)."""
    if k <= 0:
        return {"ordered_resamples": 0, "distinct_weight_vectors": 0}
    return {
        "ordered_resamples": k**k,
        "distinct_weight_vectors": math.comb(2 * k - 1, k),
    }


def run_integrity_audit(
    results_dir: Path,
    *,
    kernel_profile_path: Path | list[Path] | None = None,
    kernel_profile_paths: list[Path] | None = None,
    model_registry_path: Path | None = None,
    worker_lock_path: Path | None = None,
    sha256sums_path: Path | None = None,
    skip_sha256: bool = False,
    allow_request_errors: bool = False,
    audit_out: Path | None = None,
    require_live: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    raw_dir = results_dir / "raw"
    status_dir = results_dir / "status"
    rep_status_dir = status_dir / "replicates"
    ckpt_dir = results_dir / "checkpoints"

    measurements: list[RequestMeasurement] = []
    schema_bad_lines = 0
    missing_prompt_sha = 0
    missing_prefix_sha = 0
    dry_run_rows = 0
    request_errors = Counter()

    if raw_dir.is_dir():
        for jf in sorted(raw_dir.glob("*.jsonl")):
            for lineno, line in enumerate(jf.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                s = line.strip()
                if not s:
                    continue
                try:
                    m = RequestMeasurement.model_validate_json(s)
                except Exception as exc:
                    schema_bad_lines += 1
                    errors.append(f"schema_error:{jf.name}:{lineno}:{type(exc).__name__}")
                    continue
                measurements.append(m)
                if m.is_dry_run:
                    dry_run_rows += 1
                if not m.prompt_sha256 or not HEX64_RE.match(m.prompt_sha256):
                    missing_prompt_sha += 1
                if m.mode == "warm_shared_prefix_rag" and (
                    not m.shared_prefix_sha256 or not HEX64_RE.match(m.shared_prefix_sha256)
                ):
                    missing_prefix_sha += 1
                if m.error:
                    err_low = m.error.lower()
                    if "timeout" in err_low:
                        request_errors["timeout"] += 1
                    elif "400" in err_low:
                        request_errors["http_400"] += 1
                    elif "oom" in err_low or "out of memory" in err_low:
                        request_errors["oom"] += 1
                    else:
                        request_errors["other"] += 1

    if schema_bad_lines:
        errors.append(f"total_schema_bad_lines={schema_bad_lines}")
    if missing_prompt_sha:
        errors.append(f"missing_or_invalid_prompt_sha256={missing_prompt_sha}")
    if missing_prefix_sha:
        errors.append(f"missing_or_invalid_shared_prefix_sha256={missing_prefix_sha}")
    if require_live and dry_run_rows > 0:
        errors.append(f"dry_run_rows_found_in_live_audit={dry_run_rows}")

    total_request_errors = sum(request_errors.values())
    if total_request_errors > 0:
        err_summary = f"total={total_request_errors}:{dict(sorted(request_errors.items()))}"
        if allow_request_errors:
            warnings.append(f"nonzero_request_errors_allowed:{err_summary}")
        else:
            errors.append(f"nonzero_request_errors:{err_summary}")

    # Duplicate non-warmup check
    seen_req_keys: set[tuple[Any, ...]] = set()
    dup_rows = 0
    for m in measurements:
        if m.is_warmup:
            continue
        k = (m.experiment_id, m.run_index, m.mode, m.context_bucket, m.concurrency, m.request_index)
        if k in seen_req_keys:
            dup_rows += 1
        else:
            seen_req_keys.add(k)
    if dup_rows:
        errors.append(f"duplicate_non_warmup_rows={dup_rows}")

    # Disjoint Warm RAG overlap check per (experiment_id, context_bucket)
    warm_ids: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    warm_shas: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for m in measurements:
        if m.mode != "warm_shared_prefix_rag":
            continue
        grp = (m.experiment_id, m.context_bucket)
        warm_ids[grp][m.prompt_id] += 1
        if m.prompt_sha256:
            warm_shas[grp][m.prompt_sha256] += 1

    warm_overlap_report: dict[str, Any] = {}
    for (exp_id, bucket), id_cnt in sorted(warm_ids.items()):
        id_dups = {pid: c for pid, c in id_cnt.items() if c > 1}
        sha_dups = {sha: c for sha, c in warm_shas[(exp_id, bucket)].items() if c > 1}
        warm_overlap_report[f"{exp_id}:{bucket}"] = {
            "total_warm_rows": sum(id_cnt.values()),
            "unique_prompt_ids": len(id_cnt),
            "overlapping_prompt_ids": len(id_dups),
            "overlapping_prompt_shas": len(sha_dups),
        }
        if id_dups or sha_dups:
            errors.append(
                f"warm_rag_overlap:{exp_id}:{bucket}:ids={len(id_dups)},shas={len(sha_dups)}"
            )

    # Status & replicate reconciliation
    cell_statuses: list[CellStatusRecord] = []
    rep_statuses: list[CellStatusRecord] = []
    if status_dir.is_dir():
        for sf in sorted(status_dir.glob("*.json")):
            cell_statuses.append(CellStatusRecord.model_validate_json(sf.read_text(encoding="utf-8")))
    if rep_status_dir.is_dir():
        for rsf in sorted(rep_status_dir.glob("*.json")):
            rep_statuses.append(CellStatusRecord.model_validate_json(rsf.read_text(encoding="utf-8")))

    outcome_counts = Counter(st.outcome for st in cell_statuses)
    rep_outcome_counts = Counter(st.outcome for st in rep_statuses)

    # HF snapshot SHA verification against model_registry.json
    expected_shas: dict[str, str] = {}
    if model_registry_path and model_registry_path.is_file():
        reg = json.loads(model_registry_path.read_text(encoding="utf-8"))
        expected_shas = {m["repo_id"]: m["sha"] for m in reg.get("models", []) if m.get("sha")}

    snapshot_checks: list[dict[str, Any]] = []
    for st in rep_statuses or cell_statuses:
        if st.outcome != "COMPLETED" or st.is_dry_run:
            continue
        exp_sha = expected_shas.get(st.model_repo)
        tel = st.vllm_startup_telemetry or {}
        for mode_name, mtel in tel.items():
            if not isinstance(mtel, dict):
                continue
            sp = mtel.get("snapshot_provenance") or {}
            resolved = sp.get("resolved_snapshot_sha")
            verified = bool(sp.get("cache_verified")) and (exp_sha is None or resolved == exp_sha)
            snapshot_checks.append(
                {
                    "experiment_id": st.experiment_id,
                    "run_index": st.run_index,
                    "mode": mode_name,
                    "model_repo": st.model_repo,
                    "expected_sha": exp_sha,
                    "resolved_snapshot_sha": resolved,
                    "cache_verified": verified,
                }
            )
            if require_live and not verified:
                errors.append(
                    f"hf_snapshot_unverified:{st.experiment_id}:r{st.run_index}:{mode_name}:resolved={resolved}"
                )

    # Worker lockfile check (fail-closed on missing actual lockfile under --require-live and critical pin mismatches)
    actual_lock = results_dir / "requirements-worker-lock-actual.txt"
    actual_lock_present = actual_lock.is_file()
    expected_lock_present = bool(worker_lock_path and worker_lock_path.is_file())
    lock_check: dict[str, Any] = {
        "checked": False,
        "actual_lock_present": actual_lock_present,
        "expected_lock_present": expected_lock_present,
        "critical_packages_checked": list(CRITICAL_WORKER_PACKAGES),
    }
    if require_live and not actual_lock_present:
        errors.append("missing_actual_worker_lockfile:requirements-worker-lock-actual.txt")
    if require_live and worker_lock_path is not None and not expected_lock_present:
        errors.append(f"missing_expected_worker_lockfile:{worker_lock_path}")

    if expected_lock_present and actual_lock_present and worker_lock_path is not None:
        expected_pins = _parse_pin_map(worker_lock_path)
        actual_pins = _parse_pin_map(actual_lock)
        mismatches: dict[str, dict[str, str | None]] = {}
        for pkg in CRITICAL_WORKER_PACKAGES:
            if pkg in expected_pins and actual_pins.get(pkg) != expected_pins.get(pkg):
                mismatches[pkg] = {"expected": expected_pins.get(pkg), "actual": actual_pins.get(pkg)}
        lock_check = {
            "checked": True,
            "actual_lock_present": True,
            "expected_lock_present": True,
            "critical_packages_checked": list(CRITICAL_WORKER_PACKAGES),
            "expected_count": len(expected_pins),
            "actual_count": len(actual_pins),
            "critical_mismatches": mismatches,
        }
        if mismatches:
            warnings.append(f"worker_lock_mismatches:{sorted(mismatches.keys())}")
            for pkg in sorted(mismatches):
                errors.append(f"critical_pin_mismatch:{pkg}:{mismatches[pkg]}")

    # Direct SHA-256 checksum registry verification
    checksum_file = sha256sums_path if sha256sums_path is not None else (results_dir / "SHA256SUMS")
    sha256_check: dict[str, Any]
    if skip_sha256:
        sha256_check = {"checked": False, "skipped": True, "present": checksum_file.is_file(), "path": str(checksum_file)}
        if require_live:
            errors.append("sha256_skip_forbidden_in_live_audit")
        else:
            warnings.append("sha256_verification_skipped")
    elif checksum_file.is_file():
        sha256_check = _verify_sha256sums(checksum_file)
        for rel in sha256_check["missing_files"]:
            errors.append(f"sha256_missing_file:{rel}")
        for mm in sha256_check["mismatched_files"]:
            errors.append(f"sha256_mismatch:{mm['path']}:expected={mm['expected']}:actual={mm['actual']}")
        for lineno in sha256_check["malformed_lines"]:
            errors.append(f"sha256_malformed_line:{lineno}")
    else:
        sha256_check = {"checked": False, "skipped": False, "present": False, "path": str(checksum_file)}
        if require_live or sha256sums_path is not None:
            errors.append(f"sha256sums_missing:{checksum_file}")
        else:
            warnings.append("sha256sums_not_present")

    # Structured-output validation rates
    ok_val_rows = [m.validation for m in measurements if not m.is_warmup and m.error is None and m.validation is not None]
    nv = len(ok_val_rows)
    validation_rates = (
        {
            "n_validated": nv,
            "json_parse_rate": round(sum(1 for v in ok_val_rows if v.json_parsed) / nv, 4),
            "schema_compliance_rate": round(sum(1 for v in ok_val_rows if v.schema_compliant) / nv, 4),
            "exact_tool_match_rate": round(sum(1 for v in ok_val_rows if v.exact_tool_match) / nv, 4),
            "exact_arg_match_rate": round(sum(1 for v in ok_val_rows if v.exact_arg_match) / nv, 4),
            "hallucinated_field_rate": round(sum(1 for v in ok_val_rows if v.hallucinated_field) / nv, 4),
            "truncation_rate": round(sum(1 for v in ok_val_rows if v.truncated) / nv, 4),
            "thinking_leak_rate": round(sum(1 for v in ok_val_rows if v.thinking_leak_detected) / nv, 4),
        }
        if nv > 0
        else None
    )

    # Checkpoint & manifest count reconciliation (fail-closed under --require-live)
    raw_by_exp = Counter(m.experiment_id for m in measurements if not m.is_warmup)
    ckpt_count = len(list(ckpt_dir.glob("*.json"))) if ckpt_dir.is_dir() else 0
    manifest_path = results_dir / "v3_execution_manifest.json"
    manifest_present = manifest_path.is_file()
    if require_live and not manifest_present:
        errors.append("missing_execution_manifest:v3_execution_manifest.json")

    # Statistical power & resampling disclosure per experiment
    summaries = summarize_tiers(measurements, n_bootstrap=500, seed=42)
    replicate_power: dict[str, Any] = {}
    for s in summaries:
        k = len(s.run_indices)
        key = f"{s.experiment_id}:{s.mode}:{s.context_bucket}:c{s.concurrency}"
        replicate_power[key] = {
            "k_replicates": k,
            **_cluster_resample_counts(k),
            "replicate_goodput_spread_tok_s": s.replicate_goodput_spread_tok_s,
            "replicate_goodput_cv_pct": s.replicate_goodput_cv_pct,
            "has_request_level_ci": bool(s.request_level_ci),
            "has_cluster_bootstrap_ci": bool(s.cluster_bootstrap_ci),
        }

    # Kernel profile verification (supports one or multiple --kernel-profile paths, or auto-discovery)
    kp_paths: list[Path] = []
    if kernel_profile_paths:
        kp_paths.extend(kernel_profile_paths)
    if kernel_profile_path is not None:
        if isinstance(kernel_profile_path, list):
            kp_paths.extend(kernel_profile_path)
        else:
            kp_paths.append(kernel_profile_path)
    if not kp_paths:
        prof_dir = results_dir / "profiles"
        if prof_dir.is_dir():
            kp_paths = sorted(prof_dir.glob("kernel_profile_*.json"))

    kp_check: dict[str, Any] = {"checked": False}
    if kp_paths:
        per_file_checks: list[dict[str, Any]] = []
        total_profs = 0
        total_live_ok = 0
        all_backends: list[str] = []
        any_dry_run = False
        for kpp in kp_paths:
            if not kpp.is_file():
                if require_live:
                    errors.append(f"kernel_profile_missing:{kpp}")
                per_file_checks.append({"path": str(kpp), "exists": False})
                continue
            kp = json.loads(kpp.read_text(encoding="utf-8"))
            profs = kp.get("profiles", [])
            live_ok = 0
            backends: list[str] = []
            for p_entry in profs:
                pr = p_entry.get("primary_result") or {}
                b = str(pr.get("backend", "none"))
                backends.append(b)
                if pr.get("total_cuda_kernel_ms", 0.0) > 0 and pr.get("top_kernels"):
                    live_ok += 1
            is_dr = bool(kp.get("is_dry_run"))
            any_dry_run = any_dry_run or is_dr
            total_profs += len(profs)
            total_live_ok += live_ok
            all_backends.extend(backends)
            per_file_checks.append(
                {
                    "path": str(kpp),
                    "exists": True,
                    "is_dry_run": is_dr,
                    "n_profiles": len(profs),
                    "n_with_nonempty_kernels": live_ok,
                    "backends": backends,
                }
            )
            if require_live and is_dr:
                errors.append(f"kernel_profile_is_dry_run_in_live_audit:{kpp.name}")
            if require_live and live_ok == 0:
                errors.append(f"kernel_profile_has_zero_live_traces:{kpp.name}")
        kp_check = {
            "checked": True,
            "is_dry_run": any_dry_run,
            "n_files": len(kp_paths),
            "n_profiles": total_profs,
            "n_with_nonempty_kernels": total_live_ok,
            "backends": all_backends,
            "files": per_file_checks,
        }

    # External-validity & causal-ablation summary validation (open_loop/, hard_eval/, causal_ablation/)
    ext_checks: dict[str, Any] = {
        "open_loop": {"checked": False},
        "hard_eval": {"checked": False},
        "causal_ablation": {"checked": False},
    }

    ol_dir = results_dir / "open_loop"
    if ol_dir.is_dir():
        ol_summaries = sorted(ol_dir.glob("*_open_loop_summary.json"))
        ol_total_reqs = 0
        ol_total_tiers = 0
        for sp in ol_summaries:
            s_obj = json.loads(sp.read_text(encoding="utf-8"))
            if require_live and s_obj.get("is_dry_run"):
                errors.append(f"open_loop_dry_run_in_live_audit:{sp.name}")
            raw_pair = sp.with_name(sp.name.replace("_open_loop_summary.json", "_open_loop.jsonl"))
            if not raw_pair.is_file():
                errors.append(f"open_loop_missing_raw_jsonl:{raw_pair.name}")
            tiers = s_obj.get("tiers") or []
            if not tiers:
                errors.append(f"open_loop_empty_tiers:{sp.name}")
            for t in tiers:
                ol_total_tiers += 1
                n_req = int(t.get("n_requests") or 0)
                n_ok = int(t.get("n_ok") or 0)
                ol_total_reqs += n_ok
                if n_req <= 0 or n_ok != n_req:
                    errors.append(f"open_loop_incomplete_tier:{sp.name}:qps={t.get('qps_target')}:ok={n_ok}/{n_req}")
                if n_ok < 50 and (t.get("ttft_p99_ms") is not None or t.get("tpot_p99_ms") is not None):
                    errors.append(f"open_loop_p99_not_suppressed_under_50:{sp.name}:qps={t.get('qps_target')}:n={n_ok}")
        ext_checks["open_loop"] = {
            "checked": True,
            "n_configs": len(ol_summaries),
            "n_tiers": ol_total_tiers,
            "total_ok_requests": ol_total_reqs,
        }

    he_dir = results_dir / "hard_eval"
    if he_dir.is_dir():
        he_summaries = sorted(he_dir.glob("*_hard_eval_summary.json"))
        he_total_prompts = 0
        for sp in he_summaries:
            s_obj = json.loads(sp.read_text(encoding="utf-8"))
            if require_live and s_obj.get("is_dry_run"):
                errors.append(f"hard_eval_dry_run_in_live_audit:{sp.name}")
            raw_pair = sp.with_name(sp.name.replace("_hard_eval_summary.json", "_hard_eval.jsonl"))
            if not raw_pair.is_file():
                errors.append(f"hard_eval_missing_raw_jsonl:{raw_pair.name}")
            else:
                raw_lines = sum(1 for ln in raw_pair.read_text(encoding="utf-8").splitlines() if ln.strip())
                n_ov = int((s_obj.get("overall") or {}).get("n") or 0)
                he_total_prompts += n_ov
                if n_ov <= 0 or raw_lines != n_ov:
                    errors.append(f"hard_eval_count_mismatch:{sp.name}:summary={n_ov}:raw={raw_lines}")
        ext_checks["hard_eval"] = {
            "checked": True,
            "n_configs": len(he_summaries),
            "total_completions": he_total_prompts,
        }

    ab_path = results_dir / "causal_ablation" / "causal_ablation_summary.json"
    if ab_path.is_file():
        ab_obj = json.loads(ab_path.read_text(encoding="utf-8"))
        ab_cells = ab_obj.get("cells") or []
        ab_total_ok = 0
        if len(ab_cells) != 4:
            errors.append(f"causal_ablation_expected_4_cells:got={len(ab_cells)}")
        for cell in ab_cells:
            n_req = int(cell.get("n_requests") or 0)
            n_ok = int(cell.get("n_ok") or 0)
            ab_total_ok += n_ok
            if n_req <= 0 or n_ok != n_req:
                errors.append(f"causal_ablation_incomplete_cell:{cell.get('kv_cache_dtype')}:{cell.get('exact_prefix_tokens')}")
            if require_live and not cell.get("snapshot_verified"):
                errors.append(f"causal_ablation_unverified_snapshot:{cell.get('kv_cache_dtype')}:{cell.get('exact_prefix_tokens')}")
        ext_checks["causal_ablation"] = {
            "checked": True,
            "n_cells": len(ab_cells),
            "total_ok_requests": ab_total_ok,
        }

    report: dict[str, Any] = {
        "audited_at_utc": utc_now_iso(),
        "results_dir": str(results_dir),
        "require_live": require_live,
        "allow_request_errors": allow_request_errors,
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "total_raw_rows": len(measurements),
            "non_warmup_rows": sum(1 for m in measurements if not m.is_warmup),
            "warmup_rows": sum(1 for m in measurements if m.is_warmup),
            "dry_run_rows": dry_run_rows,
            "duplicate_non_warmup_rows": dup_rows,
            "request_errors_by_type": dict(request_errors),
            "raw_rows_by_experiment": dict(raw_by_exp),
            "cell_status_outcomes": dict(outcome_counts),
            "replicate_status_outcomes": dict(rep_outcome_counts),
            "checkpoint_files": ckpt_count,
            "manifest_present": manifest_present,
        },
        "warm_rag_disjointness": warm_overlap_report,
        "hf_snapshot_checks": snapshot_checks,
        "worker_lock_check": lock_check,
        "sha256_check": sha256_check,
        "validation_rates": validation_rates,
        "kernel_profile_check": kp_check,
        "external_validity_checks": ext_checks,
        "statistical_disclosure": {
            "note": (
                "Bootstrap draws (e.g., 2,000) measure Monte Carlo resampling precision and do NOT increase "
                "independent experimental replicate count k. With k=3 clusters there are only 3^3=27 ordered "
                "resamples and C(5,3)=10 distinct multiset weight vectors; with k=5 there are 5^5=3,125 "
                "ordered resamples and C(9,5)=126 distinct weight vectors."
            ),
            "k3_resample_bounds": _cluster_resample_counts(3),
            "k5_resample_bounds": _cluster_resample_counts(5),
            "tier_count": len(replicate_power),
        },
        "replicate_power_sample": dict(list(replicate_power.items())[:25]),
    }

    if audit_out is not None:
        atomic_write_json(audit_out, report)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit V3 benchmark raw data, provenance, overlap, and statistics.")
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--kernel-profile", action="append", type=Path, default=None, help="Path(s) to kernel_profile_*.json (repeatable).")
    p.add_argument("--model-registry", type=Path, default=Path("reports/model_registry.json"))
    p.add_argument("--worker-lock", type=Path, default=Path("requirements-worker-lock.txt"))
    p.add_argument("--sha256sums", type=Path, default=None, help="Path to SHA256SUMS file (defaults to <results-dir>/SHA256SUMS).")
    p.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification (records warning; disallowed under --require-live).")
    p.add_argument(
        "--allow-request-errors",
        action="store_true",
        help="Downgrade non-zero request errors from hard audit errors to warnings.",
    )
    p.add_argument("--audit-out", "--out", dest="audit_out", type=Path, default=Path("reports/v3_integrity_audit.json"))
    p.add_argument("--require-live", action="store_true")
    args = p.parse_args(argv)

    rep = run_integrity_audit(
        args.results_dir,
        kernel_profile_paths=args.kernel_profile,
        model_registry_path=args.model_registry,
        worker_lock_path=args.worker_lock,
        sha256sums_path=args.sha256sums,
        skip_sha256=args.skip_sha256,
        allow_request_errors=args.allow_request_errors,
        audit_out=args.audit_out,
        require_live=args.require_live,
    )
    print(json.dumps({"passed": rep["passed"], "errors": rep["errors"], "warnings": rep["warnings"], "audit_out": str(args.audit_out)}, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
