"""Fail-closed unit tests for bench/audit_v3.py remediation invariants."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bench.audit_v3 import main as audit_main
from bench.audit_v3 import run_integrity_audit
from bench.schemas import RequestMeasurement


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_live_dataset(
    tmp_path: Path,
    *,
    include_manifest: bool = True,
    include_actual_lock: bool = True,
    flashinfer_actual_version: str = "0.7.6.post1",
    include_sha256sums: bool = True,
    corrupt_sha256: bool = False,
    missing_sha_target: bool = False,
    request_error: str | None = None,
) -> tuple[Path, Path]:
    results_dir = tmp_path / "results"
    raw_dir = results_dir / "raw"
    raw_dir.mkdir(parents=True)

    rec = RequestMeasurement(
        experiment_id="v3_b200_qwen38_fp8_kv_auto",
        job_id="job1",
        run_index=1,
        model_repo="Qwen/Qwen3.8-27B-FP8",
        model_family="qwen3_8",
        hardware_target="B200-180GB",
        quant_format="fp8",
        quant_implementation="hardware_fp8_w8a8",
        kv_cache_dtype="auto",
        mode="cold_prefill",
        prefix_caching_enabled=False,
        context_bucket="8k",
        concurrency=1,
        prompt_id="p_001",
        prompt_sha256="a" * 64,
        request_index=0,
        is_dry_run=False,
        error=request_error,
    )
    raw_file = raw_dir / "v3_b200_qwen38_fp8_kv_auto.jsonl"
    raw_file.write_text(rec.model_dump_json() + "\n", encoding="utf-8")

    expected_lock = tmp_path / "requirements-worker-lock.txt"
    expected_lock.write_text(
        "\n".join(
            [
                "vllm==0.35.0",
                "torch==2.14.0",
                "triton==3.8.0",
                "flashinfer-python==0.7.6.post1",
                "transformers==5.25.1",
                "compressed-tensors==0.20.1",
                "nvidia-ml-py==13.620.70",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    if include_actual_lock:
        (results_dir / "requirements-worker-lock-actual.txt").write_text(
            "\n".join(
                [
                    "vllm==0.35.0",
                    "torch==2.14.0",
                    "triton==3.8.0",
                    f"flashinfer-python=={flashinfer_actual_version}",
                    "transformers==5.25.1",
                    "compressed-tensors==0.20.1",
                    "nvidia-ml-py==13.620.70",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    if include_manifest:
        (results_dir / "v3_execution_manifest.json").write_text(
            json.dumps({"schema": "v3_execution_manifest", "blocks": {}}),
            encoding="utf-8",
        )

    if include_sha256sums:
        raw_digest = _sha256_bytes(raw_file.read_bytes())
        if corrupt_sha256:
            raw_digest = "0" * 64
        lines = [f"{raw_digest}  raw/v3_b200_qwen38_fp8_kv_auto.jsonl"]
        if missing_sha_target:
            lines.append(f"{'1' * 64}  raw/nonexistent.jsonl")
        (results_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return results_dir, expected_lock


def test_require_live_passes_when_all_gates_satisfied(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(tmp_path)
    report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        require_live=True,
    )
    assert report["passed"] is True, report["errors"]
    assert report["errors"] == []
    assert report["counts"]["manifest_present"] is True
    assert report["sha256_check"]["checked"] is True
    assert report["sha256_check"]["entries_verified"] == 1
    assert "flashinfer-python" in report["worker_lock_check"]["critical_packages_checked"]


def test_require_live_fails_when_manifest_missing(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(tmp_path, include_manifest=False)
    report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        require_live=True,
    )
    assert report["passed"] is False
    assert report["counts"]["manifest_present"] is False
    assert any("missing_execution_manifest" in e for e in report["errors"])


def test_require_live_fails_when_actual_worker_lockfile_missing(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(tmp_path, include_actual_lock=False)
    report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        require_live=True,
    )
    assert report["passed"] is False
    assert report["worker_lock_check"]["actual_lock_present"] is False
    assert any("missing_actual_worker_lockfile" in e for e in report["errors"])


def test_flashinfer_python_version_mismatch_fails_closed(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(
        tmp_path,
        flashinfer_actual_version="0.7.5",
    )
    report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        require_live=True,
    )
    assert report["passed"] is False
    assert "flashinfer-python" in report["worker_lock_check"]["critical_mismatches"]
    assert any("critical_pin_mismatch:flashinfer-python" in e for e in report["errors"])


def test_sha256_mismatch_and_missing_file_fail_closed(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(
        tmp_path,
        corrupt_sha256=True,
        missing_sha_target=True,
    )
    report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        require_live=False,
    )
    assert report["passed"] is False
    assert any("sha256_mismatch:raw/v3_b200_qwen38_fp8_kv_auto.jsonl" in e for e in report["errors"])
    assert any("sha256_missing_file:raw/nonexistent.jsonl" in e for e in report["errors"])


def test_skip_sha256_warns_offline_but_fails_under_require_live(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(tmp_path, corrupt_sha256=True)

    offline = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        skip_sha256=True,
        require_live=False,
    )
    assert offline["passed"] is True, offline["errors"]
    assert "sha256_verification_skipped" in offline["warnings"]

    live = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        skip_sha256=True,
        require_live=True,
    )
    assert live["passed"] is False
    assert "sha256_skip_forbidden_in_live_audit" in live["errors"]


def test_request_errors_fail_by_default_and_warn_with_allow_flag(tmp_path: Path) -> None:
    results_dir, expected_lock = _make_live_dataset(
        tmp_path,
        request_error="ReadTimeout: request timed out after 120s",
    )

    strict_report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        require_live=True,
    )
    assert strict_report["passed"] is False
    assert any("nonzero_request_errors:" in e for e in strict_report["errors"])

    allowed_report = run_integrity_audit(
        results_dir,
        worker_lock_path=expected_lock,
        allow_request_errors=True,
        require_live=True,
    )
    assert allowed_report["passed"] is True, allowed_report["errors"]
    assert any("nonzero_request_errors_allowed:" in w for w in allowed_report["warnings"])

    # Verify CLI exit codes match fail-closed vs opt-in flag
    out_strict = tmp_path / "strict_out.json"
    out_allow = tmp_path / "allow_out.json"
    rc_strict = audit_main(
        [
            "--results-dir",
            str(results_dir),
            "--worker-lock",
            str(expected_lock),
            "--audit-out",
            str(out_strict),
            "--require-live",
        ]
    )
    assert rc_strict == 1

    rc_allow = audit_main(
        [
            "--results-dir",
            str(results_dir),
            "--worker-lock",
            str(expected_lock),
            "--audit-out",
            str(out_allow),
            "--require-live",
            "--allow-request-errors",
        ]
    )
    assert rc_allow == 0
