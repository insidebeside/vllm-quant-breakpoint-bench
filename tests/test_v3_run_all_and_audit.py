"""Unit tests for unified V3 run_all wrapper, hot cache guard, Drive check, budget guard, and integrity auditor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.audit_v3 import run_integrity_audit  # noqa: E402
from bench.orchestrator import build_v3_a100_80g_16k_gemma_schedule  # noqa: E402
from bench.worker_cell import _reconcile_raw_jsonl_with_checkpoint  # noqa: E402
from scripts import colab_v3_run_all  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    LiveBudgetGuard,
    ensure_hf_disk_headroom,
    flush_to_drive,
    is_drive_mounted,
)


def test_block3_includes_gemma4_kv_fp8_cell():
    jobs, _ = build_v3_a100_80g_16k_gemma_schedule()
    assert len(jobs) == 2
    cell_ids = {c.experiment_id for j in jobs for c in j.cells}
    assert "gemma4_v3_fp8_kv_auto_a100_80g" in cell_ids
    assert "gemma4_v3_fp8_kv_fp8_a100_80g" in cell_ids


def test_run_all_dry_run_single_unassign_manifest_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    local_dir = tmp_path / "local_out"
    drive_dir = tmp_path / "fake_drive" / "vllm_quant_v3"
    drive_dir.parent.mkdir(parents=True)

    unassign_calls: list[bool] = []

    def _fake_unassign(*, skip: bool = False) -> None:
        unassign_calls.append(skip)

    monkeypatch.setattr(colab_v3_run_all, "unassign_colab_runtime_safe", _fake_unassign)

    rc = colab_v3_run_all.main(
        [
            "--local-dir",
            str(local_dir),
            "--drive-dir",
            str(drive_dir),
            "--dry-run",
            "--max-requests-override",
            "2",
        ]
    )
    assert rc == 0
    assert len(unassign_calls) == 1
    assert unassign_calls[0] is True  # skipped in dry-run

    manifest_path = local_dir / "v3_execution_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["blocks"]["block1_core"]["status"] == "COMPLETED"
    assert manifest["blocks"]["block2_profile"]["status"] == "COMPLETED"
    assert manifest["blocks"]["block3_16k_gemma"]["status"] == "COMPLETED"
    assert len(manifest["artifact_sha256"]) > 10
    assert "reports/kernel_profile_v3.json" in manifest["artifact_sha256"]

    # Audit dry-run artifacts cleanly (require_live=False)
    audit = run_integrity_audit(
        drive_dir,
        kernel_profile_path=drive_dir / "reports" / "kernel_profile_v3.json",
        model_registry_path=REPO_ROOT / "reports" / "model_registry.json",
        require_live=False,
    )
    assert audit["passed"] is True, audit["errors"]
    assert audit["statistical_disclosure"]["k3_resample_bounds"] == {
        "ordered_resamples": 27,
        "distinct_weight_vectors": 10,
    }
    assert audit["statistical_disclosure"]["k5_resample_bounds"] == {
        "ordered_resamples": 3125,
        "distinct_weight_vectors": 126,
    }

    # Same data MUST fail closed under require_live=True (dry-run contamination guard)
    live_audit = run_integrity_audit(
        drive_dir,
        kernel_profile_path=drive_dir / "reports" / "kernel_profile_v3.json",
        require_live=True,
    )
    assert live_audit["passed"] is False
    assert any("dry_run_rows_found_in_live_audit" in e for e in live_audit["errors"])
    assert any("kernel_profile_is_dry_run_in_live_audit" in e for e in live_audit["errors"])


def test_run_all_unassigns_once_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    local_dir = tmp_path / "local_fail"
    drive_dir = tmp_path / "fake_drive" / "vllm_quant_v3"
    drive_dir.parent.mkdir(parents=True)

    unassign_calls: list[bool] = []
    monkeypatch.setattr(colab_v3_run_all, "unassign_colab_runtime_safe", lambda *, skip=False: unassign_calls.append(skip))

    call_count = 0

    def _fail_second_block(script_path: Path, argv: list[str], *, env: dict[str, str]) -> int:
        nonlocal call_count
        call_count += 1
        return 0 if call_count == 1 else 1

    monkeypatch.setattr(colab_v3_run_all, "_run_in_vm_child_block", _fail_second_block)
    rc = colab_v3_run_all.main(
        [
            "--local-dir",
            str(local_dir),
            "--drive-dir",
            str(drive_dir),
            "--dry-run",
            "--fail-fast",
        ]
    )
    assert rc == 1
    assert call_count == 2
    assert len(unassign_calls) == 1


def test_ensure_hf_disk_headroom_preserves_cache_and_evicts_only_when_low(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hf_home = tmp_path / "hf_cache"
    hub = hf_home / "hub"
    other = hub / "models--other--model" / "snapshots" / "aaa"
    other.mkdir(parents=True)
    (other / "config.json").write_text("{}", encoding="utf-8")
    (other / "model.safetensors").write_text("x", encoding="utf-8")

    # Plenty of free space (200 GiB): must NOT evict other model
    class _FakeDU:
        def __init__(self, free_bytes: int):
            self.total = 368 * 1024**3
            self.used = self.total - free_bytes
            self.free = free_bytes

    monkeypatch.setattr("scripts._colab_v3_common.shutil.disk_usage", lambda _: _FakeDU(200 * 1024**3))
    ev1 = ensure_hf_disk_headroom("Qwen/Qwen3.8-27B", None, 51.75, hf_home=hf_home)
    assert ev1["cleared"] is False
    assert other.exists()

    # Low free space (40 GiB < 51.75 + 35): must evict other model
    monkeypatch.setattr("scripts._colab_v3_common.shutil.disk_usage", lambda _: _FakeDU(40 * 1024**3))
    ev2 = ensure_hf_disk_headroom("Qwen/Qwen3.8-27B", None, 51.75, hf_home=hf_home)
    assert ev2["cleared"] is True
    assert ev2["evicted_repos"] == ["models--other--model"]
    assert not (hub / "models--other--model").exists()


def test_flush_to_drive_refuses_unmounted_content_drive(tmp_path: Path):
    local_dir = tmp_path / "local"
    local_dir.mkdir()
    assert is_drive_mounted(Path("/content/drive/MyDrive/vllm_quant_v3")) is False
    assert flush_to_drive(local_dir, Path("/content/drive/MyDrive/vllm_quant_v3"), require_mounted=False) is False
    with pytest.raises(RuntimeError, match="Durable storage check failed"):
        flush_to_drive(local_dir, Path("/content/drive/MyDrive/vllm_quant_v3"), require_mounted=True)


def test_live_budget_guard_stops_above_reserve():
    balances = iter([25.0, 12.0])
    guard = LiveBudgetGuard(
        min_reserve_cu=10.0,
        safety_buffer_cu=2.5,
        cu_fetcher=lambda: {"current_balance": next(balances), "consumption_rate_hourly": 13.1},
    )
    ok1, snap1 = guard.check_can_continue("rep1", estimated_step_cu=2.0)
    assert ok1 is True
    assert snap1["usable_budget_cu"] == 15.0

    ok2, snap2 = guard.check_can_continue("rep2", estimated_step_cu=2.0)
    assert ok2 is False
    assert "hard reserve 10.00 CU" in snap2["reason"]


def test_reconcile_raw_jsonl_drops_partial_uncommitted_and_duplicates(tmp_path: Path):
    from bench.schemas import RequestMeasurement

    valid_rec = RequestMeasurement(
        experiment_id="e1",
        job_id="j1",
        run_index=1,
        model_repo="Qwen/Qwen3.8-27B",
        model_family="qwen3_8",
        hardware_target="A100-80GB",
        quant_format="bf16",
        quant_implementation="bf16_native",
        kv_cache_dtype="auto",
        mode="cold_prefill",
        prefix_caching_enabled=False,
        context_bucket="8k",
        concurrency=1,
        prompt_id="p1",
        prompt_sha256="a" * 64,
        request_index=0,
    )
    uncommitted_rec = valid_rec.model_copy(update={"concurrency": 4, "prompt_id": "p2"})
    jf = tmp_path / "e1.jsonl"
    jf.write_text(
        valid_rec.model_dump_json() + "\n"
        + valid_rec.model_dump_json() + "\n"  # duplicate
        + uncommitted_rec.model_dump_json() + "\n"  # tier not in checkpoint
        + '{"truncated_json": true\n',  # partial write
        encoding="utf-8",
    )
    removed = _reconcile_raw_jsonl_with_checkpoint(jf, {"r1:cold_prefill:8k:c1"})
    assert removed == 3
    remaining = [ln for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(remaining) == 1
