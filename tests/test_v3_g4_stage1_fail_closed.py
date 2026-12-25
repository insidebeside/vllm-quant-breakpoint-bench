"""Stage 1 unit tests: fail-closed LiveBudgetGuard, SM12.0 hardware gate, bounded runner scope, and HF cache safety."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.orchestrator import build_v3_g4_blackwell_schedule  # noqa: E402
from scripts import colab_v3_block4_g4_blackwell, colab_v3_g4_probe  # noqa: E402
from scripts._colab_v3_common import (  # noqa: E402
    G4_MIN_VRAM_MIB,
    G4_REQUIRED_COMPUTE_CAP,
    G4_TARGET_GPU_NAME,
    BudgetGuardError,
    HardwareVerificationError,
    InsufficientDiskSpaceError,
    LiveBudgetGuard,
    clear_hf_hub_cache,
    ensure_hf_disk_headroom,
    probe_and_verify_gpu,
    run_v3_jobs_resilient,
    write_budget_status_snapshot,
)


def _fresh_ts(offset_sec: float = 0.0) -> str:
    return (datetime.now(UTC) + timedelta(seconds=offset_sec)).isoformat()


# ---------------------------------------------------------------------------
# 1. Fail-closed LiveBudgetGuard tests
# ---------------------------------------------------------------------------


def test_budget_guard_missing_status_file_aborts(tmp_path: Path):
    guard = LiveBudgetGuard(
        min_reserve_cu=135.0,
        max_session_cu=10.0,
        status_file=tmp_path / "does_not_exist.json",
        expected_session_id="g4-probe-20261225",
    )
    allowed, snap = guard.check_can_continue("pre_alloc", estimated_step_cu=1.0)
    assert allowed is False
    assert "status_file_missing" in snap["reason"]


def test_budget_guard_no_source_aborts():
    guard = LiveBudgetGuard(min_reserve_cu=135.0, max_session_cu=10.0)
    allowed, snap = guard.check_can_continue("step1", estimated_step_cu=1.0)
    assert allowed is False
    assert "no_live_budget_source" in snap["reason"]


def test_budget_guard_unknown_and_invalid_balances_abort(tmp_path: Path):
    status_path = tmp_path / "cu_status.json"
    guard = LiveBudgetGuard(
        min_reserve_cu=135.0,
        max_session_cu=10.0,
        status_file=status_path,
        expected_session_id="g4-probe-20261225",
    )
    for bad_bal in (None, "unknown", "NaN", float("inf"), -5.0, True):
        if isinstance(bad_bal, float) and not math.isfinite(bad_bal):
            status_path.write_text('{"balance_cu": "inf", "observed_at_utc": "' + _fresh_ts() + '", "session_id": "g4-probe-20261225", "source": "colab usage", "sequence": 1}', encoding="utf-8")
        else:
            status_path.write_text(
                json.dumps(
                    {
                        "observed_at_utc": _fresh_ts(),
                        "balance_cu": bad_bal,
                        "session_id": "g4-probe-20261225",
                        "source": "colab usage",
                        "sequence": 1,
                    }
                ),
                encoding="utf-8",
            )
        allowed, snap = guard.check_can_continue("step", estimated_step_cu=1.0)
        assert allowed is False
        assert "invalid_or_unknown_balance" in snap["reason"]


def test_budget_guard_stale_snapshot_and_missing_timestamp_abort(tmp_path: Path):
    status_path = tmp_path / "cu_status.json"
    guard = LiveBudgetGuard(
        min_reserve_cu=135.0,
        max_session_cu=10.0,
        status_file=status_path,
        expected_session_id="g4-probe-20261225",
        max_snapshot_age_sec=60.0,
    )
    # 90 seconds old -> stale
    write_budget_status_snapshot(
        status_path,
        balance_cu=150.0,
        session_id="g4-probe-20261225",
        sequence=1,
        observed_at_utc=_fresh_ts(-90.0),
    )
    allowed, snap = guard.check_can_continue("step", estimated_step_cu=1.0)
    assert allowed is False
    assert "stale_status_snapshot" in snap["reason"]

    # Missing timestamp -> fail closed
    status_path.write_text(
        json.dumps({"balance_cu": 150.0, "session_id": "g4-probe-20261225", "source": "colab usage", "sequence": 2}),
        encoding="utf-8",
    )
    allowed2, snap2 = guard.check_can_continue("step", estimated_step_cu=1.0)
    assert allowed2 is False
    assert "missing_or_invalid_timestamp" in snap2["reason"]


def test_budget_guard_non_monotonic_sequence_and_wrong_session_id_abort(tmp_path: Path):
    status_path = tmp_path / "cu_status.json"
    guard = LiveBudgetGuard(
        min_reserve_cu=135.0,
        max_session_cu=10.0,
        safety_buffer_cu=1.0,
        status_file=status_path,
        expected_session_id="g4-probe-20261225",
    )
    write_budget_status_snapshot(status_path, balance_cu=150.0, session_id="g4-probe-20261225", sequence=5)
    ok1, _ = guard.check_can_continue("ok_step", estimated_step_cu=1.0)
    assert ok1 is True

    # Sequence rollback (4 < 5) must abort
    write_budget_status_snapshot(status_path, balance_cu=150.0, session_id="g4-probe-20261225", sequence=4)
    ok2, snap2 = guard.check_can_continue("rollback_step", estimated_step_cu=1.0)
    assert ok2 is False
    assert "stale_non_monotonic_sequence" in snap2["reason"]

    # Wrong session_id must abort
    write_budget_status_snapshot(status_path, balance_cu=150.0, session_id="other-session-999", sequence=6)
    ok3, snap3 = guard.check_can_continue("wrong_sid", estimated_step_cu=1.0)
    assert ok3 is False
    assert "session_id_mismatch" in snap3["reason"]


def test_budget_guard_reserve_cumulative_cap_headroom_and_post_op_violation(tmp_path: Path):
    status_path = tmp_path / "cu_status.json"
    # B0 = 145.88, max_session_cu = 10.0, min_reserve_cu = 135.0 -> effective_floor = 135.88
    guard = LiveBudgetGuard(
        min_reserve_cu=135.0,
        max_session_cu=10.0,
        safety_buffer_cu=1.0,
        status_file=status_path,
        expected_session_id="g4-probe-20261225",
    )
    write_budget_status_snapshot(status_path, balance_cu=145.88, session_id="g4-probe-20261225", sequence=1)
    ok1, s1 = guard.check_can_continue("op1", estimated_step_cu=2.0)
    assert ok1 is True
    assert s1["effective_floor_cu"] == 135.88

    # Insufficient headroom for a 9.5 CU next op when only 10.0 CU session cap exists and 2.0 already spent
    write_budget_status_snapshot(status_path, balance_cu=143.88, session_id="g4-probe-20261225", sequence=2)
    ok_big, s_big = guard.check_can_continue("too_expensive_op", estimated_step_cu=8.5)
    assert ok_big is False
    assert "insufficient_session_headroom" in s_big["reason"]

    # Post-operation violation: balance drops to 135.50 (< 135.88 effective floor -> 10.38 CU spent >= 10.0 cap)
    write_budget_status_snapshot(status_path, balance_cu=135.50, session_id="g4-probe-20261225", sequence=3)
    ok_post, s_post = guard.check_can_continue("post_op_check", estimated_step_cu=0.0)
    assert ok_post is False
    assert "cumulative_spend" in s_post["reason"]

    # Below absolute reserve from start (B0 = 133.0 <= 135.0)
    status_low = tmp_path / "cu_low.json"
    guard_low = LiveBudgetGuard(
        min_reserve_cu=135.0,
        max_session_cu=10.0,
        safety_buffer_cu=1.0,
        status_file=status_low,
        expected_session_id="g4-probe-20261225",
    )
    write_budget_status_snapshot(status_low, balance_cu=133.0, session_id="g4-probe-20261225", sequence=1)
    ok_low, s_low = guard_low.check_can_continue("pre_alloc", estimated_step_cu=1.0)
    assert ok_low is False
    assert "135.00 CU" in s_low["reason"]


def test_run_v3_jobs_resilient_prohibits_missing_budget_guard_when_live(tmp_path: Path):
    jobs, _ = build_v3_g4_blackwell_schedule()
    with pytest.raises(BudgetGuardError, match="budget_guard=None is prohibited"):
        run_v3_jobs_resilient(
            jobs[:1],
            repo_dir=REPO_ROOT,
            local_dir=tmp_path / "local",
            drive_dir=None,
            py_bin=Path(sys.executable),
            dry_run=False,
            budget_guard=None,
        )


# ---------------------------------------------------------------------------
# 2. Exact Blackwell SM 12.0 hardware gate tests
# ---------------------------------------------------------------------------


def _mock_nvidia_smi(monkeypatch: pytest.MonkeyPatch, csv_line: str) -> None:
    monkeypatch.setattr("scripts._colab_v3_common.shutil.which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)

    def _fake_run(cmd, **kwargs):
        if "--query-gpu=name,memory.total,compute_cap,driver_version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=csv_line + "\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="CUDA Version: 13.0\n", stderr="")

    monkeypatch.setattr("scripts._colab_v3_common.subprocess.run", _fake_run)


def test_hardware_gate_sm120_rtx_pro_6000_passes(monkeypatch: pytest.MonkeyPatch):
    _mock_nvidia_smi(monkeypatch, "NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.0, 580.82.07")
    info = probe_and_verify_gpu(
        required_gpu_substr=G4_TARGET_GPU_NAME,
        min_vram_mib=G4_MIN_VRAM_MIB,
        min_compute_cap=G4_REQUIRED_COMPUTE_CAP,
        exact_compute_cap=G4_REQUIRED_COMPUTE_CAP,
        dry_run=False,
    )
    assert info["verified"] is True
    assert info["compute_cap"] == "12.0"
    assert info["vram_total_mib"] == 97887.0


@pytest.mark.parametrize(
    ("csv_line", "err_match"),
    [
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 10.0, 580.82.07", "compute capability 10.0"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 12.1, 580.82.07", "required exact 12.0"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887, 8.9, 580.82.07", "compute capability 8.9"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 49152, 12.0, 580.82.07", "VRAM too small"),
        ("NVIDIA B200, 180000, 12.0, 580.82.07", "GPU identity mismatch"),
        ("NVIDIA L4, 23034, 8.9, 580.82.07", "GPU identity mismatch"),
    ],
)
def test_hardware_gate_rejects_mismatched_cc_vram_or_identity(
    monkeypatch: pytest.MonkeyPatch, csv_line: str, err_match: str
):
    _mock_nvidia_smi(monkeypatch, csv_line)
    with pytest.raises(HardwareVerificationError, match=err_match):
        probe_and_verify_gpu(
            required_gpu_substr=G4_TARGET_GPU_NAME,
            min_vram_mib=G4_MIN_VRAM_MIB,
            min_compute_cap=G4_REQUIRED_COMPUTE_CAP,
            exact_compute_cap=G4_REQUIRED_COMPUTE_CAP,
            dry_run=False,
        )


# ---------------------------------------------------------------------------
# 3. Runner scope & bounded Stage 1 enforcement tests
# ---------------------------------------------------------------------------


def test_runners_refuse_without_explicit_mode(tmp_path: Path):
    assert colab_v3_block4_g4_blackwell.main(["--local-dir", str(tmp_path), "--dry-run"]) == 2
    assert colab_v3_g4_probe.main(["--output-dir", str(tmp_path), "--max-session-cu", "10", "--min-reserve-cu", "135", "--dry-run"]) == 2


def test_runners_reject_partial_bench_in_stage1_and_require_scope(tmp_path: Path):
    # Stage 1 rejects partial-bench on both scripts
    assert colab_v3_g4_probe.main([
        "--mode", "partial-bench",
        "--output-dir", str(tmp_path),
        "--max-session-cu", "10",
        "--min-reserve-cu", "135",
        "--dry-run",
    ]) == 2
    assert colab_v3_block4_g4_blackwell.main([
        "--mode", "partial-bench",
        "--local-dir", str(tmp_path),
        "--dry-run",
    ]) == 2
    # Even with --authorize-stage2, missing explicit job scope MUST be refused
    assert colab_v3_block4_g4_blackwell.main([
        "--mode", "partial-bench",
        "--authorize-stage2",
        "--local-dir", str(tmp_path),
        "--dry-run",
    ]) == 2


def test_probe_only_does_not_download_weights_and_smoke_cannot_invoke_full_block4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def _boom(*args, **kwargs):
        raise AssertionError("Full Block 4 schedule must NEVER be invoked in probe-only or smoke-w8a8!")

    monkeypatch.setattr(colab_v3_block4_g4_blackwell, "build_v3_g4_blackwell_schedule", _boom)

    out_probe = tmp_path / "probe_out"
    rc_probe = colab_v3_g4_probe.main([
        "--mode", "probe-only",
        "--output-dir", str(out_probe),
        "--max-session-cu", "10.0",
        "--min-reserve-cu", "135.0",
        "--dry-run",
    ])
    assert rc_probe == 0
    probe_json = json.loads((out_probe / "hardware_probe_g4.json").read_text(encoding="utf-8"))
    assert probe_json["model_weights_downloaded"] is False
    assert probe_json["full_block4_invoked"] is False

    out_smoke = tmp_path / "smoke_out"
    rc_smoke = colab_v3_block4_g4_blackwell.main([
        "--mode", "smoke-w8a8",
        "--output-dir", str(out_smoke),
        "--dry-run",
    ])
    assert rc_smoke == 0
    smoke_json = json.loads((out_smoke / "smoke_mode_guard.json").read_text(encoding="utf-8"))
    assert smoke_json["full_block4_invoked"] is False


def test_live_block4_refuses_omitted_cu_status_file(tmp_path: Path):
    rc = colab_v3_block4_g4_blackwell.main([
        "--mode", "probe-only",
        "--output-dir", str(tmp_path),
        "--max-session-cu", "10.0",
        "--min-reserve-cu", "135.0",
        "--session-id", "g4-probe-20261225",
    ])
    assert rc == 2


# ---------------------------------------------------------------------------
# 4. Isolated HF_HOME cache safety tests
# ---------------------------------------------------------------------------


def test_isolated_hf_home_never_evicts_and_fails_safely_on_low_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    isolated_hf = tmp_path / "hf_cache_g4_probe_20261225"
    other_hf = tmp_path / "historical_hf_cache"
    other_model = other_hf / "hub" / "models--historical--model"
    other_model.mkdir(parents=True)
    (other_model / "weights.safetensors").write_text("keep", encoding="utf-8")

    in_iso_other = isolated_hf / "hub" / "models--existing--iso"
    in_iso_other.mkdir(parents=True)
    (in_iso_other / "weights.safetensors").write_text("keep", encoding="utf-8")

    class _FakeDU:
        def __init__(self, free_bytes: int):
            self.total = 100 * 1024**3
            self.used = self.total - free_bytes
            self.free = free_bytes

    monkeypatch.setattr("scripts._colab_v3_common.shutil.disk_usage", lambda _: _FakeDU(30 * 1024**3))
    with pytest.raises(InsufficientDiskSpaceError, match="refusing destructive cleanup"):
        ensure_hf_disk_headroom(
            "Qwen/Qwen3.8-27B-FP8",
            "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
            28.75,
            hf_home=isolated_hf,
            min_headroom_gib=35.0,
            isolated=True,
        )
    # Neither historical cache nor isolated cache contents were deleted
    assert (other_model / "weights.safetensors").is_file()
    assert (in_iso_other / "weights.safetensors").is_file()


def test_clear_hf_hub_cache_respects_isolated_hf_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_home = tmp_path / "home"
    default_hub = fake_home / ".cache" / "huggingface" / "hub" / "models--keep--me"
    default_hub.mkdir(parents=True)
    (default_hub / "keep.txt").write_text("do-not-delete", encoding="utf-8")

    isolated_hf = tmp_path / "isolated_hf"
    iso_hub = isolated_hf / "hub" / "models--temp--probe"
    iso_hub.mkdir(parents=True)
    (iso_hub / "temp.txt").write_text("ok-to-clear", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    clear_hf_hub_cache(hf_home=isolated_hf)
    assert not iso_hub.exists()
    assert (default_hub / "keep.txt").is_file()
