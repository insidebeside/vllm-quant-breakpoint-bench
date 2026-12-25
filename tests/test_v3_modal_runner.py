"""Unit tests for Modal V3 runner, rebalanced $8.50/$16.00/$2.50 budget caps, B200->H200 fallback, and Track C."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.modal_v3_orchestrator import (
    GLOBAL_HARD_CAP_USD,
    MODAL_OVERHEAD_MULTIPLIER,
    MODAL_RATE_USD_PER_SEC,
    TRACK_A_CAP_USD,
    TRACK_B_CAP_USD,
    TRACK_C2_MAX_CUMULATIVE_SPEND_USD,
    TRACK_C_CAP_USD,
    ModalBudgetLedger,
    ModalV3Orchestrator,
    build_track_a_steps,
    build_track_b_steps,
    build_track_c_steps,
    classify_track_b_probe_decision,
    load_model_registry_shas,
)


def test_budget_ledger_rebalanced_caps_and_rollover(tmp_path: Path) -> None:
    ledger = ModalBudgetLedger(tmp_path / "modal_budget_ledger.json")
    assert ledger.global_cap_usd == GLOBAL_HARD_CAP_USD == 27.00
    assert ledger.track_caps_usd["TRACK_A"] == TRACK_A_CAP_USD == 8.50
    assert ledger.track_caps_usd["TRACK_B"] == TRACK_B_CAP_USD == 14.50
    assert ledger.track_caps_usd["TRACK_C"] == TRACK_C_CAP_USD == 2.50
    assert MODAL_OVERHEAD_MULTIPLIER == 1.20
    assert MODAL_RATE_USD_PER_SEC["B200"] == 0.00208
    assert MODAL_RATE_USD_PER_SEC["H200"] == 0.00139
    assert MODAL_RATE_USD_PER_SEC["RTX-PRO-6000"] == 0.00094
    assert MODAL_RATE_USD_PER_SEC["A100-80GB"] == 0.00075

    # Spend raw $6.25 -> with 1.20x overhead = $7.50 on Track A (leaving $1.00 unused Track A headroom)
    sec_a = (7.50 / 1.20) / MODAL_RATE_USD_PER_SEC["A100-80GB"]
    entry_a = ledger.record_spend(
        step_id="A_total",
        track="TRACK_A",
        gpu="A100-80GB",
        container_wall_sec=sec_a,
        host_wall_sec=sec_a,
        status="OK",
    )
    assert abs(entry_a["cost_usd"] - 7.50) < 0.01
    assert entry_a["overhead_multiplier"] == 1.20

    # Track A cannot exceed $8.50
    ok_a, reason_a = ledger.can_afford("TRACK_A", 1.20)
    assert not ok_a
    assert "track_cap_exceeded(TRACK_A)" in reason_a

    # Reconcile baseline up to $9.95 (Track A overage)
    rec = ledger.record_reconciliation(target_total_usd=9.95, track="TRACK_A", note="Modal UI reconciliation")
    assert abs(ledger.total_spent_usd - 9.95) < 0.01
    assert rec["status"] == "RECONCILED"

    # Spend $14.95 reconciled on Track B -> total $24.90 (> C2 $24.80 cumulative threshold)
    sec_b = (14.95 / 1.20) / MODAL_RATE_USD_PER_SEC["B200"]
    ledger.record_spend(
        step_id="B_total",
        track="TRACK_B",
        gpu="B200",
        container_wall_sec=sec_b,
        host_wall_sec=sec_b,
        status="OK",
    )
    ok_c2, reason_c2 = ledger.can_afford(
        "TRACK_C", 0.50, track_a_finished=True, max_cumulative_usd=TRACK_C2_MAX_CUMULATIVE_SPEND_USD
    )
    assert not ok_c2
    assert "cumulative_threshold_exceeded" in reason_c2

    # C1 ($0.45) still fits under configured global cap
    ok_c1, _ = ledger.can_afford("TRACK_C", 0.45, track_a_finished=True)
    assert ok_c1

    # Anything pushing over configured global cap fails closed
    ok_g, reason_g = ledger.can_afford("TRACK_C", 2.50, track_a_finished=True)
    assert not ok_g
    assert "global_cap_exceeded" in reason_g


def test_b200_h200_rtx_hardware_gates_and_wheel_fallback() -> None:
    # B200 accepted (180GB, SM 10.0)
    d_b200 = classify_track_b_probe_decision(
        requested_gpu="B200",
        probe_rc=0,
        probe_result={"gpu_name": "NVIDIA B200", "vram_total_mib": 183359.0, "compute_capability": "10.0", "wheel_incompatible": False},
        stderr_text="",
    )
    assert d_b200["accepted"] is True
    assert d_b200["should_fallback_h200"] is False

    # B200 SM 10.0 wheel incompatibility -> immediate H200 fallback
    d_wheel = classify_track_b_probe_decision(
        requested_gpu="B200",
        probe_rc=0,
        probe_result={
            "gpu_name": "NVIDIA B200",
            "vram_total_mib": 183359.0,
            "compute_capability": "10.0",
            "wheel_incompatible": True,
            "wheel_error_excerpt": "CUDA error: no kernel image is available for sm_100",
        },
        stderr_text="",
    )
    assert d_wheel["accepted"] is False
    assert d_wheel["should_fallback_h200"] is True

    # B200 rejected on Starter tier -> immediate H200 fallback
    d_blk = classify_track_b_probe_decision(
        requested_gpu="B200",
        probe_rc=1,
        probe_result=None,
        stderr_text="InvalidError: GPU B200 quota restricted on Starter plan",
    )
    assert d_blk["accepted"] is False
    assert d_blk["should_fallback_h200"] is True

    # H200 accepted (141GB, SM 9.0)
    d_h200 = classify_track_b_probe_decision(
        requested_gpu="H200",
        probe_rc=0,
        probe_result={"gpu_name": "NVIDIA H200", "vram_total_mib": 143771.0, "compute_capability": "9.0", "wheel_incompatible": False},
        stderr_text="",
    )
    assert d_h200["accepted"] is True

    # H200 VRAM below 135,000 MiB rejected
    d_h200_low = classify_track_b_probe_decision(
        requested_gpu="H200",
        probe_rc=0,
        probe_result={"gpu_name": "NVIDIA H100", "vram_total_mib": 81559.0, "compute_capability": "9.0"},
        stderr_text="",
    )
    assert d_h200_low["accepted"] is False

    # RTX-PRO-6000 accepted (96GB, SM 12.0)
    d_rtx = classify_track_b_probe_decision(
        requested_gpu="RTX-PRO-6000",
        probe_rc=0,
        probe_result={"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", "vram_total_mib": 97887.0, "compute_capability": "12.0"},
        stderr_text="",
    )
    assert d_rtx["accepted"] is True


def test_steps_pin_shas_and_include_track_c() -> None:
    shas = load_model_registry_shas()
    a_steps = build_track_a_steps(shas)
    b_steps = build_track_b_steps("B200", "b200", shas)
    c1, c2_probe, c2_bench = build_track_c_steps(shas)

    assert c1.gpu == "A100-80GB"
    assert c1.spec["target_prefix_tokens"] == [7488, 8000]
    assert c2_probe.gpu == "RTX-PRO-6000"
    assert c2_probe.max_cumulative_usd == TRACK_C2_MAX_CUMULATIVE_SPEND_USD == 24.80
    assert len(c2_bench) == 2

    for s in [*a_steps, *b_steps, c1, c2_probe, *c2_bench]:
        if s.task in ("benchmark", "strict_fp8_smoke", "ext_validity", "causal_ablation", "b1_probe_and_smoke"):
            sha = s.spec.get("hf_commit_sha")
            assert isinstance(sha, str) and len(sha) == 40


def test_orchestrator_dry_run_all_tracks_and_resume(tmp_path: Path) -> None:
    orch1 = ModalV3Orchestrator(
        results_dir=tmp_path / "run1",
        run_subdir="v3_modal_test",
        dry_run=True,
        enable_drive_sync=False,
    )
    m1 = orch1.run_all(tracks=("PREFETCH", "TRACK_A", "TRACK_B", "TRACK_C"))
    spent_after_1 = m1["total_spent_usd"]
    assert 0.0 < spent_after_1 < 27.00
    assert m1["track_b_selected_gpu"] == "B200"
    assert m1["track_c2_rtx_accepted"] is True
    assert "C1_a100_prefix_alignment_ablation" in m1["completed_steps"]

    # Resume with zero extra spend
    orch2 = ModalV3Orchestrator(
        results_dir=tmp_path / "run1",
        run_subdir="v3_modal_test",
        dry_run=True,
        enable_drive_sync=False,
    )
    m2 = orch2.run_all(tracks=("PREFETCH", "TRACK_A", "TRACK_B", "TRACK_C"))
    assert m2["total_spent_usd"] == spent_after_1
    saved_ledger = json.loads((tmp_path / "run1" / "modal_budget_ledger.json").read_text(encoding="utf-8"))
    assert saved_ledger["total_spent_usd"] == spent_after_1
