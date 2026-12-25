"""Unit tests for Strict Stage 1 G4 on-catch supervisor and dual-branch hunter routing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_v3_g4_stage1_on_catch import (  # noqa: E402
    STAGE1_G4_ABSOLUTE_FLOOR_CU,
    STAGE1_G4_DEFAULT_PINNED_SHA,
    STAGE1_G4_MAX_SESSION_CU,
    allocate_fresh_stage1_paths,
    build_remote_stage1_g4_vm_supervisor_script,
    generate_stage1_af_reports,
    should_stop_g4_stage1_runtime,
    write_and_verify_sha256sums,
)
from scripts.colab_v3_headless_hunter import (  # noqa: E402
    classify_hunted_gpu,
    select_hunter_target,
)


def test_g4_stage1_never_stops_on_transient_errors():
    for r in ("STAGE1_DONE", "BUDGET_HARD_STOP", "HARDWARE_MISMATCH", "INCOMPATIBLE_WHEEL", "FATAL_STAGE_ABORT", "USER_SIGNAL"):
        assert should_stop_g4_stage1_runtime(r) is True
    for r in (None, "WEBSOCKET_ERROR", "PROXY_ERROR", "POLL_ERROR", "NETWORK_ERROR", "PREEMPTED"):
        assert should_stop_g4_stage1_runtime(r) is False


def test_allocate_fresh_stage1_paths_never_overwrites_existing(tmp_path: Path):
    p1 = allocate_fresh_stage1_paths(tmp_path, utc_ts="20261225T080000Z")
    assert p1["output_dir"] == tmp_path / "data" / "results_v3_g4_probe_20261225T080000Z"
    assert p1["report_json"] == tmp_path / "reports" / "g4_probe_20261225T080000Z.json"
    assert p1["report_md"] == tmp_path / "reports" / "g4_probe_20261225T080000Z.md"
    assert p1["hf_home"] == "/local-scratch/hf_cache_g4_probe_20261225T080000Z"
    assert p1["drive_run_name"] == "v3_g4_stage1_probe_20261225T080000Z"

    p1["output_dir"].mkdir(parents=True)
    p2 = allocate_fresh_stage1_paths(tmp_path, utc_ts="20261225T080000Z")
    assert p2["utc_ts"] == "20261225T080000Z_1"
    assert p2["output_dir"] != p1["output_dir"]
    assert p2["drive_run_name"] == "v3_g4_stage1_probe_20261225T080000Z_1"


def test_stage1_g4_vm_supervisor_compiles_and_enforces_strict_bounds():
    src = build_remote_stage1_g4_vm_supervisor_script(
        session_id="hunt-g4-080000",
        model_repo="Qwen/Qwen3.8-27B-FP8",
        pinned_sha=STAGE1_G4_DEFAULT_PINNED_SHA,
        isolated_hf_home="/local-scratch/hf_cache_g4_probe_20261225T080000Z",
        min_reserve_cu=STAGE1_G4_ABSOLUTE_FLOOR_CU,
        max_session_cu=STAGE1_G4_MAX_SESSION_CU,
        b0_cu=142.09,
    )
    compile(src, "stage1_g4_vm_supervisor.py", "exec")
    assert "VLLM_STRICT_QUANT_SCHEME" in src
    assert "VLLM_LOGGING_LEVEL" in src
    assert "0.35.0" in src
    assert "_scaled_mm" in src
    assert "float8e4nv" in src
    assert "NVIDIA RTX PRO 6000 Blackwell Server Edition" in src
    assert "colab_v3_block4_g4_blackwell" not in src


def test_sha256sums_and_af_report_generation(tmp_path: Path):
    out_dir = tmp_path / "data" / "results_v3_g4_probe_test"
    out_dir.mkdir(parents=True)
    (out_dir / ".live_cu_status.json").write_text('{"secret_ignore": true}', encoding="utf-8")
    (out_dir / "hardware_probe_g4.json").write_text('{"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}', encoding="utf-8")
    (out_dir / "budget_ledger.json").write_text('{"b0_cu": 142.09}', encoding="utf-8")

    sha_res = write_and_verify_sha256sums(out_dir)
    assert sha_res["verify_ok"] is True
    assert sha_res["file_count"] == 2
    content = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert ".live_cu_status.json" not in content
    assert "hardware_probe_g4.json" in content

    rep_json = tmp_path / "reports" / "g4_probe_test.json"
    rep_md = tmp_path / "reports" / "g4_probe_test.md"
    summary = {
        "session_id": "hunt-g4-test",
        "final_status": "W8A8_SMOKE_PASS",
        "output_dir": str(out_dir),
        "drive_run_name": "v3_g4_stage1_probe_test",
        "target_model": "Qwen/Qwen3.8-27B-FP8",
        "pinned_model_sha": STAGE1_G4_DEFAULT_PINNED_SHA,
        "isolated_hf_home": "/local-scratch/hf_cache_g4_probe_test",
        "hardware_probe": {
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "vram_total_mib": 97887.0,
            "vram_total_gib": 95.59,
            "compute_cap_smi": "12.0",
            "stage1_gate": {"passed": True},
        },
        "vllm_install": {"ok": True, "vllm_version": "0.35.0"},
        "smoke_kv_auto": {"server_started": True, "both_requests_succeeded": True, "requests": [{}, {}]},
        "teardown": {"sessions_after": {"active_count": 0}},
    }
    ledger = {
        "b0_cu": 142.09,
        "hard_stop_balance_cu": 135.0,
        "b_end_cu": 139.59,
        "cu_delta_total": 2.5,
        "g4_wall_time_sec": 720.0,
        "empirical_g4_cu_per_hr": 12.5,
        "checkpoints": [
            {"checkpoint": "1_before_allocation", "timestamp_utc": "2026-12-25T08:00:00Z", "balance_cu": 142.09, "delta_from_b0_cu": 0.0, "usage_rate_cu_per_hr": 0.0, "decision": "OK"},
            {"checkpoint": "9_after_teardown", "timestamp_utc": "2026-12-25T08:12:00Z", "balance_cu": 139.59, "delta_from_b0_cu": 2.5, "usage_rate_cu_per_hr": 0.0, "decision": "TEARDOWN_ACCOUNTING"},
        ],
    }
    generate_stage1_af_reports(
        summary=summary,
        ledger=ledger,
        report_json_path=rep_json,
        report_md_path=rep_md,
        repo_dir=REPO_ROOT,
    )
    parsed = json.loads(rep_json.read_text(encoding="utf-8"))
    assert parsed["final_status"] == "W8A8_SMOKE_PASS"
    md_text = rep_md.read_text(encoding="utf-8")
    for sec in (
        "## A. Executive Verdict",
        "## B. Storage and Git Integrity",
        "## C. V3 Patch and Verification Gate",
        "## D. G4 Probe and W8A8 Smoke Telemetry",
        "## E. Resource Accounting — 9-Point Ledger",
        "## F. Stage 2 Go / No-Go Plan",
    ):
        assert sec in md_text
    assert "c=64" in md_text


def test_dual_branch_hunter_respects_stage1_g4_floor_and_strict_name():
    assert STAGE1_G4_MAX_SESSION_CU == 10.0
    assert STAGE1_G4_ABSOLUTE_FLOOR_CU == 135.0
    # When balance <= 135 + margin, allow_g4=False routes strictly to A100_HM
    for i in range(4):
        kind, _, _ = select_hunter_target(i, "080000", allow_g4=False)
        assert kind == "A100_HM"
    # Strict GPU name check for G4 Blackwell
    cls_bad, _ = classify_hunted_gpu({"gpu_name": "NVIDIA Mystery SM120", "vram_total_mib": 97887.0, "compute_cap_smi": "12.0"})
    assert cls_bad == "HARDWARE_MISMATCH"
    cls_ok, _ = classify_hunted_gpu({"gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "vram_total_mib": 97887.0, "compute_cap_smi": "12.0"})
    assert cls_ok == "G4_BLACKWELL"
