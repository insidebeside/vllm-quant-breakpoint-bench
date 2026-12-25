"""Unit tests for Stage 2 A100-80GB controller, hard quality breakpoint suite, and open-loop Poisson bench."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.hard_eval import (  # noqa: E402
    clopper_pearson_ci,
    generate_hard_eval_suite,
    grade_hard_eval_response,
    paired_mcnemar_exact,
    run_hard_eval_async,
)
from bench.open_loop_bench import run_open_loop_sweep_async, summarize_open_loop_tier  # noqa: E402
from bench.profile_kernels import run_kernel_profiling, stage2_a100_profile_targets  # noqa: E402
from scripts._colab_v3_common import write_budget_status_snapshot  # noqa: E402
from scripts.colab_v3_a100_stage2 import (  # noqa: E402
    build_stage2_budget_guard,
    build_stage2_program,
    format_browser_fallback_command,
    verify_a100_80g_hardware_gate,
)


def test_a100_80g_hardware_gate_passes_80gb_and_rejects_40gb_and_wrong_cc():
    ok, code, _ = verify_a100_80g_hardware_gate(
        {"gpu_name": "NVIDIA A100-SXM4-80GB", "vram_total_mib": 81920.0, "compute_cap_smi": "8.0"}
    )
    assert ok is True
    assert code == "HARDWARE_A100_80GB_PASS"

    ok40, code40, _ = verify_a100_80g_hardware_gate(
        {"gpu_name": "NVIDIA A100-SXM4-40GB", "vram_total_mib": 40960.0, "compute_cap_smi": "8.0"}
    )
    assert ok40 is False
    assert code40 == "HARDWARE_MISMATCH_40GB"
    assert "A100" in format_browser_fallback_command()

    ok_l4, code_l4, _ = verify_a100_80g_hardware_gate(
        {"gpu_name": "NVIDIA L4", "vram_total_mib": 23034.0, "compute_cap_smi": "8.9"}
    )
    assert ok_l4 is False
    assert code_l4 == "HARDWARE_MISMATCH_GPU"


def test_stage2_full_balance_guard_remains_fail_closed_and_drains_at_2cu(tmp_path: Path):
    sf = tmp_path / "cu.json"
    guard = build_stage2_budget_guard(
        status_file=sf,
        session_id="a100-stage2-20261225",
        allow_full_balance=True,
        min_reserve_cu=0.0,
        drain_buffer_cu=2.0,
    )
    # Missing file -> fail closed
    ok0, s0 = guard.check_can_continue("pre", estimated_step_cu=0.0)
    assert ok0 is False
    assert "status_file_missing" in s0["reason"]

    # 145.0 CU -> allowed down to > 2.0 CU (no 10 CU cap!)
    write_budget_status_snapshot(sf, balance_cu=145.0, session_id="a100-stage2-20261225", sequence=1)
    ok1, _ = guard.check_can_continue("p1", estimated_step_cu=0.0)
    assert ok1 is True

    # 25.0 CU (120 CU spent) -> still allowed under full-balance authorization
    write_budget_status_snapshot(sf, balance_cu=25.0, session_id="a100-stage2-20261225", sequence=2)
    ok2, _ = guard.check_can_continue("p2", estimated_step_cu=0.0)
    assert ok2 is True

    # 1.95 CU <= 2.0 CU drain buffer -> stops cleanly!
    write_budget_status_snapshot(sf, balance_cu=1.95, session_id="a100-stage2-20261225", sequence=3)
    ok3, s3 = guard.check_can_continue("p3", estimated_step_cu=0.0)
    assert ok3 is False
    assert "effective floor 0.00 CU" in s3["reason"]


def test_stage2_program_priority_ordering():
    prog = build_stage2_program({"Qwen/Qwen3.8-27B": "a" * 40, "Qwen/Qwen3.8-27B-FP8": "b" * 40})
    prios = [u.priority for u in prog]
    rank = {"P0": 0, "P0.5": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5}
    assert [rank[p] for p in prios] == sorted(rank[p] for p in prios)
    assert prios[0] == "P0"
    assert sum(1 for p in prios if p == "P0.5") == 6
    assert sum(1 for p in prios if p == "P1") == 18


def test_hard_eval_suite_72_unique_deterministic_and_mcnemar(tmp_path: Path):
    prompts = generate_hard_eval_suite(tasks_per_family=24)
    assert len(prompts) == 72
    assert len({p.prompt_id for p in prompts}) == 72
    assert len({p.prompt_sha256 for p in prompts}) == 72
    assert all(len(p.prompt_sha256) == 64 for p in prompts)
    # Family A should be ~12k-14k tokens (~31k+ chars)
    fam_a = [p for p in prompts if p.family == "family_a_conflicting_facts"]
    assert all(p.estimated_tokens >= 11000 for p in fam_a)

    # Exact grading catches extra hallucinated field & exact match
    p0 = prompts[0]
    g_ok = grade_hard_eval_response(p0, json.dumps(p0.expected))
    assert g_ok["exact_match"] is True and g_ok["schema_compliant"] is True
    bad_payload = dict(p0.expected, hallucinated_extra="nope")
    g_bad = grade_hard_eval_response(p0, json.dumps(bad_payload))
    assert g_bad["exact_match"] is False and g_bad["hallucinated_field"] is True

    # Clopper-Pearson CI & paired McNemar exact test
    lo, hi = clopper_pearson_ci(72, 72)
    assert 0.94 < lo < 0.96 and hi == 1.0
    base = [{"prompt_id": f"p{i}", "exact_match": True} for i in range(20)]
    cand = [{"prompt_id": f"p{i}", "exact_match": i >= 8} for i in range(20)]
    mc = paired_mcnemar_exact(base, cand)
    assert mc["baseline_only_pass"] == 8 and mc["candidate_only_pass"] == 0
    assert mc["significant_at_0_05"] is True

    # End-to-end dry-run
    summary = asyncio.run(
        run_hard_eval_async(
            experiment_id="dry_he",
            model_repo="Qwen/Qwen3.8-27B",
            base_url="http://127.0.0.1:8000",
            output_dir=tmp_path,
            dry_run=True,
            tasks_per_family=4,
            family_a_target_chars=2000,
        )
    )
    assert summary["overall"]["exact_match_rate"] == 1.0
    assert (tmp_path / "hard_eval" / "dry_he_hard_eval.jsonl").is_file()


def test_open_loop_poisson_sweep_dry_run_and_slo_metrics(tmp_path: Path):
    tier = summarize_open_loop_tier(
        qps_target=2.0,
        wall_time_sec=10.0,
        records=[
            {"ok": True, "ttft_ms": 500.0, "tpot_ms": 20.0, "e2e_ms": 2000.0, "itl_ms_list": [20.0, 21.0], "completion_tokens": 100},
            {"ok": True, "ttft_ms": 2500.0, "tpot_ms": 25.0, "e2e_ms": 4500.0, "itl_ms_list": [25.0, 26.0], "completion_tokens": 100},
        ],
    )
    assert tier["regime"] == "open_loop_poisson_qps"
    assert tier["slo_attainment_rate"] == 0.5
    assert tier["slo_goodput_tok_per_sec"] == 10.0

    summary = asyncio.run(
        run_open_loop_sweep_async(
            experiment_id="dry_ol",
            model_repo="nicosuter/Qwen3.8-27B-AWQ",
            base_url="http://127.0.0.1:8000",
            output_dir=tmp_path,
            qps_levels=(0.5, 2.0),
            requests_per_qps=4,
            dry_run=True,
        )
    )
    assert len(summary["tiers"]) == 2
    assert (tmp_path / "open_loop" / "dry_ol_open_loop_summary.json").is_file()


def test_stage2_a100_profile_suite_has_n64_sustained_targets(tmp_path: Path):
    targets = stage2_a100_profile_targets()
    assert len(targets) == 6
    assert all(t.n_requests == 64 for t in targets)
    out = run_kernel_profiling(
        tmp_path / "prof",
        tmp_path / "kp_s2.json",
        profile_suite="stage2_a100",
        target_ids={"s2_warm_8k_c16_ct48_kv_auto", "s2_warm_8k_c64_fp8marlin_kv_fp8"},
        dry_run=True,
    )
    assert len(out["profiles"]) == 2
    assert (tmp_path / "kp_s2.json").is_file()


def test_stage2_budget_guard_rejects_missing_full_balance_and_cap(tmp_path: Path):
    with pytest.raises(ValueError, match="allow-full-balance"):
        build_stage2_budget_guard(
            status_file=tmp_path / "cu.json",
            session_id="s1",
            allow_full_balance=False,
            min_reserve_cu=0.0,
            drain_buffer_cu=2.0,
            max_session_cu=None,
        )
