"""Unit tests for worker cell, resume, UNSUPPORTED handling, and orchestrator guardrails."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from bench.dataset import generate_bucket_prompts
from bench.orchestrator import (
    BenchmarkOrchestrator,
    BudgetExceededError,
    CellSpec,
    ExecutionGateBlockedError,
    JobSpec,
    parse_cu_balance,
    verify_preflight_budget,
)
from bench.worker_cell import (
    WorkerConfig,
    build_chat_payload,
    build_vllm_serve_command,
    classify_quant_implementation,
    run_worker_cell,
)


def test_quant_implementation_distinguishes_hw_fp8_from_a100_marlin():
    assert classify_quant_implementation("bf16", "12.0", None) == "bf16_native"
    assert classify_quant_implementation("fp8", "12.0", {"quantization_config": {"quant_method": "fp8"}}) == "hardware_fp8_w8a8"
    assert classify_quant_implementation("fp8", "8.0", {"quantization_config": {"quant_method": "fp8"}}) == "software_fp8_marlin_w8a16"
    assert (
        classify_quant_implementation("awq_compressed_tensors", "12.0", {"quantization_config": {"quant_method": "compressed-tensors"}})
        == "compressed_tensors_int4_int8_marlin"
    )
    assert (
        classify_quant_implementation("fp8", "12.0", {"quantization_config": {"quant_method": "compressed-tensors"}})
        == "compressed_tensors_fp8_dynamic"
    )


def test_chat_payload_disables_thinking_and_vllm_prefix_flags(tmp_path: Path):
    prompt = generate_bucket_prompts("cold_prefill", "2k", count=1, seed=42)[0]
    cfg_qwen = WorkerConfig(
        experiment_id="e1",
        job_id="j1",
        model_repo="Qwen/Qwen3.8-27B",
        model_family="qwen3_8",
        hardware_target="G4",
        quant_format="bf16",
        kv_cache_dtype="auto",
        output_dir=tmp_path,
    )
    payload = build_chat_payload(cfg_qwen, prompt)
    assert payload["temperature"] == 0.0
    assert payload["top_p"] == 1.0
    assert payload["seed"] == 42
    assert payload["max_tokens"] == 256
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}

    cmd_cold = build_vllm_serve_command(cfg_qwen, enable_prefix_caching=False)
    assert "--no-enable-prefix-caching" in cmd_cold
    assert "--max-model-len" in cmd_cold and "20480" in cmd_cold

    cmd_warm = build_vllm_serve_command(cfg_qwen, enable_prefix_caching=True)
    assert "--enable-prefix-caching" in cmd_warm


def test_worker_cell_dry_run_resume_does_not_duplicate(tmp_path: Path):
    cfg = WorkerConfig(
        experiment_id="qwen_dry_resume",
        job_id="job_test",
        model_repo="Qwen/Qwen3.8-27B-FP8",
        model_family="qwen3_8",
        hardware_target="G4",
        quant_format="fp8",
        kv_cache_dtype="auto",
        output_dir=tmp_path,
        cold_buckets=("2k",),
        warm_buckets=("8k",),
        cold_concurrencies=(1, 4),
        warm_concurrencies=(1,),
        max_requests_override=4,
        dry_run=True,
        resume=True,
    )
    rec1 = run_worker_cell(cfg)
    assert rec1.outcome == "COMPLETED"
    raw_file = tmp_path / "raw" / "qwen_dry_resume.jsonl"
    lines_first = raw_file.read_text(encoding="utf-8").strip().splitlines()
    # cold: 4 + 4 = 8; warm: 1 warmup + 4 measured = 5 -> total 13
    assert len(lines_first) == 13

    # Re-running with resume=True must skip completed tiers and add 0 new lines
    rec2 = run_worker_cell(cfg)
    assert rec2.outcome == "COMPLETED"
    lines_second = raw_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_second) == 13


def test_worker_cell_records_unsupported_without_substitution(tmp_path: Path):
    cfg = WorkerConfig(
        experiment_id="gemma4_fp8_kv_fp8_unsup",
        job_id="job_2",
        model_repo="LargitData/gemma-4-31b-it-fp8",
        model_family="gemma_4",
        hardware_target="G4",
        quant_format="fp8",
        kv_cache_dtype="fp8",
        output_dir=tmp_path,
        dry_run=True,
        simulate_unsupported_reason="ValueError: FP8 KV cache unsupported for heterogeneous head_dim=512.",
    )
    rec = run_worker_cell(cfg)
    assert rec.outcome == "UNSUPPORTED"
    assert "head_dim=512" in (rec.exact_error or "")
    assert (tmp_path / "status" / "gemma4_fp8_kv_fp8_unsup.json").exists()


def test_orchestrator_enforces_execution_gate_and_budget_guardrails(tmp_path: Path):
    job = JobSpec(
        job_id="job_guard",
        description="Guard test",
        runtime_gpu="G4",
        expected_minutes=60.0,
        timeout_minutes=75.0,
        min_vram_gib=70.0,
        cells=(
            CellSpec(
                experiment_id="e_guard",
                model_repo="Qwen/Qwen3.8-27B",
                model_family="qwen3_8",
                quant_format="bf16",
                kv_cache_dtype="auto",
            ),
        ),
    )

    # Must block live GPU run without explicit --go-confirmed
    orch = BenchmarkOrchestrator(output_dir=tmp_path, dry_run=False, go_confirmed=False)
    with pytest.raises(ExecutionGateBlockedError):
        orch.run_job(job)

    # Must block when exceeding 240-min hard cap
    with pytest.raises(BudgetExceededError):
        verify_preflight_budget(
            job, cumulative_gpu_minutes=200.0, cu_balance=200.0, local_disk_dir=tmp_path
        )

    # Must block when CU balance < 145 CU
    with pytest.raises(BudgetExceededError):
        verify_preflight_budget(
            job, cumulative_gpu_minutes=0.0, cu_balance=140.0, local_disk_dir=tmp_path
        )

    # Must block when probed VRAM < required VRAM
    with pytest.raises(BudgetExceededError):
        verify_preflight_budget(
            job,
            cumulative_gpu_minutes=0.0,
            cu_balance=200.0,
            local_disk_dir=tmp_path,
            probed_vram_gib=40.0,
        )

    assert parse_cu_balance("Compute Units Remaining: 194.5 CU") == 194.5


def test_orchestrator_always_stops_runtime_in_finally_on_failure(tmp_path: Path):
    calls: list[list[str]] = []

    def fake_colab(args: list[str], _timeout: int) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if "usage" in args:
            return subprocess.CompletedProcess(args, 0, "Remaining: 200.0 CU", "")
        if "new" in args or "upload" in args:
            return subprocess.CompletedProcess(args, 0, "ok", "")
        if "exec" in args:
            if any("bootstrap.py" in a for a in args):
                return subprocess.CompletedProcess(args, 0, "[bootstrap] READY", "")
            return subprocess.CompletedProcess(args, 1, "", "Simulated remote OOM")
        if "sessions" in args:
            return subprocess.CompletedProcess(args, 0, "No active sessions.", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    job = JobSpec(
        job_id="job_fail_cleanup",
        description="Failure cleanup test",
        runtime_gpu="A100",
        expected_minutes=20.0,
        timeout_minutes=30.0,
        min_vram_gib=38.0,
        cells=(
            CellSpec(
                experiment_id="e_fail",
                model_repo="Qwen/Qwen3.8-27B-FP8",
                model_family="qwen3_8",
                quant_format="fp8",
                kv_cache_dtype="auto",
            ),
        ),
    )
    orch = BenchmarkOrchestrator(
        output_dir=tmp_path,
        dry_run=False,
        go_confirmed=True,
        colab_runner=fake_colab,
    )
    with pytest.raises(RuntimeError, match="failed without status file"):
        orch.run_job(job)

    # Verify stop was called in finally AND failure record + accounting were written
    assert any("stop" in c for c in calls)
    assert (tmp_path / "failures" / "job_fail_cleanup.json").exists()
    assert (tmp_path / "resource_accounting.jsonl").exists()
