"""Unit tests covering all 6 V2 methodological audit fixes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from bench.analyze import summarize_tiers
from bench.dataset import generate_disjoint_warm_rag_suite
from bench.orchestrator import (
    REMOTE_BOOTSTRAP_SCRIPT,
    BenchmarkOrchestrator,
    build_v2_a100_80g_schedule,
    load_model_registry_shas,
)
from bench.schemas import RequestMeasurement
from bench.worker_cell import (
    WorkerConfig,
    build_vllm_serve_command,
    configure_local_scratch_hf_home,
    parse_vllm_startup_log,
    run_worker_cell,
)


def test_disjoint_warm_rag_zero_prompt_overlap(tmp_path: Path):
    warmup, tier_map = generate_disjoint_warm_rag_suite("8k", (1, 16, 64), seed=42, run_index=1)
    all_prompts = [warmup, *tier_map[1], *tier_map[16], *tier_map[64]]
    assert len(all_prompts) == 1 + 16 + 32 + 64 == 113

    # Strictly zero prompt-ID and full-prompt-hash overlap across warmup and all tiers
    assert len({p.prompt_id for p in all_prompts}) == 113
    assert len({p.prompt_sha256 for p in all_prompts}) == 113
    assert warmup.prompt_id not in {p.prompt_id for p in tier_map[1] + tier_map[16] + tier_map[64]}

    # All 113 prompts share the exact same SHA-256-verified RAG corpus prefix
    assert len({p.shared_prefix_sha256 for p in all_prompts}) == 1

    # End-to-end worker cell verification across 2 independent replicates
    for run_idx in (1, 2):
        cfg = WorkerConfig(
            experiment_id="warm_disjoint_test",
            job_id="job_disjoint",
            model_repo="Qwen/Qwen3.8-27B-FP8",
            model_family="qwen3_8",
            hardware_target="A100",
            quant_format="fp8",
            kv_cache_dtype="auto",
            output_dir=tmp_path,
            modes=("warm_shared_prefix_rag",),
            warm_buckets=("8k",),
            warm_concurrencies=(1, 16, 64),
            run_index=run_idx,
            max_requests_override=4,
            dry_run=True,
        )
        rec = run_worker_cell(cfg)
        assert rec.outcome == "COMPLETED"

    rows = [
        RequestMeasurement.model_validate_json(ln)
        for ln in (tmp_path / "raw" / "warm_disjoint_test.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Per replicate: 1 warmup + 4 + 4 + 4 = 13 -> 26 total, ALL distinct prompt_ids
    assert len(rows) == 26
    assert len({r.prompt_id for r in rows}) == 26


def test_vllm_serve_revision_pinning_and_worker_dep_pinning(tmp_path: Path):
    sha = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
    cfg = WorkerConfig(
        experiment_id="rev_test",
        job_id="job_rev",
        model_repo="Qwen/Qwen3.8-27B-FP8",
        model_family="qwen3_8",
        hardware_target="A100",
        quant_format="fp8",
        kv_cache_dtype="auto",
        output_dir=tmp_path,
        hf_commit_sha=sha,
    )
    cmd = build_vllm_serve_command(cfg, enable_prefix_caching=False)
    assert "--revision" in cmd
    assert cmd[cmd.index("--revision") + 1] == sha

    assert "vllm==0.35.0" in REMOTE_BOOTSTRAP_SCRIPT
    assert "nvidia-ml-py" in REMOTE_BOOTSTRAP_SCRIPT
    req_file = Path(__file__).resolve().parent.parent / "requirements-worker.txt"
    assert req_file.exists()
    assert "vllm==0.35.0" in req_file.read_text(encoding="utf-8")


def test_honest_vram_telemetry_and_vllm_startup_log_parser(tmp_path: Path):
    sample_log = """
[harness] launch_cmd: python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3.8-27B-FP8 --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81
INFO Model loading took 28.75 GiB memory and 41.2 seconds
INFO Available KV cache memory: 7.72 GiB
INFO # GPU blocks: 1420, # CPU blocks: 512
INFO Allocated Mamba cache blocks (156) for linear attention layers
"""
    parsed = parse_vllm_startup_log(
        sample_log, expected_revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
    )
    assert parsed["loaded_weights_gib"] == 28.75
    assert parsed["kv_cache_pool_gib"] == 7.72
    assert parsed["gpu_kv_blocks"] == 1420
    assert parsed["mamba_cache_blocks"] == 156
    assert parsed["loaded_revision"] == "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
    assert parsed["revision_verified"] is True

    # Dry-run must NOT alias nvidia-smi snapshot into PyTorch allocator allocated/reserved fields
    cfg = WorkerConfig(
        experiment_id="vram_honesty",
        job_id="job_vram",
        model_repo="Qwen/Qwen3.8-27B-FP8",
        model_family="qwen3_8",
        hardware_target="A100",
        quant_format="fp8",
        kv_cache_dtype="auto",
        output_dir=tmp_path,
        modes=("cold_prefill",),
        cold_buckets=("2k",),
        cold_concurrencies=(1,),
        max_requests_override=2,
        dry_run=True,
    )
    run_worker_cell(cfg)
    row = RequestMeasurement.model_validate_json(
        (tmp_path / "raw" / "vram_honesty.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert row.gpu_mem_allocated_mib is None
    assert row.gpu_mem_reserved_mib is None
    assert row.nvml_peak_used_mib is not None
    assert row.nvml_mean_used_mib is not None
    assert row.tier_wall_time_sec is not None and row.tier_wall_time_sec > 0


def test_direct_wall_time_goodput_and_p99_suppression_and_replicates():
    # Construct 16 requests in run 1 (n=16 < 50 -> p99 must be suppressed)
    def _make_batch(run_idx: int, count: int, wall_sec: float, tokens: int) -> list[RequestMeasurement]:
        return [
            RequestMeasurement(
                experiment_id="exp_goodput",
                job_id="job_gp",
                run_index=run_idx,
                model_repo="Qwen/Qwen3.8-27B-FP8",
                model_family="qwen3_8",
                hardware_target="A100",
                quant_format="fp8",
                quant_implementation="software_fp8_marlin_w8a16",
                kv_cache_dtype="auto",
                mode="cold_prefill",
                prefix_caching_enabled=False,
                context_bucket="8k",
                concurrency=16,
                prompt_id=f"p_r{run_idx}_{i}",
                request_index=i,
                tier_start_ts=1000.0,
                tier_end_ts=1000.0 + wall_sec,
                tier_wall_time_sec=wall_sec,
                ttft_ms=100.0 + i,
                tpot_ms=20.0 + i * 0.1,
                e2e_latency_ms=2000.0 + i * 10,
                completion_tokens=tokens,
                nvml_peak_used_mib=36864.0,
                nvml_mean_used_mib=35840.0,
            )
            for i in range(count)
        ]

    # Single run with n=16 (< 50): p99 MUST be suppressed, goodput = (16 * 100) / 4.0 = 400.0 tok/s
    s_small = summarize_tiers(_make_batch(1, 16, wall_sec=4.0, tokens=100), n_bootstrap=500, seed=42)[0]
    assert s_small.workload_model == "closed_loop_fixed_concurrency_batching"
    assert s_small.throughput_method == "direct_wall_time_goodput"
    assert s_small.tier_wall_time_sec == 4.0
    assert s_small.goodput_tok_per_sec == 400.0
    assert s_small.output_throughput_tok_s == 400.0
    assert s_small.ttft_p99_ms is None
    assert s_small.tpot_p99_ms is None
    assert s_small.e2e_p99_ms is None
    assert s_small.p99_suppressed_reason == "N/A (n=16<50)"

    # Aggregated 2 replicates (32 + 32 = 64 >= 50): p99 enabled, goodput = 6400 / (5.0 + 3.0) = 800.0 tok/s
    combined = _make_batch(1, 32, wall_sec=5.0, tokens=100) + _make_batch(2, 32, wall_sec=3.0, tokens=100)
    s_agg = summarize_tiers(combined, n_bootstrap=500, seed=42, aggregate_replicates=True)[0]
    assert s_agg.run_indices == [1, 2]
    assert s_agg.n_success == 64
    assert s_agg.tier_wall_time_sec == 8.0
    assert s_agg.goodput_tok_per_sec == 800.0
    assert s_agg.p99_suppressed_reason is None
    assert s_agg.ttft_p99_ms is not None


def test_sha256_seeds_invariant_across_pythonhashseed():
    snippet = (
        "import json; "
        "from bench.worker_cell import deterministic_seed; "
        "print(json.dumps([deterministic_seed(42, 'expA', 'cold_prefill', '8k', 16), "
        "deterministic_seed(42, 'expB', 'warm_shared_prefix_rag', '16k', 64)]))"
    )
    out1 = subprocess.check_output(
        [sys.executable, "-c", snippet],
        env={**os.environ, "PYTHONHASHSEED": "1"},
        text=True,
    )
    out2 = subprocess.check_output(
        [sys.executable, "-c", snippet],
        env={**os.environ, "PYTHONHASHSEED": "999999"},
        text=True,
    )
    assert json.loads(out1) == json.loads(out2)


def test_local_scratch_auto_detection_and_v2_a100_80g_dry_run(tmp_path: Path, monkeypatch):
    fake_scratch = tmp_path / "local-scratch"
    fake_scratch.mkdir()
    monkeypatch.delenv("HF_HOME", raising=False)
    resolved = configure_local_scratch_hf_home(candidates=(fake_scratch, tmp_path))
    assert resolved == fake_scratch / "hf_cache"
    assert os.environ["HF_HOME"] == str(fake_scratch / "hf_cache")
    monkeypatch.delenv("HF_HOME", raising=False)

    repo_root = Path(__file__).resolve().parent.parent
    shas = load_model_registry_shas(repo_root / "reports" / "model_registry.json")
    jobs, skipped = build_v2_a100_80g_schedule(shas)
    assert len(jobs) == 4
    assert len(skipped) == 1
    assert all(j.high_mem and j.min_vram_gib >= 75.0 for j in jobs)
    # Qwen3.8 BF16, CT-INT4/8, FP8 jobs have 2 replicates each; Gemma 4 16k job includes 16k
    assert jobs[0].cells[0].replicates == 2
    assert jobs[1].cells[0].replicates == 2
    assert jobs[2].cells[0].replicates == 2
    assert "16k" in jobs[3].cells[0].cold_buckets and "16k" in jobs[3].cells[0].warm_buckets

    # Dry-run one v2 job end-to-end
    orch = BenchmarkOrchestrator(output_dir=tmp_path / "v2_dry", dry_run=True)
    recs = orch.run_job(jobs[0], max_requests_override=2)
    # 2 cells x 2 replicates = 4 CellStatusRecords
    assert len(recs) == 4
    assert all(r.outcome == "COMPLETED" for r in recs)
