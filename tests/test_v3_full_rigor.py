"""Unit tests covering all V3 full-rigor upgrades and invariants."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from bench.analyze import plot_fig5_kernel_profiling, run_analysis, summarize_tiers
from bench.dataset import DATASET_VERSION
from bench.orchestrator import (
    REMOTE_BOOTSTRAP_SCRIPT,
    BenchmarkOrchestrator,
    build_v3_a100_80g_16k_gemma_schedule,
    build_v3_a100_80g_core_schedule,
    build_v3_native_fp8_schedule,
    load_model_registry_shas,
)
from bench.profile_kernels import (
    build_nsys_profile_command,
    classify_cuda_kernel,
    parse_nsys_cuda_gpu_kern_sum_csv,
    parse_torch_profiler_trace,
    run_kernel_profiling,
)
from bench.schemas import RequestMeasurement
from bench.worker_cell import (
    WorkerConfig,
    order_concurrencies,
    run_worker_cell,
    tier_order_for_replicate,
    verify_hf_cache_snapshot,
)


def test_self_proving_raw_schema_and_v1_v2_backward_compat(tmp_path: Path):
    cfg = WorkerConfig(
        experiment_id="v3_schema_check",
        job_id="job_v3_schema",
        model_repo="nicosuter/Qwen3.8-27B-AWQ",
        model_family="qwen3_8",
        hardware_target="A100-80GB",
        quant_format="awq_compressed_tensors",
        kv_cache_dtype="auto",
        output_dir=tmp_path,
        modes=("cold_prefill", "warm_shared_prefix_rag"),
        cold_buckets=("8k",),
        warm_buckets=("8k",),
        cold_concurrencies=(1, 16),
        warm_concurrencies=(1, 16),
        run_index=2,
        tier_order="descending",
        max_requests_override=2,
        dry_run=True,
    )
    rec = run_worker_cell(cfg)
    assert rec.outcome == "COMPLETED"
    assert rec.tier_order == "descending"
    assert (tmp_path / "status" / "replicates" / "v3_schema_check_r2.json").is_file()

    rows = [
        RequestMeasurement.model_validate_json(ln)
        for ln in (tmp_path / "raw" / "v3_schema_check.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) > 0
    for r in rows:
        assert r.schema_version == "3.0.0"
        assert r.prompt_sha256 is not None and len(r.prompt_sha256) == 64
        assert r.dataset_seed == 42
        assert r.dataset_version == DATASET_VERSION
        assert r.tier_order == "descending"
        if r.mode == "warm_shared_prefix_rag":
            assert r.shared_prefix_sha256 is not None and len(r.shared_prefix_sha256) == 64
        else:
            assert r.shared_prefix_sha256 is None

    # Verify backward compatibility against actual V1 and V2 JSONL files if present in repo
    repo_root = Path(__file__).resolve().parent.parent
    for sample_path in (
        repo_root / "data" / "results" / "raw" / "qwen38_awq_ct_kv_auto_a100.jsonl",
        repo_root / "data" / "results_v2" / "raw" / "qwen38_v2_bf16_kv_auto_a100_80g.jsonl",
    ):
        if sample_path.is_file():
            first_line = sample_path.read_text(encoding="utf-8").splitlines()[0]
            parsed = RequestMeasurement.model_validate_json(first_line)
            assert parsed.experiment_id


def test_tier_order_counterbalancing_and_v3_schedules(tmp_path: Path):
    assert [tier_order_for_replicate(i) for i in (1, 2, 3)] == ["ascending", "descending", "shuffled"]

    concs = [1, 4, 8, 16, 32, 64]
    asc = order_concurrencies(concs, "ascending", seed=42, run_index=1)
    desc = order_concurrencies(concs, "descending", seed=42, run_index=2)
    shuf1 = order_concurrencies(concs, "shuffled", seed=42, run_index=3, experiment_id="expX", mode="cold_prefill", bucket="8k")
    shuf2 = order_concurrencies(concs, "shuffled", seed=42, run_index=3, experiment_id="expX", mode="cold_prefill", bucket="8k")
    assert asc == [1, 4, 8, 16, 32, 64]
    assert desc == [64, 32, 16, 8, 4, 1]
    assert shuf1 == shuf2  # deterministic
    assert sorted(shuf1) == concs
    assert shuf1 != asc and shuf1 != desc

    repo_root = Path(__file__).resolve().parent.parent
    shas = load_model_registry_shas(repo_root / "reports" / "model_registry.json")
    core_jobs, _ = build_v3_a100_80g_core_schedule(shas)
    gemma_jobs, _ = build_v3_a100_80g_16k_gemma_schedule(shas)
    native_jobs, _ = build_v3_native_fp8_schedule(shas, runtime_gpu="H100")

    assert len(core_jobs) == 3
    assert len(gemma_jobs) == 2
    assert len(native_jobs) == 2
    for j in (*core_jobs, *gemma_jobs, *native_jobs):
        for c in j.cells:
            assert c.replicates == 3
            assert c.tier_order_schedule == ("ascending", "descending", "shuffled")

    # Dry-run 1 core job and verify all 3 counterbalanced orders appear in raw JSONL
    orch = BenchmarkOrchestrator(output_dir=tmp_path / "v3_core", dry_run=True)
    recs = orch.run_job(core_jobs[0], max_requests_override=2)
    assert len(recs) == 3
    assert [r.tier_order for r in recs] == ["ascending", "descending", "shuffled"]
    rows = [
        RequestMeasurement.model_validate_json(ln)
        for ln in (tmp_path / "v3_core" / "raw" / "qwen38_v3_bf16_kv_auto_a100_80g.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert {r.tier_order for r in rows} == {"ascending", "descending", "shuffled"}


def test_hf_cache_snapshot_verification_and_enforced_lockfile(tmp_path: Path):
    expected_sha = "6918041e51da39125154efd3d987607c5d2bd287"
    fake_hf_home = tmp_path / "hf_cache"
    snap_dir = fake_hf_home / "hub" / "models--nicosuter--Qwen3.8-27B-AWQ" / "snapshots" / expected_sha
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (snap_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    refs_dir = fake_hf_home / "hub" / "models--nicosuter--Qwen3.8-27B-AWQ" / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "main").write_text(expected_sha, encoding="utf-8")

    ok_info = verify_hf_cache_snapshot("nicosuter/Qwen3.8-27B-AWQ", expected_sha, hf_home=fake_hf_home)
    assert ok_info["cache_verified"] is True
    assert ok_info["resolved_snapshot_sha"] == expected_sha
    assert ok_info["snapshot_has_config"] is True
    assert ok_info["snapshot_has_weights"] is True

    # Wrong expected SHA must fail closed (never rubber-stamped)
    bad_info = verify_hf_cache_snapshot("nicosuter/Qwen3.8-27B-AWQ", "0" * 40, hf_home=fake_hf_home)
    assert bad_info["cache_verified"] is False

    # Root lockfile must exist, pin vllm==0.35.0, and exclude editable local checkouts
    repo_root = Path(__file__).resolve().parent.parent
    lock_file = repo_root / "requirements-worker-lock.txt"
    assert lock_file.is_file()
    lock_lines = [ln.strip() for ln in lock_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(lock_lines) >= 150
    assert "vllm==0.35.0" in lock_lines
    assert not any(ln.startswith("-e ") or "file://" in ln for ln in lock_lines)
    assert "--constraint" in REMOTE_BOOTSTRAP_SCRIPT


def test_cluster_bootstrap_k3_active_vs_k2_suppressed():
    def _make_rep(run_idx: int, wall_sec: float, ttft_base: float, order: str) -> list[RequestMeasurement]:
        return [
            RequestMeasurement(
                experiment_id="exp_cluster",
                job_id="job_cluster",
                run_index=run_idx,
                tier_order=order,  # type: ignore[arg-type]
                model_repo="nicosuter/Qwen3.8-27B-AWQ",
                model_family="qwen3_8",
                hardware_target="A100-80GB",
                quant_format="awq_compressed_tensors",
                quant_implementation="compressed_tensors_int4_int8_marlin",
                kv_cache_dtype="auto",
                mode="warm_shared_prefix_rag",
                prefix_caching_enabled=True,
                context_bucket="8k",
                concurrency=64,
                prompt_id=f"p_r{run_idx}_{i}",
                prompt_sha256="a" * 64,
                shared_prefix_sha256="b" * 64,
                dataset_seed=42,
                dataset_version=DATASET_VERSION,
                request_index=i,
                tier_start_ts=1000.0,
                tier_end_ts=1000.0 + wall_sec,
                tier_wall_time_sec=wall_sec,
                ttft_ms=ttft_base + i * 2.0,
                tpot_ms=15.0 + i * 0.05,
                e2e_latency_ms=ttft_base + 1500.0 + i * 3.0,
                completion_tokens=100,
            )
            for i in range(20)
        ]

    # k=2 replicates -> cluster bootstrap MUST be suppressed with explicit reason, spread/CV still reported
    k2_rows = _make_rep(1, 4.0, 3200.0, "ascending") + _make_rep(2, 4.2, 3300.0, "descending")
    s_k2 = summarize_tiers(k2_rows, n_bootstrap=500, seed=42)[0]
    assert s_k2.request_level_ci is not None
    assert s_k2.request_level_ci["ttft_p50_ms"] is not None
    assert s_k2.cluster_bootstrap_ci is None
    assert s_k2.cluster_bootstrap_suppressed_reason is not None
    assert "k=2<3" in s_k2.cluster_bootstrap_suppressed_reason
    assert len(s_k2.replicate_metrics) == 2
    assert s_k2.replicate_goodput_spread_tok_s is not None and s_k2.replicate_goodput_spread_tok_s > 0
    assert s_k2.replicate_goodput_cv_pct is not None and s_k2.replicate_goodput_cv_pct > 0

    # k=3 replicates -> cluster bootstrap MUST be active with n_replicates=3
    k3_rows = k2_rows + _make_rep(3, 3.9, 3150.0, "shuffled")
    s_k3 = summarize_tiers(k3_rows, n_bootstrap=500, seed=42)[0]
    assert s_k3.cluster_bootstrap_suppressed_reason is None
    assert s_k3.cluster_bootstrap_ci is not None
    gp_ci = s_k3.cluster_bootstrap_ci["goodput_tok_per_sec"]
    assert gp_ci is not None
    assert gp_ci.n_replicates == 3
    assert gp_ci.ci_low <= gp_ci.estimate <= gp_ci.ci_high
    assert [rm.tier_order for rm in s_k3.replicate_metrics] == ["ascending", "descending", "shuffled"]


def test_kernel_profiler_parsers_and_fig5_rendering(tmp_path: Path):
    cmd = build_nsys_profile_command(["python", "-m", "vllm"], tmp_path / "out_prof")
    assert "--trace=cuda,nvtx" in cmd
    assert "--sample=none" in cmd
    assert "--cpuctxsw=none" in cmd
    assert "--stats=true" in cmd

    nsys_csv = """NOTICE: Generating CUDA GPU Kernel Summary
Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
52.4,524000000,2000,262000,260000,240000,300000,12000,vllm::fp8_kv_dequant_paged_attention_sm80
30.1,301000000,1500,200666,200000,190000,220000,8000,marlin::gptq_marlin_gemm_int4_bf16
17.5,175000000,1000,175000,174000,160000,190000,5000,fla_fused_recurrent_gated_delta_rule_fwd
"""
    parsed_nsys = parse_nsys_cuda_gpu_kern_sum_csv(nsys_csv)
    assert parsed_nsys["backend"] == "nsys"
    assert parsed_nsys["n_unique_kernels"] == 3
    assert round(parsed_nsys["total_cuda_kernel_ms"], 1) == 1000.0
    assert parsed_nsys["category_breakdown_pct"]["fp8_kv_cache_dequant_attn"] == 52.4
    assert parsed_nsys["category_breakdown_pct"]["marlin_dequant_gemm"] == 30.1
    assert parsed_nsys["category_breakdown_pct"]["mamba_linear_attn"] == 17.5

    # Test PyTorch profiler Chrome trace (.json.gz)
    trace_payload = {
        "traceEvents": [
            {"ph": "X", "cat": "kernel", "name": "nvjet_tst_256x128_bf16_gemm", "dur": 700000},
            {"ph": "X", "cat": "kernel", "name": "flash_fwd_kernel_bf16_hdim128", "dur": 200000},
            {"ph": "X", "cat": "kernel", "name": "vllm::rms_norm_kernel", "dur": 100000},
            {"ph": "X", "cat": "cpu_op", "name": "aten::linear", "dur": 9999999},  # ignored (CPU)
        ]
    }
    gz_path = tmp_path / "trace.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(trace_payload, f)
    parsed_torch = parse_torch_profiler_trace(gz_path)
    assert parsed_torch["backend"] == "torch_profiler"
    assert parsed_torch["total_cuda_kernel_ms"] == 1000.0
    assert parsed_torch["category_breakdown_pct"]["bf16_gemm_tensorcore"] == 70.0
    assert parsed_torch["category_breakdown_pct"]["attention_kv_auto"] == 20.0
    assert parsed_torch["category_breakdown_pct"]["elementwise_norm_rope"] == 10.0
    assert classify_cuda_kernel("marlin::gptq_marlin_gemm_int4") == "marlin_dequant_gemm"

    # End-to-end dry-run profiler + Figure 5 rendering
    summary_json = tmp_path / "kernel_profile_v3.json"
    out = run_kernel_profiling(tmp_path / "prof_out", summary_json, dry_run=True)
    assert out["is_dry_run"] is True
    assert len(out["profiles"]) == 4
    assert summary_json.is_file()
    assert summary_json.with_suffix(".csv").is_file()

    fig5 = plot_fig5_kernel_profiling(summary_json, tmp_path / "fig5.png")
    assert fig5.is_file()
    assert fig5.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_colab_v3_runner_resume_and_single_bucket_fig1(tmp_path: Path):
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.colab_v3_block1_core import main as block1_main

    drive_dir = tmp_path / "fake_drive" / "vllm_quant_v3"
    drive_dir.parent.mkdir(parents=True)
    local1 = tmp_path / "local1"

    # First run: executes all replicates in dry-run and flushes to fake_drive
    rc1 = block1_main(
        [
            "--local-dir",
            str(local1),
            "--drive-dir",
            str(drive_dir),
            "--dry-run",
            "--max-requests-override",
            "2",
            "--no-unassign",
        ]
    )
    assert rc1 == 0
    assert (drive_dir / "status" / "replicates" / "qwen38_v3_bf16_kv_auto_a100_80g_r3.json").is_file()

    # Second run on fresh local dir: MUST restore from drive_dir and skip all already-completed replicates
    from bench.orchestrator import build_v3_a100_80g_core_schedule
    from scripts._colab_v3_common import run_v3_jobs_resilient

    jobs, _ = build_v3_a100_80g_core_schedule()
    local2 = tmp_path / "local2"
    res2 = run_v3_jobs_resilient(
        jobs,
        repo_dir=Path(__file__).resolve().parent.parent,
        local_dir=local2,
        drive_dir=drive_dir,
        py_bin=Path(json.__file__).resolve().parent,  # unused because all skipped
        dry_run=True,
    )
    assert res2["completed"] == []
    assert res2["failed"] == []
    assert len(res2["skipped"]) == 15  # 5 cells x 3 replicates

    # Run full V3 analysis including kernel profile and verify single-bucket Fig 1 + Fig 5 render cleanly
    kp_json = tmp_path / "kp.json"
    run_kernel_profiling(tmp_path / "kp_out", kp_json, dry_run=True)
    analysis = run_analysis(
        results_dir=drive_dir,
        figures_dir=tmp_path / "figs_v3",
        summary_out=tmp_path / "summary_v3.json",
        n_bootstrap=200,
        seed=42,
        kernel_profile_path=kp_json,
    )
    assert len(analysis["figures"]) == 5
    for fig_path in analysis["figures"]:
        assert Path(fig_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_v3_g4_blackwell_schedule_block4_runner_and_fig4_live_comparison(tmp_path: Path):
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from bench.orchestrator import build_v3_g4_blackwell_schedule
    from scripts.colab_v3_block4_g4_blackwell import main as block4_main

    shas = load_model_registry_shas(repo_root / "reports" / "model_registry.json")
    g4_jobs, _ = build_v3_g4_blackwell_schedule(shas)
    assert len(g4_jobs) == 3
    all_cells = [c for j in g4_jobs for c in j.cells]
    assert len(all_cells) == 6
    assert all(c.replicates == 3 and c.tier_order_schedule == ("ascending", "descending", "shuffled") for c in all_cells)
    # Gemma 4 on G4 Blackwell 96 GB covers BOTH kv=auto and kv=fp8 at 8k & 16k
    gemma_cells = [c for c in all_cells if c.model_family == "gemma_4"]
    assert {c.kv_cache_dtype for c in gemma_cells} == {"auto", "fp8"}
    assert all(c.cold_buckets == ("8k", "16k") and c.warm_buckets == ("8k", "16k") for c in gemma_cells)

    # Combine A100-80GB FP8 (k=3) + G4 Blackwell FP8 (k=3) in one results dir to test Fig 4 side-by-side
    drive_dir = tmp_path / "fake_drive" / "vllm_quant_v3"
    drive_dir.parent.mkdir(parents=True)
    local_dir = tmp_path / "local_g4"

    # Run Block 4 dry-run with explicit Stage 2 authorization and explicit job scope
    rc = block4_main(
        [
            "--mode",
            "partial-bench",
            "--authorize-stage2",
            "--jobs",
            "job_v3_g4_qwen_fp8",
            "job_v3_g4_qwen_awq_ct",
            "job_v3_g4_gemma4_fp8",
            "--replicates",
            "3",
            "--context-buckets",
            "8k",
            "16k",
            "--concurrency",
            "1",
            "4",
            "8",
            "16",
            "32",
            "64",
            "--local-dir",
            str(local_dir),
            "--drive-dir",
            str(drive_dir),
            "--dry-run",
            "--max-requests-override",
            "2",
            "--no-unassign",
        ]
    )
    assert rc == 0
    g4_kp = drive_dir / "reports" / "kernel_profile_v3_g4.json"
    assert g4_kp.is_file()
    kp_data = json.loads(g4_kp.read_text(encoding="utf-8"))
    assert len(kp_data["profiles"]) == 2
    assert {p["profile_id"] for p in kp_data["profiles"]} == {
        "g4_warm_8k_c64_ct48_kv_auto",
        "g4_warm_8k_c64_ct48_kv_fp8",
    }

    # Also add A100-80GB FP8 Marlin (k=3) into the same drive_dir and verify Fig 4 renders with cluster CIs
    core_jobs, _ = build_v3_a100_80g_core_schedule(shas)
    a100_fp8_job = [j for j in core_jobs if j.job_id == "job_v3_core_qwen_fp8_a100_80g"][0]
    orch = BenchmarkOrchestrator(output_dir=drive_dir, dry_run=True)
    orch.run_job(a100_fp8_job, max_requests_override=2)

    analysis = run_analysis(
        results_dir=drive_dir,
        figures_dir=tmp_path / "figs_g4_vs_a100",
        summary_out=tmp_path / "summary_g4_vs_a100.json",
        n_bootstrap=200,
        seed=42,
        kernel_profile_path=g4_kp,
    )
    # Verify both G4 and A100-80GB FP8 tiers have active k=3 cluster_bootstrap_ci
    fp8_cold_8k = [
        t
        for t in analysis["tier_summaries"]
        if t["model_family"] == "qwen3_8"
        and t["quant_format"] == "fp8"
        and t["mode"] == "cold_prefill"
        and t["context_bucket"] == "8k"
    ]
    hw_targets = {t["hardware_target"] for t in fp8_cold_8k}
    assert any("G4" in h for h in hw_targets)
    assert any("A100" in h for h in hw_targets)
    assert all(t["cluster_bootstrap_ci"] is not None for t in fp8_cold_8k)
    assert Path(tmp_path / "figs_g4_vs_a100" / "fig4_g4_hw_fp8_vs_a100_sw_fp8.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

