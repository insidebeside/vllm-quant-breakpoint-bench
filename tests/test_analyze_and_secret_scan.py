"""Unit tests for bootstrap analysis, non-pooling, 4 PNG figures, and fail-closed secret scan."""

from __future__ import annotations

from pathlib import Path

from bench.analyze import bootstrap_percentile_ci, run_analysis
from bench.orchestrator import BenchmarkOrchestrator, default_job_schedule
from bench.secret_scan import scan_paths, scan_text


def test_bootstrap_percentile_ci_reproducible_and_bounded():
    vals = [100.0, 105.0, 110.0, 120.0, 130.0, 140.0, 160.0, 200.0]
    ci1 = bootstrap_percentile_ci(vals, 50, n_bootstrap=2000, seed=42)
    ci2 = bootstrap_percentile_ci(vals, 50, n_bootstrap=2000, seed=42)
    assert ci1 is not None and ci2 is not None
    assert ci1 == ci2
    assert ci1.n_bootstrap == 2000
    assert ci1.n_samples == len(vals)
    assert ci1.ci_low <= ci1.estimate <= ci1.ci_high


def test_end_to_end_dry_run_and_four_png_figures(tmp_path: Path):
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    summary_out = tmp_path / "analysis_summary.json"

    orch = BenchmarkOrchestrator(output_dir=results_dir, dry_run=True, go_confirmed=False)
    schedule = default_job_schedule()
    for job in schedule:
        orch.run_job(
            job,
            max_requests_override=4,
            simulate_unsupported_ids={"gemma4_fp8_kv_fp8_g4"},
        )

    out = run_analysis(
        results_dir=results_dir,
        figures_dir=figures_dir,
        summary_out=summary_out,
        n_bootstrap=2000,
        seed=42,
    )
    assert out["is_dry_run"] is True
    assert len(out["unsupported_configs"]) == 1
    assert out["unsupported_configs"][0]["experiment_id"] == "gemma4_fp8_kv_fp8_g4"

    # Anti-pooling check: every TierSummary has a single explicit context_bucket
    buckets_seen = {t["context_bucket"] for t in out["tier_summaries"]}
    assert buckets_seen == {"2k", "8k", "16k"}

    # Check BF16 accuracy delta computed for quantized G4 tiers
    deltas = [
        t["exact_arg_delta_vs_bf16"]
        for t in out["tier_summaries"]
        if t["quant_format"] != "bf16" and t["hardware_target"] == "G4"
    ]
    assert any(d is not None for d in deltas)

    # All 4 PNG figures exist and start with PNG signature
    expected_figs = [
        "fig1_ttft_vs_concurrency.png",
        "fig2_throughput_vs_concurrency.png",
        "fig3_quant_kv_memory_perf_quality.png",
        "fig4_g4_hw_fp8_vs_a100_sw_fp8.png",
    ]
    for name in expected_figs:
        p = figures_dir / name
        assert p.exists(), f"Missing figure {name}"
        header = p.read_bytes()[:8]
        assert header == b"\x89PNG\r\n\x1a\n"


def test_secret_scanner_blocks_all_forbidden_patterns(tmp_path: Path):
    # Construct synthetic test strings dynamically so test source never contains literal token prefixes
    samples = [
        ("HF_TOKEN", "hf" + "_" + "A" * 24),
        ("GITHUB_PAT_CLASSIC", "ghp" + "_" + "B" * 24),
        ("GITHUB_PAT_FINE_GRAINED", "github" + "_pat_" + "C" * 24),
        ("GOOGLE_OAUTH_ACCESS_TOKEN", "ya29" + "." + "D" * 24),
        ("MODAL_TOKEN", "ak" + "-" + "E" * 20),
        ("PRIVATE_KEY_HEADER", "-----BEGIN " + "RSA PRIVATE KEY-----"),
        ("CREDENTIAL_URL", "https://user:" + "pass123" + "@github.com/org/repo.git"),
        ("LEAKED_MODAL_USER", "https://modal.com/" + "apps/" + "zhig" + "333/main"),
        ("LEAKED_MODAL_APP_URL", "https://modal.com/" + "apps/example/main"),
        ("LEAKED_HOME_PATH", "/home/" + "ubuntu/work/repo"),
        ("LEAKED_RCLONE_REMOTE", "dot_" + "gdrive_dr:bucket"),
        ("LEAKED_RCLONE_CONF", "/etc/backup/rclone." + "conf"),
        ("LEAKED_DEPLOY_KEY", "~/.ssh/dot_" + "github_deploy_ed25519"),
        ("LEAKED_BILLING_AMOUNT", "reconciled $" + "25.13 spent"),
        ("LEAKED_RENTAL_RATE", "rate $" + "7.49/hr"),
        ("LEAKED_COLAB_BALANCE_KEY", '{"current' + 'Balance": 12.3}'),
        ("LEAKED_PRIVATE_IPV4", "host 172." + "31.10.22"),
    ]
    for expected_rule, line in samples:
        findings = scan_text(line, "synthetic.txt")
        assert any(f.rule_id == expected_rule for f in findings), f"Missed {expected_rule}"

    clean_file = tmp_path / "clean.py"
    clean_file.write_text("x = 42\nprint('hello world')\n", encoding="utf-8")
    assert scan_paths([clean_file]) == []
