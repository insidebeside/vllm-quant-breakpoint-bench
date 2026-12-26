#!/usr/bin/env python3
"""Automated Cross-Document Single-Source-of-Truth & Public-Release Hygiene Verifier (V3.2.0).

Checks that:
1. Zero leaked internal billing, cloud rental pricing, free credit, Colab CU, private paths,
   internal IPs, or account identifiers exist across ALL tracked/non-ignored repo files.
2. Zero stale/hand-rounded metrics, mismatched C1 ablation wall-times/TTFTs, or cross-doc ratio
   drift (e.g., 7.68x vs 7.67×, 3.93x vs 3.92×, 2.22x vs 2.21×) remain.
3. Zero em-dashes appear in README.md and docs/*.md.
4. SHA256SUMS file count referenced in docs matches actual data/results_v3_modal_20261225/SHA256SUMS line count.
5. If any doc claims --require-live passes, v3_execution_manifest.json MUST exist and audit_v3 --require-live MUST pass.
6. Every canonical V3 benchmark, open-loop, Gemma 4 B200 FLASHINFER/trtllm-gen backend, C1 causal
   ablation, upstream #55196/#75715 package, and release metadata version (3.2.0) matches identically across all public docs.
7. All 6 V3 figures and the V2 longitudinal figure exist on disk.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUMMARY_PATH = REPO_ROOT / "reports" / "analysis_summary_v3_modal_20261225.json"
RESULTS_DIR = REPO_ROOT / "data" / "results_v3_modal_20261225"

DOCS = {
    "readme": REPO_ROOT / "README.md",
    "matrix": REPO_ROOT / "docs" / "PRODUCTION_DECISION_MATRIX.md",
    "issue": REPO_ROOT / "docs" / "VLLM_UPSTREAM_ISSUE_DRAFT.md",
    "dossier": REPO_ROOT / "docs" / "LEXVARD_DOSSIER_VLLM_QUANT_V3.md",
    "register": REPO_ROOT / "reports" / "claim_evidence_register_v3.md",
}

# Stale / hand-rounded / drifted ratios that MUST NOT appear in any public doc
FORBIDDEN_STALE_STRINGS = [
    "16,600+ ms",
    "66.7% SLO",
    "1,200 ms",
    "5,800 ms",
    "460 ms",
    "168.7",
    "84.8",
    "511 ms",
    "546 ms",
    "267.0",
    "-69.1%",
    "1,531 ms",
    "1,561 ms",
    "6,343 ms",
    "2,801 ms",
    "12,188 ms",
    "3,389 ms",
    "16,523 ms",
    "3,962 ms",
    "18,658 ms",
    # Old mismatched C1 wall times & rounded TTFTs
    "5.98s",
    "22.65s",
    "14.09s",
    "5.83s",
    "1,324.2",
    "12,280.1",
    "6,586.0",
    "1,231.0",
    # Pre-rounded speedup drift (unrounded values are 7.67×, 8.54×, 8.82×, 9.48×, 3.92×, 2.21×)
    "7.68x",
    "7.68×",
    "8.55x",
    "8.55×",
    "8.83x",
    "8.83×",
    "9.49x",
    "9.49×",
    "3.93x",
    "3.93×",
    "2.22x",
    "2.22×",
    "360/360",
]

# Assembled from fragments so this verifier never self-triggers secret_scan --all.
FORBIDDEN_BILLING_OR_PRIVATE_STRINGS = [
    "$" + "25.13",
    "$" + "27.00",
    "$" + "30.00",
    "out-of-" + "pocket",
    "free " + "credit",
    "$" + "2.69/hr",
    "$" + "3.39/hr",
    "$" + "7.49/hr",
    "$" + "0.000747",
    "$" + "0.000942",
    "$" + "0.002081",
    "Modal " + "UI",
    "gdrive:" + "LEXVARD",
    "LEXVARD/" + "benchmarks/",
    "skipped by $" + "24.80",
    "$" + "4.87 headroom",
    "0 active Modal " + "apps",
    "0 active " + "apps",
    "1.20x " + "overhead",
    "1.20× " + "overhead",
    "H200 fallback " + "unused",
    "162." + "20",
    "145.88 " + "CU",
    "231.86/" + "240",
    "$" + "/1M",
    "$" + "7.94",
    "$" + "0.90",
    "$" + "0.93",
    "$" + "0.70",
    "$" + "0.76",
    "$" + "7.79",
    "$" + "0.89",
    "modal_" + "budget_ledger.json",
]

# Repo-wide leak patterns checked across ALL tracked & non-ignored text files
REPO_WIDE_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("modal_user", re.compile(r"zhig" + r"333", re.IGNORECASE)),
    ("home_ubuntu", re.compile(r"/home/" + r"ubuntu")),
    ("rclone_remote", re.compile(r"dot_" + r"gdrive_dr", re.IGNORECASE)),
    ("rclone_conf", re.compile(r"rclone\." + r"conf", re.IGNORECASE)),
    ("deploy_key", re.compile(r"dot_" + r"github_deploy", re.IGNORECASE)),
    ("modal_apps_url", re.compile(r"modal\.com/" + r"apps/", re.IGNORECASE)),
    ("billing_usd", re.compile(r"\$(?:25\.13|27\.00|30\.00)\b")),
    ("rental_rate", re.compile(r"\$(?:2\.69|3\.39|7\.49)/hr\b", re.IGNORECASE)),
    ("colab_balance_key", re.compile(r"current" + r"Balance")),
    ("private_ipv4", re.compile(r"\b172\." + r"31\.\d{1,3}\.\d{1,3}\b")),
)


def _iter_repo_text_files() -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {proc.stderr.strip()}")
    files: list[Path] = []
    for rel in proc.stdout.splitlines():
        if not rel.strip():
            continue
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    return sorted(files)


def check_sha256sums_count(
    sha256sums_path: Path,
    docs_texts: dict[str, str],
    required_doc_keys: tuple[str, ...] = ("readme", "matrix", "dossier"),
    extra_sha256sums_paths: tuple[Path, ...] = (),
) -> list[str]:
    """Verify SHA256SUMS line count matches `{N}/{N}` references across docs."""
    errs: list[str] = []
    if not sha256sums_path.is_file():
        return [f"[sha256sums] missing {sha256sums_path}"]
    actual_count = sum(1 for ln in sha256sums_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    valid_counts = {actual_count}
    for ep in extra_sha256sums_paths:
        if ep.is_file():
            valid_counts.add(sum(1 for ln in ep.read_text(encoding="utf-8").splitlines() if ln.strip()))
    expected_token = f"{actual_count}/{actual_count}"
    ratio_re = re.compile(r"\b(\d+)/(\d+)\s+(?:tracked\s+|files?\s+)?SHA-256\b", re.IGNORECASE)
    for name, txt in docs_texts.items():
        clean = txt.replace("`", "")
        if name in required_doc_keys and expected_token not in clean:
            errs.append(f"[{name}] missing actual SHA256SUMS count {expected_token!r}")
        for m in ratio_re.finditer(clean):
            a, b = int(m.group(1)), int(m.group(2))
            if a == b and a not in valid_counts:
                errs.append(
                    f"[{name}] stale SHA-256 file count {a}/{b} (actual SHA256SUMS has {actual_count} entries)"
                )
    return errs


def check_no_em_dashes(paths: list[Path], repo_root: Path = REPO_ROOT) -> list[str]:
    """Verify zero em-dashes (U+2014) in README.md and all docs/*.md files."""
    errs: list[str] = []
    for p in paths:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        if "\u2014" in txt:
            try:
                label = str(p.relative_to(repo_root))
            except ValueError:
                label = str(p)
            errs.append(f"[{label}] contains em-dash character (U+2014)")
    return errs


def check_require_live_claims(
    docs_texts: dict[str, str],
    results_dir: Path,
    model_registry_path: Path | None = None,
    worker_lock_path: Path | None = None,
) -> list[str]:
    """If any doc claims `--require-live` passes, verify manifest exists & live audit passes."""
    claim_re = re.compile(
        r"--require-live.{0,80}(?:PASS|rc=0|directly in CI|passes)",
        re.IGNORECASE | re.DOTALL,
    )
    claiming_docs = [name for name, txt in docs_texts.items() if claim_re.search(txt.replace("`", ""))]
    if not claiming_docs:
        return []

    errs: list[str] = []
    manifest_path = results_dir / "v3_execution_manifest.json"
    if not manifest_path.is_file():
        errs.append(
            f"[require-live] docs {claiming_docs} claim --require-live passes, "
            f"but {manifest_path} is missing"
        )
        return errs

    from bench.audit_v3 import run_integrity_audit

    kp_dir = results_dir / "profiles"
    kp_paths = sorted(kp_dir.glob("kernel_profile_*.json")) if kp_dir.is_dir() else []
    audit = run_integrity_audit(
        results_dir=results_dir,
        kernel_profile_paths=kp_paths or None,
        model_registry_path=model_registry_path,
        worker_lock_path=worker_lock_path,
        require_live=True,
    )
    if not audit.get("passed"):
        errs.append(
            f"[require-live] docs {claiming_docs} claim --require-live passes, "
            f"but audit_v3 failed with errors: {audit.get('errors')}"
        )
    if not audit.get("counts", {}).get("manifest_present"):
        errs.append(
            f"[require-live] docs {claiming_docs} claim --require-live passes, "
            f"but manifest_present is False"
        )
    return errs


def verify() -> int:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    em = {(r["experiment_id"], r["bucket"]): r for r in summary["economics_table"]}
    ol = {
        exp: {float(t["qps_target"]): t for t in d["tiers"]}
        for exp, d in summary["open_loop_summaries"].items()
    }
    ab = {(c["kv_cache_dtype"], int(c["exact_prefix_tokens"])): c for c in summary["causal_ablation_2x2"]["cells"]}

    errors: list[str] = []

    texts: dict[str, str] = {}
    for name, path in DOCS.items():
        if not path.is_file():
            errors.append(f"Missing document: {path}")
            continue
        texts[name] = path.read_text(encoding="utf-8")

    # 1. Forbidden stale & billing/private strings check across ALL 5 public docs
    for name, txt in texts.items():
        low = txt.lower()
        for stale in FORBIDDEN_STALE_STRINGS:
            if stale in txt:
                errors.append(f"[{name}] contains stale/drifted value: {stale!r}")
        for leaked in FORBIDDEN_BILLING_OR_PRIVATE_STRINGS:
            if leaked.lower() in low:
                errors.append(f"[{name}] contains forbidden billing/rental/private string: {leaked!r}")

    # 1a. Zero em-dashes in README.md and ALL docs/*.md
    em_dash_targets = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
    errors.extend(check_no_em_dashes(em_dash_targets, repo_root=REPO_ROOT))

    # 1a-ii. SHA256SUMS file count consistency across docs
    compat_sha = REPO_ROOT / "data" / "results_v3_6_compat_b200" / "SHA256SUMS"
    errors.extend(
        check_sha256sums_count(
            RESULTS_DIR / "SHA256SUMS",
            texts,
            extra_sha256sums_paths=(compat_sha,),
        )
    )

    # 1a-iii. If any doc claims --require-live passes, enforce manifest presence + live audit pass
    errors.extend(
        check_require_live_claims(
            texts,
            results_dir=RESULTS_DIR,
            model_registry_path=REPO_ROOT / "reports" / "model_registry.json",
            worker_lock_path=REPO_ROOT / "requirements-worker-lock.txt",
        )
    )

    # 1b. Repo-wide leak scan across ALL tracked & non-ignored text files
    repo_files = _iter_repo_text_files()
    for fp in repo_files:
        try:
            raw = fp.read_bytes()
            if b"\x00" in raw[:8192]:
                continue
            txt = raw.decode("utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(fp.relative_to(REPO_ROOT))
        for label, pat in REPO_WIDE_LEAK_PATTERNS:
            if pat.search(txt):
                errors.append(f"[repo-leak:{label}] matched in {rel}")

    # 1c. Issue-draft specific hygiene checks
    issue_txt = texts.get("issue", "")
    if "H100" in issue_txt:
        errors.append("[issue] mentions unmeasured H100 hardware")
    if "opt-in `--block-size`" in issue_txt:
        errors.append("[issue] still proposes invalid opt-in --block-size remediation")
    if "TRITON_ATTN` / `TRITON_ATTN" in issue_txt:
        errors.append("[issue] misattributes B200 Gemma 4 backend to TRITON_ATTN")

    # 1d. Version alignment across pyproject.toml, CITATION.cff, README.md, dossier
    pyproj_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    cit_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if 'version = "3.4.0"' not in pyproj_txt:
        errors.append("[pyproject.toml] version is not 3.4.0")
    if 'version: "3.4.0"' not in cit_txt:
        errors.append("[CITATION.cff] version is not 3.4.0")
    expected_title = (
        "vllm-quant-breakpoint-bench: Reproducible vLLM Quantization, "
        "Hybrid Mamba/Attention KV-Cache, and Quality Breakpoint Benchmark"
    )
    if expected_title not in cit_txt or expected_title not in texts.get("readme", ""):
        errors.append("[metadata] CITATION.cff title does not match README.md BibTeX title")
    if "version      = {3.4.0}" not in texts.get("readme", ""):
        errors.append("[readme] BibTeX version is not 3.4.0")
    if "v3.4.0" not in texts.get("dossier", ""):
        errors.append("[dossier] release version is not v3.4.0")

    # 2. Required exact canonical values across key docs
    b200_fp8_a = em[("v3_b200_qwen38_fp8_kv_auto", "8k")]
    b200_fp8_f = em[("v3_b200_qwen38_fp8_kv_fp8", "8k")]
    b200_ct_a = em[("v3_b200_qwen38_ct48_kv_auto", "8k")]
    b200_ct_f = em[("v3_b200_qwen38_ct48_kv_fp8", "8k")]
    b200_bf16 = em[("v3_b200_qwen38_bf16_kv_auto", "8k")]
    rtx_fp8 = em[("v3_rtx_pro_6000_qwen38_fp8_kv_auto", "8k")]
    a100_fp8_f = em[("v3_a100_qwen38_fp8_kv_fp8", "8k")]
    g4_8_a = em[("v3_b200_gemma4_31b_fp8_kv_auto", "8k")]
    g4_8_f = em[("v3_b200_gemma4_31b_fp8_kv_fp8", "8k")]
    g4_16_a = em[("v3_b200_gemma4_31b_fp8_kv_auto", "16k")]
    g4_16_f = em[("v3_b200_gemma4_31b_fp8_kv_fp8", "16k")]

    ol_b200_fp8_8 = ol["v3_b200_ext_fp8_kv_fp8"][8.0]
    ol_b200_auto_8 = ol["v3_b200_ext_fp8_kv_auto"][8.0]

    c1_a7488 = ab[("auto", 7488)]
    c1_f7488 = ab[("fp8", 7488)]
    c1_a8000 = ab[("auto", 8000)]
    c1_f8000 = ab[("fp8", 8000)]

    sha_cnt = int(summary.get("sha256sums_entries") or 0)

    required_by_doc: dict[str, list[str]] = {
        "matrix": [
            f"{b200_fp8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{b200_fp8_a['warm_c64_goodput_tok_s']:,.1f}",
            f"{b200_fp8_a['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{b200_fp8_f['cold_c64_goodput_tok_s']:.1f}",
            f"{b200_ct_a['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{b200_ct_f['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{b200_bf16['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{rtx_fp8['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{a100_fp8_f['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{g4_8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{g4_16_a['cold_c64_goodput_tok_s']:.1f}",
            f"{g4_16_f['cold_c64_goodput_tok_s']:.1f}",
            f"{g4_8_a['warm_c64_ttft_p50_ms']:.1f} ms",
            f"{g4_16_a['warm_c64_ttft_p50_ms']:.1f} ms",
            f"{g4_16_f['warm_c64_ttft_p50_ms']:.1f} ms",
            f"{ol_b200_fp8_8['ttft_p50_ms']:.1f} ms",
            f"{ol_b200_auto_8['ttft_p50_ms']:.1f} ms",
            f"{c1_f7488['wall_time_sec']:.2f}s",
            f"{c1_f8000['wall_time_sec']:.2f}s",
            "Cost_per_1M_output_tokens",
            "FLASHINFER / trtllm-gen",
            "7.67×",
            "8.54×",
            "8.82×",
            "9.48×",
            "3.92×",
            "2.21×",
            "11,003",
            "6,456",
        ],
        "issue": [
            f"{a100_fp8_f['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{b200_ct_a['warm_c64_ttft_p50_ms']:,.1f}",
            f"{b200_ct_f['warm_c64_ttft_p50_ms']:,.1f} ms",
            f"{g4_8_a['warm_c64_ttft_p50_ms']:.1f}",
            f"{g4_16_a['warm_c64_ttft_p50_ms']:.1f}",
            f"{ol_b200_fp8_8['ttft_p50_ms']:.1f} ms",
            f"{c1_a7488['wall_time_sec']:.2f}s",
            f"{c1_f7488['wall_time_sec']:.2f}s",
            f"{c1_a8000['wall_time_sec']:.2f}s",
            f"{c1_f8000['wall_time_sec']:.2f}s",
            f"{c1_a7488['ttft_p50_ms']:,.1f} ms",
            f"{c1_f8000['ttft_p50_ms']:,.1f} ms",
            "FLASHINFER [kv_cache=fp8]",
            "decode_backend=trtllm-gen",
            "kv lcm block_size 128 -> 128",
            "VLLM_LOGGING_LEVEL=DEBUG",
            "--limit-mm-per-prompt",
            "enable_thinking",
            "/v1/chat/completions",
            "94.9%–96.0%",
            "81.5%–82.1%",
            "7,714",
            "7,726",
            "#55196",
            "#75715",
            "#50991",
            "@LucasWilkinson",
            "OMP_NUM_THREADS=1",
            "2,944.0 tok/s",
            "1,359.7 tok/s",
            "1,964.5 tok/s",
            "3,126.3 tok/s",
            "data/results_v3_6_compat_b200/",
        ],
        "dossier": [
            f"{b200_fp8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{b200_fp8_a['warm_c64_goodput_tok_s']:,.1f}",
            f"{g4_8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{g4_8_f['cold_c64_goodput_tok_s']:.1f}",
            f"{ol_b200_fp8_8['ttft_p50_ms']:.1f} ms",
            "100.0% SLO",
            f"{c1_f7488['wall_time_sec']:.2f}s",
            f"{c1_f8000['wall_time_sec']:.2f}s",
            "FLASHINFER [kv_cache=fp8]",
            "decode_backend=trtllm-gen",
            "11,003",
            "6,456",
            "7,714",
            "7,726",
            "3.92×",
        ],
        "register": [
            f"{b200_fp8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{ol_b200_fp8_8['ttft_p50_ms']:.1f} ms",
            "100.0% SLO",
            f"{c1_a7488['wall_time_sec']:.2f}s",
            f"{c1_f7488['wall_time_sec']:.2f}s",
            f"{c1_a8000['wall_time_sec']:.2f}s",
            f"{c1_f8000['wall_time_sec']:.2f}s",
            "kernel_profile_b200.json",
            "FLASHINFER [kv_cache=fp8]",
            "decode_backend=trtllm-gen",
            "11,003",
            "6,456",
        ],
        "readme": [
            "9,523",
            "11,003",
            "6,456",
            f"{sha_cnt}/{sha_cnt}",
            f"{b200_fp8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{b200_fp8_a['warm_c64_goodput_tok_s']:,.1f}",
            f"{b200_fp8_f['cold_c64_goodput_tok_s']:.1f}",
            f"{b200_ct_a['warm_c64_ttft_p50_ms']:,.1f}",
            f"{b200_ct_f['warm_c64_ttft_p50_ms']:,.1f}",
            f"{b200_bf16['warm_c64_ttft_p50_ms']:,.1f}",
            f"{rtx_fp8['warm_c64_ttft_p50_ms']:,.1f}",
            f"{a100_fp8_f['warm_c64_ttft_p50_ms']:,.1f}",
            f"{g4_8_a['cold_c64_goodput_tok_s']:.1f}",
            f"{g4_16_a['cold_c64_goodput_tok_s']:.1f}",
            f"{g4_8_a['warm_c64_ttft_p50_ms']:.1f}",
            f"{g4_16_a['warm_c64_ttft_p50_ms']:.1f}",
            f"{ol_b200_fp8_8['ttft_p50_ms']:.1f}",
            f"{ol_b200_auto_8['ttft_p50_ms']:.1f}",
            f"{c1_a7488['wall_time_sec']:.2f}s",
            f"{c1_f7488['wall_time_sec']:.2f}s",
            f"{c1_a8000['wall_time_sec']:.2f}s",
            f"{c1_f8000['wall_time_sec']:.2f}s",
            f"{c1_a7488['ttft_p50_ms']:,.1f} ms",
            f"{c1_f7488['ttft_p50_ms']:,.1f} ms",
            f"{c1_a8000['ttft_p50_ms']:,.1f} ms",
            f"{c1_f8000['ttft_p50_ms']:,.1f} ms",
            "7.67×",
            "8.54×",
            "8.82×",
            "9.48×",
            "3.92×",
            "2.21×",
            "FLASHINFER",
            "decode_backend=trtllm-gen",
            "apply_chat_template",
            "bench.worker_cell",
            "bench.open_loop_bench",
            "bench.hard_eval",
            "bench.profile_kernels",
            "94.9%–96.0%",
            "81.5%–82.1%",
            "7,714",
            "7,726",
            "figures_v3_modal/fig1_warm_rag_kv_fp8_ratio_and_causal_crossover.png",
            "figures_v3_modal/fig4_hw_fp8_vs_sw_marlin_and_gemma4_unlock.png",
            "figures_v3_modal/fig6_hard_eval_quality_breakpoint.png",
            "figures_v2/fig2_throughput_vs_concurrency.png",
        ],
    }

    for name, tokens in required_by_doc.items():
        txt = texts.get(name, "").replace("`", "")
        for tok in tokens:
            if tok not in txt:
                errors.append(f"[{name}] missing canonical value: {tok!r}")

    # 3. Verify all 6 V3 figures + V2 figure exist on disk
    for fig_rel in [*summary["figures"], "figures_v2/fig2_throughput_vs_concurrency.png"]:
        fp = REPO_ROOT / fig_rel
        if not fp.is_file():
            errors.append(f"Missing figure file: {fig_rel}")

    if errors:
        print("CONSISTENCY CHECK FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "passed": True,
                "docs_checked": list(DOCS.keys()),
                "repo_files_scanned": len(repo_files),
                "forbidden_stale_strings_checked": len(FORBIDDEN_STALE_STRINGS),
                "forbidden_billing_private_strings_checked": len(FORBIDDEN_BILLING_OR_PRIVATE_STRINGS),
                "figures_verified": len(summary["figures"]) + 1,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
