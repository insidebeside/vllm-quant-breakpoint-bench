# LEXVARD Engineering Research Dossier (V3)
## vLLM `0.35.0` Quantization Breakpoints, Hybrid Mamba/Attention Prefix-Cache Fragmentation & Triple-Architecture FP8 Performance

**Organization:** LEXVARD Engineering Research  
**Repository:** `vllm-quant-breakpoint-bench` (release `v3.4.0`)  
**Canonical Audited Dataset:** `data/results_v3_modal_20261225/` (includes sanitized `v3_execution_manifest.json` with cloud billing & local host paths stripped, all 3 hardware probes, all 4 worker locks, 10 profiling server logs, and `profiles/RAW_TRACES_SHA256SUMS.txt` anchoring 30 raw `.pt.trace.json.gz` traces published as `v3_modal_20261225_cuda_traces.tar` on the GitHub Release; `4,976 / 4,976` closed-loop V3 completions, `0` errors; `6,456` total V3 live completions including `720` Open-Loop + `504` Hard Eval + `256` `C1` causal ablation; `9,523` closed-loop / `11,003` total validated live completions across V1 + V2 + V3; `bench/audit_v3.py --require-live` **PASSED `rc=0` in CI**, `0` errors, `0` warnings, `manifest_present: true`; `289/289` SHA-256 verified)  
**Single Source of Truth:** [reports/analysis_summary_v3_modal_20261225.json](../reports/analysis_summary_v3_modal_20261225.json) (direct wall-time goodput; pooled request-level TTFT/TPOT p50 across `64 × k` non-warmup completions; per-suite `max_tokens`: `256` closed-loop, `128` open-loop/`C1`, `384` hard-eval, `64` kernel-profile, `32` smoke)  
**PDF Dossier:** [LEXVARD_vLLM_Quant_Breakpoint_Dossier_V3.pdf](LEXVARD_vLLM_Quant_Breakpoint_Dossier_V3.pdf)

---

## 1. Executive Summary

This investigation resolves the root cause of a severe **`-68.6%` Warm Shared-Prefix RAG goodput collapse** under `kv_cache_dtype="fp8"` originally observed on `A100-SXM4-80GB` (V2), verifies native hardware FP8 W8A8 execution across **three GPU architectures on an identical pinned software stack (`vllm==0.35.0`, zero software confound)**, unlocks **Gemma 4-31B-FP8** past both V1 40 GB walls, validates serving behavior via **open-loop Poisson QPS SLO curves** and a **72-prompt hard quality breakpoint suite**, and provides a vendor-neutral hardware efficiency and TCO break-even model.

### Headline Scientific & Engineering Discoveries

1. **Upstream vLLM Root Cause (`platforms/interface.py:1206`):** Worker-level PyTorch CUDA traces falsified the naive "SM80 FP8 KV dequantization overhead" hypothesis. On hybrid Mamba/Attention models (`Qwen3.8-27B`: 48 linear-attention + 16 full-attention layers, `mamba_ssm_dtype="float32"`), halving KV element width via `kv_cache_dtype="fp8"` forces vLLM's page-size aligner to **double the attention block size from `832` -> `1,600` tokens**. On V3 `8k` Warm Shared-Prefix RAG prompts (byte-0 nonce medians `7,714` Cold / `7,726` Warm tokens), prefix cache hit rate drops from **`95.4%` -> `81.5%` (-13.9 pp)** in isolated Level 4 `c=64` logs (`94.9%–96.0%` vs `81.5%–82.1%` across Level 3 multi-tier cumulative logs), forcing **`~4.0×` more uncached tokens** to be re-prefilled through all 64 layers.
   - **`A100 80GB PCIe` (SM 8.0):** All 3 weight formats collapse identically: `BF16` (`495.4 -> 174.8 tok/s`, **`-64.7%`**, TTFT `2,690.1 -> 13,721.2 ms`), `CT-INT4/8` (`534.8 -> 156.0 tok/s`, **`-70.8%`**, TTFT `3,451.3 -> 16,477.3 ms`), and `FP8 Marlin` (`472.9 -> 139.3 tok/s`, **`-70.5%`**, TTFT `3,766.8 -> 18,537.1 ms`). Worker traces show `marlin::Marlin` linear GEMMs accounting for **`82.7%`** (`+21,093.17 ms`) of the A100 `CT-INT4/8` CUDA slowdown (`+25,519.02 ms`).
   - **`NVIDIA B200` (180 GB HBM3e, SM 10.0), Zero Backend Confound:** Both `kv=auto` and `kv=fp8` dispatch the **exact same `FLASHINFER` backend** on SM 10.0. Yet `FP8 W8A8` still collapses **`-52.5%`** (`2,321.6 -> 1,102.8 tok/s`, TTFT `493.3 -> 2,599.0 ms`) and `CT-INT4/8` collapses **`-70.6%`** (`1,402.9 -> 413.0 tok/s`, TTFT `2,251.2 -> 8,774.7 ms`). Worker CUDA traces prove **Decode GEMMs are actually `1.9%–2.0%` faster** under `kv=fp8` (`736.3 -> 722.4 ms` FP8; `313.8 -> 307.5 ms` Marlin), while Prefill `cutlass_3x_gemm_fp8_blockwise` explodes **`6.0×`** (`383.9 -> 2,297.6 ms`, `72.5%` of total delta) and Prefill Marlin adds `+9,138.3 ms` (`94.9%` of total delta; `88.78%` of total CUDA time vs `1.57%` FlashInfer FP8 Attention).
2. **2×2 Double-Dissociation Causal Proof (`C1`):** On A100 PCIe `CT-INT4/8` (`c=64`, `n=64`, `max_tokens=128`), shifting the shared prefix by just **`+512` tokens (`7,488 = 9×832` -> `8,000 = 5×1,600`)** flips the winner completely (note: `C1` executed both prefix cells sequentially per server, so post-`8,000` hit rates `94.4%` auto / `90.8%` fp8 are cumulative two-cell running averages):
   - `kv=fp8` jumps **`3.89×` (`247.5 -> 962.6 tok/s`, TTFT `12,279.9 -> 1,231.4 ms` = `10.0×` lower, wall `28.77s -> 7.24s`)** and **beats aligned `kv=auto` (`938.7 tok/s`) by `+2.5%`**.
   - `kv=auto` simultaneously collapses **`-57.6%` (`938.7 -> 398.1 tok/s`, TTFT `1,323.9 -> 6,586.3 ms`, wall `7.88s -> 18.45s`)** because `8,000 mod 832 = 512` uncached prefix tokens.
3. **Pure-Attention Non-Mamba Control & Gemma 4-31B-FP8 Double-Wall Unlock (`B3`):** On the exact same B200 SM 10.0 GPU (with `--limit-mm-per-prompt '{"image": 0, "video": 0}'`), `LargitData/gemma-4-31b-it-fp8` runs **`FLASHINFER` / `FLASHINFER [kv_cache=fp8]` (`decode_backend=trtllm-gen`, `kv cache group sizes (64..128)`, `kv lcm block_size 128 -> 128`)**, breaking both V1 A100-40GB walls (KV-OOM above `3,392` tokens and V1 SM80 `TRITON_ATTN` `fp8e4nv` rejection on `global_head_dim=512`) and **GAINING `+18.8%` Warm `8k` (`2,494.2 -> 2,963.1 tok/s`, `18.46 tok/s/GiB`, `10.67M tok/GPU-hr`) and `+34.4%` Warm `16k` (`2,047.3 -> 2,751.8 tok/s`, `17.00 tok/s/GiB`, `9.91M tok/GPU-hr`)** (plus `+11.4%` Cold `8k`: `214.9 -> 239.4` and `+11.4%` Cold `16k`: `113.5 -> 126.4`).
4. **Triple-Architecture Native HW FP8 W8A8 Verification & Roofline Inversion:** Under `VLLM_STRICT_QUANT_SCHEME=1`, both `B200` (`71.4%` `cutlass_3x_gemm_fp8_blockwise`) and `RTX PRO 6000` (`81.7%` `cutlass_3x_gemm_fp8_blockwise`) pass `W8A8_SMOKE_PASS` with zero Marlin fallback, while A100 SM80 rejects strict mode and falls back to `79.45%` `marlin::Marlin` W8A16.
   - `Qwen3.8-27B-FP8 kv=auto`: `B200` (`k=3`, cluster-bootstrap CI `[2,301.4, 2,337.5]`) beats A100 Marlin by **`9.36×` Cold (`262.2` vs `28.0 tok/s`)** and **`4.91×` Warm (`2,321.6` vs `472.9 tok/s`, `14.36 tok/s/GiB`, `8.36M tok/GPU-hr`)**.
   - `RTX PRO 6000` (96GB, SM 12.0) delivers `109.9` Cold (`3.92×` A100) and `1,015.4` Warm (`2.15×` A100, `11.58 tok/s/GiB`, `3.66M tok/GPU-hr`), breaking even with `B200` on Warm RAG at `<= 43.7%` of `B200` hourly TCO.
   - **Roofline Inversion:** On A100 SM80, `CT-INT4/8` wins Warm RAG (`534.8 tok/s`); on B200 SM100, `CT-INT4/8` is an anti-pattern (`80.3` Cold / `1,402.9` Warm) outperformed by native `FP8 W8A8` (`3.27×` Cold, `1.65×` Warm) and `BF16` (`247.2` Cold / `2,387.3` Warm).
5. **External Validity (`A4` & `B4`):**
   - **Open-Loop Poisson QPS (`TTFT<=2s & TPOT<=50ms`, `n=24/QPS`, `p99` suppressed when `n < 50`):** On A100, `CT-INT4/8 kv=auto` holds `100.0%` SLO through `8.0 QPS` (`294.5 ms` TTFT), whereas `kv=fp8` collapses to `0.0%` at `>= 2.0 QPS` (`4,250.8 ms` TTFT @ 8 QPS, **`16×` capacity loss**). On B200, `FP8 W8A8 kv=auto` holds `100.0%` SLO through `8.0 QPS` at **`44.3 ms` TTFT p50** (`8.1×` below A100 Marlin's `360.4 ms`), while `B200 FP8 W8A8 kv=fp8` also holds `100.0%` SLO through `8.0 QPS` (`24/24` compliant) but incurs **`2.31×` higher TTFT p50 (`102.3 ms`)** and **`1.60×` higher TPOT p50 (`15.8` vs `9.9 ms`)**.
   - **72-Prompt Hard Quality Breakpoint Suite (`504` completions, `max_tokens=384`):** All 7 live A100 + B200 configs score **`48/72 = 66.7%`** (`95%` Clopper-Pearson `[54.6%, 77.3%]`; Family A `100%`, Family B exact Decimal recon without CoT `0%`, Family C `100%`), with **`0` discordant pairs, `+0.00 pp` delta vs live `BF16`, and paired McNemar exact `p = 1.0`** (applies strictly to `enable_thinking=False` structured extraction, not long-CoT reasoning; `A100 CT-INT4/8 kv=fp8` had `1/72 = 1.4%` truncated output in Family B, `71/72 = 98.6%` JSON parse/schema compliance, while all other 6 configs achieved `72/72 = 100%` parse and `0%` truncation).

---

## 2. Four-Level Evidentiary Architecture

| Evidence Level | Scope & Separation Rule | Audited Artifacts (`data/results_v3_modal_20261225/`) |
|---|---|---|
| **Level 1 (`HARDWARE_PROBE`)** | Exact GPU model, VRAM, SM, driver/CUDA, `pip freeze`, Triton `fp8e4nv`. Note: in `v3_execution_manifest.json`, remote `A1_hw_probe` succeeded and wrote `hardware_probe_modal_a100_80g.json` cleanly; the local client wrapper returned `rc=1` solely due to missing local `torch` during Modal deserialization. | `hardware_probe_modal_a100_80g.json`, `hardware_probe_track_b.json`, `hardware_probe_rtx_pro_6000.json`, `requirements-worker-lock-*.txt`, `v3_execution_manifest.json` |
| **Level 2 (`MODEL_SMOKE_TEST`)** | Pinned 40-char HF SHA, `VLLM_STRICT_QUANT_SCHEME=1`, `VLLM_LOGGING_LEVEL=DEBUG`, 2 sequential requests (`max_tokens=32`), worker PyTorch CUDA kernel verification. | `level2_smoke/{a100_sm80_*,b200_*,rtx_pro_6000_*}/smoke_result.json` |
| **Level 3 (`PERFORMANCE_BENCHMARK`)** | Unprofiled closed-loop (`4,976` measured reqs, `0` errors, `max_tokens=256`), 100 ms `pynvml`, disjoint Warm RAG (`0` overlap), full SHA-256 prompt provenance, counterbalanced replicate orders, Open-Loop Poisson QPS (`720` reqs, `max_tokens=128`), 72-prompt Hard Eval (`504` reqs, `max_tokens=384`), `C1` 2×2 causal ablation (`256` reqs, `max_tokens=128`). | `raw/*.jsonl`, `status/*.json`, `open_loop/*`, `hard_eval/*`, `causal_ablation/*` |
| **Level 4 (`KERNEL_DIAGNOSTIC`)** | Completely isolated from Level 3; sustained `c=16` & `c=64` (`n=64`, `max_tokens=64`) worker-level PyTorch CUDA profiler captures + EngineCore dispatch logs. 30 raw `.pt.trace.json.gz` traces are SHA-256 anchored in `profiles/RAW_TRACES_SHA256SUMS.txt` and published as `v3_modal_20261225_cuda_traces.tar` on the GitHub Release. | `profiles/kernel_profile_a100_80g.{json,csv}`, `profiles/kernel_profile_b200.{json,csv}`, `profiles/*/vllm_profile_server.log`, `profiles/RAW_TRACES_SHA256SUMS.txt` |

---

## 3. Publication Figures (`figures_v3_modal/`, 300 DPI)

1. ![Figure 1: Warm RAG Ratio & 2×2 Causal Proof](../figures_v3_modal/fig1_warm_rag_kv_fp8_ratio_and_causal_crossover.png)
2. ![Figure 2: Worker CUDA Kernel Attribution Diff](../figures_v3_modal/fig2_cuda_kernel_attribution_diff.png)
3. ![Figure 3: 3-Way Roofline Crossover A100 vs B200](../figures_v3_modal/fig3_roofline_crossover_a100_vs_b200.png)
4. ![Figure 4: 3-Tier HW FP8 vs SW Marlin & Gemma 4 Unlock](../figures_v3_modal/fig4_hw_fp8_vs_sw_marlin_and_gemma4_unlock.png)
5. ![Figure 5: Open-Loop Poisson QPS SLO Curves](../figures_v3_modal/fig5_open_loop_poisson_qps_slo.png)
6. ![Figure 6: 72-Prompt Hard Quality Breakpoint Suite](../figures_v3_modal/fig6_hard_eval_quality_breakpoint.png)

---

## 4. Companion Release Artifacts
- **Production Decision Matrix & Vendor-Neutral TCO Model:** [docs/PRODUCTION_DECISION_MATRIX.md](PRODUCTION_DECISION_MATRIX.md)
- **Claim-Evidence Register:** [reports/claim_evidence_register_v3.md](../reports/claim_evidence_register_v3.md)
- **Upstream vLLM Discussion:** [vllm-project/vllm#55196 (evidence comment)](https://github.com/vllm-project/vllm/issues/55196#issuecomment-8083119981) | [vllm-project/vllm#75715 (KV Cache Manager Overhaul RFC)](https://github.com/vllm-project/vllm/issues/75715)
- **Machine-Readable Analysis Summary:** [reports/analysis_summary_v3_modal_20261225.json](../reports/analysis_summary_v3_modal_20261225.json)
- **Integrity Audit Report:** [reports/v3_modal_integrity_audit.json](../reports/v3_modal_integrity_audit.json)
- **Raw CUDA Trace SHA-256 Manifest:** [data/results_v3_modal_20261225/profiles/RAW_TRACES_SHA256SUMS.txt](../data/results_v3_modal_20261225/profiles/RAW_TRACES_SHA256SUMS.txt)
