# Production Decision Matrix & Vendor-Neutral Hardware Efficiency Model (vLLM 0.35.0)

**Scope & Hardware Provenance:** All V3 measurements below were executed on the **exact same pinned software stack** (`vllm==0.35.0`, `torch==2.14.0+cu130`, `triton==3.8.0`, `flashinfer==0.7.6.post1`, `transformers==5.25.1`, `compressed-tensors==0.20.1`, Driver `620.70.10`) across **3 live GPU architectures** (`NVIDIA A100 80GB PCIe` SM 8.0, `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB SM 12.0, `NVIDIA B200` 180GB SM 10.0) with **zero software-version confound**, audited directly in CI via `bench/audit_v3.py --require-live` at `rc=0` (`0` errors, `0` warnings, `manifest_present: true`, sanitized `v3_execution_manifest.json` + all 3 hardware probes + all worker locks + 10 profiling server logs committed; `4,976/4,976` closed-loop V3 completions, `0` errors; `6,456` total V3 live completions including `720` Open-Loop + `504` Hard Eval + `256` `C1` ablation; `9,523` closed-loop / `11,003` total validated live completions across V1+V2+V3; `289/289` SHA-256 verified; 30 raw `.pt.trace.json.gz` traces SHA-256 anchored in `profiles/RAW_TRACES_SHA256SUMS.txt` and published as `v3_modal_20261225_cuda_traces.tar` on the GitHub Release; `reports/v3_modal_integrity_audit.json`). Historical V1 (`A100-SXM4-40GB`) and V2 (`A100-SXM4-80GB`) reference rows are separated and labeled explicitly to distinguish 400 W SXM4 vs 300 W PCIe envelopes.

**Canonical Aggregation Definitions (Single Source of Truth: `reports/analysis_summary_v3_modal_20261225.json`):**
- **Direct Goodput (`tok/s`):** `sum(successful_output_tokens across all k replicates) / sum(tier_wall_time_sec across all k replicates)`. All speedup multipliers and TCO ratios are computed from unrounded goodputs.
- **TTFT / TPOT `p50` (`ms`):** Pooled request-level median across all `n_success` (`64 × k`) non-warmup completions in the tier (`bench.analyze.summarize_tiers`). On `k = 3` (`B200 FP8 kv=auto`), cluster-bootstrap 95% CI on goodput is `[2,301.4, 2,337.5] tok/s` (`CV = 0.80%`).
- **Per-Suite `max_tokens`:** `256` (Level 3 closed-loop), `128` (Open-Loop & `C1` causal ablation), `384` (72-prompt Hard Eval), `64` (Level 4 kernel profiling), `32` (Level 2 smoke). Open-Loop `p99` is suppressed (`null`/`N/A`) whenever `n < 50`.
- **Throughput Density (`tok/s per GiB`):** `warm_c64_goodput_tok_s / nvml_peak_used_gib`.
- **Hourly Capacity (`M tok/GPU-hr`):** `(warm_c64_goodput_tok_s × 3,600) / 1,000,000`.

---

## 1. Executive Decision Rules (Deploy / Avoid)

| Deployment Regime | Recommended Stack (Champion) | Avoid / Anti-Pattern | Quantified Engineering Impact |
|---|---|---|---|
| **Single-Stream Low-Latency (`Warm 8k c=1`) on Ampere SM80** | **`CT-INT4/8` (`kv=auto`)** on `A100-80GB` | `BF16` (`27.3 tok/s`) or `FP8 Marlin` (`45.2 tok/s`) | **`60.5 tok/s`** (`2.21×` faster than `BF16`) |
| **Compute-Bound Batch Prefill (`Cold 8k c=64`) on Ampere SM80** | **`BF16` (`kv=auto` or `kv=fp8`)** on `A100-80GB` | `FP8 Marlin` (`28.0 tok/s`) or `CT-INT4/8` (`34.1 tok/s`) | **`39.8–41.2 tok/s`** (`+42%` to `+47%` over FP8 Marlin) |
| **Warm Shared-Prefix RAG (`8k c=64`) on Ampere SM80** | **`CT-INT4/8` (`kv=auto`, `block_size=832`)** | **Unaligned `kv=fp8` on hybrid Mamba+Attn (`Qwen3.8`)** | **`534.8 tok/s`** (`1.93M tok/GPU-hr`) vs `156.0 tok/s` (`-70.8%`, `16×` open-loop SLO collapse) |
| **Workstation / Mid-Tier Native FP8 (`SM 12.0`, 96GB)** | **`Qwen3.8-27B-FP8` (`kv=auto`)** on **`RTX PRO 6000`** | `A100-80GB` Marlin W8A16 | **`109.9` Cold (`3.92×`) / `1,015.4` Warm (`2.15×`)**, `11.58 tok/s/GiB`, `3.66M tok/GPU-hr` |
| **Maximum Throughput Hybrid Serving (`SM 10.0`, 180GB)** | **`Qwen3.8-27B-FP8` (`kv=auto`)** or **`BF16` (`kv=auto`)** on **`NVIDIA B200`** | **`CT-INT4/8` Marlin on B200** (`80.3` Cold / `1,402.9` Warm) & unaligned `kv=fp8` | **`262.2` Cold (`9.36×` A100 Marlin) / `2,321.6` Warm (`4.91×`, `493.3 ms` TTFT, `8.36M tok/GPU-hr`)** |
| **Pure-Attention Long-Context (`8k / 16k`, No Mamba: `Gemma 4-31B-FP8`)** | **`Gemma 4-31B-FP8` (`kv=fp8`)** on **`NVIDIA B200`** (`FLASHINFER / trtllm-gen`, `kv lcm block_size=128`) | `A100-40GB` (KV-OOM > 3.4k & V1 SM80 `TRITON_ATTN` `fp8e4nv` reject) | **`2,963.1` (`8k`) / `2,751.8` (`16k`) tok/s** (`+18.8%` / `+34.4%` over `kv=auto`; `18.46` / `17.00 tok/s/GiB`; up to `10.67M tok/GPU-hr`) |
| **Hybrid Mamba+Attn (`Qwen3.8`) Requiring `kv=fp8` for KV Capacity** | **Pad static system prefix (post-chat-template) to exact `k × 1,600` tokens** | Unaligned shared prefix (e.g., `7,488–7,726` tok) | **`C1` Causal Proof:** Padding `7,488 -> 8,000` tok lifts `kv=fp8` **`3.89×` (`247.5 -> 962.6 tok/s`, TTFT `12,279.9 -> 1,231.4 ms`, wall `28.77s -> 7.24s`)**, beating aligned `kv=auto` (`938.7 tok/s`) |

---

## 2. Vendor-Neutral TCO Break-Even Model (On-Premises & Multi-Cloud)

Because GPU pricing varies widely across bare-metal amortization, reserved enterprise capacity, and cloud spot/on-demand markets, plug your actual fully-loaded hourly GPU TCO (hardware depreciation + power/cooling + host overhead, or cloud hourly rate) directly into the empirical hourly capacity column below:

```text
Cost_per_1M_output_tokens = Hourly_GPU_TCO / (M_tok_per_GPU_hr * sustained_utilization)
```

**Dimensionless Hardware TCO Break-Even Ratios (`Qwen3.8-27B-FP8 kv=auto`, `8k c=64`):**
- **`RTX PRO 6000` vs `NVIDIA B200`:** `RTX PRO 6000` delivers **`43.7%`** of `B200` Warm RAG throughput (`1,015.4` vs `2,321.6 tok/s`) and **`41.9%`** of `B200` Cold Prefill throughput (`109.9` vs `262.2 tok/s`). Therefore, **`RTX PRO 6000` achieves lower cost per token than `B200` whenever its hourly TCO is `<= 43.7%` of `B200` (Warm RAG) or `<= 41.9%` (Cold Batch)**.
- **`RTX PRO 6000` vs `A100 80GB PCIe` (Marlin):** `RTX PRO 6000` beats `A100` cost-per-token whenever its hourly TCO is **`<= 2.15×` (Warm RAG)** or **`<= 3.92×` (Cold Prefill)** of `A100` hourly TCO.
- **`NVIDIA B200` vs `A100 80GB PCIe` (Marlin):** `B200` beats `A100` cost-per-token whenever its hourly TCO is **`<= 4.91×` (Warm RAG)** or **`<= 9.36×` (Cold Prefill)** of `A100` hourly TCO.
- **`Gemma 4-31B-FP8 kv=fp8` vs `kv=auto` on `B200`:** Enabling `kv=fp8` on pure-attention `Gemma 4` reduces effective cost per output token by **`15.8%` at Warm `8k`** (`1 / 1.188`) and **`25.6%` at Warm `16k`** (`1 / 1.344`) at identical hardware TCO.

---

## 3. Master Triple-Architecture Hardware Efficiency Table (`8k` & `16k`, V3)

| Hardware Tier | Model & Quantization | KV | Bucket | `k` | VRAM (`W+KV` / NVML Peak) | Warm `c=1` (tok/s) | Cold `c=64` (tok/s) | Warm `c=64` (tok/s) | Warm `c=64` TTFT p50 | Density (`tok/s/GiB`) | Hourly Capacity (`M tok/GPU-hr`) | Speedup vs A100 Marlin (`Cold / Warm`) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`A100 80GB PCIe`** (`SM 8.0`) | `Qwen3.8 BF16` | `auto` | `8k` | `1` | `50.1+18.5` / `72.5 GiB` | `27.3` | `39.8` | `495.4` | `2,690.1 ms` | `6.83` | `1.78M` | `1.42× / 1.05×` |
| **`A100 80GB PCIe`** (`SM 8.0`) | `Qwen3.8 BF16` | `fp8` | `8k` | `1` | `50.1+18.5` / `72.0 GiB` | `24.9` | `41.2` | `174.8` | `13,721.2 ms` | `2.43` | `0.63M` | `1.47× / 0.37×` |
| **`A100 80GB PCIe`** (`SM 8.0`) | `Qwen3.8 CT-INT4/8` | `auto` | `8k` | `2` | `18.7+49.9` / `72.5 GiB` | `60.5` | `34.1` | `534.8` | `3,451.3 ms` | `7.38` | `1.93M` | `1.22× / 1.13×` |
| **`A100 80GB PCIe`** (`SM 8.0`) | `Qwen3.8 CT-INT4/8` | `fp8` | `8k` | `2` | `18.7+49.9` / `72.0 GiB` | `47.1` | `32.6` | `156.0` | `16,477.3 ms` | `2.17` | `0.56M` | `1.16× / 0.33×` |
| **`A100 80GB PCIe`** (`SM 8.0`) | `Qwen3.8 FP8` (Marlin) | `auto` | `8k` | `1` | `27.9+40.7` / `72.5 GiB` | `45.2` | `28.0` | `472.9` | `3,766.8 ms` | `6.52` | `1.70M` | `1.00× / 1.00×` |
| **`A100 80GB PCIe`** (`SM 8.0`) | `Qwen3.8 FP8` (Marlin) | `fp8` | `8k` | `1` | `27.9+40.7` / `72.0 GiB` | `37.5` | `28.9` | `139.3` | `18,537.1 ms` | `1.94` | `0.50M` | `1.03× / 0.29×` |
| **`RTX PRO 6000 96GB`** (`SM 12.0`) | `Qwen3.8 FP8` (W8A8) | `auto` | `8k` | `1` | `27.6+56.8` / `87.7 GiB` | `45.6` | `109.9` | `1,015.4` | `1,185.8 ms` | `11.58` | `3.66M` | `3.92× / 2.15×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 BF16` | `auto` | `8k` | `1` | `50.1+108.0` / `161.3 GiB` | `103.9` | `247.2` | `2,387.3` | `768.9 ms` | `14.80` | `8.59M` | `8.82× / 5.05×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 FP8` (W8A8) | `auto` | `8k` | `3` | `27.6+130.9` / `161.7 GiB` | `117.8` | `262.2` | `2,321.6` | `493.3 ms` | `14.36` | `8.36M` | `9.36× / 4.91×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 FP8` (W8A8) | `fp8` | `8k` | `2` | `27.6+130.9` / `164.1 GiB` | `110.8` | `265.6` | `1,102.8` | `2,599.0 ms` | `6.72` | `3.97M` | `9.48× / 2.33×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 CT-INT4/8` | `auto` | `8k` | `1` | `18.7+139.4` / `161.3 GiB` | `122.0` | `80.3` | `1,402.9` | `2,251.2 ms` | `8.70` | `5.05M` | `2.87× / 2.97×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 CT-INT4/8` | `fp8` | `8k` | `1` | `18.7+139.4` / `163.1 GiB` | `97.2` | `80.7` | `413.0` | `8,774.7 ms` | `2.53` | `1.49M` | `2.88× / 0.87×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `auto` | `8k` | `1` | `30.6+126.7` / `160.7 GiB` | `102.2` | `214.9` | `2,494.2` | `340.9 ms` | `15.52` | `8.98M` | `7.67× / 5.27×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `fp8` | `8k` | `1` | `30.6+126.7` / `160.6 GiB` | `101.8` | `239.4` | `2,963.1` | `307.9 ms` | `18.46` | `10.67M` | `8.54× / 6.27×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `auto` | `16k` | `1` | `30.6+126.7` / `162.0 GiB` | `97.0` | `113.5` | `2,047.3` | `575.0 ms` | `12.64` | `7.37M` | `4.05× / 4.33×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `fp8` | `16k` | `1` | `30.6+126.7` / `161.9 GiB` | `98.5` | `126.4` | `2,751.8` | `380.7 ms` | `17.00` | `9.91M` | `4.51× / 5.82×` |

---

## 4. Historical Context: V1 (`A100-SXM4-40GB`) & V2 (`A100-SXM4-80GB`) vs V3 (`A100 80GB PCIe`)

- **`A100-SXM4-80GB` (V2, 2.0 TB/s HBM2e, 400 W) vs `A100 80GB PCIe` (V3, 1.935 TB/s, 300 W):**
  - `BF16 kv=auto`: V2 SXM4 `43.9` Cold / `522.9` Warm vs V3 PCIe `39.8` Cold / `495.4` Warm (`-5.3%` to `-9.3%`, consistent with 300 W PCIe vs 400 W SXM4 TDP).
  - `CT-INT4/8 kv=auto`: V2 SXM4 `34.7` Cold / `541.8` Warm vs V3 PCIe `34.1` Cold / `534.8` Warm (`-1.3%` to `-1.7%`).
  - `CT-INT4/8 kv=fp8`: V2 SXM4 `170.2` Warm (`-68.6%`) vs V3 PCIe `156.0` Warm (`-70.8%`).
- **`A100-SXM4-40GB` (V1):** Hard-blocked on unquantized `BF16` (`51.75 GiB` weights) and `Gemma 4-31B-FP8` (`kv=auto` KV-OOM above `3,392` tokens; `kv=fp8` V1 SM80 `TRITON_ATTN` `fp8e4nv` rejection). Both walls are completely broken on `NVIDIA B200 180GB` (`FLASHINFER / trtllm-gen`, `kv lcm block_size 128 -> 128`).

---

## 5. Open-Loop Production Serving Capacity (`TTFT <= 2,000 ms AND TPOT <= 50 ms`)

| Config (`Warm Shared-Prefix 8k`) | Max `100%`-SLO QPS | SLO @ `2.0 QPS` | SLO @ `8.0 QPS` | `TTFT p50` @ `8.0 QPS` | `TTFT p95` @ `8.0 QPS` | `TPOT p50` @ `8.0 QPS` | Production Guidance |
|---|---:|---:|---:|---:|---:|---:|---|
| `A100 BF16 kv=auto` | `1.0 QPS` | `54.2%` | `33.3%` | `252.9 ms` | `478.4 ms` | `53.8 ms` | Avoid for `> 1 QPS` single-GPU interactive serving (TPOT-limited) |
| `A100 FP8 Marlin kv=auto` | `4.0 QPS` | `100.0%` | `83.3%` | `360.4 ms` | `663.1 ms` | `42.7 ms` | Usable up to `4.0 QPS` if weights must remain FP8 on SM80 |
| `A100 CT-INT4/8 kv=auto` | `8.0 QPS` | `100.0%` | `100.0%` | `294.5 ms` | `558.0 ms` | `37.3 ms` | **Best single-A100 interactive Warm RAG config (`100.0%` SLO @ 8 QPS)** |
| `A100 CT-INT4/8 kv=fp8` | `0.5 QPS` | `0.0%` | `0.0%` | `4,250.8 ms` | `7,859.7 ms` | `76.7 ms` | **Avoid unaligned (`16×` SLO capacity collapse to `0.0%` at `>= 2.0 QPS`)** |
| `B200 FP8 W8A8 kv=auto` | `>= 8.0 QPS` | `100.0%` | `100.0%` | `44.3 ms` | `55.9 ms` | `9.9 ms` | **Lowest-latency serving (`44.3 ms` TTFT p50, `8.1×` below A100 Marlin)** |
| `B200 FP8 W8A8 kv=fp8` | `>= 8.0 QPS` | `100.0%` | `100.0%` | `102.3 ms` | `195.2 ms` | `15.8 ms` | Holds `100.0%` SLO through `8.0 QPS`, but `2.31×` slower TTFT p50 (`102.3` vs `44.3 ms`) and `1.60×` slower TPOT (`15.8` vs `9.9 ms`); use `kv=auto` unless prefix is `1,600`-aligned |
