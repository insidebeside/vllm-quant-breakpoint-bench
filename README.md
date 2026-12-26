# vLLM Quantization & Breakpoint Benchmark (`vllm-quant-breakpoint-bench`)

### FP8 KV cache on hybrid Qwen inflates `block_size` to 1,600; misaligned shared prefixes pay the price

Enabling `--kv-cache-dtype fp8` on hybrid Mamba/Attention models (`Qwen3.8-27B`: 48 linear/Mamba + 16 full-attention layers) causes vLLM's page-size aligner (`vllm/platforms/interface.py:1206` in `v0.35.0`, `:1231` in `v0.36.0`) to double attention `block_size` from `832` to `1,600` tokens so `attention_page_bytes >= mamba_page_bytes`. The `-52.5%` to `-70.8%` Warm RAG `8k` goodput drop is **not** an intrinsic FP8 KV-cache penalty: it is a prefix-boundary misalignment effect on unaligned shared prefixes (`~7,726` tokens) that leaves up to `1,599` tail tokens uncached per request. When the shared prefix lands on a multiple of `1,600` tokens, `kv=fp8` eliminates the uncached tail and **outperforms** `kv=auto`:

| Exact Shared Prefix | `kv=auto` (`block_size=832`) Uncached Tail | `kv=fp8` (`block_size=1,600`) Uncached Tail | `kv=fp8` vs `kv=auto` (`vllm==0.36.0`, B200 `Qwen3.8-27B-FP8`) |
|---|---:|---:|---|
| **`7,488` tokens (`9 × 832`)** | `0` tokens | `1,088` tokens | **`-53.8%`** (`1,359.7` vs `2,944.0 tok/s`) |
| **`8,000` tokens (`5 × 1,600`)** | `512` tokens | `0` tokens | **`+59.1%`** (`3,126.3` vs `1,964.5 tok/s`) |

Empirical investigation across **5 NVIDIA GPU SKUs** and 3 microarchitectures: Ampere (`A100-SXM4-40GB`, `A100-SXM4-80GB`, `A100 80GB PCIe`, SM 8.0), Blackwell Data Center (`NVIDIA B200 180GB`, SM 10.0), and Blackwell Workstation (`RTX PRO 6000 96GB`, SM 12.0). Primary V3 matrix pinned on `vllm==0.35.0`; B200 default-APC (`#50991`) compatibility verified live on `vllm==0.36.0`. Upstream evidence posted in [`vllm-project/vllm#55196`](https://github.com/vllm-project/vllm/issues/55196#issuecomment-8083119981) and [`vllm-project/vllm#75715`](https://github.com/vllm-project/vllm/issues/75715).

```text
Pinned Zero-Confound Stack : vllm==0.35.0 (primary V3) & vllm==0.36.0 (B200 compat) | torch==2.14.0+cu130 | triton==3.8.0 | flashinfer==0.7.6.post1 | Driver 620.70.10
Total Empirical Scope      : 9,523 closed-loop (V1: 3,107 | V2: 1,440 | V3: 4,976) / 11,003 total validated live completions (6,456 in V3) + 256 isolated v0.36.0 B200 completions
Pinned Model Provenance    : 5 Hugging Face checkpoints verified to exact 40-char commit SHAs (reports/model_registry.json)
Integrity & Checksum Gate  : audit_v3 --require-live PASS in CI (rc=0, 0 errors, 0 warnings, manifest_present=true, 289/289 primary + 12/12 v0.36.0 SHA-256 verified)
Canonical V3 Data Source   : reports/analysis_summary_v3_modal_20261225.json (direct wall-time goodput; pooled request p50)
```

---

## 1. Scientific Arc: V1 Discovery -> V2 Confirmation -> V3 Falsification & Causal Proof

Across three longitudinal experimental phases, the investigation progressed from exploratory discovery to root-cause falsification and causal intervention:

1. **V1 Discovery (`A100-SXM4-40GB`, `3,107` validated completions):** Mapped multi-context (`2k / 8k / 16k`) scaling under 40 GB VRAM pressure, discovered that `nicosuter/Qwen3.8-27B-AWQ` uses `compressed-tensors` mixed INT4/INT8 rather than legacy AutoAWQ, documented the `Gemma 4-31B-FP8` double hardware wall (KV-OOM above `3,392` tokens and V1 SM80 `TRITON_ATTN` `triton_attn.py` `fp8e4nv` rejection on `global_head_dim=512`), and flagged an unexpected Warm Shared-Prefix RAG slowdown under `kv_cache_dtype="fp8"`.
2. **V2 Confirmation (`A100-SXM4-80GB`, `1,440` validated completions, `0` errors):** Eliminated both 40 GB memory pressure (`52.3 GiB` KV headroom) and V1 prompt reuse (`226/226` strictly disjoint Warm RAG prompts, `0` overlap), confirming a `-68.6%` Warm `8k c=64` goodput collapse (`541.8 -> 170.2 tok/s`, TTFT `3,302 -> 15,098 ms`) alongside a real `BF16` vs `CT-INT4/8` roofline crossover. V1/V2 initially hypothesized an SM80 software KV-dequantization bottleneck.
3. **V3 Falsification & Causal Evidence (`A100 80GB PCIe` + `RTX PRO 6000 96GB` + `NVIDIA B200 180GB`, `4,976` closed-loop / `6,456` total V3 live completions including `720` Open-Loop + `504` Hard Eval + `256` `C1` causal ablation, `0` errors):** Worker-level profiling and cross-architecture testing **falsified** the naive SM80 KV-dequantization hypothesis through four independent checks:
   - **Cross-Architecture Invariance (Zero Backend Confound):** On hybrid `Qwen3.8-27B` (`48` linear/Mamba + `16` full-attention layers, `mamba_ssm_dtype="float32"`), `vllm/platforms/interface.py:1206` enforces `attention_page_bytes >= mamba_page_bytes`. Halving KV bytes/token via `kv_cache_dtype="fp8"` doubles `block_size` from `832` to `1,600` tokens, dropping Warm RAG (`~7,726`-token unaligned prefix) hit rate from `95.4%` to `81.5%` (`-13.9 pp`) in isolated Level 4 `c=64` logs (`94.9%–96.0%` vs `81.5%–82.1%` across Level 3 multi-tier cumulative Warm RAG logs) and forcing `~4.0×` more uncached tokens to be re-prefilled through all 64 layers. On `A100 PCIe`, all 3 formats degrade on the unaligned `8k` prefix (`BF16 -64.7%`, `CT-INT4/8 -70.8%`, `FP8 Marlin -70.5%`). On `NVIDIA B200`, where *both* `kv=auto` and `kv=fp8` dispatch the identical `FLASHINFER` attention backend, native `FP8 W8A8` still degrades `-52.5%` (`2,321.6 -> 1,102.8 tok/s`) and `CT-INT4/8` degrades `-70.6%` (`1,402.9 -> 413.0 tok/s`).
   - **Worker-PID CUDA Kernel Attribution (`c=64`, `n=64`, `max_tokens=64`):** Sustained worker PyTorch CUDA traces on `B200` prove **Decode GEMMs are actually `1.9%–2.0%` faster** under `kv=fp8` (`736.3 -> 722.4 ms` FP8; `313.8 -> 307.5 ms` Marlin), whereas Prefill `cutlass_3x_gemm_fp8_blockwise` explodes `6.0×` (`383.9 -> 2,297.6 ms`, `72.5%` of total delta) and Prefill Marlin explodes `+9,138.3 ms` (`94.9%` of delta).
   - **2×2 Double-Dissociation Causal Crossover (`C1`, `max_tokens=128`):** On `A100 PCIe` `CT-INT4/8` (`c=64`, `n=64`), increasing shared prefix length by `+512` tokens (`7,488 = 9×832 -> 8,000 = 5×1,600`) lifts `kv=fp8` `3.89×` (`247.5 -> 962.6 tok/s`, wall `28.77s -> 7.24s`, TTFT `12,279.9 -> 1,231.4 ms`, beating aligned `kv=auto` by `+2.5%`), while `kv=auto` simultaneously drops `-57.6%` (`938.7 -> 398.1 tok/s`, wall `7.88s -> 18.45s`). The same double-dissociation reproduces on `vllm==0.36.0` B200 (`-53.8%` at `7,488` -> `+59.1%` at `8,000`).
   - **Pure-Attention Non-Mamba Control (`B3`):** On the exact same `B200` GPU (with `--limit-mm-per-prompt '{"image": 0, "video": 0}'`), pure-attention `Gemma 4-31B-FP8` runs `FLASHINFER / FLASHINFER [kv_cache=fp8]` (`decode_backend=trtllm-gen`, `kv cache group sizes (64..128)`, `kv lcm block_size 128 -> 128`), breaks both V1 40 GB walls, and **gains `+18.8%` at Warm `8k` (`2,494.2 -> 2,963.1 tok/s`) and `+34.4%` at Warm `16k` (`2,047.3 -> 2,751.8 tok/s`)** under `kv=fp8`.

---

## 2. Validated Model Registry (Pinned 40-Character HF Commit SHAs)

All 5 checkpoints were verified via `huggingface_hub.HfApi` in [`reports/model_registry.json`](reports/model_registry.json) and enforced at worker startup via `--revision <sha>`:

| Repository | Pinned 40-Char Commit SHA | License | Weights (GiB) | Architecture & Layer Composition | Quantization Metadata & Discovery Notes |
|---|---|---|---:|---|---|
| `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `apache-2.0` | `51.75` | `Qwen3_5ForConditionalGeneration` (`48` linear/Mamba + `16` full attn, `d=256`, `64` layers) | Unquantized **BF16** baseline (`50.1 GiB` loaded VRAM). Executed in V2 (`A100-SXM4-80GB`) and V3 (`A100 PCIe`, `B200`). |
| `Qwen/Qwen3.8-27B-FP8` | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | `apache-2.0` | `28.75` | Same (`48` linear/Mamba + `16` full attn) | `quant_method: "fp8"`, `e4m3`, dynamic activation, `weight_block_size: [128, 128]`. Runs SW Marlin W8A16 on SM80; native `cutlass_3x_gemm_fp8_blockwise` W8A8 on SM100/SM120. |
| `nicosuter/Qwen3.8-27B-AWQ` | `6918041e51da39125154efd3d987607c5d2bd287` | `apache-2.0` | `20.07` | Same (`48` linear/Mamba + `16` full attn) | **Metadata discovery:** Despite the `-AWQ` repo name, `config.json` specifies `quant_method: "compressed-tensors"` (`pack-quantized`), mixed **INT4 asymmetric (`g=128`)** on MLP/full-attn/`out_proj` + **INT8 symmetric (`g=128`)** on `linear_attn.in_proj_{qkv,z}` (not legacy AutoAWQ). |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` | `apache-2.0` | `58.25` | `Gemma4ForConditionalGeneration` (`50` sliding `d=256` + `10` full `d=512`, `0` Mamba layers) | Unquantized **BF16** reference checkpoint (registered; unscheduled in V1-V3 compute matrix). |
| `LargitData/gemma-4-31b-it-fp8` | `b51a7d319b6265c2579327616bbf4d687cdfdfb4` | `other` | `30.98` | Same (`50` sliding `d=256` + `10` full `d=512`, pure attention) | `compressed-tensors` (`FP8_DYNAMIC`). Blocked on V1 `A100-40GB` (KV-OOM `>3,392` tok & V1 SM80 `TRITON_ATTN` `fp8e4nv` reject); unlocked on V3 `B200` with `FLASHINFER / FLASHINFER [kv_cache=fp8]` (`decode_backend=trtllm-gen`, `kv lcm block_size 128 -> 128`) at `8k` & `16k`. |

---

## 3. Five-GPU Hardware Matrix & Four-Level Verification Verdicts

| Phase | Exact Observed GPU (`nvidia-smi`) | VRAM / SM / TDP Envelope | Level 1 (`HARDWARE_PROBE`) | Level 2 (`VLLM_STRICT_QUANT_SCHEME=1` Smoke) | Level 3 (`PERFORMANCE_BENCHMARK`) | Level 4 (`KERNEL_DIAGNOSTIC`) |
|---|---|---|---|---|---|---|
| **V1** | `NVIDIA A100-SXM4-40GB` | `40 GiB` (`39.49` usable) / `SM 8.0` / `400 W` | PASS (`torch._scaled_mm` rejected CC `< 8.9`) | SW FP8 Marlin fallback confirmed via probe | `3,107` validated (`2k / 8k / 16k`, Gemma 4 double-wall probes) | Not run in V1 |
| **V2** | `NVIDIA A100-SXM4-80GB` | `80 GiB` (`81,920 MiB`) / `SM 8.0` / `400 W`, `2.0 TB/s` | PASS (`vllm==0.35.0`, CUDA `13.0`, Driver `580.82.07`) | Validated pinned SHA startup & VRAM telemetry | `1,440/1,440` ok (`0` errors, `0` Warm RAG overlap; `BF16` + `CT-INT4/8`) | Not run in V2 |
| **V3 (Track A)** | `NVIDIA A100 80GB PCIe` | `80 GiB` (`81,920 MiB`) / `SM 8.0` / `300 W`, `1.935 TB/s` | PASS (`_scaled_mm` & Triton `fp8e4nv` rejected as expected on SM80) | `SM80_STRICT_W8A8_REJECTED_AS_EXPECTED` + `SM80_SW_FP8_W8A16_MARLIN` (`79.45%` `marlin::Marlin`) | 6 Qwen `8k` cells (`k=1..2`), Open-Loop (4, `480` reqs), Hard Eval (5, `360` reqs), `C1` 2×2 causal ablation (`256` reqs) | `c=16` & `c=64` (`n=64`) on `CT-INT4/8` & `FP8 Marlin` |
| **V3 (Track C)** | `NVIDIA RTX PRO 6000 Blackwell Server Edition` | `96 GiB` (`97,887 MiB`) / `SM 12.0` / GDDR7 | PASS (Triton `fp8e4nv` PASS; micro-probe `_scaled_mm` shape bug disclosed & superseded by Level 2) | **`W8A8_SMOKE_PASS`** on `kv=auto` & `kv=fp8` (`81.7–82.0%` `cutlass_3x_gemm_fp8_blockwise`, `0` Marlin) | `k=1` matched `8k` Cold + Warm RAG on `Qwen3.8-27B-FP8 kv=auto` | Covered by Track A + B diffs |
| **V3 (Track B)** | `NVIDIA B200` | `180 GiB` (`183,359 MiB`) / `SM 10.0` / HBM3e | PASS (Triton `fp8e4nv` PASS; micro-probe `_scaled_mm` shape bug disclosed & superseded by Level 2) | **`W8A8_SMOKE_PASS`** on `kv=auto` & `kv=fp8` (`71.1–71.4%` `cutlass_3x_gemm_fp8_blockwise`, `0` Marlin) | 5 Qwen `8k` cells (incl. `k=3` FP8 `auto`), Gemma 4 `8k/16k` `auto/fp8`, Open-Loop (2, `240` reqs), Hard Eval (2, `144` reqs) | `c=64` (`n=64`) on `FP8 W8A8` & `CT-INT4/8`, `auto` vs `fp8` |

---

## 4. Master V3 Triple-Architecture Performance & Hardware Efficiency (`8k` & `16k`)

> **Canonical Definitions ([`reports/analysis_summary_v3_modal_20261225.json`](reports/analysis_summary_v3_modal_20261225.json)):**
> - **Direct Goodput (`tok/s`):** `sum(successful_output_tokens across k replicates) / sum(tier_wall_time_sec across k replicates)`. All speedup multipliers and TCO ratios are computed directly from unrounded goodputs.
> - **TTFT `p50` (`ms`):** Pooled request-level median across all `64 × k` non-warmup completions in the tier.
> - **Replication Scope (`k=1` vs `k=3`):** Cells with `k=1` (including `RTX PRO 6000`, single-run `A100`/`B200` cells, and the `C1` causal ablation) report **request-level statistics only** (`n=64` disjoint requests from a single server run; no independent multi-run replication). On `k=3` (`B200 FP8 kv=auto`), both request-level medians and replicate-level cluster-bootstrap 95% CIs are reported (`[2,301.4, 2,337.5] tok/s`, `CV = 0.80%`; `3^3=27` ordered / `C(5,3)=10` distinct multiset resamples disclosed).
> - **Density (`tok/s/GiB`):** `warm_c64_goodput_tok_s / nvml_peak_used_gib`. **Hourly Capacity (`M tok/GPU-hr`):** `warm_c64_goodput_tok_s × 3,600 / 1e6`.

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
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 FP8` (W8A8) | `auto` | `8k` | `3` | `27.6+130.9` / `161.7 GiB` | `117.8` | **`262.2`** | **`2,321.6`** | **`493.3 ms`** | `14.36` | `8.36M` | **`9.36× / 4.91×`** |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 FP8` (W8A8) | `fp8` | `8k` | `2` | `27.6+130.9` / `164.1 GiB` | `110.8` | `265.6` | `1,102.8` | `2,599.0 ms` | `6.72` | `3.97M` | `9.48× / 2.33×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 CT-INT4/8` | `auto` | `8k` | `1` | `18.7+139.4` / `161.3 GiB` | `122.0` | `80.3` | `1,402.9` | `2,251.2 ms` | `8.70` | `5.05M` | `2.87× / 2.97×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Qwen3.8 CT-INT4/8` | `fp8` | `8k` | `1` | `18.7+139.4` / `163.1 GiB` | `97.2` | `80.7` | `413.0` | `8,774.7 ms` | `2.53` | `1.49M` | `2.88× / 0.87×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `auto` | `8k` | `1` | `30.6+126.7` / `160.7 GiB` | `102.2` | `214.9` | `2,494.2` | `340.9 ms` | `15.52` | `8.98M` | `7.67× / 5.27×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `fp8` | `8k` | `1` | `30.6+126.7` / `160.6 GiB` | `101.8` | **`239.4`** | **`2,963.1`** | **`307.9 ms`** | **`18.46`** | **`10.67M`** | `8.54× / 6.27×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `auto` | `16k` | `1` | `30.6+126.7` / `162.0 GiB` | `97.0` | `113.5` | `2,047.3` | `575.0 ms` | `12.64` | `7.37M` | `4.05× / 4.33×` |
| **`NVIDIA B200 180GB`** (`SM 10.0`) | `Gemma 4-31B-FP8` | `fp8` | `16k` | `1` | `30.6+126.7` / `161.9 GiB` | `98.5` | **`126.4`** | **`2,751.8`** | **`380.7 ms`** | **`17.00`** | **`9.91M`** | `4.51× / 5.82×` |

---

## 5. Worker-PID CUDA Kernel Attribution (`Warm 8k c=64`, `n=64`, `max_tokens=64`)

Isolated from unprofiled Level 3 runs (`profiles/kernel_profile_a100_80g.json`, `profiles/kernel_profile_b200.json`):

| GPU & Model (`kv=auto` -> `kv=fp8`) | Backend (`auto` / `fp8`) | Wall Time (`auto` -> `fp8`) | Total CUDA Delta | Primary Linear GEMM Bucket (`auto` -> `fp8`, % of Delta) | Decode vs Prefill Kernel Split (Top Symbols) | Attention / KV Bucket (`auto` -> `fp8`, % of Delta) |
|---|---|---:|---:|---|---|---|
| **`A100 PCIe` `CT-INT4/8`** | `FLASH_ATTN` / `FLASHINFER` | `9.612s -> 35.237s` | `+25,519.0 ms` | `6,039.3 -> 27,132.5 ms` (**`+21,093.2 ms` = `82.7%`**) | `marlin::Marlin` prefill GEMMs dominate (`3.68×` CUDA time); driven by `~4.0×` more uncached tokens | `1,836.1 -> 3,985.3 ms` (`+2,149.2 ms` = `8.4%`) |
| **`A100 PCIe` `FP8 Marlin`** | `FLASH_ATTN` / `FLASHINFER` | `10.179s -> 37.526s` | `+27,339.6 ms` | `6,555.6 -> 29,514.2 ms` (**`+22,958.5 ms` = `84.0%`**) | Top `marlin::Marlin` prefill kernel `5,694.3 -> 27,304.1 ms` (`4.79×`; `3.74×` total CUDA time) | `1,803.2 -> 3,960.9 ms` (`+2,157.7 ms` = `7.9%`) |
| **`B200` `FP8 W8A8`** | **`FLASHINFER` / `FLASHINFER`** | `1.972s -> 4.560s` | `+2,638.4 ms` | `1,169.7 -> 3,074.6 ms` (**`+1,904.9 ms` = `72.2%`**) | **Decode `cutlass_3x_gemm_fp8`: `736.3 -> 722.4 ms (-1.9%)`**; **Prefill: `383.9 -> 2,297.6 ms (6.0×, 72.5%)`** | `204.4 -> 352.7 ms` (`+148.2 ms` = `5.6%`) |
| **`B200` `CT-INT4/8`** | **`FLASHINFER` / `FLASHINFER`** | `3.558s -> 13.171s` | `+9,627.1 ms` | `2,830.9 -> 11,994.0 ms` (**`+9,163.2 ms` = `95.2%`**) | **Decode `marlin::Marlin`: `313.8 -> 307.5 ms (-2.0%)`**; **Prefill: `2,509.2 -> 11,647.6 ms (+9,138.3 ms, 94.9%)`** | `196.4 -> 290.4 ms` (`+94.1 ms` = `1.0%`) |

---

## 6. 2×2 Causal Prefix-Alignment Crossover (`C1`) & Production Workaround

Measured on `NVIDIA A100 80GB PCIe` (`CT-INT4/8`, `c=64`, `n=64` disjoint queries per cell, `max_tokens=128`, `causal_ablation/causal_ablation_summary.json`):

| Exact Shared Prefix (Pinned Tokenizer) | `kv=auto` (`block_size=832`, `FLASH_ATTN`) | `kv=fp8` (`block_size=1,600`, `FLASHINFER`) | Crossover Verdict |
|---|---:|---:|---|
| **`7,488` tokens (`9 × 832`)** | **`938.7 tok/s`** (`wall = 7.88s`, `TTFT p50 = 1,323.9 ms`, `p95 = 1,510.0 ms`, `TPOT = 55.2 ms`, `hit = 97.6%`) | `247.5 tok/s` (`wall = 28.77s`, `TTFT p50 = 12,279.9 ms`, `p95 = 23,289.9 ms`, `TPOT = 146.8 ms`, `hit = 83.5%`) | `kv=auto` wins **`3.79×`** (`kv=fp8` `-73.6%`) |
| **`8,000` tokens (`5 × 1,600`)** | `398.1 tok/s` (`wall = 18.45s`, `TTFT p50 = 6,586.3 ms`, `p95 = 12,045.3 ms`, `TPOT = 99.8 ms`, `-57.6%`) | **`962.6 tok/s`** (`wall = 7.24s`, `TTFT p50 = 1,231.4 ms`, `p95 = 1,442.7 ms`, `TPOT = 52.0 ms`, **`3.89×` jump**) | **`kv=fp8` wins `2.42×` & beats aligned `kv=auto` (`+2.5%`)** |

*Hit-rate footnote:* Each `kv` dtype ran both `7,488` and `8,000` prefix cells sequentially on the same vLLM server instance; vLLM's prefix-cache hit-rate metric is a cumulative running counter across requests, so the post-`8,000` readings (`94.4%` auto, `90.8%` fp8) reflect two-cell cumulative averages rather than isolated cell hit rates.

### Live `vllm==0.36.0` B200 Compatibility Verification (`#50991` Default Hybrid APC, Isolated Servers)

To verify whether the exact same mechanism persists after **`#50991`** (which enables hybrid Mamba/Attention prefix caching by default in **`vllm==0.36.0`** without passing `--enable-prefix-caching`), we ran all 4 `C1` cells on `NVIDIA B200` (`Qwen/Qwen3.8-27B-FP8` W8A8, `c=64`, `n=64/cell = 256` live completions, `0` errors, `max_tokens=128`, `OMP_NUM_THREADS=1`, **no `--enable-prefix-caching` CLI flag**) with a **fresh isolated `vllm serve` process and separate server log per cell** ([`data/results_v3_6_compat_b200/v036_compat_summary.json`](data/results_v3_6_compat_b200/v036_compat_summary.json), `12/12` SHA-256 verified):

| Exact Shared Prefix (`vllm==0.36.0`, B200 `Qwen3.8-27B-FP8`) | `kv=auto` (`block_size=832`, `FLASHINFER`, isolated hit) | `kv=fp8` (`block_size=1,600`, `FLASHINFER`, isolated hit) | Crossover Verdict |
|---|---:|---:|---|
| **`7,488` tokens (`9 × 832`)** | **`2,944.0 tok/s`** (`wall = 2.51s`, `TTFT p50 = 280.5 ms`, `p95 = 281.5 ms`, `hit = 97.6%`) | `1,359.7 tok/s` (`wall = 5.56s`, `TTFT p50 = 2,701.7 ms`, `p95 = 3,392.4 ms`, `hit = 83.5%`) | `kv=auto` wins **`2.17×`** (`kv=fp8` **`-53.8%`**) |
| **`8,000` tokens (`5 × 1,600`)** | `1,964.5 tok/s` (`wall = 3.82s`, `TTFT p50 = 1,240.9 ms`, `p95 = 1,527.0 ms`, `hit = 91.4%`, `-33.3%`) | **`3,126.3 tok/s`** (`wall = 2.40s`, `TTFT p50 = 252.0 ms`, `p95 = 253.2 ms`, `hit = 97.7%`, **`2.30×` jump**) | **`kv=fp8` wins `1.59×` & beats aligned `kv=auto` (`+6.2%`)** |

*Key `vllm==0.36.0` confirmations:* (1) `config/model.py:2587` (`Generative hybrid models support prefix caching.`) and `v1/engine/core.py:162` (`enable_prefix_caching=True`) confirm default hybrid APC without `--enable-prefix-caching`; (2) `platforms/interface.py:1231` still doubles `block_size` from `832` (`auto`) to `1,600` (`fp8`); (3) strictly non-cumulative per-cell hit rates cleanly confirm `97.6% -> 83.5%` at `7,488` tokens and `91.4% -> 97.7%` at `8,000` tokens with `0` `OMP_NUM_THREADS` warnings.

**Immediate Production Workaround (Zero vLLM Patch Required, also in [`bench/prefix_alignment.py`](bench/prefix_alignment.py)):**
```python
from bench.prefix_alignment import QUERY_BOUNDARY_MARKER, DEFAULT_PAD_UNITS


def rendered_prefix_tokens(tokenizer, system_prefix: str, *, marker: str = QUERY_BOUNDARY_MARKER) -> int:
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prefix}, {"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    head = rendered.split(marker, 1)[0]
    return len(tokenizer.encode(head, add_special_tokens=False))


def pad_prefix_for_hybrid_fp8_kv(
    tokenizer, system_prefix: str, block_size: int = 1600, pad_units=DEFAULT_PAD_UNITS
) -> str:
    """Pad static RAG system prefix so the post-chat-template shared prefix lands on exact k * block_size."""
    cur = rendered_prefix_tokens(tokenizer, system_prefix)
    target = -(-cur // block_size) * block_size
    if cur == target:
        return system_prefix
    text = system_prefix
    bulk = text + pad_units[0] * (target - cur)
    if rendered_prefix_tokens(tokenizer, bulk) == target:
        text, cur = bulk, target
    while cur < target:
        for unit in pad_units:
            nxt = text + unit
            nxt_len = rendered_prefix_tokens(tokenizer, nxt)
            if cur < nxt_len <= target:
                text, cur = nxt, nxt_len
                break
        else:
            raise ValueError(f"cannot reach exact alignment: stuck at {cur} tokens (target {target})")
    final_len = rendered_prefix_tokens(tokenizer, text)
    assert final_len % block_size == 0, (final_len, block_size)
    return text
```

---

## 7. External Validity: Open-Loop Poisson QPS SLO & 72-Prompt Hard Quality Suite

Open-loop exponential-arrival sweep (`Warm 8k`, `n=24/QPS`, `max_tokens=128`, `p99` suppressed to `null`/`N/A` since `n < 50`, SLO: `TTFT <= 2,000 ms AND TPOT <= 50 ms`) paired with the deterministic 72-prompt hard-eval suite (`504` total completions across 7 live configs, `max_tokens=384`; 24 Family A 12-14k conflicting facts, 24 Family B exact Decimal financial reconciliation, 24 Family C nested tool disambiguation):

| Config (`Warm 8k` Open-Loop & Hard Eval) | Max `100%`-SLO QPS | SLO @ `2.0 QPS` | SLO @ `8.0 QPS` | `TTFT p50 / p95` @ `8.0 QPS` | `TPOT p50` @ `8.0 QPS` | Hard Eval (`72` Prompts, 95% Clopper-Pearson CI, Paired McNemar vs `BF16`) |
|---|---:|---:|---:|---:|---:|---|
| `A100 BF16 kv=auto` | `1.0 QPS` | `54.2%` | `33.3%` | `252.9 / 478.4 ms` | `53.8 ms` | `48/72 = 66.7%` `[54.6%, 77.3%]` *(live BF16 ref)* |
| `A100 FP8 Marlin kv=auto` | `4.0 QPS` | `100.0%` | `83.3%` | `360.4 / 663.1 ms` | `42.7 ms` | `48/72 = 66.7%` (`+0.00 pp`, `0` discordant, `p=1.0`) |
| `A100 FP8 Marlin kv=fp8` | *not run* | *-* | *-* | *-* | *-* | `48/72 = 66.7%` (`+0.00 pp`, `0` discordant, `p=1.0`) |
| `A100 CT-INT4/8 kv=auto` | **`8.0 QPS`** | **`100.0%`** | **`100.0%`** | `294.5 / 558.0 ms` | `37.3 ms` | `48/72 = 66.7%` (`+0.00 pp`, `0` discordant, `p=1.0`) |
| `A100 CT-INT4/8 kv=fp8` | **`0.5 QPS`** | **`0.0%`** | **`0.0%`** | `4,250.8 / 7,859.7 ms` | `76.7 ms` | `48/72 = 66.7%` (`+0.00 pp`, `0` discordant, `p=1.0`) |
| `B200 FP8 W8A8 kv=auto` | **`>= 8.0 QPS`** | **`100.0%`** | **`100.0%`** | **`44.3 / 55.9 ms`** | **`9.9 ms`** | `48/72 = 66.7%` (`+0.00 pp`, `0` discordant, `p=1.0`) |
| `B200 FP8 W8A8 kv=fp8` | `>= 8.0 QPS` | `100.0%` | `100.0%` | `102.3 / 195.2 ms` (`2.31×`) | `15.8 ms` (`1.60×`) | `48/72 = 66.7%` (`+0.00 pp`, `0` discordant, `p=1.0`) |

*Hard-Eval Scope Caveat:* Every live config passed `24/24` (`100%`) on Family A and Family C and `0/24` (`0%`) on Family B because `enable_thinking=False` disables chain-of-thought scratchpad arithmetic even in unquantized `BF16`. These results demonstrate `0.00 pp` quantization degradation under non-CoT strict structured extraction, and do not claim zero quantization sensitivity on long-CoT reasoning or open-ended coding workloads.

---

## 8. Production Deploy / Avoid Matrix & Vendor-Neutral TCO Break-Even Rules

| Workload / GPU Tier | Deploy (Champion) | Avoid (Anti-Pattern) | Quantified Engineering Rationale |
|---|---|---|---|
| **A100-80GB Single-Stream (`c=1`)** | `CT-INT4/8 kv=auto` | `BF16` (`27.3 tok/s`) | `60.5 tok/s` (`2.21×` faster than `BF16`) |
| **A100-80GB Cold Batch Prefill (`c=64`)** | `BF16` (`kv=auto` or `kv=fp8`) | `FP8 Marlin` (`28.0 tok/s`) | `39.8–41.2 tok/s` (`+42%` to `+47%` over Marlin) |
| **A100-80GB Warm Shared-Prefix RAG** | `CT-INT4/8 kv=auto` | Unaligned `kv=fp8` on `Qwen3.8` | `534.8` vs `156.0 tok/s` (`-70.8%`, `16×` open-loop SLO collapse) |
| **Workstation Native FP8 (`SM 12.0`, 96GB)** | `RTX PRO 6000` `FP8 W8A8 kv=auto` | `A100` FP8 Marlin | `109.9` Cold (`3.92×`) / `1,015.4` Warm (`2.15×`), `11.58 tok/s/GiB`, `3.66M tok/GPU-hr` |
| **Max-Throughput Hybrid Qwen3.8 (`SM 10.0`)** | `B200` `FP8 W8A8 kv=auto` (or `BF16 kv=auto`) | `CT-INT4/8` on B200 & unaligned `kv=fp8` | `262.2` Cold (`9.36×`) / `2,321.6` Warm (`4.91×`, `8.36M tok/GPU-hr`); `3.27×` Cold over `CT-INT4/8` |
| **Pure-Attention Long-Context (`Gemma 4`)** | `B200` `Gemma 4-31B-FP8 kv=fp8` (`FLASHINFER / trtllm-gen`) | `A100-40GB` (KV-OOM / SM80 `TRITON_ATTN` reject) | `2,963.1` (`8k`, `+18.8%`, `18.46 tok/s/GiB`) & `2,751.8` (`16k`, `+34.4%`, `17.00 tok/s/GiB`) |

**Vendor-Neutral TCO Break-Even Formula (On-Premises Bare-Metal & Multi-Cloud):**
```text
Cost_per_1M_output_tokens = Hourly_GPU_TCO / (M_tok_per_GPU_hr * sustained_utilization)
```
- **`RTX PRO 6000` vs `NVIDIA B200` (`Qwen3.8 FP8 kv=auto`):** `RTX PRO 6000` delivers `43.7%` of `B200` Warm RAG throughput (`1,015.4` vs `2,321.6 tok/s`) and `41.9%` of Cold throughput (`109.9` vs `262.2 tok/s`), breaking even with `B200` whenever its hourly TCO is `<= 43.7%` (Warm) or `<= 41.9%` (Cold) of `B200` hourly TCO.
- **`RTX PRO 6000` vs `A100 80GB PCIe` (Marlin):** Breaks even up to `2.15×` (Warm) or `3.92×` (Cold) of `A100` hourly TCO.
- **`NVIDIA B200` vs `A100 80GB PCIe` (Marlin):** Breaks even up to `4.91×` (Warm) or `9.36×` (Cold) of `A100` hourly TCO.
- **`Gemma 4-31B-FP8 kv=fp8` vs `kv=auto` (`B200`):** Cuts cost per output token by `15.8%` (`8k`) and `25.6%` (`16k`) at identical hardware TCO.

---

## 9. Longitudinal V2 (`A100-SXM4-80GB`) & V1 (`A100-SXM4-40GB`) Evidence

All historical V2 ([`data/results_v2/`](data/results_v2/), [`figures_v2/`](figures_v2/)) and V1 ([`data/results/`](data/results/), [`figures/`](figures/)) datasets remain immutable in-repo for longitudinal comparison.

### V2 Canonical Validation (`NVIDIA A100-SXM4-80GB`, `1,440/1,440` ok, `0` Warm RAG Overlap)

Comparing 400 W `A100-SXM4-80GB` (`2.0 TB/s` HBM2e, V2) against 300 W `A100 80GB PCIe` (`1.935 TB/s`, V3) shows tight replication (`-1.3%` to `-9.3%` PCIe delta consistent with TDP/bandwidth), with `100.0%` strict Pydantic v2 structured-extraction parity vs live `BF16` (`+0.0 pp`, `0` hallucinations, `0` truncations):

| V2 Config (`A100-SXM4-80GB`, vLLM `0.35.0`) | Replicates (`n` reqs) | Cold `8k c=1 / c=64` (tok/s) | Cold `c=64` TTFT p50 | Warm `8k c=1 / c=64` (tok/s) | Warm `c=64` TTFT p50 | Parsed VRAM (`W+KV` / NVML Peak) | Exact-Arg Match vs BF16 |
|---|---:|---:|---:|---:|---:|---|---:|
| `Qwen3.8 BF16 kv=auto` | `r1` (`288`) | `18.1 / 43.9` | `62,675 ms` | `27.5 / 522.9` | `2,577 ms` | `50.1+20.8` / `72.5 GiB` | `100.0% (BF16 ref)` |
| `CT-INT4/8 kv=auto` | `r1+r2` (`576`) | `24.1 / 34.7` | `81,454 ms` | `59.3 / 541.8` | `3,302 ms` | `18.7+52.3` / `72.4 GiB` | `100.0% (+0.0 pp)` |
| `CT-INT4/8 kv=fp8` | `r1+r2` (`576`) | `24.0 / 35.9` | `79,969 ms` | `49.7 / 170.2` (`-68.6%`) | `15,098 ms` | `18.7+52.3` / `72.0 GiB` | `100.0% (+0.0 pp)` |

![V2 Direct Wall-Time Batch Goodput on A100-SXM4-80GB](figures_v2/fig2_throughput_vs_concurrency.png)
*V2 Figure 2 (A100-SXM4-80GB): Direct wall-time batch goodput showing the BF16 vs CT-INT4/8 Cold prefill crossover and the `-68.6%` Warm RAG `kv=fp8` collapse prior to V3 causal dissection.*

### V1 Still-Valid `A100-SXM4-40GB` Hardware Walls & Multi-Context Scaling (`3,107` Validated / `3,770` Total Rows)

| V1 Finding (`A100-SXM4-40GB`, `39.49 GiB` usable VRAM) | Exact Measured Evidence | Status |
|---|---|---|
| **Gemma 4-31B-FP8 Double Hardware Wall** | `kv=auto` requires `5.52 GiB` KV for 1 req at `20480` vs `2.92 GiB` available after `30.98 GiB` weights (max feasible seq len: `3,392` tok). `kv=fp8` was rejected on V1 SM80 by `TRITON_ATTN` (`triton_attn.py`, `global_head_dim=512`, `fp8e4nv` requires SM89+). | Valid 40GB/SM80 wall; both broken on V3 `B200` (`FLASHINFER / trtllm-gen`) |
| **40 GB Mamba Block Expansion under `kv=fp8`** | Under `--gpu-memory-utilization 0.92`, `kv=fp8` expanded Qwen3.8 Mamba blocks by `+48.6%` (`105 -> 156`), cutting Cold `c=16` queueing TTFT p50 by `-23.4%` (`10,724 -> 8,217 ms`, `CT-INT4/8 8k`) and `-52.9%` (`62,892 -> 29,644 ms`, `FP8 Marlin` pre-cal `12.4k`). | Valid 40GB memory-pressure benefit |
| **Multi-Context `2k / 8k / 16k` Scaling (`CT-INT4/8` vs `FP8 Marlin`)** | `CT-INT4/8` (`20.07 GiB`) delivered `1.37×` faster single-user decode (`TPOT p50 = 17.3–18.0 ms` vs `23.8–24.5 ms`), `2.31×` lower `16k c=16` TTFT (`30,412` vs `70,131 ms`), and fewer `16k c=64` timeouts (`6/64` vs `13/64`). | Valid 40GB calibrated Cold scaling |
| **Legacy V1 Metrics (Superseded by V2/V3)** | Legacy V1 Warm RAG reused prompts across tiers, estimated throughput via Little's Law (`47.8` vs true V2 `34.7 tok/s` Cold `c=64`), and aliased a single `nvidia-smi` snapshot into allocator fields. | Preserved verbatim in `data/results/`; superseded by V2/V3 |

---

## 10. V3 Publication Figures (`figures_v3_modal/`, 300 DPI)

![Figure 1: Warm RAG kv=fp8 Ratio & 2×2 Causal Crossover](figures_v3_modal/fig1_warm_rag_kv_fp8_ratio_and_causal_crossover.png)
*Figure 1: Warm RAG `Goodput(kv=fp8)/Goodput(kv=auto)` collapse on hybrid Qwen3.8 across A100 and B200 vs `+18.8%/+34.4%` gain on pure-attention Gemma 4 (left), and 2×2 double-dissociation causal flip (`7,488` vs `8,000` tokens, right).*

![Figure 2: Worker-PID CUDA Kernel Attribution Diff](figures_v3_modal/fig2_cuda_kernel_attribution_diff.png)
*Figure 2: Sustained `c=64` (`n=64`) worker-level PyTorch CUDA kernel diff proving Prefill linear GEMMs drive `72.2%–95.2%` of the slowdown (`3.68×–3.74×` A100 CUDA kernel time) while B200 Decode GEMMs are `1.9%–2.0%` faster under `kv=fp8`.*

![Figure 3: 3-Way Roofline Crossover A100 vs B200](figures_v3_modal/fig3_roofline_crossover_a100_vs_b200.png)
*Figure 3: Ampere-to-Blackwell roofline inversion across Single-Stream (`c=1`), Cold Batch (`c=64`), and Warm RAG (`c=64`) for `BF16`, `FP8`, and `CT-INT4/8`.*

![Figure 4: 3-Tier Native HW FP8 W8A8 Efficiency vs SM80 Marlin & Gemma 4 Unlock](figures_v3_modal/fig4_hw_fp8_vs_sw_marlin_and_gemma4_unlock.png)
*Figure 4: Vendor-neutral 3-tier native HW FP8 W8A8 (`RTX PRO 6000`, `B200`) vs SM80 SW Marlin (`A100`) throughput, unrounded speedup multipliers (`3.92×`/`2.15×`, `9.36×`/`4.91×`), hourly capacity, and VRAM density (left), alongside `Gemma 4-31B-FP8` double-wall unlock on `B200` (`FLASHINFER / trtllm-gen`) at `8k`/`16k` (right).*

![Figure 5: Open-Loop Poisson QPS SLO Curves](figures_v3_modal/fig5_open_loop_poisson_qps_slo.png)
*Figure 5: Open-loop Poisson arrival sweep (`0.5–8.0 QPS`, Warm `8k`) showing A100 `CT-INT4/8 kv=fp8` `16×` SLO collapse vs `100.0%` SLO on B200 (`31–44 ms` across `0.5–8 QPS` for `kv=auto` vs `102.3 ms` at `8 QPS` for `kv=fp8`).*

![Figure 6: 72-Prompt Hard Quality Breakpoint Suite](figures_v3_modal/fig6_hard_eval_quality_breakpoint.png)
*Figure 6: Deterministic 72-prompt hard-eval accuracy (`48/72 = 66.7%`, 95% Clopper-Pearson `[54.6%, 77.3%]`, `0` discordant pairs, paired McNemar `p = 1.0`) across all 7 live A100 and B200 configs; Family B `0/24` without CoT.*

---

## 11. Methodology & Epistemic Invariants

- **Separated Experiment Regimes:** Cold Prefill runs with `--no-enable-prefix-caching` and unique byte-0 nonces in both system and user messages (`0%` cache hit). Warm Shared-Prefix RAG runs with `--enable-prefix-caching`, an explicit `shared_prefix_sha256`, 1 excluded warmup request, and strictly disjoint query sets across all tiers and replicates (`0` prompt-ID overlap verified by `audit_v3`).
- **Token Calibration (`CHARS_PER_TOKEN=2.45`):** Initial V1 pre-calibration runs used `4.0` chars/token, overflowing `16k` prompts above `max_model_len=20480` (`576` HTTP 400s). Calibrating to `2.45` against the real Qwen3.8 and Gemma 4 tokenizers produced V1 calibrated baselines of `1,871 / 7,626 / 15,449` tokens on Qwen3.8 (and V3 `8k` byte-0 nonce prompt medians of `7,714` Cold / `7,726` Warm tokens) with `0` context overflows across all subsequent V1, V2, and V3 runs. Context buckets are never pooled.
- **Per-Suite Generation Budgets (`max_tokens`):** `256` (Level 3 closed-loop), `128` (Open-Loop Poisson QPS & `C1` causal ablation), `384` (72-prompt Hard Eval), `64` (Level 4 kernel profiling), `32` (Level 2 strict smoke).
- **Direct Wall-Time Goodput & Telemetry:** Every closed-loop tier records `tier_start_ts`, `tier_end_ts`, and `tier_wall_time_sec` (first dispatch to last completion) alongside a `100 ms` background `pynvml` sampler (`nvml_peak_used_mib`, `nvml_mean_used_mib`) and parsed vLLM startup weight/KV telemetry.
- **Statistics & Non-Determinism Honesty:** Latency percentiles report `p50 / p95 / p99` with `p99` suppressed (`null`/`N/A`) whenever `n < 50` (enforced across both closed-loop `bench/analyze.py` and open-loop `bench/open_loop_bench.py`). Request-level 95% bootstrap CIs use `n=2000` SHA-256-seeded resamples and quantify within-run request variance only (for `k=1` cells such as `RTX PRO 6000` and `C1` causal ablation, these are not independent multi-run replications). Replicate-level cluster-bootstrap CIs are emitted only when `k >= 3` (such as `B200 FP8 kv=auto`, `k=3`, with `27` ordered / `10` distinct multiset resamples) and suppressed for `k < 3`. Generation uses `temperature=0.0`, `top_p=1.0`, `seed=42`, `enable_thinking=False`; we explicitly do not claim bit-exact GPU determinism from `temperature=0.0` alone.
- **Strict `--require-live` CI Gate & Complete Evidence Provenance:** `bench/audit_v3.py` enforces fail-closed integrity checks across schema validation, direct `SHA256SUMS` hash verification (`289/289` tracked files), critical worker package pins (including `flashinfer-python`), and zero request errors by default (use `--allow-request-errors` to explicitly downgrade request errors to warnings). Under `--require-live`, `audit_v3.py` additionally fails closed if `v3_execution_manifest.json` or `requirements-worker-lock-actual.txt` is missing, or if `--skip-sha256` is passed. `data/results_v3_modal_20261225/` includes the sanitized [`v3_execution_manifest.json`](data/results_v3_modal_20261225/v3_execution_manifest.json) (cloud billing telemetry and local host paths stripped), all 3 hardware probes, all 4 worker lock files, and all 10 profiling server logs (`profiles/*/vllm_profile_server.log`), and passes `bench/audit_v3.py --require-live` directly in CI (`rc=0`, `0` errors, `0` warnings, `manifest_present: true`; full audit snapshot in [`reports/v3_modal_integrity_audit.json`](reports/v3_modal_integrity_audit.json)). Note on `A1_hw_probe` in the manifest: the remote A100 hardware probe succeeded and wrote `hardware_probe_modal_a100_80g.json` cleanly, while the local client wrapper returned `rc=1` solely due to missing local `torch` during Modal object deserialization.

---

## 12. Repository Layout, Artifact Index, Reproducibility & Citation

### Artifact Index
- **8-Page PDF Engineering Dossier:** [`docs/LEXVARD_vLLM_Quant_Breakpoint_Dossier_V3.pdf`](docs/LEXVARD_vLLM_Quant_Breakpoint_Dossier_V3.pdf)
- **Markdown Engineering Dossier:** [`docs/LEXVARD_DOSSIER_VLLM_QUANT_V3.md`](docs/LEXVARD_DOSSIER_VLLM_QUANT_V3.md)
- **Production Decision Matrix & Vendor-Neutral TCO Model:** [`docs/PRODUCTION_DECISION_MATRIX.md`](docs/PRODUCTION_DECISION_MATRIX.md)
- **Upstream `vllm-project/vllm` Discussion:** [`vllm-project/vllm#55196` (evidence comment)](https://github.com/vllm-project/vllm/issues/55196#issuecomment-8083119981) | [`vllm-project/vllm#75715` (KV Cache Manager Overhaul RFC)](https://github.com/vllm-project/vllm/issues/75715)
- **Claim-Evidence Register:** [`reports/claim_evidence_register_v3.md`](reports/claim_evidence_register_v3.md)
- **Canonical Machine-Readable Summary:** [`reports/analysis_summary_v3_modal_20261225.json`](reports/analysis_summary_v3_modal_20261225.json)
- **Strict Integrity Audit (`rc=0`):** [`reports/v3_modal_integrity_audit.json`](reports/v3_modal_integrity_audit.json)
- **Model Registry, Checksums & Raw Trace Anchor:** [`reports/model_registry.json`](reports/model_registry.json) | [`data/results_v3_modal_20261225/SHA256SUMS`](data/results_v3_modal_20261225/SHA256SUMS) (`289/289` files, primary `vllm==0.35.0`) | [`data/results_v3_6_compat_b200/SHA256SUMS`](data/results_v3_6_compat_b200/SHA256SUMS) (`12/12` files, `vllm==0.36.0` B200 compat probe) | [`data/results_v3_modal_20261225/profiles/RAW_TRACES_SHA256SUMS.txt`](data/results_v3_modal_20261225/profiles/RAW_TRACES_SHA256SUMS.txt) (`30` raw traces)
- *Raw Profiler Traces Note:* Large gzipped PyTorch Chrome trace dumps (`*.pt.trace.json.gz`, `30` files totaling `160.5 MiB` across `profiles/` and `level2_smoke/`) are excluded from git via `.gitignore` due to size, SHA-256 anchored in [`data/results_v3_modal_20261225/profiles/RAW_TRACES_SHA256SUMS.txt`](data/results_v3_modal_20261225/profiles/RAW_TRACES_SHA256SUMS.txt), and published as the `v3_modal_20261225_cuda_traces.tar` asset on the GitHub Release. All 10 profiling server logs (`profiles/*/vllm_profile_server.log`), all parsed kernel attribution tables (`kernel_profile_a100_80g.{json,csv}`, `kernel_profile_b200.{json,csv}`), the sanitized `v3_execution_manifest.json`, all 3 hardware probes, all 4 worker lock files, and all 4,976 V3 closed-loop + 1,480 external-validity/ablation rows are committed directly in Git.

### Directory Layout
```text
bench/                           # Benchmark harness, schemas, dataset, validator, prefix_alignment, audit_v3, open_loop_bench, hard_eval, profile_kernels, secret_scan
scripts/                         # Ephemeral GPU runners, Phase 4 figure/PDF/doc generator, cross-doc consistency verifier
tests/                           # Unit tests covering schemas, prefix alignment, audit invariants, causal/budget guards, hard-eval McNemar, runners
docs/                            # LEXVARD V3 Dossier (MD + 8-page PDF), Production Decision Matrix
figures_v3_modal/                # 6 canonical V3 300-DPI PNG figures (vendor-neutral)
reports/                         # Canonical V3 JSON summary, integrity audit JSON, claim-evidence register, model registry
data/results_v3_modal_20261225/  # Audited primary V3 (vllm==0.35.0) raw JSONLs, statuses, causal ablation, open-loop, hard-eval, kernel summaries, SHA256SUMS
data/results_v3_6_compat_b200/   # Isolated 4-cell vllm==0.36.0 B200 C1 compatibility probe (#50991 default hybrid APC, OMP_NUM_THREADS=1), SHA256SUMS
data/results_v2/ & figures_v2/   # Historical V2 canonical A100-SXM4-80GB dataset & figures (immutable)
data/results/ & figures/         # Historical V1 exploratory A100-SXM4-40GB dataset & figures (immutable)
```

### Exact Reproduction & Verification Commands
```bash
# 1. Local setup & verification gate (CPU-only)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/ruff check bench tests scripts
.venv/bin/python -m pytest -v
.venv/bin/python -m bench.secret_scan --all
(cd data/results_v3_modal_20261225 && sha256sum -c SHA256SUMS)

# 2. Strict live V3 artifact audit (289/289 SHA-256 + v3_execution_manifest.json + flashinfer-python pin check) & cross-doc consistency (CPU-only)
.venv/bin/python -m bench.audit_v3 \
  --results-dir data/results_v3_modal_20261225 \
  --kernel-profile data/results_v3_modal_20261225/profiles/kernel_profile_a100_80g.json \
  --kernel-profile data/results_v3_modal_20261225/profiles/kernel_profile_b200.json \
  --model-registry reports/model_registry.json \
  --worker-lock requirements-worker-lock.txt \
  --require-live \
  --audit-out /tmp/v3_live_audit.json
.venv/bin/python scripts/verify_v3_doc_consistency.py

# 3. Single-GPU live reproduction entrypoints (requires CUDA GPU + pinned vllm==0.35.0)
# 3a. Closed-loop cell (Cold Prefill + Warm Shared-Prefix RAG, max_tokens=256)
python -m bench.worker_cell \
  --experiment-id v3_b200_qwen38_fp8_kv_auto --job-id repro_b200_fp8 \
  --model-repo Qwen/Qwen3.8-27B-FP8 --model-family qwen3_8 \
  --hf-commit-sha c3a462cc3d38cf351f3b26cbd763469eeb74ef81 \
  --hardware-target B200-180GB --quant-format fp8 --kv-cache-dtype auto \
  --output-dir data/repro_v3 --cold-buckets 8k --warm-buckets 8k \
  --cold-concurrencies 1 64 --warm-concurrencies 1 64 --max-tokens 256

# 3b. Open-loop Poisson QPS serving sweep (against running vLLM server, max_tokens=128)
python -m bench.open_loop_bench \
  --experiment-id repro_ol_fp8_auto --model-repo Qwen/Qwen3.8-27B-FP8 \
  --base-url http://127.0.0.1:8000 --output-dir data/repro_v3 \
  --qps 0.5 1.0 2.0 4.0 8.0 --requests-per-qps 24 --max-tokens 128

# 3c. Deterministic 72-prompt Hard Quality Breakpoint Suite (against running vLLM server, max_tokens=384)
python -m bench.hard_eval \
  --experiment-id repro_he_fp8_auto --model-repo Qwen/Qwen3.8-27B-FP8 \
  --base-url http://127.0.0.1:8000 --output-dir data/repro_v3 \
  --concurrency 4 --max-tokens 384 --tasks-per-family 24

# 3d. Isolated Level 4 worker-PID PyTorch CUDA kernel profiling (max_tokens=64)
python -m bench.profile_kernels \
  --output-dir data/repro_v3/profiles \
  --summary-out data/repro_v3/profiles/kernel_profile_repro.json \
  --backend torch_profiler --profile-suite stage2_a100 \
  --model-registry reports/model_registry.json
```

### Citation

Metadata is provided in [`CITATION.cff`](CITATION.cff) (Apache-2.0 [`LICENSE`](LICENSE), contribution guide in [`CONTRIBUTING.md`](CONTRIBUTING.md)):

```bibtex
@software{lexvard_vllm_quant_breakpoint_bench_2026,
  author       = {{LEXVARD Engineering Research}},
  title        = {vllm-quant-breakpoint-bench: Reproducible vLLM Quantization, Hybrid Mamba/Attention KV-Cache, and Quality Breakpoint Benchmark},
  version      = {3.4.0},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/insidebeside/vllm-quant-breakpoint-bench},
  license      = {Apache-2.0}
}
```
