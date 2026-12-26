# [DRAFT - FOR HUMAN REVIEW ONLY, DO NOT AUTO-PUBLISH]
# Upstream vLLM Evidence Package: Comments for `vllm-project/vllm#55196` & `vllm-project/vllm#75715`

> **Status:** Draft prepared by LEXVARD Engineering Research for maintainer/owner review prior to manual posting on `vllm-project/vllm`. Zero em-dashes; all numbers trace directly to `reports/analysis_summary_v3_modal_20261225.json` (`289/289` SHA-256 verified, `audit_v3.py --require-live` PASS `rc=0`).

---

## Part 1: Evidence Comment for `vllm-project/vllm#55196`

### Serving-Performance Impact of Hybrid Mamba/Attention `block_size` Inflation (`832 -> 1,600`) Under `--kv-cache-dtype fp8`

While `#55196` focuses on the **memory-capacity** impact of hybrid page-size alignment (`vllm/platforms/interface.py:1206`/`:1233`, `vllm/v1/core/kv_cache_utils.py:908`), we measured a severe **serving-performance cliff** on the exact same mechanism when `--enable-prefix-caching` is active. Note that **`#50991` (v0.36.0)** enables hybrid/Mamba prefix caching by default, substantially widening the production blast radius for users combining hybrid models with `--kv-cache-dtype fp8`.

#### Environment (Pinned Zero-Confound Stack)
- **vLLM:** `0.35.0` (V1 engine), `torch==2.14.0+cu130`, `triton==3.8.0`, `flashinfer-python==0.7.6.post1`, `transformers==5.25.1`, `compressed-tensors==0.20.1`, Driver `620.70.10`.
- **Measured GPUs:** `NVIDIA A100 80GB PCIe` (SM `8.0`) and `NVIDIA B200` (180 GB HBM3e, SM `10.0`).
- **Affected Hybrid Models** (`Qwen3_5ForConditionalGeneration`, 48 linear/Mamba + 16 full attention layers, `mamba_ssm_dtype="float32"`): `Qwen/Qwen3.8-27B` (`37561816`), `Qwen/Qwen3.8-27B-FP8` (`c3a462cc`), `nicosuter/Qwen3.8-27B-AWQ` (`compressed-tensors` INT4/INT8, `6918041e`).
- **Pure-Attention Control (Same B200 GPU):** `LargitData/gemma-4-31b-it-fp8` (`b51a7d31`) with `--limit-mm-per-prompt '{"image": 0, "video": 0}'` runs **`FLASHINFER` (`kv=auto`) / `FLASHINFER [kv_cache=fp8]` (`kv=fp8`)** (`decode_backend=trtllm-gen`, `kv cache group sizes (64, 64, 64, 64, 64, 128)`, `kv lcm block_size 128 -> 128`) and **gains `+18.8%` (`8k`) / `+34.4%` (`16k`)** under `kv=fp8`.

#### Observed EngineCore Logs (`interface.py:1206`/`:1233` & `kv_cache_utils.py:908`)
```text
# kv_cache_dtype="auto" (BF16)
INFO [platforms/interface.py:1206] Setting attention block size to 832 tokens to ensure that attention page size is >= mamba page size.
INFO [platforms/interface.py:1233] Padding mamba page size by 6.26% to ensure that mamba page size and attention page size are exactly equal.
INFO [v1/core/kv_cache_utils.py:908] kv cache group sizes (832, 832, 832, 832)

# kv_cache_dtype="fp8"
INFO [platforms/interface.py:1206] Setting attention block size to 1600 tokens to ensure that attention page size is >= mamba page size.
INFO [platforms/interface.py:1233] Padding mamba page size by 2.17% to ensure that mamba page size and attention page size are exactly equal.
INFO [v1/core/kv_cache_utils.py:908] kv cache group sizes (1600, 1600, 1600, 1600)
```

#### Four-Pillar Empirical Proof (Warm Shared-Prefix RAG `8k`, V3 nonce medians `7,714` Cold / `7,726` Warm)
1. **Cross-Architecture Goodput & Hit-Rate Cliff:** Doubling `block_size` from `832 -> 1,600` leaves up to `1,599` uncached shared-prefix tail tokens per request, dropping prefix-cache hit rate from **`95.4%` -> `81.5%` (`-13.9 pp`)** in isolated Level 4 `c=64` profiling logs (`94.9%–96.0%` vs `81.5%–82.1%` across Level 3 multi-tier cumulative logs) and collapsing Warm RAG `c=64` goodput by **`-52.5%` to `-70.8%`** on both A100 SM80 and B200 SM100 (even with the identical `FLASHINFER` backend on B200). On open-loop Poisson serving (`TTFT <= 2s & TPOT <= 50ms`, `n=24/QPS`, `max_tokens=128`), A100 `CT-INT4/8` suffers a `16×` SLO capacity drop (`100.0%` @ `8.0 QPS` -> `0.0%` @ `>= 2.0 QPS`), and B200 `FP8` suffers `2.31×` higher TTFT p50 (`44.3 -> 102.3 ms`).

| GPU (`vllm==0.35.0`) | Model | Attention Backend (`auto` / `fp8`) | `block_size` (`auto` -> `fp8`) | Warm `c=64` `kv=auto` (tok/s) | Warm `c=64` `kv=fp8` (tok/s) | Goodput Delta | TTFT p50 (`auto` -> `fp8`) |
|---|---|---|---|---:|---:|---:|---:|
| `A100 80GB PCIe` (SM80) | `Qwen3.8 BF16` | `FLASH_ATTN` / `FLASHINFER` | `832 -> 1,600` | `495.4` | `174.8` | **`-64.7%`** | `2,690.1 -> 13,721.2 ms` |
| `A100 80GB PCIe` (SM80) | `Qwen3.8 CT-INT4/8` | `FLASH_ATTN` / `FLASHINFER` | `832 -> 1,600` | `534.8` | `156.0` | **`-70.8%`** | `3,451.3 -> 16,477.3 ms` |
| `A100 80GB PCIe` (SM80) | `Qwen3.8 FP8` (Marlin) | `FLASH_ATTN` / `FLASHINFER` | `832 -> 1,600` | `472.9` | `139.3` | **`-70.5%`** | `3,766.8 -> 18,537.1 ms` |
| `NVIDIA B200` (SM100) | `Qwen3.8 FP8` (W8A8) | **`FLASHINFER` / `FLASHINFER`** | `832 -> 1,600` | `2,321.6` | `1,102.8` | **`-52.5%`** | `493.3 -> 2,599.0 ms` |
| `NVIDIA B200` (SM100) | `Qwen3.8 CT-INT4/8` | **`FLASHINFER` / `FLASHINFER`** | `832 -> 1,600` | `1,402.9` | `413.0` | **`-70.6%`** | `2,251.2 -> 8,774.7 ms` |
| `NVIDIA B200` (SM100) | **`Gemma 4-31B-FP8` (No Mamba)** | **`FLASHINFER` / `FLASHINFER [kv_cache=fp8]`** (`decode_backend=trtllm-gen`) | `64..128` (`kv lcm block_size 128 -> 128`) | `2,494.2` (`8k`) / `2,047.3` (`16k`) | **`2,963.1` (`8k`) / `2,751.8` (`16k`)** | **`+18.8%` / `+34.4%`** | `340.9 -> 307.9 ms` / `575.0 -> 380.7 ms` |

2. **B200 Worker CUDA Kernel Breakdown (`c=64`, `n=64`, `max_tokens=64`, Same `FLASHINFER` Backend):**
   - `B200 CT-INT4/8 kv=fp8` (`wall 3.558s -> 13.171s`, `+9,627.10 ms` CUDA time): FlashInfer FP8 Attention is only **`1.57%`** of total CUDA time (`2.21%` including `reshape_and_cache`), while excess prefill `marlin::Marlin` GEMMs consume **`88.78%`** (`11,647.6 ms` of `13,118.7 ms`, `+9,138.3 ms` = `94.9%` of total delta; decode Marlin is `-2.0%` faster: `313.8 -> 307.5 ms`).
   - `B200 FP8 W8A8 kv=fp8` (`wall 1.972s -> 4.560s`, `+2,638.44 ms`): prefill `cutlass_3x_gemm_fp8_blockwise` explodes **`6.0×`** (`383.9 -> 2,297.6 ms`, `72.5%` of total delta), while decode GEMM is **`-1.9%` faster** (`736.3 -> 722.4 ms`).
   - `A100 PCIe CT-INT4/8` (`wall 9.612s -> 35.237s`, `+25,519.02 ms`): Marlin linear GEMM bucket accounts for **`82.7%`** (`+21,093.17 ms`), while Attention/KV is `8.4%` (`+2,149.25 ms`).
3. **2×2 Causal Crossover (`C1`, `A100 80GB PCIe`, `CT-INT4/8`, `c=64`, `n=64`, `max_tokens=128`):** Adding **`+512` tokens (`+6.8%`)** to align the rendered prefix from `7,488` (`9 × 832`) to `8,000` (`5 × 1,600`) completely inverts the winner:

| Exact Shared Prefix | `kv=auto` (`block_size=832`, `FLASH_ATTN`) | `kv=fp8` (`block_size=1,600`, `FLASHINFER`) | Crossover Verdict |
|---|---:|---:|---|
| **`7,488` tokens (`9 × 832`)** | **`938.7 tok/s`** (`TTFT p50 = 1,323.9 ms`, `wall = 7.88s`, `hit=97.6%`) | `247.5 tok/s` (`TTFT p50 = 12,279.9 ms`, `wall = 28.77s`, `hit=83.5%`) | `kv=auto` wins **`3.79×`** (`kv=fp8` `-73.6%`) |
| **`8,000` tokens (`5 × 1,600`)** | `398.1 tok/s` (`TTFT p50 = 6,586.3 ms`, `wall = 18.45s`, `-57.6%`) | **`962.6 tok/s`** (`TTFT p50 = 1,231.4 ms`, `wall = 7.24s`, **`3.89×` jump**) | **`kv=fp8` wins `2.42×` & beats aligned `kv=auto` (`+2.5%`)** |

*Hit-rate footnote:* Both cells per `kv` dtype ran sequentially on the same server; post-`8,000` readings (`94.4%` auto, `90.8%` fp8) reflect vLLM's cumulative two-cell running counter.

4. **Pure-Attention Control:** On the exact same B200 GPU, `Gemma 4-31B-FP8` (`FLASHINFER / trtllm-gen`, `kv lcm block_size 128 -> 128`) **gains `+18.8%` (`8k`) and `+34.4%` (`16k`)** under `kv=fp8`.

5. **Live `vllm==0.36.0` B200 Compatibility Verification (`#50991` Default Hybrid APC, `OMP_NUM_THREADS=1`, Isolated Servers):**
   Re-running the 4-cell `C1` matrix on `NVIDIA B200` (`Qwen/Qwen3.8-27B-FP8`, `c=64`, `n=64/cell = 256` live completions, `0` errors, `max_tokens=128`, `OMP_NUM_THREADS=1`, **WITHOUT passing `--enable-prefix-caching` on the CLI**) with a fresh isolated `vllm serve` subprocess and separate log per cell (`data/results_v3_6_compat_b200/`, `12/12` SHA-256 verified) confirms the exact same behavior on **`vllm==0.36.0`**:
   - Default hybrid APC activates automatically without CLI flags: `config/model.py:2587` (`Generative hybrid models support prefix caching.`) -> `v1/engine/core.py:162` (`enable_prefix_caching=True`).
   - `platforms/interface.py:1231` still doubles `block_size` from `832` (`auto`, `interface.py:1258` `6.26%` Mamba pad, `kv_cache_utils.py:907` `(832, 832, 832, 832)`) to `1,600` (`fp8`, `interface.py:1258` `2.17%` Mamba pad, `kv_cache_utils.py:907` `(1600, 1600, 1600, 1600)`), with `FLASHINFER` selected on all 4 cells and zero `OMP_NUM_THREADS` warnings.

| Exact Shared Prefix (`vllm==0.36.0`, B200 `Qwen3.8-27B-FP8`) | `kv=auto` (`block_size=832`, `FLASHINFER`, isolated hit) | `kv=fp8` (`block_size=1,600`, `FLASHINFER`, isolated hit) | Crossover Verdict |
|---|---:|---:|---|
| **`7,488` tokens (`9 × 832`)** | **`2,944.0 tok/s`** (`TTFT p50 = 280.5 ms`, `p95 = 281.5 ms`, `wall = 2.51s`, `hit = 97.6%`) | `1,359.7 tok/s` (`TTFT p50 = 2,701.7 ms`, `p95 = 3,392.4 ms`, `wall = 5.56s`, `hit = 83.5%`) | `kv=auto` wins **`2.17×`** (`kv=fp8` **`-53.8%`**) |
| **`8,000` tokens (`5 × 1,600`)** | `1,964.5 tok/s` (`TTFT p50 = 1,240.9 ms`, `p95 = 1,527.0 ms`, `wall = 3.82s`, `hit = 91.4%`, `-33.3%`) | **`3,126.3 tok/s`** (`TTFT p50 = 252.0 ms`, `p95 = 253.2 ms`, `wall = 2.40s`, `hit = 97.7%`, **`2.30×` jump**) | **`kv=fp8` wins `1.59×` & beats aligned `kv=auto` (`+6.2%`)** |

   *Artifacts:* `data/results_v3_6_compat_b200/v036_compat_summary.json`, `vllm_server_{auto,fp8}_{7488,8000}.log`, `c1_b200_v036_*.jsonl`, `hardware_probe_b200_v036.json`, `requirements-worker-lock-v036.txt`.

#### Minimal Reproducer
```bash
# 1. Start vLLM 0.35.0 on measured A100 / B200 with OMP_NUM_THREADS=1 & --enable-prefix-caching
OMP_NUM_THREADS=1 VLLM_LOGGING_LEVEL=DEBUG vllm serve nicosuter/Qwen3.8-27B-AWQ \
  --revision 6918041e51da39125154efd3d987607c5d2bd287 \
  --max-model-len 20480 --gpu-memory-utilization 0.90 --max-num-seqs 64 --seed 42 \
  --enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --kv-cache-dtype fp8   # repeat with --kv-cache-dtype auto
```
```python
# 2. Self-contained client (`pip install httpx numpy transformers`):
#    Builds exact 7,488-token (9×832) and 8,000-token (5×1,600) post-template shared prefixes,
#    sends 1 warmup + 64 concurrent streaming requests to /v1/chat/completions, and prints TTFT p50 & goodput.
import asyncio
import json
import time
import httpx
import numpy as np
from transformers import AutoTokenizer

MODEL = "nicosuter/Qwen3.8-27B-AWQ"
REV = "6918041e51da39125154efd3d987607c5d2bd287"
MARKER = "QUERY_BOUNDARY_MARKER"
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)


def build_exact_prefix(target_tokens: int) -> str:
    def _plen(txt: str) -> int:
        rendered = tok.apply_chat_template(
            [{"role": "system", "content": txt}, {"role": "user", "content": MARKER}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return len(tok.encode(rendered.split(MARKER, 1)[0], add_special_tokens=False))

    unit = " [NODE-LOG] service=gateway region=us-east-1 status=NOMINAL latency_p99=18ms."
    header = f"SRE analyst (target={target_tokens}). Answer concisely in JSON.\n"
    lo, hi = 1, 1200
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _plen(header + unit * mid) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    text = header + unit * lo
    while _plen(text) < target_tokens:
        for pad in (" ok", " .", " a"):
            if _plen(text) < _plen(text + pad) <= target_tokens:
                text += pad
                break
    assert _plen(text) == target_tokens
    return text


async def send_one(client: httpx.AsyncClient, sys_prefix: str, i: int) -> tuple[float, int]:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": f"Query {i}: return concise JSON status."},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    first_t, out_tok = None, 0
    async with client.stream("POST", "http://127.0.0.1:8000/v1/chat/completions", json=payload) as r:
        r.raise_for_status()
        async for ln in r.aiter_lines():
            if not ln.startswith("data:") or ln[5:].strip() == "[DONE]":
                continue
            chunk = json.loads(ln[5:])
            if chunk.get("usage"):
                out_tok = int(chunk["usage"]["completion_tokens"])
            if (chunk.get("choices") or [{}])[0].get("delta", {}).get("content") and first_t is None:
                first_t = time.perf_counter()
    return ((first_t or time.perf_counter()) - t0) * 1000.0, out_tok


async def main() -> None:
    async with httpx.AsyncClient(timeout=300.0, limits=httpx.Limits(max_connections=128)) as client:
        for target in (7488, 8000):
            prefix = build_exact_prefix(target)
            await send_one(client, prefix, -1)  # excluded warmup to populate prefix cache
            t0 = time.perf_counter()
            res = await asyncio.gather(*[send_one(client, prefix, i) for i in range(64)])
            wall = time.perf_counter() - t0
            ttfts, toks = [x[0] for x in res], sum(x[1] for x in res)
            print(f"prefix={target} tok | goodput={toks / wall:.1f} tok/s | TTFT_p50={np.median(ttfts):.1f} ms")


asyncio.run(main())
# Expected on A100 80GB PCIe: EngineCore logs `Setting attention block size to 832` (auto) vs `1600` (fp8),
# and kv=fp8 jumps 3.89× in goodput / 10.0× lower TTFT p50 at 8,000 tokens.
```

#### Why `--block-size` Cannot Override This & Actionable Fixes
In V1's unified `KVCacheManager`, `vllm/platforms/interface.py:1206` enforces `attention_page_bytes >= mamba_page_bytes` and `interface.py:1233` pads the Mamba page to match so attention blocks and Mamba state pages share one physical pool. Passing a smaller `--block-size` would violate that invariant and is not a valid workaround. Actionable fixes: (1) decouple prefix-cache hashing/sub-block granularity from physical Mamba state page size (Phase 3 Slab Allocator in `#75715`), and (2) short-term startup `WARNING` in `interface.py` whenever `kv_cache_dtype="fp8"` inflates hybrid `block_size >= 1024` with `--enable-prefix-caching` active.

---

## Part 2: Short Cross-Link Comment for `vllm-project/vllm#75715` (KV Cache Manager Overhaul RFC)

Cross-linking quantitative serving-performance evidence from `#55196` to motivate Phase 3 Slab Allocator (`#71224` / `#74739`) decoupling of attention prefix-cache block size from Mamba state page size:

- On hybrid `Qwen3.8-27B` (48 linear/Mamba + 16 full attention layers) under `vllm==0.35.0`, `--kv-cache-dtype fp8` + `--enable-prefix-caching` doubles `block_size` (`832 -> 1,600` via `interface.py:1206`), dropping Warm Shared-Prefix RAG `8k` hit rate from `95.4% -> 81.5%` and collapsing `c=64` goodput by **`-52.5%` to `-70.8%`** on both A100 SM80 and B200 SM100 (while pure-attention `Gemma 4-31B-FP8` gains `+18.8%` / `+34.4%` on the same B200).
- Worker CUDA traces on B200 (`FLASHINFER` for both dtypes) confirm FlashInfer FP8 attention is only `1.57%` of CUDA time while excess prefill GEMMs consume `88.78%` (`CT-INT4/8`) / `6.0×` (`FP8 W8A8`), and a 2×2 prefix-alignment intervention (`7,488 -> 8,000` tok, `+512` tok) flips `kv=fp8` by **`3.89×`** (`247.5 -> 962.6 tok/s`).
- **Verified live on `vllm==0.36.0` (B200 `Qwen3.8-27B-FP8`, `OMP_NUM_THREADS=1`, NO `--enable-prefix-caching` CLI flag, 4 isolated servers):** `#50991` enables `enable_prefix_caching=True` by default while `platforms/interface.py:1231` still doubles `block_size` (`832 -> 1,600`), reproducing the exact double-dissociation with strictly non-cumulative hit rates (`7,488` tok: `kv=auto` `2,944.0 tok/s` / `97.6%` hit vs `kv=fp8` `1,359.7 tok/s` / `83.5%` hit = `-53.8%`; `8,000` tok: `kv=fp8` jumps **`2.30×`** to `3,126.3 tok/s` / `97.7%` hit / `252.0 ms` TTFT p50, beating aligned `kv=auto` by `+6.2%`, while `kv=auto` drops `-33.3%` to `1,964.5 tok/s` / `91.4%` hit; full logs/JSONLs in `data/results_v3_6_compat_b200/`).
- With `#50991` enabling hybrid prefix caching by default (and related hybrid KV work in `#71516` and `#60838` / PR `#61182`), we are happy to contribute our Warm RAG `8k` + `C1` (`7,488` vs `8,000` tok) crossover as a Phase 3 acceptance test.
- `@LucasWilkinson`: while Phase 3 Slab Allocator lands, would you welcome a narrow observability PR in `vllm/platforms/interface.py` emitting an actionable startup `WARNING` for `v0.36` to `v0.38` when hybrid `kv_cache_dtype="fp8"` inflates `block_size >= 1024` with prefix caching enabled?
