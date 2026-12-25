# [DRAFT - FOR HUMAN REVIEW ONLY, DO NOT AUTO-PUBLISH]
# [Performance Bug] Hybrid Mamba/Attention `kv_cache_dtype="fp8"` Doubles Prefix-Cache `block_size` (`832 -> 1,600`), Causing `-52.5%` to `-70.8%` Warm Shared-Prefix RAG Regression on Both Ampere (SM80) and Blackwell (SM100)

> **Status:** Draft prepared by LEXVARD Engineering Research for maintainer/owner review prior to manual submission to `vllm-project/vllm`.

## Environment
- **vLLM version:** `0.35.0` (V1 engine)
- **PyTorch / Triton / FlashInfer:** `torch==2.14.0+cu130`, `triton==3.8.0`, `flashinfer-python==0.7.6.post1`, `transformers==5.25.1`, `compressed-tensors==0.20.1`
- **GPUs measured (identical pinned wheel stack):**
  1. `NVIDIA A100 80GB PCIe` (SM `8.0`, Driver `620.70.10`)
  2. `NVIDIA B200` (180 GB HBM3e, SM `10.0`, Driver `620.70.10`)
- **Affected Hybrid Models (48 linear/Mamba + 16 full attention layers, `mamba_ssm_dtype="float32"`):**
  - `Qwen/Qwen3.8-27B` (BF16, rev `37561816e66b5b9153b1b64c10968c18c1e6f4a0`)
  - `Qwen/Qwen3.8-27B-FP8` (FP8, rev `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`)
  - `nicosuter/Qwen3.8-27B-AWQ` (`compressed-tensors` INT4/INT8, rev `6918041e51da39125154efd3d987607c5d2bd287`)
- **Unaffected Pure-Attention Control Model (same B200 GPU, same workload):**
  - `LargitData/gemma-4-31b-it-fp8` (rev `b51a7d319b6265c2579327616bbf4d687cdfdfb4`). With `--limit-mm-per-prompt '{"image": 0, "video": 0}'`, vLLM disables `mm_prefix` mode and selects **`FLASHINFER` (`kv=auto`) / `FLASHINFER [kv_cache=fp8]` (`kv=fp8`)** with `decode_backend=trtllm-gen`, `kv cache group sizes (64, 64, 64, 64, 64, 128)`, and `kv lcm block_size 128 -> 128` (unchanged). It **GAINS `+18.8%` (`8k`) and `+34.4%` (`16k`)** under `kv_cache_dtype="fp8"`. (`TRITON_ATTN` was only selected on V1 SM80 `A100-40GB`, where `fp8e4nv` failed.)

## Summary of the Bug
When enabling `--kv-cache-dtype fp8` together with `--enable-prefix-caching` on hybrid Mamba/Attention models (`Qwen3_5ForConditionalGeneration`), vLLM's hybrid page-size alignment logic (`vllm/platforms/interface.py:1206`) enforces `attention_page_bytes >= mamba_page_bytes` (and `interface.py:1233` pads the Mamba page size to match for V1's unified `KVCacheManager`). Because `fp8` halves the KV bytes per token relative to `bfloat16`, vLLM **doubles the attention block size from `832` tokens to `1,600` tokens**:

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

Because automatic prefix caching hashes and caches **only full blocks**, doubling `block_size` from `832` to `1,600` tokens creates severe prefix-boundary fragmentation (up to `1,599` uncached shared-prefix tail tokens per request). On V3 `8k` shared-prefix RAG workloads (median prompt `7,726` tokens Warm / `7,714` tokens Cold with byte-0 nonces):
- Prefix cache hit rate drops from **`95.4%` -> `81.5%` (-13.9 pp)** in isolated Level 4 `c=64` (`n=64`) profiling logs (and **`94.9%–96.0%` vs `81.5%–82.1%`** across Level 3 multi-tier cumulative Warm RAG logs), forcing **`~4.0×` more prompt tokens per request** to be re-prefilled through all 64 layers.
- Warm Shared-Prefix RAG `c=64` direct goodput collapses **`-52.5%` to `-70.8%`** across **all weight formats** (`BF16`, `FP8`, `INT4/INT8`) and **both measured Ampere SM80 (`A100 80GB PCIe`) and Blackwell SM100 (`NVIDIA B200`)** (even when both `kv=auto` and `kv=fp8` use the **exact same `FLASHINFER` attention backend** on B200).
- Open-loop Poisson serving (`TTFT <= 2s & TPOT <= 50ms`, `n=24/QPS`, `max_tokens=128`) on A100 suffers a **`16×` SLO-capacity cliff** (`100.0%` SLO at `8.0 QPS` with `kv=auto` -> `0.0%` SLO at `>= 2.0 QPS` with `kv=fp8`), and on B200 suffers `2.31×` higher TTFT p50 (`44.3 -> 102.3 ms`) and `1.60×` higher TPOT p50 (`9.9 -> 15.8 ms`) at `8.0 QPS`.

## Quantitative Evidence (Benchmarks + Worker CUDA Kernel Traces)

*Metric & Generation Definitions:* Direct wall-time batch goodput = `sum(out_tok) / sum(tier_wall_s)`; TTFT p50 = pooled request-level median across all `64 × k` non-warmup completions in the tier (`reports/analysis_summary_v3_modal_20261225.json`). Per-suite `max_tokens`: `256` (Level 3 closed-loop), `128` (Open-Loop & `C1` ablation), `384` (Hard Eval), `64` (Level 4 kernel profile), `32` (Level 2 smoke).

### 1. Cross-Architecture Warm RAG `8k` (`c=64`) Regression vs Pure-Attention Control

| GPU (Exact `vllm==0.35.0`) | Model | Attention Backend (`auto` / `fp8`) | `block_size` (`auto` -> `fp8`) | Warm `c=64` `kv=auto` (tok/s) | Warm `c=64` `kv=fp8` (tok/s) | Goodput Delta | TTFT p50 (`auto` -> `fp8`) |
|---|---|---|---|---:|---:|---:|---:|
| `A100 80GB PCIe` (SM80) | `Qwen3.8 BF16` | `FLASH_ATTN` / `FLASHINFER` | `832 -> 1,600` | `495.4` | `174.8` | **`-64.7%`** | `2,690.1 -> 13,721.2 ms` |
| `A100 80GB PCIe` (SM80) | `Qwen3.8 CT-INT4/8` | `FLASH_ATTN` / `FLASHINFER` | `832 -> 1,600` | `534.8` | `156.0` | **`-70.8%`** | `3,451.3 -> 16,477.3 ms` |
| `A100 80GB PCIe` (SM80) | `Qwen3.8 FP8` (Marlin) | `FLASH_ATTN` / `FLASHINFER` | `832 -> 1,600` | `472.9` | `139.3` | **`-70.5%`** | `3,766.8 -> 18,537.1 ms` |
| `NVIDIA B200` (SM100) | `Qwen3.8 FP8` (W8A8) | **`FLASHINFER` / `FLASHINFER`** | `832 -> 1,600` | `2,321.6` | `1,102.8` | **`-52.5%`** | `493.3 -> 2,599.0 ms` |
| `NVIDIA B200` (SM100) | `Qwen3.8 CT-INT4/8` | **`FLASHINFER` / `FLASHINFER`** | `832 -> 1,600` | `1,402.9` | `413.0` | **`-70.6%`** | `2,251.2 -> 8,774.7 ms` |
| `NVIDIA B200` (SM100) | **`Gemma 4-31B-FP8` (No Mamba)** | **`FLASHINFER` / `FLASHINFER [kv_cache=fp8]`** (`decode_backend=trtllm-gen`) | `64..128` (`kv lcm block_size 128 -> 128`) | `2,494.2` (`8k`) / `2,047.3` (`16k`) | **`2,963.1` (`8k`) / `2,751.8` (`16k`)** | **`+18.8%` / `+34.4%`** | `340.9 -> 307.9 ms` / `575.0 -> 380.7 ms` |

### 2. Worker-Level PyTorch CUDA Profiler Proof (B200 `c=64`, `n=64`, Same `FLASHINFER` Backend)
- **`Qwen3.8-27B-FP8` on B200 (`wall 1.972s -> 4.560s`, `+2,638.44 ms` CUDA time):**
  - Prefill `cutlass_3x_gemm_fp8_blockwise`: **`383.9 ms` -> `2,297.6 ms` (`6.0×` slower; `+1,913.7 ms` = `72.5%` of total CUDA delta; linear GEMM bucket `+1,904.85 ms` = `72.2%`)**
  - Decode `cutlass_3x_gemm_fp8_blockwise`: **`736.3 ms` -> `722.4 ms` (`-1.9%`, unchanged/faster)**
- **`CT-INT4/8` on B200 (`wall 3.558s -> 13.171s`, `+9,627.10 ms` CUDA time):**
  - Prefill `marlin::Marlin` (INT4+INT8): **`2,509.2 ms` -> `11,647.6 ms` (`+9,138.3 ms` = `94.9%` of total CUDA delta; total Marlin bucket `+9,163.15 ms`)**
  - Decode `marlin::Marlin`: **`313.8 ms` -> `307.5 ms` (`-2.0%`, unchanged/faster)**
- **`CT-INT4/8` on A100 PCIe (`wall 9.612s -> 35.237s`, `+25,519.02 ms` CUDA time):**
  - Total `marlin::Marlin` bucket: **`6,039.34 ms` -> `27,132.51 ms` (`+21,093.17 ms` = `82.7%` of total delta)**
  - Secondary `FLASH_ATTN` -> `FLASHINFER` attention bucket: **`1,836.07 ms` -> `3,985.32 ms` (`+2,149.25 ms` = `8.4%`)**

### 3. 2×2 Causal Crossover Ablation (`NVIDIA A100 80GB PCIe`, `CT-INT4/8`, `c=64`, `n=64`, `max_tokens=128`)
Using the exact pinned tokenizer (`nicosuter/Qwen3.8-27B-AWQ`) with chat-template alignment (`enable_thinking=False`), we tested two shared prefix lengths differing by just **`+512` tokens (`+6.8%`)**:

| Exact Shared Prefix | `kv=auto` (`block_size=832`, `FLASH_ATTN`) | `kv=fp8` (`block_size=1,600`, `FLASHINFER`) | Crossover Verdict |
|---|---:|---:|---|
| **`7,488` tokens (`9 × 832`)** | **`938.7 tok/s`** (`TTFT p50 = 1,323.9 ms`, `wall = 7.88s`, `hit=97.6%`) | `247.5 tok/s` (`TTFT p50 = 12,279.9 ms`, `wall = 28.77s`, `hit=83.5%`) | `kv=auto` wins **`3.79×`** (`kv=fp8` `-73.6%`) |
| **`8,000` tokens (`5 × 1,600`)** | `398.1 tok/s` (`TTFT p50 = 6,586.3 ms`, `wall = 18.45s`, `-57.6%`) | **`962.6 tok/s`** (`TTFT p50 = 1,231.4 ms`, `wall = 7.24s`, **`3.89×` jump**) | **`kv=fp8` wins `2.42×` & beats aligned `kv=auto` (`+2.5%`)** |

*Hit-rate footnote:* Each `kv` dtype executed the `7,488` and `8,000` prefix cells sequentially on the same server instance; vLLM's logged prefix-cache hit rate is a cumulative running counter across requests, so the post-`8,000` readings (`94.4%` auto, `90.8%` fp8) reflect two-cell cumulative averages rather than isolated cell hit rates.

## Minimal Reproducer
```bash
# 1. Start vLLM 0.35.0 on measured A100 / B200 with --enable-prefix-caching & text-only mm limit
VLLM_LOGGING_LEVEL=DEBUG vllm serve nicosuter/Qwen3.8-27B-AWQ \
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

## Why `--block-size` Cannot Override This & Suggested Remediation Options for vLLM Maintainers
In V1's unified `KVCacheManager`, `vllm/platforms/interface.py:1206` enforces `attention_page_bytes >= mamba_page_bytes` and `interface.py:1233` pads the Mamba page size to match so attention blocks and Mamba state pages share a single physical pool. Passing a smaller `--block-size` would violate that allocator invariant and is therefore not a valid workaround. Actionable upstream fixes:
1. **Decouple prefix-cache radix/hash block granularity from physical Mamba state page alignment** (e.g., hash/reuse smaller attention sub-blocks within a physical hybrid page, or checkpoint Mamba state at a finer stride rather than inflating prefix-cache granularity to `1,600` tokens when `kv_cache_dtype="fp8"`).
2. **Short-term UX safeguard:** Emit an explicit startup `WARNING` whenever `kv_cache_dtype="fp8"` inflates hybrid attention `block_size >= 1024` with `--enable-prefix-caching` enabled, surfacing the effective `block_size` and recommending post-chat-template prefix alignment to `k × block_size` (or keeping `kv_cache_dtype="auto"` when VRAM headroom is ample).
