# Contributing to `vllm-quant-breakpoint-bench`

We welcome reproducible benchmark extensions, new hardware/architecture tracks, upstream kernel diagnostics, and statistical audit improvements.

## Non-Negotiable Scientific & Engineering Invariants

1. **Exact Provenance & Pinning:** Always pin Hugging Face model revisions (`40`-char commit SHAs in `reports/model_registry.json`) and worker Python dependencies (`requirements-worker-lock.txt`). Clearly disclose any software-version delta when comparing across GPUs.
2. **Four Separated Levels of Evidence:** Never mix profiled kernel captures (Level 4) with unprofiled latency/goodput runs (Level 3), and never claim native HW FP8 W8A8 without `VLLM_STRICT_QUANT_SCHEME=1` + worker-level CUDA kernel verification (Level 2).
3. **Zero Overlap & Strict Schemas:** Every Warm Shared-Prefix RAG measurement must have `0` prompt-ID/SHA-256 overlap across warmups, tiers, and replicates, and must pass `python -m bench.audit_v3 --require-live` with `rc=0`.
4. **Immutability & Secret Hygiene:** Never overwrite historical result directories (`data/results/`, `data/results_v2/`, `data/results_v3_modal_20261225/`). Always run the verification gate before opening a PR:

```bash
.venv/bin/ruff check bench tests scripts
.venv/bin/python -m pytest -v
.venv/bin/python -m bench.secret_scan --all
```
