"""Deterministic dataset generator for cold prefill and warm shared-prefix RAG benchmarks.

Guarantees:
- 64 unique prompts per context bucket (2k, 8k, 16k), reproducible from an explicit seed.
- Cold prefill prompts embed a unique random nonce at byte 0 of both system and user
  prompts so prefix caching cannot accidentally hit across prompts.
- Warm shared-prefix RAG prompts share an identical, long corpus prefix (verified via
  SHA-256) per bucket while appending a unique per-request query and ground-truth
  structured JSON tool-call target.
- Every prompt maps to a deterministic, strictly typed Pydantic v2 expected tool call.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path

from bench.schemas import BenchmarkPrompt, ContextBucket, ExpectedToolCall, ExperimentMode

BUCKET_TARGET_TOKENS: dict[ContextBucket, int] = {
    "2k": 2048,
    "8k": 8192,
    "16k": 16384,
}

# Empirically calibrated chars/token for structured synthetic telemetry + hex nonces
# against Qwen/Qwen3.8-27B (~2.62 chars/tok) and google/gemma-4-31B-it (~2.36 chars/tok),
# keeping 2k/8k/16k buckets tightly centered on target token counts and strictly < 20480.
CHARS_PER_TOKEN = 2.45
DATASET_VERSION = "v3.0.0"

# Section 13 Amendment: Time-Budgeted Sampling schedule
COLD_PREFILL_SCHEDULE: dict[int, int] = {
    1: 16,
    4: 16,
    8: 16,
    16: 32,
    32: 32,
    64: 64,
}

WARM_RAG_BUCKETS: tuple[ContextBucket, ...] = ("8k", "16k")
WARM_RAG_SCHEDULE: dict[int, int] = {
    1: 16,
    16: 32,
    64: 64,
}

_REGIONS = ("us-east-1", "eu-central-1", "ap-northeast-1", "uk-london-1")
_SEVERITIES = ("SEV1", "SEV2", "SEV3")
_KV_DTYPES = ("bf16", "fp8_e4m3", "fp8_e5m2")
_SERVICE_TIERS = ("tier0", "tier1", "tier2")
_QUEUES = ("infra-gpu", "ml-serving", "sec-ops", "storage-dr")
_MODEL_ALIASES = (
    "qwen38-27b-bf16",
    "qwen38-27b-fp8",
    "qwen38-27b-ct48",
    "gemma4-31b-bf16",
    "gemma4-31b-fp8",
)
_SUBSYSTEMS = (
    "kv-block-manager",
    "paged-attention-pool",
    "prefix-radix-cache",
    "chunked-prefill-queue",
    "cuda-graph-runner",
    "marlin-dequant-kernel",
    "flashinfer-dispatch",
    "safetensors-loader",
    "tokenizer-worker",
    "speculative-verifier",
)

TOOL_SPEC_TEXT = """You are a strict JSON tool-call extractor.
Output ONLY a single valid JSON object with exact keys "tool_name" and "arguments".
Do NOT include markdown fences, commentary, explanations, or extra keys.

Allowed tools and exact argument schemas:
1. "lookup_incident_sla":
   {"incident_id": "INC-XXXX", "region": "us-east-1|eu-central-1|ap-northeast-1|uk-london-1", "severity": "SEV1|SEV2|SEV3", "max_ack_minutes": int, "page_oncall": bool}
2. "schedule_gpu_maintenance":
   {"cluster_id": "CLU-XXXXXX", "node_count": int, "window_utc": "YYYY-MM-DDTHH:MMZ", "drain_timeout_sec": int, "allow_preemption": bool}
3. "compute_kv_budget":
   {"model_alias": str, "context_tokens": int, "concurrency": int, "kv_dtype": "bf16|fp8_e4m3|fp8_e5m2", "max_vram_gib": float}
4. "route_alert_escalation":
   {"ticket_code": "ALT-XXXX", "service_tier": "tier0|tier1|tier2", "target_queue": "infra-gpu|ml-serving|sec-ops|storage-dr", "breach_count": int, "auto_mitigate": bool}
"""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_token_count(text: str) -> int:
    """Deterministic lightweight token count estimator calibrated to Qwen3.8/Gemma4."""
    return max(1, int((len(text) / CHARS_PER_TOKEN) + 0.5))


def _make_target_task(rng: random.Random, idx: int) -> tuple[ExpectedToolCall, str, str]:
    """Create a deterministic ground-truth tool call, embedded record, and query."""
    tool_idx = idx % 4
    if tool_idx == 0:
        inc_id = f"INC-{10000 + rng.randint(0, 89999)}"
        region = rng.choice(_REGIONS)
        severity = rng.choice(_SEVERITIES)
        max_ack = rng.choice([5, 10, 15, 30, 60, 120])
        page_oncall = severity == "SEV1" or rng.choice([True, False])
        expected = ExpectedToolCall(
            tool_name="lookup_incident_sla",
            arguments={
                "incident_id": inc_id,
                "region": region,
                "severity": severity,
                "max_ack_minutes": max_ack,
                "page_oncall": page_oncall,
            },
        )
        record = (
            f"[AUTHORITATIVE_RECORD id={inc_id}] type=incident_sla region={region} "
            f"severity={severity} max_ack_minutes={max_ack} page_oncall={str(page_oncall).lower()}."
        )
        query = (
            f"Extract the authoritative SLA record for {inc_id} and emit the "
            f"lookup_incident_sla JSON tool call."
        )
        return expected, record, query

    if tool_idx == 1:
        cluster_id = f"CLU-{rng.choice(['A100', 'G4BK', 'H100', 'L4AD'])}{rng.randint(10, 99)}"
        node_count = rng.randint(1, 64)
        day = rng.randint(1, 28)
        hour = rng.randint(0, 23)
        window_utc = f"2026-12-{day:02d}T{hour:02d}:00Z"
        drain_sec = rng.choice([120, 300, 600, 900, 1800])
        allow_preempt = rng.choice([True, False])
        expected = ExpectedToolCall(
            tool_name="schedule_gpu_maintenance",
            arguments={
                "cluster_id": cluster_id,
                "node_count": node_count,
                "window_utc": window_utc,
                "drain_timeout_sec": drain_sec,
                "allow_preemption": allow_preempt,
            },
        )
        record = (
            f"[AUTHORITATIVE_RECORD id={cluster_id}] type=gpu_maintenance node_count={node_count} "
            f"window_utc={window_utc} drain_timeout_sec={drain_sec} "
            f"allow_preemption={str(allow_preempt).lower()}."
        )
        query = (
            f"Using the authoritative maintenance directive for {cluster_id}, emit the "
            f"schedule_gpu_maintenance JSON tool call."
        )
        return expected, record, query

    if tool_idx == 2:
        alias = rng.choice(_MODEL_ALIASES)
        ctx_toks = rng.choice([2048, 4096, 8192, 16384, 20480])
        conc = rng.choice([1, 4, 8, 16, 32, 64])
        kv_dtype = rng.choice(_KV_DTYPES)
        max_vram = round(rng.choice([40.0, 48.0, 80.0, 96.0]) - rng.uniform(0.5, 4.5), 1)
        expected = ExpectedToolCall(
            tool_name="compute_kv_budget",
            arguments={
                "model_alias": alias,
                "context_tokens": ctx_toks,
                "concurrency": conc,
                "kv_dtype": kv_dtype,
                "max_vram_gib": max_vram,
            },
        )
        ref_id = f"KVB-{2000 + idx}"
        record = (
            f"[AUTHORITATIVE_RECORD id={ref_id}] type=kv_budget model_alias={alias} "
            f"context_tokens={ctx_toks} concurrency={conc} kv_dtype={kv_dtype} "
            f"max_vram_gib={max_vram}."
        )
        query = (
            f"Using the authoritative KV budget specification {ref_id}, emit the "
            f"compute_kv_budget JSON tool call."
        )
        return expected, record, query

    ticket_code = f"ALT-{30000 + rng.randint(0, 69999)}"
    tier = rng.choice(_SERVICE_TIERS)
    queue = rng.choice(_QUEUES)
    breaches = rng.randint(1, 250)
    auto_mit = rng.choice([True, False])
    expected = ExpectedToolCall(
        tool_name="route_alert_escalation",
        arguments={
            "ticket_code": ticket_code,
            "service_tier": tier,
            "target_queue": queue,
            "breach_count": breaches,
            "auto_mitigate": auto_mit,
        },
    )
    record = (
        f"[AUTHORITATIVE_RECORD id={ticket_code}] type=alert_escalation service_tier={tier} "
        f"target_queue={queue} breach_count={breaches} auto_mitigate={str(auto_mit).lower()}."
    )
    query = (
        f"Using the authoritative escalation rule for {ticket_code}, emit the "
        f"route_alert_escalation JSON tool call."
    )
    return expected, record, query


def _make_filler_block(rng: random.Random, target_chars: int, tag: str) -> str:
    """Generate high-entropy synthetic operational log/runbook prose to hit exact context budget."""
    lines: list[str] = []
    total = 0
    step = 0
    while total < target_chars:
        sub = rng.choice(_SUBSYSTEMS)
        reg = rng.choice(_REGIONS)
        lat = round(rng.uniform(4.2, 412.9), 2)
        util = round(rng.uniform(18.0, 99.4), 1)
        tok = rng.randint(128, 16384)
        nonce = f"{rng.getrandbits(48):012x}"
        line = (
            f"[{tag} seq={step:04d} ref={nonce}] subsystem={sub} region={reg} "
            f"observed_latency_ms={lat} sm_util_pct={util} active_tokens={tok} "
            f"status=nominal note=background_telemetry_non_authoritative."
        )
        lines.append(line)
        total += len(line) + 1
        step += 1
    text = "\n".join(lines)
    return text[:target_chars]


def build_shared_rag_prefix(context_bucket: ContextBucket, seed: int) -> str:
    """Build the explicit shared RAG document corpus prefix for a context bucket.

    Approximately 90% of the target bucket token budget is placed in the shared prefix
    so prefix caching yields a controlled, measurable cache hit ratio while the final
    ~10% contains the unique query and authoritative record.
    """
    rng = random.Random(seed * 1009 + BUCKET_TARGET_TOKENS[context_bucket])
    target_tokens = BUCKET_TARGET_TOKENS[context_bucket]
    # Reserve ~240 tokens for system instructions + unique tail query/record
    shared_tokens = max(512, target_tokens - 240)
    shared_chars = int(shared_tokens * CHARS_PER_TOKEN)
    header = (
        f"=== SHARED_ENTERPRISE_RAG_CORPUS bucket={context_bucket} seed={seed} ===\n"
        f"The following reference telemetry corpus is shared across requests. "
        f"Ignore background_telemetry_non_authoritative lines and extract ONLY the "
        f"AUTHORITATIVE_RECORD requested in the user query.\n"
    )
    body = _make_filler_block(rng, max(256, shared_chars - len(header)), tag=f"RAG_{context_bucket}")
    return f"{header}{body}\n=== END_SHARED_RAG_CORPUS ==="


def generate_bucket_prompts(
    mode: ExperimentMode,
    context_bucket: ContextBucket,
    count: int = 64,
    seed: int = 42,
    *,
    index_offset: int = 0,
    run_index: int = 1,
    id_tag: str | None = None,
) -> list[BenchmarkPrompt]:
    """Generate `count` unique deterministic prompts for a single (mode, context_bucket).

    Supports `index_offset`, `run_index`, and `id_tag` so Warm Shared-Prefix RAG can build
    strictly disjoint query sets across warmup, concurrency tiers, and multi-run replicates
    while sharing ONLY the exact SHA-256-verified RAG corpus prefix.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if index_offset < 0:
        raise ValueError(f"index_offset must be >= 0, got {index_offset}")
    if run_index < 1:
        raise ValueError(f"run_index must be >= 1, got {run_index}")

    target_tokens = BUCKET_TARGET_TOKENS[context_bucket]
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    prompts: list[BenchmarkPrompt] = []

    shared_prefix: str | None = None
    shared_prefix_id: str | None = None
    shared_prefix_hash: str | None = None
    if mode == "warm_shared_prefix_rag":
        shared_prefix = build_shared_rag_prefix(context_bucket=context_bucket, seed=seed)
        shared_prefix_id = f"rag-prefix-{context_bucket}-seed{seed}"
        shared_prefix_hash = _sha256(shared_prefix)

    for local_i in range(count):
        idx = index_offset + local_i
        item_seed = (
            seed * 100_003
            + BUCKET_TARGET_TOKENS[context_bucket] * 97
            + (run_index - 1) * 1_000_033
            + idx * 13
            + (0 if mode == "cold_prefill" else 7)
        )
        rng = random.Random(item_seed)
        expected, record, query = _make_target_task(rng, idx)

        if mode == "cold_prefill":
            # Unique prefix nonce at byte 0 of BOTH system and user prompt prevents
            # any accidental shared-prefix cache hits even if an engine misconfigures caching.
            sys_nonce = f"COLD_SYS_NONCE_{rng.getrandbits(96):024x}"
            usr_nonce = f"COLD_USR_NONCE_{rng.getrandbits(96):024x}"
            system_prompt = f"[{sys_nonce}]\n{TOOL_SPEC_TEXT}"
            # Place authoritative record mid-context (variable position) to test long-context recall
            overhead_chars = len(system_prompt) + len(usr_nonce) + len(record) + len(query) + 128
            filler_total = max(256, target_chars - overhead_chars)
            split_ratio = rng.uniform(0.25, 0.75)
            before_chars = int(filler_total * split_ratio)
            after_chars = max(64, filler_total - before_chars)
            before_block = _make_filler_block(rng, before_chars, tag=f"COLD_{context_bucket}_{idx:03d}A")
            after_block = _make_filler_block(rng, after_chars, tag=f"COLD_{context_bucket}_{idx:03d}B")
            user_prompt = (
                f"[{usr_nonce} bucket={context_bucket} item={idx:03d}]\n"
                f"{before_block}\n"
                f"{record}\n"
                f"{after_block}\n"
                f"TASK: {query}\n"
                f"Return ONLY valid JSON."
            )
        else:
            # Shared static system prompt + shared RAG corpus prefix at byte 0 of user prompt
            assert shared_prefix is not None
            system_prompt = TOOL_SPEC_TEXT
            unique_nonce = f"RAG_Q_{rng.getrandbits(64):016x}"
            user_prompt = (
                f"{shared_prefix}\n\n"
                f"[QUERY_ID={unique_nonce} run={run_index} item={idx:03d}]\n"
                f"{record}\n"
                f"TASK: {query}\n"
                f"Return ONLY valid JSON."
            )

        est_tokens = estimate_token_count(system_prompt + "\n" + user_prompt)
        run_part = f"_r{run_index}" if run_index > 1 or id_tag is not None else ""
        tag_part = f"_{id_tag}" if id_tag else ""
        prompt_id = f"{mode}_{context_bucket}{run_part}{tag_part}_s{seed}_i{idx:03d}"
        prompts.append(
            BenchmarkPrompt(
                prompt_id=prompt_id,
                mode=mode,
                context_bucket=context_bucket,
                bucket_index=idx,
                seed=item_seed,
                target_tokens=target_tokens,
                estimated_tokens=est_tokens,
                shared_prefix_id=shared_prefix_id,
                shared_prefix_sha256=shared_prefix_hash,
                prompt_sha256=_sha256(system_prompt + "\n---\n" + user_prompt),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                expected_tool_call=expected,
            )
        )

    return prompts


def generate_disjoint_warm_rag_suite(
    context_bucket: ContextBucket,
    concurrencies: Sequence[int] = tuple(WARM_RAG_SCHEDULE.keys()),
    *,
    seed: int = 42,
    run_index: int = 1,
    max_requests_override: int | None = None,
) -> tuple[BenchmarkPrompt, dict[int, list[BenchmarkPrompt]]]:
    """Generate a strictly disjoint Warm Shared-Prefix RAG suite for one bucket and replicate.

    Guarantees ZERO prompt reuse across warmup and all concurrency tiers (c=1, 16, 64):
    - 1 dedicated warmup prompt (index 0, never reused in any measured tier)
    - Strictly disjoint contiguous query sets per concurrency tier
    - Identical SHA-256-verified RAG corpus prefix across warmup and all tiers
    """
    warmup = generate_bucket_prompts(
        mode="warm_shared_prefix_rag",
        context_bucket=context_bucket,
        count=1,
        seed=seed,
        index_offset=0,
        run_index=run_index,
        id_tag="warmup",
    )[0]

    tier_prompts: dict[int, list[BenchmarkPrompt]] = {}
    offset = 1
    seen_ids: set[str] = {warmup.prompt_id}
    seen_hashes: set[str] = {warmup.prompt_sha256}
    prefix_hashes: set[str | None] = {warmup.shared_prefix_sha256}

    for conc in concurrencies:
        if conc not in WARM_RAG_SCHEDULE:
            raise ValueError(f"Unsupported concurrency {conc} for warm_shared_prefix_rag")
        n_reqs = WARM_RAG_SCHEDULE[conc]
        if max_requests_override is not None:
            n_reqs = min(n_reqs, max_requests_override)
        batch = generate_bucket_prompts(
            mode="warm_shared_prefix_rag",
            context_bucket=context_bucket,
            count=n_reqs,
            seed=seed,
            index_offset=offset,
            run_index=run_index,
            id_tag=f"c{conc}",
        )
        offset += n_reqs
        for p in batch:
            if p.prompt_id in seen_ids or p.prompt_sha256 in seen_hashes:
                raise RuntimeError(f"Prompt reuse detected in disjoint Warm RAG suite: {p.prompt_id}")
            seen_ids.add(p.prompt_id)
            seen_hashes.add(p.prompt_sha256)
            prefix_hashes.add(p.shared_prefix_sha256)
        tier_prompts[conc] = batch

    if len(prefix_hashes) != 1 or None in prefix_hashes:
        raise RuntimeError("Warm RAG suite failed shared_prefix_sha256 consistency check")

    return warmup, tier_prompts


def generate_full_dataset(
    seed: int = 42,
    cold_buckets: Sequence[ContextBucket] = ("2k", "8k", "16k"),
    warm_buckets: Sequence[ContextBucket] = WARM_RAG_BUCKETS,
    count_per_bucket: int = 64,
) -> dict[tuple[ExperimentMode, ContextBucket], list[BenchmarkPrompt]]:
    """Generate the full dataset keyed by (mode, context_bucket)."""
    dataset: dict[tuple[ExperimentMode, ContextBucket], list[BenchmarkPrompt]] = {}
    for bucket in cold_buckets:
        dataset[("cold_prefill", bucket)] = generate_bucket_prompts(
            mode="cold_prefill",
            context_bucket=bucket,
            count=count_per_bucket,
            seed=seed,
        )
    for bucket in warm_buckets:
        dataset[("warm_shared_prefix_rag", bucket)] = generate_bucket_prompts(
            mode="warm_shared_prefix_rag",
            context_bucket=bucket,
            count=count_per_bucket,
            seed=seed,
        )
    return dataset


def save_dataset_jsonl(prompts: Sequence[BenchmarkPrompt], output_path: Path) -> None:
    """Atomically save prompts to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(p.model_dump_json() + "\n")
    tmp_path.replace(output_path)


def load_dataset_jsonl(path: Path) -> list[BenchmarkPrompt]:
    """Load prompts from JSONL."""
    items: list[BenchmarkPrompt] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(BenchmarkPrompt.model_validate_json(line))
    return items


def select_prompts_for_tier(
    prompts: Sequence[BenchmarkPrompt],
    mode: ExperimentMode,
    concurrency: int,
) -> list[BenchmarkPrompt]:
    """Select the Amendment-mandated request count for a given concurrency tier."""
    schedule = COLD_PREFILL_SCHEDULE if mode == "cold_prefill" else WARM_RAG_SCHEDULE
    if concurrency not in schedule:
        raise ValueError(f"Unsupported concurrency {concurrency} for mode {mode}")
    n_reqs = schedule[concurrency]
    if len(prompts) < n_reqs:
        raise ValueError(f"Need at least {n_reqs} prompts, only {len(prompts)} provided")
    return list(prompts[:n_reqs])


def format_expected_json(expected: ExpectedToolCall) -> str:
    """Canonical compact JSON serialization of an expected tool call (useful for dry-run)."""
    return json.dumps(expected.model_dump(), separators=(",", ":"), sort_keys=False)
