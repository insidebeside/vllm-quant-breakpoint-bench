"""Unit tests for deterministic dataset generation and sampling schedules."""

from __future__ import annotations

from pathlib import Path

import pytest

from bench.dataset import (
    COLD_PREFILL_SCHEDULE,
    WARM_RAG_SCHEDULE,
    format_expected_json,
    generate_bucket_prompts,
    generate_full_dataset,
    load_dataset_jsonl,
    save_dataset_jsonl,
    select_prompts_for_tier,
)
from bench.validator import validate_tool_call_response


@pytest.mark.parametrize("bucket", ["2k", "8k", "16k"])
def test_cold_prefill_64_unique_prompts_no_shared_prefix(bucket):
    prompts = generate_bucket_prompts(mode="cold_prefill", context_bucket=bucket, count=64, seed=42)
    assert len(prompts) == 64

    # All prompts must be unique and reproducible
    prompts_again = generate_bucket_prompts(mode="cold_prefill", context_bucket=bucket, count=64, seed=42)
    assert [p.prompt_sha256 for p in prompts] == [p.prompt_sha256 for p in prompts_again]
    assert len({p.prompt_sha256 for p in prompts}) == 64

    # Cold prefill anti-cache-hit invariant: first 32 chars of system AND user prompts are all distinct
    assert len({p.system_prompt[:32] for p in prompts}) == 64
    assert len({p.user_prompt[:32] for p in prompts}) == 64
    assert all(p.shared_prefix_id is None for p in prompts)

    # Every ground-truth expected tool call must pass strict Pydantic v2 validation
    for p in prompts:
        _, res = validate_tool_call_response(format_expected_json(p.expected_tool_call), p.expected_tool_call)
        assert res.json_parsed and res.schema_compliant and res.exact_tool_match and res.exact_arg_match
        assert not res.hallucinated_field and not res.truncated


@pytest.mark.parametrize("bucket", ["8k", "16k"])
def test_warm_shared_prefix_rag_invariants(bucket):
    prompts = generate_bucket_prompts(
        mode="warm_shared_prefix_rag", context_bucket=bucket, count=64, seed=42
    )
    assert len(prompts) == 64

    # Exact shared prefix across all 64 prompts in bucket
    prefix_hashes = {p.shared_prefix_sha256 for p in prompts}
    assert len(prefix_hashes) == 1
    assert None not in prefix_hashes
    first_prefix_marker = "=== END_SHARED_RAG_CORPUS ==="
    prefixes = {p.user_prompt.split(first_prefix_marker)[0] for p in prompts}
    assert len(prefixes) == 1

    # Shared system prompt, unique full prompts
    assert len({p.system_prompt for p in prompts}) == 1
    assert len({p.prompt_sha256 for p in prompts}) == 64


def test_time_budgeted_sampling_schedules():
    prompts = generate_bucket_prompts(mode="cold_prefill", context_bucket="2k", count=64, seed=42)
    for conc, expected_n in COLD_PREFILL_SCHEDULE.items():
        selected = select_prompts_for_tier(prompts, mode="cold_prefill", concurrency=conc)
        assert len(selected) == expected_n

    warm_prompts = generate_bucket_prompts(
        mode="warm_shared_prefix_rag", context_bucket="8k", count=64, seed=42
    )
    for conc, expected_n in WARM_RAG_SCHEDULE.items():
        selected = select_prompts_for_tier(warm_prompts, mode="warm_shared_prefix_rag", concurrency=conc)
        assert len(selected) == expected_n


def test_dataset_jsonl_roundtrip(tmp_path: Path):
    full = generate_full_dataset(seed=42, count_per_bucket=8)
    assert ("cold_prefill", "2k") in full
    assert ("cold_prefill", "8k") in full
    assert ("cold_prefill", "16k") in full
    assert ("warm_shared_prefix_rag", "8k") in full
    assert ("warm_shared_prefix_rag", "16k") in full

    out = tmp_path / "prompts.jsonl"
    save_dataset_jsonl(full[("cold_prefill", "2k")], out)
    loaded = load_dataset_jsonl(out)
    assert len(loaded) == 8
    assert loaded[0].prompt_sha256 == full[("cold_prefill", "2k")][0].prompt_sha256
