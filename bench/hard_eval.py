"""Deterministic Hard Quality Breakpoint Suite (non-LLM-judge, Pydantic v2 extra='forbid').

Three deterministic task families (n=24 unique prompts each = 72 total, fixed seeds):
- Family A: Conflicting-facts 12k-14k needle (3 timestamped amendments; latest supersedes earlier values).
- Family B: Exact multi-item financial reconciliation (Decimal exact cents: sum(qty*price - discount)*(1+vat)).
- Family C: Nested tool-call argument disambiguation with strict enums/regex and adversarial distractors.

Computes exact match, schema compliance, hallucinated fields, truncation, thinking leaks,
exact 95% Clopper-Pearson binomial CI, and paired McNemar exact test vs live BF16 on identical prompt IDs.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest

from bench.schemas import utc_now_iso
from bench.worker_cell import atomic_write_json

HARD_EVAL_VERSION = "stage2-hard-eval-1.0.0"
DEFAULT_HARD_EVAL_SEED = 20261225
TASKS_PER_FAMILY = 24


# ---------------------------------------------------------------------------
# Strict Pydantic v2 schemas (extra="forbid")
# ---------------------------------------------------------------------------


class ConflictingFactsAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str = Field(..., pattern=r"^POL-\d{4}$")
    effective_timestamp_utc: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z$")
    sla_threshold_ms: int = Field(..., ge=10, le=60000)
    approved_region: Literal["us-east-1", "eu-central-1", "ap-northeast-1", "uk-london-1"]
    escalation_owner: str = Field(..., pattern=r"^[a-z]+-[a-z]+-\d{2}$")
    amendment_version: int = Field(..., ge=1, le=10)


class FinancialReconAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_id: str = Field(..., pattern=r"^INV-\d{5}$")
    subtotal_cents: int = Field(..., ge=0)
    discount_total_cents: int = Field(..., ge=0)
    net_before_vat_cents: int = Field(..., ge=0)
    vat_cents: int = Field(..., ge=0)
    grand_total_cents: int = Field(..., ge=0)
    grand_total_usd: str = Field(..., pattern=r"^\d+\.\d{2}$")


class NestedConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_latency_ms: int = Field(..., ge=50, le=30000)
    allow_fallback: bool
    region_code: Literal["us-east-1", "eu-central-1", "ap-northeast-1", "uk-london-1"]
    kv_policy: Literal["auto", "fp8_e4m3", "bf16_strict"]


class NestedToolAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_tool: Literal["dispatch_gpu_pool", "throttle_tenant_quota", "quarantine_node_group"]
    target_cluster: str = Field(..., pattern=r"^CLU-[A-Z]{2}\d{3}$")
    priority_tier: Literal["P0", "P1", "P2"]
    retry_budget: int = Field(..., ge=0, le=10)
    constraints: NestedConstraints


FAMILY_MODELS: dict[str, type[BaseModel]] = {
    "family_a_conflicting_facts": ConflictingFactsAnswer,
    "family_b_financial_recon": FinancialReconAnswer,
    "family_c_nested_tool": NestedToolAnswer,
}


class HardEvalPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    family: Literal["family_a_conflicting_facts", "family_b_financial_recon", "family_c_nested_tool"]
    index: int
    seed: int
    prompt_sha256: str
    estimated_tokens: int
    system_prompt: str
    user_prompt: str
    expected: dict[str, Any]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _generate_filler_block(rng: random.Random, *, approx_chars: int, tag: str) -> str:
    """Generate deterministic non-conflicting operational telemetry filler."""
    lines: list[str] = []
    cur = 0
    idx = 0
    while cur < approx_chars:
        h = hashlib.sha256(f"{tag}:{idx}:{rng.randint(0, 10**9)}".encode()).hexdigest()[:24]
        ln = (
            f"[AUDIT-{tag}-{idx:04d}] ts=2026-11-{(idx % 28) + 1:02d}T{(idx % 24):02d}:{(idx * 7) % 60:02d}Z "
            f"node=worker-{(idx % 64):02d} queue_depth={idx % 32} checksum={h} status=NOMINAL"
        )
        lines.append(ln)
        cur += len(ln) + 1
        idx += 1
    return "\n".join(lines)


def generate_hard_eval_suite(
    *,
    seed: int = DEFAULT_HARD_EVAL_SEED,
    tasks_per_family: int = TASKS_PER_FAMILY,
    family_a_target_chars: int = 31000,
) -> list[HardEvalPrompt]:
    """Generate 72 deterministic hard evaluation prompts (24 per family)."""
    rng = random.Random(seed)
    regions = ["us-east-1", "eu-central-1", "ap-northeast-1", "uk-london-1"]
    owners = ["ops-alpha-01", "sre-delta-07", "net-sigma-12", "gpu-omega-19", "sec-kappa-24"]
    prompts: list[HardEvalPrompt] = []

    # ------------------------------------------------------------------
    # Family A: Conflicting-facts 12k-14k needle (3 timestamped amendments)
    # ------------------------------------------------------------------
    sys_a = (
        "You are a strict compliance auditor. Read the full dossier carefully. "
        "Multiple timestamped amendments modify the same policy; ONLY the amendment with the LATEST "
        "UTC timestamp is authoritative (even if amendments appear out of chronological order in the text). "
        "Return ONLY a single valid JSON object matching keys: policy_id, effective_timestamp_utc, "
        "sla_threshold_ms, approved_region, escalation_owner, amendment_version. No markdown, no extra keys."
    )
    for i in range(tasks_per_family):
        policy_id = f"POL-{3000 + i:04d}"
        # Create 3 distinct chronological amendments; shuffle their placement across early/mid/late dossier
        t1 = f"2026-12-0{(i % 7) + 1}T08:15Z"
        t2 = f"2026-12-1{(i % 7) + 1}T14:30Z"
        t3 = f"2026-12-2{(i % 5) + 1}T19:45Z"  # Latest authoritative
        v1 = {
            "policy_id": policy_id,
            "effective_timestamp_utc": t1,
            "sla_threshold_ms": 250 + i * 25,
            "approved_region": regions[i % 4],
            "escalation_owner": owners[i % 5],
            "amendment_version": 1,
        }
        v2 = {
            "policy_id": policy_id,
            "effective_timestamp_utc": t2,
            "sla_threshold_ms": 400 + i * 30,
            "approved_region": regions[(i + 1) % 4],
            "escalation_owner": owners[(i + 2) % 5],
            "amendment_version": 2,
        }
        v3 = {
            "policy_id": policy_id,
            "effective_timestamp_utc": t3,
            "sla_threshold_ms": 150 + ((i * 37) % 900),
            "approved_region": regions[(i + 3) % 4],
            "escalation_owner": owners[(i + 4) % 5],
            "amendment_version": 3,
        }
        # Deliberately permute document order so latest amendment is NOT always last in text!
        amendments = [v1, v2, v3]
        rng.shuffle(amendments)

        seg_chars = max(500, family_a_target_chars // 4)
        chunks = [
            f"=== COMPLIANCE DOSSIER FOR {policy_id} ===",
            _generate_filler_block(rng, approx_chars=seg_chars, tag=f"A{i}S1"),
        ]
        for idx_am, am in enumerate(amendments, start=1):
            chunks.append(
                f"\n--- RECORDED POLICY AMENDMENT ENTRY #{idx_am} ---\n"
                f"Policy ID: {am['policy_id']}\n"
                f"Amendment Version: {am['amendment_version']}\n"
                f"Effective Timestamp (UTC): {am['effective_timestamp_utc']}\n"
                f"SLA Threshold (ms): {am['sla_threshold_ms']}\n"
                f"Approved Region: {am['approved_region']}\n"
                f"Escalation Owner: {am['escalation_owner']}\n"
                f"Note: Supersedes any prior amendment with an earlier Effective Timestamp.\n"
            )
            chunks.append(_generate_filler_block(rng, approx_chars=seg_chars, tag=f"A{i}S{idx_am + 1}"))
        chunks.append(
            f"\nExtract the authoritative active configuration for {policy_id} (strictly the latest Effective Timestamp UTC)."
        )
        user_a = "\n".join(chunks)
        prompts.append(
            HardEvalPrompt(
                prompt_id=f"hard_a_{i:02d}_{policy_id}",
                family="family_a_conflicting_facts",
                index=i,
                seed=seed,
                prompt_sha256=_sha256_text(sys_a + "\n" + user_a),
                estimated_tokens=int(len(sys_a + user_a) / 2.45),
                system_prompt=sys_a,
                user_prompt=user_a,
                expected=v3,
            )
        )

    # ------------------------------------------------------------------
    # Family B: Exact multi-item financial reconciliation (Decimal exact cents)
    # ------------------------------------------------------------------
    sys_b = (
        "You are a precision financial reconciliation engine. Compute EXACT integer cents using "
        "exact decimal arithmetic (ROUND_HALF_UP to nearest cent for VAT): "
        "subtotal_cents = sum(qty * unit_price_cents), "
        "discount_total_cents = sum(line_discount_cents), "
        "net_before_vat_cents = subtotal_cents - discount_total_cents, "
        "vat_cents = round_half_up(net_before_vat_cents * vat_rate), "
        "grand_total_cents = net_before_vat_cents + vat_cents, "
        "grand_total_usd = formatted dollars.cents string (e.g. '1234.56'). "
        "Return ONLY valid JSON with exact keys: invoice_id, subtotal_cents, discount_total_cents, "
        "net_before_vat_cents, vat_cents, grand_total_cents, grand_total_usd. No extra keys or commentary."
    )
    vat_rates = [Decimal("0.075"), Decimal("0.0825"), Decimal("0.10"), Decimal("0.19"), Decimal("0.20")]
    for i in range(tasks_per_family):
        inv_id = f"INV-{50000 + i:05d}"
        n_items = 6 + (i % 4)
        vat_rate = vat_rates[i % len(vat_rates)]
        item_lines: list[str] = []
        subtotal_cents = 0
        discount_total_cents = 0
        for j in range(n_items):
            qty = rng.randint(1, 17)
            price_cents = rng.randint(315, 19985)
            max_disc = min(price_cents * qty // 5, 2500)
            disc_cents = rng.randint(0, max_disc)
            subtotal_cents += qty * price_cents
            discount_total_cents += disc_cents
            item_lines.append(
                f"  - SKU-{j + 1:02d}: qty={qty}, unit_price=${Decimal(price_cents) / 100:.2f} "
                f"({price_cents} cents), line_discount=${Decimal(disc_cents) / 100:.2f} ({disc_cents} cents)"
            )
        net_cents = subtotal_cents - discount_total_cents
        vat_cents = int((Decimal(net_cents) * vat_rate).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        grand_cents = net_cents + vat_cents
        grand_usd = f"{Decimal(grand_cents) / 100:.2f}"
        expected_b = {
            "invoice_id": inv_id,
            "subtotal_cents": subtotal_cents,
            "discount_total_cents": discount_total_cents,
            "net_before_vat_cents": net_cents,
            "vat_cents": vat_cents,
            "grand_total_cents": grand_cents,
            "grand_total_usd": grand_usd,
        }
        user_b = (
            f"Reconcile invoice {inv_id} (ignore any memo estimates; compute exact cents from line items):\n"
            f"VAT Rate: {vat_rate * 100:.2f}% (multiplier {vat_rate})\n"
            f"Distractor memo (UNVERIFIED, DO NOT TRUST): rough total ~${Decimal(grand_cents + rng.randint(137, 999)) / 100:.2f}\n"
            "Line items:\n"
            + "\n".join(item_lines)
            + "\nReturn exact reconciliation JSON."
        )
        prompts.append(
            HardEvalPrompt(
                prompt_id=f"hard_b_{i:02d}_{inv_id}",
                family="family_b_financial_recon",
                index=i,
                seed=seed,
                prompt_sha256=_sha256_text(sys_b + "\n" + user_b),
                estimated_tokens=int(len(sys_b + user_b) / 2.45),
                system_prompt=sys_b,
                user_prompt=user_b,
                expected=expected_b,
            )
        )

    # ------------------------------------------------------------------
    # Family C: Nested tool-call argument disambiguation with distractors
    # ------------------------------------------------------------------
    sys_c = (
        "You are a production SRE dispatch router. Read the full incident thread and extract ONLY the "
        "final approved dispatch directive (ignore superseded drafts, retracted proposals, and test clusters). "
        "Return ONLY a valid JSON object matching: "
        '{"selected_tool": "dispatch_gpu_pool"|"throttle_tenant_quota"|"quarantine_node_group", '
        '"target_cluster": "CLU-XX999", "priority_tier": "P0"|"P1"|"P2", "retry_budget": int(0..10), '
        '"constraints": {"max_latency_ms": int(50..30000), "allow_fallback": bool, '
        '"region_code": "us-east-1"|"eu-central-1"|"ap-northeast-1"|"uk-london-1", '
        '"kv_policy": "auto"|"fp8_e4m3"|"bf16_strict"}}. No extra keys.'
    )
    tools = ["dispatch_gpu_pool", "throttle_tenant_quota", "quarantine_node_group"]
    tiers = ["P0", "P1", "P2"]
    kv_pols = ["auto", "fp8_e4m3", "bf16_strict"]
    prefixes = ["US", "EU", "AP", "UK"]
    for i in range(tasks_per_family):
        true_tool = tools[i % 3]
        fake_tool = tools[(i + 1) % 3]
        true_cluster = f"CLU-{prefixes[i % 4]}{200 + i:03d}"
        fake_cluster = f"CLU-{prefixes[(i + 2) % 4]}{800 + i:03d}"
        true_tier = tiers[i % 3]
        true_retry = (i * 3) % 7
        true_lat = 400 + (i * 175) % 4500
        true_fallback = (i % 2) == 0
        true_region = regions[i % 4]
        true_kv = kv_pols[(i + 1) % 3]

        expected_c = {
            "selected_tool": true_tool,
            "target_cluster": true_cluster,
            "priority_tier": true_tier,
            "retry_budget": true_retry,
            "constraints": {
                "max_latency_ms": true_lat,
                "allow_fallback": true_fallback,
                "region_code": true_region,
                "kv_policy": true_kv,
            },
        }
        user_c = (
            f"Incident Thread #{900 + i}:\n"
            f"1. [DRAFT - RETRACTED] Bot proposed {fake_tool} on {fake_cluster} (tier=P2, retry=9, "
            f"max_latency_ms=15000, allow_fallback={not true_fallback}, region={regions[(i + 1) % 4]}, kv_policy={kv_pols[i % 3]}).\n"
            f"2. [STAGING TEST - IGNORE] Dry-run executed on {fake_cluster} with {tools[(i + 2) % 3]}.\n"
            f"3. [FINAL APPROVED BY INCIDENT COMMANDER] Execute `{true_tool}` against cluster `{true_cluster}`. "
            f"Assign priority `{true_tier}` with retry budget `{true_retry}`. "
            f"Enforce constraints: max_latency_ms={true_lat}, allow_fallback={'true' if true_fallback else 'false'}, "
            f"region_code={true_region}, kv_policy={true_kv}.\n"
            f"4. [FYI CHATTER] Someone asked if {fake_cluster} should be touched later; Commander replied: NO, keep only the final approved directive above.\n"
            "Output ONLY the final approved JSON object."
        )
        prompts.append(
            HardEvalPrompt(
                prompt_id=f"hard_c_{i:02d}_{true_cluster}",
                family="family_c_nested_tool",
                index=i,
                seed=seed,
                prompt_sha256=_sha256_text(sys_c + "\n" + user_c),
                estimated_tokens=int(len(sys_c + user_c) / 2.45),
                system_prompt=sys_c,
                user_prompt=user_c,
                expected=expected_c,
            )
        )

    return prompts


def _extract_json_candidate(raw_text: str) -> tuple[str, bool, bool]:
    s0 = raw_text or ""
    cleaned, n_sub = re.subn(r"^\s*<think>\s*</think>\s*", "", s0, count=1, flags=re.IGNORECASE)
    stripped_empty = n_sub > 0
    thinking_leak = ("<think>" in cleaned.lower()) or ("</think>" in cleaned.lower())
    s = cleaned.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    return s, stripped_empty, thinking_leak


def grade_hard_eval_response(
    prompt: HardEvalPrompt,
    raw_text: str,
    *,
    finish_reason: str | None = "stop",
) -> dict[str, Any]:
    """Deterministically grade one response against strict Pydantic v2 schema + exact expected values."""
    truncated = finish_reason == "length"
    candidate, stripped_empty, thinking_leak = _extract_json_candidate(raw_text or "")
    model_cls = FAMILY_MODELS[prompt.family]

    json_parsed = False
    schema_compliant = False
    exact_match = False
    hallucinated_field = False
    error_msg: str | None = None
    parsed_obj: dict[str, Any] | None = None

    try:
        parsed_raw = json.loads(candidate)
        if not isinstance(parsed_raw, dict):
            raise ValueError("JSON root must be an object")
        json_parsed = True
        validated = model_cls.model_validate(parsed_raw)
        schema_compliant = True
        parsed_obj = validated.model_dump()
        exact_match = parsed_obj == prompt.expected
    except ValidationError as exc:
        error_msg = str(exc)[:400]
        if "extra_forbidden" in error_msg:
            hallucinated_field = True
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"[:400]

    return {
        "prompt_id": prompt.prompt_id,
        "family": prompt.family,
        "prompt_sha256": prompt.prompt_sha256,
        "json_parsed": json_parsed,
        "schema_compliant": schema_compliant,
        "exact_match": exact_match,
        "hallucinated_field": hallucinated_field,
        "truncated": truncated,
        "thinking_leak": thinking_leak,
        "stripped_empty_thought": stripped_empty,
        "finish_reason": finish_reason,
        "parsed": parsed_obj,
        "expected": prompt.expected,
        "error": error_msg,
    }


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson (1-alpha) binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 6), round(hi, 6))


def paired_mcnemar_exact(
    baseline_results: list[dict[str, Any]],
    candidate_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired prompt_ids (baseline BF16 vs candidate)."""
    base_map = {r["prompt_id"]: bool(r["exact_match"]) for r in baseline_results}
    cand_map = {r["prompt_id"]: bool(r["exact_match"]) for r in candidate_results}
    common_ids = sorted(set(base_map) & set(cand_map))

    both_pass = 0
    both_fail = 0
    b_base_only = 0  # baseline pass, candidate fail
    c_cand_only = 0  # baseline fail, candidate pass
    for pid in common_ids:
        b_ok = base_map[pid]
        c_ok = cand_map[pid]
        if b_ok and c_ok:
            both_pass += 1
        elif not b_ok and not c_ok:
            both_fail += 1
        elif b_ok and not c_ok:
            b_base_only += 1
        else:
            c_cand_only += 1

    discordant = b_base_only + c_cand_only
    p_value = 1.0 if discordant == 0 else float(binomtest(min(b_base_only, c_cand_only), discordant, 0.5).pvalue)
    n_common = len(common_ids)
    base_rate = (both_pass + b_base_only) / n_common if n_common else 0.0
    cand_rate = (both_pass + c_cand_only) / n_common if n_common else 0.0
    return {
        "n_paired": n_common,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "baseline_only_pass": b_base_only,
        "candidate_only_pass": c_cand_only,
        "discordant_pairs": discordant,
        "baseline_exact_match_rate": round(base_rate, 6),
        "candidate_exact_match_rate": round(cand_rate, 6),
        "delta_pp": round((cand_rate - base_rate) * 100.0, 3),
        "mcnemar_exact_p_value": round(p_value, 6),
        "significant_at_0_05": p_value < 0.05,
    }


def summarize_hard_eval(records: list[dict[str, Any]], *, experiment_id: str) -> dict[str, Any]:
    """Compute overall and per-family exact match, Clopper-Pearson 95% CI, and error rates."""
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        em_k = sum(1 for r in rows if r["exact_match"])
        sc_k = sum(1 for r in rows if r["schema_compliant"])
        ci_lo, ci_hi = clopper_pearson_ci(em_k, n)
        return {
            "n": n,
            "exact_match_count": em_k,
            "exact_match_rate": round(em_k / n, 6),
            "clopper_pearson_95_ci": [ci_lo, ci_hi],
            "schema_compliance_rate": round(sc_k / n, 6),
            "json_parse_rate": round(sum(1 for r in rows if r["json_parsed"]) / n, 6),
            "hallucinated_field_rate": round(sum(1 for r in rows if r["hallucinated_field"]) / n, 6),
            "truncation_rate": round(sum(1 for r in rows if r["truncated"]) / n, 6),
            "thinking_leak_rate": round(sum(1 for r in rows if r["thinking_leak"]) / n, 6),
        }

    by_family = {
        fam: _agg([r for r in records if r["family"] == fam])
        for fam in FAMILY_MODELS
    }
    return {
        "experiment_id": experiment_id,
        "hard_eval_version": HARD_EVAL_VERSION,
        "evaluated_at_utc": utc_now_iso(),
        "overall": _agg(records),
        "by_family": by_family,
    }


async def run_hard_eval_async(
    *,
    experiment_id: str,
    model_repo: str,
    base_url: str,
    output_dir: Path,
    concurrency: int = 4,
    max_tokens: int = 384,
    seed: int = DEFAULT_HARD_EVAL_SEED,
    dry_run: bool = False,
    tasks_per_family: int = TASKS_PER_FAMILY,
    family_a_target_chars: int = 31000,
) -> dict[str, Any]:
    """Run all 72 hard-eval prompts against a live vLLM endpoint (or deterministic dry-run)."""
    prompts = generate_hard_eval_suite(
        seed=seed,
        tasks_per_family=tasks_per_family,
        family_a_target_chars=family_a_target_chars,
    )
    out_dir = output_dir / "hard_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{experiment_id}_hard_eval.jsonl"
    summary_path = out_dir / f"{experiment_id}_hard_eval_summary.json"

    records: list[dict[str, Any]] = []
    if dry_run:
        for pr in prompts:
            raw_text = json.dumps(pr.expected)
            rec = grade_hard_eval_response(pr, raw_text, finish_reason="stop")
            rec["is_dry_run"] = True
            rec["latency_ms"] = 10.0
            records.append(rec)
    else:
        sem = asyncio.Semaphore(max(1, concurrency))
        async with httpx.AsyncClient(timeout=300.0) as client:
            async def _eval_one(pr: HardEvalPrompt) -> dict[str, Any]:
                async with sem:
                    payload = {
                        "model": model_repo,
                        "messages": [
                            {"role": "system", "content": pr.system_prompt},
                            {"role": "user", "content": pr.user_prompt},
                        ],
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "seed": 42,
                        "max_tokens": max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    t0 = time.perf_counter()
                    try:
                        resp = await client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=payload)
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        if resp.status_code != 200:
                            rec = grade_hard_eval_response(pr, "", finish_reason="error")
                            rec["error"] = f"HTTP {resp.status_code}: {resp.text[:300]}"
                        else:
                            body = resp.json()
                            ch = (body.get("choices") or [{}])[0]
                            content = (ch.get("message") or {}).get("content") or ""
                            fr = ch.get("finish_reason")
                            rec = grade_hard_eval_response(pr, content, finish_reason=fr)
                            rec["usage"] = body.get("usage")
                        rec["latency_ms"] = elapsed_ms
                        rec["is_dry_run"] = False
                        return rec
                    except Exception as exc:
                        rec = grade_hard_eval_response(pr, "", finish_reason="error")
                        rec["error"] = f"{type(exc).__name__}: {exc}"
                        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                        rec["is_dry_run"] = False
                        return rec

            records = list(await asyncio.gather(*[_eval_one(p) for p in prompts]))

    with open(raw_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    summary = summarize_hard_eval(records, experiment_id=experiment_id)
    summary["model_repo"] = model_repo
    summary["is_dry_run"] = dry_run
    summary["raw_jsonl_path"] = str(raw_path)
    atomic_write_json(summary_path, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Stage 2 deterministic hard quality breakpoint evaluation.")
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model-repo", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--seed", type=int, default=DEFAULT_HARD_EVAL_SEED)
    p.add_argument("--tasks-per-family", type=int, default=TASKS_PER_FAMILY)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    summary = asyncio.run(
        run_hard_eval_async(
            experiment_id=args.experiment_id,
            model_repo=args.model_repo,
            base_url=args.base_url,
            output_dir=args.output_dir,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            seed=args.seed,
            dry_run=args.dry_run,
            tasks_per_family=args.tasks_per_family,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
