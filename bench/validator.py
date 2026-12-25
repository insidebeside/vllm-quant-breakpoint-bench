"""Deterministic Pydantic v2 JSON tool-call validator (Section 13 Amendment).

Strictly avoids LLM-as-a-judge. Evaluates every response for:
- JSON parse rate
- Pydantic v2 schema compliance (extra="forbid")
- Exact tool match
- Exact argument match
- Hallucinated field rate
- Truncation rate
- Empty thought wrapper stripping & thinking-leak detection
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from pydantic import TypeAdapter, ValidationError

from bench.schemas import ExpectedToolCall, ToolCallPayload, ValidationResult

_TOOL_CALL_ADAPTER: TypeAdapter[Any] = TypeAdapter(ToolCallPayload)

# Empty thought wrappers emitted when thinking mode is disabled:
# - Qwen3.8: "<think>\n\n</think>\n\n"
# - Gemma 4: "<|channel>thought\n<channel|>"
_EMPTY_QWEN_THINK_RE = re.compile(r"^\s*<think>\s*</think>\s*", re.DOTALL)
_EMPTY_GEMMA_THOUGHT_RE = re.compile(r"^\s*<\|channel>thought\s*<channel\|>\s*", re.DOTALL)

# Non-empty thinking leak detectors
_NONEMPTY_QWEN_THINK_RE = re.compile(r"<think>.*?\S.*?</think>", re.DOTALL)
_NONEMPTY_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?\S.*?<channel\|>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"(<think>|<\|channel>thought)", re.DOTALL)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)

_ALLOWED_TOP_LEVEL_KEYS = {"tool_name", "arguments"}
_EXPECTED_ARG_KEYS_BY_TOOL: dict[str, set[str]] = {
    "lookup_incident_sla": {
        "incident_id",
        "region",
        "severity",
        "max_ack_minutes",
        "page_oncall",
    },
    "schedule_gpu_maintenance": {
        "cluster_id",
        "node_count",
        "window_utc",
        "drain_timeout_sec",
        "allow_preemption",
    },
    "compute_kv_budget": {
        "model_alias",
        "context_tokens",
        "concurrency",
        "kv_dtype",
        "max_vram_gib",
    },
    "route_alert_escalation": {
        "ticket_code",
        "service_tier",
        "target_queue",
        "breach_count",
        "auto_mitigate",
    },
}


def strip_empty_thought_wrappers(raw_output: str) -> tuple[str, bool, bool]:
    """Strip ONLY empty Qwen/Gemma thought wrappers; flag non-empty thinking leaks.

    Returns:
        (cleaned_text, stripped_empty_wrapper, thinking_leak_detected)
    """
    text = raw_output
    stripped = False

    for pattern in (_EMPTY_QWEN_THINK_RE, _EMPTY_GEMMA_THOUGHT_RE):
        new_text, n = pattern.subn("", text, count=1)
        if n > 0:
            text = new_text
            stripped = True

    leak = bool(
        _NONEMPTY_QWEN_THINK_RE.search(text)
        or _NONEMPTY_GEMMA_THOUGHT_RE.search(text)
        or _UNCLOSED_THINK_RE.search(text)
    )
    return text.strip(), stripped, leak


def _detect_truncation(
    cleaned_text: str,
    finish_reason: str | None,
    completion_tokens: int | None,
    max_tokens: int,
    json_parsed: bool,
) -> bool:
    if finish_reason == "length":
        return True
    if completion_tokens is not None and completion_tokens >= max_tokens and not json_parsed:
        return True
    if not json_parsed and cleaned_text:
        opens = cleaned_text.count("{")
        closes = cleaned_text.count("}")
        if opens > closes:
            return True
    return False


def _values_equal(actual: Any, expected: Any, float_tol: float = 1e-6) -> bool:
    # bool is a subclass of int in Python; enforce strict bool vs int separation!
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=float_tol)
    if isinstance(expected, int) and isinstance(actual, int):
        return actual == expected
    return type(actual) is type(expected) and actual == expected


def _find_hallucinated_fields(parsed: dict[str, Any]) -> list[str]:
    hallucinated: list[str] = []
    for k in parsed.keys():
        if k not in _ALLOWED_TOP_LEVEL_KEYS:
            hallucinated.append(str(k))
    tool_name = parsed.get("tool_name")
    args = parsed.get("arguments")
    if isinstance(tool_name, str) and tool_name in _EXPECTED_ARG_KEYS_BY_TOOL and isinstance(args, dict):
        allowed_args = _EXPECTED_ARG_KEYS_BY_TOOL[tool_name]
        for k in args.keys():
            if k not in allowed_args:
                hallucinated.append(f"arguments.{k}")
    return sorted(set(hallucinated))


def validate_tool_call_response(
    raw_output: str,
    expected: ExpectedToolCall,
    *,
    finish_reason: str | None = None,
    completion_tokens: int | None = None,
    max_tokens: int = 256,
) -> tuple[str, ValidationResult]:
    """Deterministically validate a model's raw output against strict Pydantic v2 schemas."""
    cleaned, stripped_empty, thinking_leak = strip_empty_thought_wrappers(raw_output)

    candidate = cleaned
    extracted_fence = False
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        candidate = fence_match.group(1).strip()
        extracted_fence = True

    parsed: Any = None
    json_parsed = False
    parse_error: str | None = None

    if candidate:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                json_parsed = True
            else:
                parse_error = f"Expected JSON object, got {type(parsed).__name__}"
        except json.JSONDecodeError as exc:
            parse_error = f"JSONDecodeError: {exc.msg} (pos={exc.pos})"
    else:
        parse_error = "Empty output after stripping empty thought wrappers"

    truncated = _detect_truncation(
        cleaned_text=candidate,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
        json_parsed=json_parsed,
    )

    if not json_parsed:
        return cleaned, ValidationResult(
            json_parsed=False,
            schema_compliant=False,
            exact_tool_match=False,
            exact_arg_match=False,
            hallucinated_field=False,
            truncated=truncated,
            stripped_empty_thought_wrapper=stripped_empty,
            thinking_leak_detected=thinking_leak,
            extracted_from_code_fence=extracted_fence,
            validation_error=parse_error,
        )

    assert isinstance(parsed, dict)
    hallucinated_fields = _find_hallucinated_fields(parsed)
    parsed_tool_name = parsed.get("tool_name") if isinstance(parsed.get("tool_name"), str) else None

    schema_compliant = False
    validation_error: str | None = None
    validated_obj: Any = None
    try:
        validated_obj = _TOOL_CALL_ADAPTER.validate_python(parsed)
        schema_compliant = True
    except ValidationError as exc:
        validation_error = f"ValidationError ({exc.error_count()} errors): {exc.errors()[0]['msg']}"
        for err in exc.errors():
            if err.get("type") == "extra_forbidden":
                loc = ".".join(str(x) for x in err.get("loc", []))
                if loc and loc not in hallucinated_fields:
                    hallucinated_fields.append(loc)
        hallucinated_fields = sorted(set(hallucinated_fields))

    exact_tool_match = parsed_tool_name == expected.tool_name

    mismatched_args: list[str] = []
    exact_arg_match = False
    if schema_compliant and exact_tool_match and validated_obj is not None:
        actual_args = validated_obj.arguments.model_dump()
        for k, exp_val in expected.arguments.items():
            if k not in actual_args or not _values_equal(actual_args[k], exp_val):
                mismatched_args.append(k)
        for k in actual_args:
            if k not in expected.arguments and k not in mismatched_args:
                mismatched_args.append(k)
        exact_arg_match = len(mismatched_args) == 0
    elif exact_tool_match and isinstance(parsed.get("arguments"), dict):
        # Record mismatched args for diagnostic clarity even when schema failed (e.g., extra key)
        raw_args = parsed["arguments"]
        for k, exp_val in expected.arguments.items():
            if k not in raw_args or not _values_equal(raw_args[k], exp_val):
                mismatched_args.append(k)

    return cleaned, ValidationResult(
        json_parsed=True,
        schema_compliant=schema_compliant,
        exact_tool_match=exact_tool_match,
        exact_arg_match=exact_arg_match,
        hallucinated_field=len(hallucinated_fields) > 0,
        truncated=truncated,
        stripped_empty_thought_wrapper=stripped_empty,
        thinking_leak_detected=thinking_leak,
        extracted_from_code_fence=extracted_fence,
        parsed_tool_name=parsed_tool_name,
        hallucinated_fields=hallucinated_fields,
        mismatched_args=sorted(mismatched_args),
        validation_error=validation_error,
    )
