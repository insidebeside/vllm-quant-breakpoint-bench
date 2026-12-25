"""Unit tests for deterministic Pydantic v2 JSON tool-call validation."""

from __future__ import annotations

import json

from bench.schemas import ExpectedToolCall
from bench.validator import validate_tool_call_response


def _sample_expected() -> ExpectedToolCall:
    return ExpectedToolCall(
        tool_name="lookup_incident_sla",
        arguments={
            "incident_id": "INC-42424",
            "region": "us-east-1",
            "severity": "SEV1",
            "max_ack_minutes": 15,
            "page_oncall": True,
        },
    )


def test_exact_valid_json_passes_all_metrics():
    exp = _sample_expected()
    raw = json.dumps(exp.model_dump())
    cleaned, res = validate_tool_call_response(raw, exp, finish_reason="stop", completion_tokens=40)
    assert cleaned == raw
    assert res.json_parsed is True
    assert res.schema_compliant is True
    assert res.exact_tool_match is True
    assert res.exact_arg_match is True
    assert res.hallucinated_field is False
    assert res.truncated is False
    assert res.thinking_leak_detected is False


def test_strips_empty_qwen_and_gemma_thought_wrappers():
    exp = _sample_expected()
    body = json.dumps(exp.model_dump())

    _, res_qwen = validate_tool_call_response(f"<think>\n\n</think>\n\n{body}", exp)
    assert res_qwen.stripped_empty_thought_wrapper is True
    assert res_qwen.thinking_leak_detected is False
    assert res_qwen.exact_arg_match is True

    _, res_gemma = validate_tool_call_response(f"<|channel>thought\n<channel|>{body}", exp)
    assert res_gemma.stripped_empty_thought_wrapper is True
    assert res_gemma.thinking_leak_detected is False
    assert res_gemma.exact_arg_match is True


def test_detects_nonempty_thinking_leak():
    exp = _sample_expected()
    body = json.dumps(exp.model_dump())
    _, res = validate_tool_call_response(f"<think>Let me analyze this carefully</think>{body}", exp)
    assert res.thinking_leak_detected is True
    assert res.json_parsed is False


def test_detects_hallucinated_fields_strictly():
    exp = _sample_expected()
    bad = exp.model_dump()
    bad["arguments"]["extra_hallucinated_key"] = "oops"
    bad["confidence"] = 0.98
    _, res = validate_tool_call_response(json.dumps(bad), exp)
    assert res.json_parsed is True
    assert res.schema_compliant is False
    assert res.exact_tool_match is True
    assert res.exact_arg_match is False
    assert res.hallucinated_field is True
    assert "confidence" in res.hallucinated_fields
    assert "arguments.extra_hallucinated_key" in res.hallucinated_fields


def test_detects_truncation_from_finish_reason_and_unclosed_json():
    exp = _sample_expected()
    partial = '{"tool_name": "lookup_incident_sla", "arguments": {"incident_id": "INC-42424"'
    _, res = validate_tool_call_response(partial, exp, finish_reason="length", completion_tokens=256, max_tokens=256)
    assert res.json_parsed is False
    assert res.truncated is True
    assert res.schema_compliant is False


def test_rejects_wrong_argument_value_and_bool_int_confusion():
    exp = _sample_expected()
    wrong_val = exp.model_dump()
    wrong_val["arguments"]["max_ack_minutes"] = 30
    _, res = validate_tool_call_response(json.dumps(wrong_val), exp)
    assert res.schema_compliant is True
    assert res.exact_tool_match is True
    assert res.exact_arg_match is False
    assert res.mismatched_args == ["max_ack_minutes"]
