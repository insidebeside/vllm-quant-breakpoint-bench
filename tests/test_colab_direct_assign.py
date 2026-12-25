"""Unit tests for scripts/colab_direct_assign.py pure helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_direct_assign import (  # noqa: E402
    build_probe_specs,
    classify_gpu_info,
    parse_nvidia_smi_csv,
    redact_body_text,
    redact_headers,
    redact_payload,
    strip_xssi,
)


def test_redact_headers_hides_tokens_and_cookies():
    raw = {
        "Authorization": "Bearer dummy-auth-header-value",
        "X-Goog-Colab-Token": "xsrf-secret-value",
        "X-Colab-Runtime-Proxy-Token": "proxy-secret",
        "Set-Cookie": "SID=abc",
        "Server": "ESF",
        "Server-Timing": "gfet4t7; dur=30000",
        "Content-Type": "text/html; charset=utf-8",
        "X-Custom-Diag": "ok",
    }
    req_r = redact_headers(raw, response_mode=False)
    assert "dummy-auth-header-value" not in str(req_r)
    assert "xsrf-secret-value" not in str(req_r)
    assert "proxy-secret" not in str(req_r)
    assert "SID=abc" not in str(req_r)
    assert req_r["Authorization"].startswith("<REDACTED len=")

    resp_r = redact_headers(raw, response_mode=True)
    assert resp_r["Server"] == "ESF"
    assert resp_r["Server-Timing"] == "gfet4t7; dur=30000"
    assert resp_r["X-Custom-Diag"] == "ok"
    assert "dummy-auth-header-value" not in str(resp_r)


def test_redact_payload_preserves_eligible_gpus_and_redacts_tokens():
    data = {
        "eligibleGpus": ["G4", "A100", "L4", "T4"],
        "ineligibleGpus": ["H100"],
        "token": "very-secret-token",
        "runtimeProxyInfo": {"token": "nested-secret", "url": "https://example.invalid"},
        "email": "user@example.invalid",
    }
    r = redact_payload(data)
    assert r["eligibleGpus"] == ["G4", "A100", "L4", "T4"]
    assert r["ineligibleGpus"] == ["H100"]
    assert "very-secret-token" not in str(r)
    assert "nested-secret" not in str(r)
    assert "user@example.invalid" not in str(r)
    assert r["runtimeProxyInfo"]["url"] == "https://example.invalid"


def test_strip_xssi_and_redact_body_text():
    raw = ")]}'\n" + '{"token":"abc","outcome":5}'
    assert strip_xssi(raw) == '{"token":"abc","outcome":5}'
    red = redact_body_text(raw)
    assert "abc" not in red
    assert '"outcome": 5' in red


@pytest.mark.parametrize(
    ("csv_line", "expected_cls"),
    [
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB, 12.0", "G4_BLACKWELL"),
        ("NVIDIA H100 80GB HBM3, 81559 MiB, 9.0", "H100_HOPPER"),
        ("NVIDIA A100-SXM4-80GB, 81920 MiB, 8.0", "A100_80GB"),
        ("NVIDIA A100-SXM4-40GB, 40960 MiB, 8.0", "HARDWARE_MISMATCH"),
        ("Tesla T4, 15360 MiB, 7.5", "HARDWARE_MISMATCH"),
        ("NVIDIA L4, 23034 MiB, 8.9", "HARDWARE_MISMATCH"),
    ],
)
def test_parse_and_classify_nvidia_smi_csv(csv_line, expected_cls):
    info = parse_nvidia_smi_csv(csv_line)
    cls, _ = classify_gpu_info(info)
    assert cls == expected_cls


def test_probe_specs_exclude_h100_and_g4_hm():
    specs = build_probe_specs()
    ids = [s.probe_id for s in specs]
    assert "baseline_a100_hm_cli" in ids
    assert "path_a1_a100_hm_vscode_empty" in ids
    assert "path_a2_g4_vscode_empty" in ids
    assert "path_a3_a100_hm_json_ct" in ids
    assert "path_c1_a100_standard" in ids
    assert "control_c2_cpu" in ids
    for s in specs:
        assert s.accelerator != "H100"
        if s.accelerator == "G4":
            assert s.shape is None
