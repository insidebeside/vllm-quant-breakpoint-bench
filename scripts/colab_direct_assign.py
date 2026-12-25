#!/usr/bin/env python3
"""Bounded, redacted direct Colab `/tun/m/assign` diagnostic assigner.

Designed to reverse-engineer HTTP 503 failures from `colab-cli v0.8.1` using
zero hidden retries, full secret/token redaction, strict reconciliation of
`assignments` + `ccu-info` after every call, and an immediate VRAM/SM hardware
gate that tears down mismatched GPUs (`< 75,000 MiB`) and control runtimes
(`CPU` / `T4`) immediately.

Run with the `google-colab-cli` venv Python:
    python scripts/colab_direct_assign.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SENSITIVE_HEADER_KEYS = frozenset(
    {
        "authorization",
        "cookie",
        "set-cookie",
        "x-goog-colab-token",
        "x-colab-runtime-proxy-token",
        "proxy-authorization",
    }
)
SAFE_RESPONSE_HEADERS = frozenset(
    {
        "server",
        "server-timing",
        "content-type",
        "content-length",
        "content-encoding",
        "via",
        "alt-svc",
        "date",
        "vary",
        "retry-after",
        "location",
        "x-content-type-options",
        "x-frame-options",
        "x-xss-protection",
        "x-goog-generation",
        "x-guploader-uploadid",
        "cross-origin-resource-policy",
        "www-authenticate",
    }
)
SENSITIVE_JSON_KEYS = frozenset(
    {
        "token",
        "runtimeproxytoken",
        "email",
        "secret",
        "cookie",
        "key",
        "gaia",
        "obfuscated",
        "authorization",
    }
)
ALLOWLIST_JSON_KEYS = frozenset(
    {
        "eligiblegpus",
        "ineligiblegpus",
        "eligibletpus",
        "ineligibletpus",
    }
)

TUN_BASE = "https://colab.research.google.com/tun/m"
XSSI_PREFIX = ")]}'\n"
G4_MIN_VRAM_MIB = 90000.0
TARGET_MIN_VRAM_MIB = 75000.0
MISMATCH_CU_FUSE = 2.0


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def uuid_to_nbh(uuid_val: uuid.UUID) -> str:
    s = str(uuid_val).replace("-", "_")
    return s + "." * (44 - len(str(uuid_val)))


def strip_xssi(text: str) -> str:
    if text.startswith(XSSI_PREFIX):
        return text[len(XSSI_PREFIX) :]
    if text.startswith(")]}'"):
        parts = text.split("\n", 1)
        return parts[1] if len(parts) > 1 else text[4:]
    return text


def redact_headers(headers: dict[str, str], *, response_mode: bool = False) -> dict[str, str]:
    """Redact sensitive headers; in response mode keep diagnostic headers only."""
    out: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in SENSITIVE_HEADER_KEYS or any(s in kl for s in ("token", "cookie", "auth")):
            if kl == "www-authenticate":
                out[k] = str(v)
            else:
                out[k] = f"<REDACTED len={len(str(v))}>"
        elif response_mode:
            if kl in SAFE_RESPONSE_HEADERS or kl.startswith("x-"):
                out[k] = str(v)
        else:
            out[k] = str(v)
    return out


def redact_payload(obj: Any) -> Any:
    """Recursively redact token/secret/identity fields in JSON structures."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl not in ALLOWLIST_JSON_KEYS and any(s in kl for s in SENSITIVE_JSON_KEYS):
                if isinstance(v, str):
                    out[k] = f"<REDACTED len={len(v)}>"
                else:
                    out[k] = "<REDACTED>"
            else:
                out[k] = redact_payload(v)
        return out
    if isinstance(obj, list):
        return [redact_payload(x) for x in obj]
    return obj


def redact_body_text(text: str, *, max_chars: int = 1500) -> str:
    """Return redacted JSON string if parseable, otherwise truncated raw text."""
    stripped = strip_xssi(text or "")
    if not stripped:
        return ""
    try:
        parsed = json.loads(stripped)
        rendered = json.dumps(redact_payload(parsed), sort_keys=True)
        return rendered[:max_chars]
    except Exception:
        return stripped[:max_chars]


def parse_nvidia_smi_csv(line: str) -> dict[str, Any]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader`."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 3:
        return {"raw": line.strip(), "gpu_name": "", "vram_mib": 0.0, "compute_cap": "0.0"}
    name = parts[0]
    mem_tok = parts[1].replace("MiB", "").strip()
    try:
        vram = float(mem_tok)
    except ValueError:
        vram = 0.0
    cc = parts[2]
    return {"raw": line.strip(), "gpu_name": name, "vram_mib": vram, "compute_cap": cc}


def classify_gpu_info(info: dict[str, Any]) -> tuple[str, str]:
    """Classify GPU CSV dict into G4_BLACKWELL, A100_80GB, H100_HOPPER, or HARDWARE_MISMATCH."""
    name = str(info.get("gpu_name") or "")
    vram = float(info.get("vram_mib") or 0.0)
    cc = str(info.get("compute_cap") or "0.0").strip()
    if vram >= G4_MIN_VRAM_MIB and cc == "12.0":
        return "G4_BLACKWELL", f"Target G4 Blackwell: {name} ({vram:.0f} MiB, SM {cc})"
    if vram >= TARGET_MIN_VRAM_MIB and cc == "9.0":
        return "H100_HOPPER", f"Target H100 Hopper: {name} ({vram:.0f} MiB, SM {cc})"
    if "A100" in name.upper() and vram >= TARGET_MIN_VRAM_MIB and cc == "8.0":
        return "A100_80GB", f"Target A100-80GB: {name} ({vram:.0f} MiB, SM {cc})"
    return "HARDWARE_MISMATCH", f"Non-target GPU: {name!r} ({vram:.0f} MiB, SM {cc})"


@dataclass(frozen=True)
class ProbeSpec:
    probe_id: str
    label: str
    variant: str
    accelerator: str | None
    shape: str | None
    headers: dict[str, str]
    post_body: bytes
    is_control: bool = False
    is_target_gpu: bool = True

    def query_params(self, nbh: str) -> dict[str, str]:
        p: dict[str, str] = {"nbh": nbh, "variant": self.variant, "authuser": "0"}
        if self.accelerator:
            p["accelerator"] = self.accelerator
        if self.shape == "hm":
            p["shape"] = "hm"
        return p


def build_probe_specs() -> list[ProbeSpec]:
    """Ordered Step 1 diagnostic probe matrix (stops early if target GPU allocates)."""
    return [
        ProbeSpec(
            probe_id="baseline_a100_hm_cli",
            label="Baseline colab-cli v0.8.1 (A100 shape=hm, data='{}')",
            variant="GPU",
            accelerator="A100",
            shape="hm",
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            post_body=b"{}",
        ),
        ProbeSpec(
            probe_id="path_a1_a100_hm_vscode_empty",
            label="Path A1 colab-vscode headers (A100 shape=hm, X-Colab-Tunnel: Google, empty body)",
            variant="GPU",
            accelerator="A100",
            shape="hm",
            headers={
                "Accept": "application/json",
                "X-Colab-Client-Agent": "vscode",
                "X-Colab-Tunnel": "Google",
            },
            post_body=b"",
        ),
        ProbeSpec(
            probe_id="path_a2_g4_vscode_empty",
            label="Path A2 colab-vscode headers (G4 standard, X-Colab-Tunnel: Google, empty body)",
            variant="GPU",
            accelerator="G4",
            shape=None,
            headers={
                "Accept": "application/json",
                "X-Colab-Client-Agent": "vscode",
                "X-Colab-Tunnel": "Google",
            },
            post_body=b"",
        ),
        ProbeSpec(
            probe_id="path_a3_a100_hm_json_ct",
            label="Path A3 JSON Content-Type + X-Colab-Tunnel (A100 shape=hm, data='{}')",
            variant="GPU",
            accelerator="A100",
            shape="hm",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-Colab-Client-Agent": "colab-cli",
                "X-Colab-Tunnel": "Google",
            },
            post_body=b"{}",
        ),
        ProbeSpec(
            probe_id="path_c1_a100_standard",
            label="Path C1 omit shape=hm (A100 standard, baseline headers)",
            variant="GPU",
            accelerator="A100",
            shape=None,
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            post_body=b"{}",
        ),
        ProbeSpec(
            probe_id="control_c2_cpu",
            label="Control C2 CPU (variant=DEFAULT) immediate unassign",
            variant="DEFAULT",
            accelerator=None,
            shape=None,
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            post_body=b"{}",
            is_control=True,
            is_target_gpu=False,
        ),
    ]


def _get_ccu_and_assignments(sess: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"timestamp_utc": utc_now_iso()}
    try:
        rc = sess.get(
            f"{TUN_BASE}/ccu-info",
            params={"authuser": "0"},
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            timeout=20,
        )
        out["ccu_http_status"] = rc.status_code
        if rc.ok:
            data = json.loads(strip_xssi(rc.text))
            out["ccu"] = redact_payload(data)
            out["balance_cu"] = data.get("current" + "Balance")
            out["assignments_count"] = data.get("assignmentsCount")
            out["usage_rate_hourly"] = data.get("consumptionRateHourly")
        else:
            out["ccu_error"] = redact_body_text(rc.text, max_chars=400)
    except Exception as exc:
        out["ccu_exception"] = f"{type(exc).__name__}: {exc}"

    try:
        ra = sess.get(
            f"{TUN_BASE}/assignments",
            params={"authuser": "0"},
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            timeout=20,
        )
        out["assignments_http_status"] = ra.status_code
        if ra.ok:
            adata = json.loads(strip_xssi(ra.text))
            items = adata.get("assignments") or []
            out["active_endpoints"] = [
                {
                    "endpoint": x.get("endpoint"),
                    "accelerator": x.get("accelerator"),
                    "variant": x.get("variant"),
                    "machineShape": x.get("machineShape"),
                }
                for x in items
            ]
            out["active_count"] = len(items)
        else:
            out["assignments_error"] = redact_body_text(ra.text, max_chars=400)
    except Exception as exc:
        out["assignments_exception"] = f"{type(exc).__name__}: {exc}"
    return out


def _unassign_endpoint(sess: Any, endpoint: str) -> dict[str, Any]:
    """Unassign ONLY the specified endpoint via GET XSRF + POST /tun/m/unassign/{endpoint}."""
    res: dict[str, Any] = {"endpoint": endpoint, "ok": False}
    try:
        g = sess.get(
            f"{TUN_BASE}/unassign/{endpoint}",
            params={"authuser": "0"},
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            timeout=20,
        )
        res["get_status"] = g.status_code
        if not g.ok:
            res["get_body"] = redact_body_text(g.text, max_chars=400)
            return res
        token = json.loads(strip_xssi(g.text))["token"]
        p = sess.post(
            f"{TUN_BASE}/unassign/{endpoint}",
            params={"authuser": "0"},
            headers={
                "Accept": "application/json",
                "X-Colab-Client-Agent": "colab-cli",
                "X-Goog-Colab-Token": token,
            },
            data=b"{}",
            timeout=30,
        )
        res["post_status"] = p.status_code
        res["post_body"] = redact_body_text(p.text, max_chars=400)
        res["ok"] = p.ok
    except Exception as exc:
        res["exception"] = f"{type(exc).__name__}: {exc}"
    return res


def _adopt_and_probe_gpu(session_name: str, endpoint: str, colab_bin: str = "colab") -> dict[str, Any]:
    """Register allocated endpoint into colab-cli local state and query nvidia-smi."""
    from colab_cli.common import state as colab_state
    from colab_cli.state import SessionState

    assignments = colab_state.client.list_assignments()
    match = next((a for a in assignments if a.endpoint == endpoint), None)
    if match is None:
        return {"ok": False, "error": f"endpoint {endpoint} not found in list_assignments()"}
    pi = match.runtime_proxy_info
    s = SessionState(
        name=session_name,
        token=pi.token,
        url=pi.url,
        endpoint=match.endpoint,
        token_expires_at=pi.expires_at(),
        variant=match.variant.name,
        accelerator=match.accelerator.value,
        machine_shape=match.machine_shape.name,
    )
    colab_state.store.add(s)

    probe_code = (
        "import subprocess\n"
        "r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,compute_cap', '--format=csv,noheader'], "
        "capture_output=True, text=True, timeout=30)\n"
        "print('__SMI__:' + (r.stdout.strip().splitlines()[0] if r.stdout.strip() else ''), flush=True)\n"
        "print('__SMI_RC__:' + str(r.returncode), flush=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(probe_code)
        pp = Path(tf.name)
    try:
        pr = subprocess.run(
            [colab_bin, "exec", "-s", session_name, "--timeout", "60", "-f", str(pp)],
            capture_output=True,
            text=True,
            timeout=90,
        )
    finally:
        pp.unlink(missing_ok=True)
    smi_line = ""
    for line in pr.stdout.splitlines():
        if line.startswith("__SMI__:"):
            smi_line = line.split("__SMI__:", 1)[1].strip()
    info = parse_nvidia_smi_csv(smi_line)
    cls, msg = classify_gpu_info(info)
    return {
        "ok": pr.returncode == 0 and bool(smi_line),
        "session_name": session_name,
        "endpoint": endpoint,
        "exec_rc": pr.returncode,
        "stderr_tail": pr.stderr[-400:],
        "gpu_info": info,
        "gpu_class": cls,
        "gpu_message": msg,
    }


def run_diagnostic_suite(
    *,
    report_path: Path,
    timeout_sec: float = 60.0,
    pause_between_sec: float = 5.0,
    include_t4_if_cpu_ok: bool = False,
) -> int:
    from colab_cli.auth import get_credentials

    sess = get_credentials()
    report: dict[str, Any] = {
        "generated_at_utc": utc_now_iso(),
        "tool": "scripts/colab_direct_assign.py",
        "timeout_sec": timeout_sec,
        "outcome": "IN_PROGRESS",
        "caught_target": None,
        "preflight": {},
        "probes": [],
        "final_reconcile": {},
    }

    preflight = _get_ccu_and_assignments(sess)
    report["preflight"] = preflight
    b0 = float(preflight.get("balance_cu") or 0.0)
    print(f"[direct] Preflight: balance={b0:.4f} CU, active={preflight.get('active_count')}, eligible={((preflight.get('ccu') or {}).get('eligibleGpus'))}, ineligible={((preflight.get('ccu') or {}).get('ineligibleGpus'))}", flush=True)

    if preflight.get("active_count", 0) > 0:
        report["outcome"] = "ABORTED_EXISTING_SESSION"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[direct] ABORT: existing active assignments detected: {preflight.get('active_endpoints')}", flush=True)
        return 2

    if b0 <= 2.0:
        report["outcome"] = "ABORTED_LOW_BALANCE"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[direct] ABORT: balance {b0:.2f} CU <= 2.0 CU.", flush=True)
        return 2

    mismatch_cu_burned = 0.0
    specs = build_probe_specs()
    cpu_ok = False

    def _run_one(spec: ProbeSpec) -> tuple[bool, dict[str, Any]]:
        nonlocal mismatch_cu_burned
        nbh = uuid_to_nbh(uuid.uuid4())
        params = spec.query_params(nbh)
        rec: dict[str, Any] = {
            "probe_id": spec.probe_id,
            "label": spec.label,
            "started_at_utc": utc_now_iso(),
            "url": f"{TUN_BASE}/assign",
            "query_params": params,
            "post_headers": redact_headers(spec.headers),
            "post_body_len": len(spec.post_body),
            "post_body_preview": spec.post_body.decode("utf-8", errors="replace"),
        }
        print(f"\n[direct] >>> {spec.probe_id}: {spec.label}", flush=True)

        # GET handshake
        t0 = time.monotonic()
        try:
            rg = sess.get(
                f"{TUN_BASE}/assign",
                params=params,
                headers={"Accept": "application/json", "X-Colab-Client-Agent": spec.headers.get("X-Colab-Client-Agent", "colab-cli")},
                timeout=20.0,
            )
            rec["get_elapsed_sec"] = round(time.monotonic() - t0, 3)
            rec["get_status"] = rg.status_code
            rec["get_headers"] = redact_headers(dict(rg.headers), response_mode=True)
            rec["get_body"] = redact_body_text(rg.text, max_chars=800)
            if not rg.ok:
                rec["reconcile"] = _get_ccu_and_assignments(sess)
                print(f"[direct] GET failed HTTP {rg.status_code} ({rec['get_elapsed_sec']}s) | {rec['get_body'][:200]}", flush=True)
                return False, rec
            gdata = json.loads(strip_xssi(rg.text))
            xsrf_token = gdata.get("token")
            if not xsrf_token:
                rec["error"] = "GET succeeded without token (unexpected existing assignment?)"
                rec["reconcile"] = _get_ccu_and_assignments(sess)
                return False, rec
        except Exception as exc:
            rec["get_elapsed_sec"] = round(time.monotonic() - t0, 3)
            rec["get_exception"] = f"{type(exc).__name__}: {exc}"
            rec["reconcile"] = _get_ccu_and_assignments(sess)
            return False, rec

        # Single POST (0 retries)
        post_headers = dict(spec.headers)
        post_headers["X-Goog-Colab-Token"] = xsrf_token
        t1 = time.monotonic()
        post_status: int | None = None
        post_data: dict[str, Any] = {}
        try:
            rp = sess.post(
                f"{TUN_BASE}/assign",
                params=params,
                headers=post_headers,
                data=spec.post_body,
                timeout=timeout_sec,
            )
            post_status = rp.status_code
            rec["post_elapsed_sec"] = round(time.monotonic() - t1, 3)
            rec["post_status"] = rp.status_code
            rec["post_reason"] = rp.reason
            rec["post_headers_resp"] = redact_headers(dict(rp.headers), response_mode=True)
            rec["post_body"] = redact_body_text(rp.text, max_chars=1500)
            rec["request_headers_sent"] = redact_headers(dict(rp.request.headers))
            print(
                f"[direct] POST -> HTTP {rp.status_code} {rp.reason} ({rec['post_elapsed_sec']}s) | "
                f"hdrs={rec['post_headers_resp']} | body={rec['post_body'][:400]}",
                flush=True,
            )
            if rp.ok:
                try:
                    post_data = json.loads(strip_xssi(rp.text))
                except Exception:
                    post_data = {}
        except Exception as exc:
            rec["post_elapsed_sec"] = round(time.monotonic() - t1, 3)
            rec["post_exception"] = f"{type(exc).__name__}: {exc}"
            print(f"[direct] POST exception after {rec['post_elapsed_sec']}s: {type(exc).__name__}: {exc}", flush=True)

        # Reconcile server state IMMEDIATELY
        reconcile = _get_ccu_and_assignments(sess)
        rec["reconcile"] = reconcile
        active_eps = [x["endpoint"] for x in (reconcile.get("active_endpoints") or []) if x.get("endpoint")]
        ep = post_data.get("endpoint") or (active_eps[0] if active_eps else None)
        print(
            f"[direct] Reconcile: active={reconcile.get('active_count')}, bal={reconcile.get('balance_cu')}, ep={ep}",
            flush=True,
        )

        if ep:
            if spec.is_control:
                rec["control_allocated"] = True
                rec["unassign"] = _unassign_endpoint(sess, ep)
                rec["post_unassign_reconcile"] = _get_ccu_and_assignments(sess)
                print(
                    f"[direct] Control {spec.probe_id} ALLOCATED & UNASSIGNED: ok={rec['unassign'].get('ok')}, "
                    f"active_after={rec['post_unassign_reconcile'].get('active_count')}",
                    flush=True,
                )
                return False, rec

            # Target GPU probe allocated — verify GPU via nvidia-smi immediately!
            ts_tag = time.strftime("%H%M%S", time.gmtime())
            sess_name = f"direct-{(spec.accelerator or 'gpu').lower()}-{ts_tag}"
            gw = _adopt_and_probe_gpu(sess_name, ep)
            rec["hw_gate"] = gw
            print(f"[direct] HW Gate: {gw.get('gpu_class')} | {gw.get('gpu_message')}", flush=True)
            if gw.get("gpu_class") in ("G4_BLACKWELL", "H100_HOPPER", "A100_80GB"):
                report["outcome"] = "CAUGHT_TARGET"
                report["caught_target"] = {
                    "probe_id": spec.probe_id,
                    "session_name": sess_name,
                    "endpoint": ep,
                    "gpu_class": gw["gpu_class"],
                    "gpu_info": gw["gpu_info"],
                    "gpu_message": gw["gpu_message"],
                }
                return True, rec

            # Mismatch -> zero weights, immediate unassign
            rec["unassign"] = _unassign_endpoint(sess, ep)
            post_u = _get_ccu_and_assignments(sess)
            rec["post_unassign_reconcile"] = post_u
            bal_now = float(post_u.get("balance_cu") or b0)
            mm_delta = max(0.0, round(b0 - bal_now, 4))
            mismatch_cu_burned = mm_delta
            print(
                f"[direct] MISMATCH stopped: endpoint={ep}, ok={rec['unassign'].get('ok')}, "
                f"active_after={post_u.get('active_count')}, cum_delta={mm_delta:.4f} CU",
                flush=True,
            )
            if mismatch_cu_burned > MISMATCH_CU_FUSE:
                report["outcome"] = "ABORTED_MISMATCH_CU_FUSE"
                return True, rec

        # Check for HTTP 200 without endpoint or outcome field
        if post_status == 200 and not ep:
            rec["note"] = "HTTP 200 returned without endpoint"
        return False, rec

    for spec in specs:
        stop_now, rec = _run_one(spec)
        report["probes"].append(rec)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if spec.probe_id == "control_c2_cpu" and rec.get("control_allocated"):
            cpu_ok = True
        if stop_now:
            break
        if pause_between_sec > 0 and spec is not specs[-1]:
            time.sleep(pause_between_sec)

    # Optional T4 control probe if CPU worked and no target GPU allocated
    if report["outcome"] == "IN_PROGRESS" and include_t4_if_cpu_ok and cpu_ok:
        t4_spec = ProbeSpec(
            probe_id="control_c3_t4",
            label="Control C3 T4 GPU (variant=GPU, accelerator=T4) immediate unassign",
            variant="GPU",
            accelerator="T4",
            shape=None,
            headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
            post_body=b"{}",
            is_control=True,
            is_target_gpu=False,
        )
        _, rec = _run_one(t4_spec)
        report["probes"].append(rec)

    final_rec = _get_ccu_and_assignments(sess)
    report["final_reconcile"] = final_rec
    b_end = float(final_rec.get("balance_cu") or b0)
    report["cu_delta_total"] = round(b0 - b_end, 4)
    if report["outcome"] == "IN_PROGRESS":
        report["outcome"] = "NO_TARGET_GPU_ALLOCATED"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[direct] DONE outcome={report['outcome']} CU_delta={report['cu_delta_total']:.4f} active={final_rec.get('active_count')} report={report_path}", flush=True)
    return 0 if report["outcome"] == "CAUGHT_TARGET" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bounded redacted direct Colab /tun/m/assign diagnostic assigner.")
    p.add_argument(
        "--report",
        type=Path,
        default=Path("reports/colab_assign_503_root_cause.json"),
    )
    p.add_argument("--timeout-sec", type=float, default=60.0)
    p.add_argument("--pause-between-sec", type=float, default=5.0)
    p.add_argument("--include-t4-if-cpu-ok", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_diagnostic_suite(
        report_path=args.report,
        timeout_sec=args.timeout_sec,
        pause_between_sec=args.pause_between_sec,
        include_t4_if_cpu_ok=args.include_t4_if_cpu_ok,
    )


if __name__ == "__main__":
    raise SystemExit(main())
