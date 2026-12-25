"""Shared resilient Colab V3 execution helpers (lockfile bootstrap, hot HF cache, budget guard, Drive check, safe teardown)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.orchestrator import CellSpec, JobSpec, _resolve_cell_tier_order
from bench.schemas import utc_now_iso
from bench.worker_cell import verify_hf_cache_snapshot

DEFAULT_DRIVE_DIR = Path("/content/drive/MyDrive/vllm_quant_v3")
DEFAULT_LOCAL_OUT = Path("/content/vllm_quant_v3_out")
DEFAULT_VENV_DIR = Path("/content/vllm_venv")
DEFAULT_MIN_RESERVE_CU = 10.0
DEFAULT_SAFETY_BUFFER_CU = 2.5
DEFAULT_MIN_HF_HEADROOM_GIB = 35.0
DEFAULT_MAX_SNAPSHOT_AGE_SEC = 60.0

G4_TARGET_GPU_NAME = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
G4_REQUIRED_COMPUTE_CAP: tuple[int, int] = (12, 0)
G4_MIN_VRAM_MIB = 90000.0


class HardwareVerificationError(RuntimeError):
    """Raised when live GPU identity, VRAM, or compute capability fails verification."""


class BudgetGuardError(RuntimeError):
    """Raised when a live GPU execution path lacks a valid fail-closed budget guard."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when isolated HF cache storage lacks required disk headroom."""


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_memtotal_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    except Exception:
        return None
    return None


def _parse_cuda_version_from_nvidia_smi() -> str | None:
    try:
        proc = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10, check=False)
        m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", proc.stdout or "")
        return m.group(1) if m else None
    except Exception:
        return None


def _disk_stats_gib(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    try:
        du = shutil.disk_usage(path)
        return {
            "total_gib": round(du.total / (1024**3), 2),
            "used_gib": round(du.used / (1024**3), 2),
            "free_gib": round(du.free / (1024**3), 2),
        }
    except OSError:
        return None


def probe_and_verify_gpu(
    *,
    required_gpu_substr: str = "A100",
    min_vram_mib: float = 75000.0,
    min_compute_cap: tuple[int, int] | None = None,
    exact_compute_cap: tuple[int, int] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Query real live nvidia-smi, RAM, and scratch disk and fail closed on downgraded GPUs."""
    if dry_run:
        if exact_compute_cap is not None:
            dry_cc = f"{exact_compute_cap[0]}.{exact_compute_cap[1]}"
        elif min_compute_cap is not None and min_compute_cap[0] >= 10:
            dry_cc = f"{min_compute_cap[0]}.{min_compute_cap[1]}"
        else:
            dry_cc = "8.0"
        return {
            "verified": True,
            "is_dry_run": True,
            "gpu_name": f"DRY-RUN-{required_gpu_substr or 'GPU'}",
            "vram_total_mib": max(min_vram_mib, 81920.0),
            "compute_cap": dry_cc,
            "driver_version": "dry-run",
            "cuda_version": "dry-run",
            "ram_total_gib": _parse_memtotal_gib(),
            "local_scratch_disk": _disk_stats_gib(Path("/local-scratch")),
            "content_disk": _disk_stats_gib(Path("/content")),
            "probed_at_utc": utc_now_iso(),
        }

    if not shutil.which("nvidia-smi"):
        raise HardwareVerificationError("nvidia-smi not found on host; refusing to run GPU benchmark.")

    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise HardwareVerificationError(f"nvidia-smi query failed (rc={proc.returncode}): {proc.stderr.strip()}")

    first = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 4:
        raise HardwareVerificationError(f"Unexpected nvidia-smi CSV output: {first!r}")

    gpu_name, vram_s, cc_s, driver_ver = parts[:4]
    try:
        vram_mib = float(vram_s)
    except ValueError as exc:
        raise HardwareVerificationError(f"Could not parse VRAM MiB from {vram_s!r}") from exc

    info: dict[str, Any] = {
        "verified": False,
        "is_dry_run": False,
        "gpu_name": gpu_name,
        "vram_total_mib": vram_mib,
        "compute_cap": cc_s,
        "driver_version": driver_ver,
        "cuda_version": _parse_cuda_version_from_nvidia_smi(),
        "ram_total_gib": _parse_memtotal_gib(),
        "local_scratch_disk": _disk_stats_gib(Path("/local-scratch")),
        "content_disk": _disk_stats_gib(Path("/content")),
        "probed_at_utc": utc_now_iso(),
    }

    if required_gpu_substr and required_gpu_substr.upper() not in gpu_name.upper():
        raise HardwareVerificationError(
            f"GPU identity mismatch: got {gpu_name!r}, required substring {required_gpu_substr!r}."
        )
    if vram_mib < min_vram_mib:
        raise HardwareVerificationError(
            f"GPU VRAM too small: got {vram_mib:.0f} MiB ({gpu_name}), required >= {min_vram_mib:.0f} MiB."
        )
    if min_compute_cap is not None or exact_compute_cap is not None:
        try:
            maj_s, mn_s = cc_s.split(".", 1)
            cc_tuple = (int(maj_s), int(mn_s))
        except Exception as exc:
            raise HardwareVerificationError(f"Could not parse compute capability {cc_s!r}") from exc
        if min_compute_cap is not None and cc_tuple < min_compute_cap:
            raise HardwareVerificationError(
                f"GPU compute capability {cc_s} ({gpu_name}) < required {min_compute_cap[0]}.{min_compute_cap[1]}."
            )
        if exact_compute_cap is not None and cc_tuple != exact_compute_cap:
            raise HardwareVerificationError(
                f"GPU compute capability {cc_s} ({gpu_name}) != required exact {exact_compute_cap[0]}.{exact_compute_cap[1]}."
            )

    info["verified"] = True
    return info


def configure_hf_scratch() -> Path | None:
    """Route HF_HOME onto /local-scratch when available (368 GB on Colab A100-80GB)."""
    if os.environ.get("HF_HOME"):
        hf_dir = Path(os.environ["HF_HOME"])
        hf_dir.mkdir(parents=True, exist_ok=True)
        return hf_dir
    local_scratch = Path("/local-scratch")
    if local_scratch.is_dir() and os.access(local_scratch, os.W_OK):
        hf_dir = local_scratch / "hf_cache"
        hf_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_dir)
        print(f"[v3-colab] HF_HOME routed to scratch disk: {hf_dir}", flush=True)
        return hf_dir
    return None


def _get_hf_hub_dir(hf_home: Path | None = None) -> Path:
    if hf_home is not None:
        return hf_home / "hub"
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub)
    base = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    return base / "hub"


def ensure_hf_disk_headroom(
    model_repo: str,
    hf_commit_sha: str | None,
    weight_size_gib: float,
    *,
    hf_home: Path | None = None,
    min_headroom_gib: float = DEFAULT_MIN_HF_HEADROOM_GIB,
    isolated: bool = False,
    allow_eviction: bool = True,
    fail_if_insufficient: bool = False,
) -> dict[str, Any]:
    """Preserve hot HF hub cache unless free disk space is insufficient for the next model.

    When `isolated=True` (Stage 1 dedicated HF_HOME), NEVER evicts or deletes any cached
    models (inside or outside `hf_home`) and fails safely with `InsufficientDiskSpaceError`
    when free disk space is below `required_gib`.
    """
    if isolated:
        allow_eviction = False
        fail_if_insufficient = True

    hub_dir = _get_hf_hub_dir(hf_home)
    probe_path = hub_dir if hub_dir.exists() else (hf_home if (hf_home and hf_home.exists()) else hub_dir.parent)
    while not probe_path.exists() and probe_path.parent != probe_path:
        probe_path = probe_path.parent

    free_before_gib = shutil.disk_usage(probe_path).free / (1024**3)
    snap = verify_hf_cache_snapshot(model_repo, hf_commit_sha, hf_home=hf_home)
    if snap.get("snapshot_has_weights") and (hf_commit_sha is None or snap.get("cache_verified")):
        msg = {
            "model_repo": model_repo,
            "already_cached": True,
            "cleared": False,
            "evicted_repos": [],
            "free_before_gib": round(free_before_gib, 2),
            "free_after_gib": round(free_before_gib, 2),
            "weight_size_gib": weight_size_gib,
            "isolated": isolated,
            "sufficient_headroom": True,
        }
        print(
            f"[v3-colab] HF cache HIT for {model_repo} (free={free_before_gib:.1f} GiB); keeping hot cache intact.",
            flush=True,
        )
        return msg

    required_gib = max(weight_size_gib, 15.0) + min_headroom_gib
    evicted: list[str] = []
    if free_before_gib < required_gib and allow_eviction and hub_dir.is_dir():
        target_folder = f"models--{model_repo.replace('/', '--')}"
        candidates = sorted(
            [p for p in hub_dir.iterdir() if p.is_dir() and p.name.startswith("models--") and p.name != target_folder],
            key=lambda p: p.stat().st_mtime,
        )
        for cand in candidates:
            cur_free = shutil.disk_usage(probe_path).free / (1024**3)
            if cur_free >= required_gib:
                break
            print(
                f"[v3-colab] Free disk {cur_free:.1f} GiB < required {required_gib:.1f} GiB; evicting {cand.name}...",
                flush=True,
            )
            shutil.rmtree(cand, ignore_errors=True)
            evicted.append(cand.name)

    free_after_gib = shutil.disk_usage(probe_path).free / (1024**3)
    sufficient = free_after_gib >= required_gib
    result = {
        "model_repo": model_repo,
        "already_cached": False,
        "cleared": bool(evicted),
        "evicted_repos": evicted,
        "free_before_gib": round(free_before_gib, 2),
        "free_after_gib": round(free_after_gib, 2),
        "weight_size_gib": weight_size_gib,
        "required_gib": round(required_gib, 2),
        "isolated": isolated,
        "sufficient_headroom": sufficient,
    }
    if fail_if_insufficient and not sufficient:
        raise InsufficientDiskSpaceError(
            f"Insufficient disk space at {probe_path}: free {free_after_gib:.2f} GiB < required {required_gib:.2f} GiB "
            f"(isolated={isolated}; refusing destructive cleanup)."
        )
    return result


def clear_hf_hub_cache(hf_home: Path | None = None) -> None:
    """Clear only the specified/isolated HF hub cache (never evicts unrelated caches when HF_HOME is set)."""
    if hf_home is not None:
        targets = [hf_home / "hub"]
    elif os.environ.get("HF_HOME"):
        targets = [Path(os.environ["HF_HOME"]) / "hub"]
    else:
        targets = [Path.home() / ".cache" / "huggingface" / "hub"]
    for hub in targets:
        if hub.exists():
            print(f"[v3-colab] Clearing HF hub cache at {hub}...", flush=True)
            shutil.rmtree(hub, ignore_errors=True)


def ensure_locked_worker_venv(repo_dir: Path, venv_dir: Path = DEFAULT_VENV_DIR) -> Path:
    """Create Python 3.12 venv and install worker deps strictly constrained by requirements-worker-lock.txt."""
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("uv binary not found in PATH")

    py_bin = venv_dir / "bin" / "python"
    if py_bin.exists():
        chk = subprocess.run(
            [str(py_bin), "-c", "import vllm, torch; assert vllm.__version__ == '0.35.0'; print(vllm.__version__)"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if chk.returncode == 0:
            print(f"[v3-colab] Reusing existing locked venv at {venv_dir} (vllm==0.35.0 verified).", flush=True)
            return py_bin

    if not py_bin.exists():
        print(f"[v3-colab] Creating Python 3.12 venv at {venv_dir}...", flush=True)
        subprocess.run([uv_bin, "venv", "--python", "3.12", str(venv_dir)], check=True)

    env = os.environ.copy()
    if Path("/local-scratch").is_dir() and os.access("/local-scratch", os.W_OK):
        uv_cache = Path("/local-scratch/uv_cache")
        uv_cache.mkdir(parents=True, exist_ok=True)
        env["UV_CACHE_DIR"] = str(uv_cache)

    req_file = repo_dir / "requirements-worker.txt"
    lock_file = repo_dir / "requirements-worker-lock.txt"
    cmd = [
        uv_bin,
        "pip",
        "install",
        "--python",
        str(py_bin),
        "--prefer-binary",
        "--only-binary",
        "vllm,torch,triton,flashinfer-python",
        "-r",
        str(req_file),
    ]
    if lock_file.is_file():
        cmd.extend(["--constraint", str(lock_file)])
        print(f"[v3-colab] Enforcing exact pins from {lock_file} (--prefer-binary)", flush=True)
    else:
        print(f"[v3-colab] WARNING: {lock_file} not found; installing from {req_file} only", flush=True)

    subprocess.run(cmd, env=env, check=True)
    subprocess.run([uv_bin, "pip", "install", "--python", str(py_bin), "--no-deps", "-e", str(repo_dir)], env=env, check=True)
    return py_bin


def _copy_tree_merge(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (target_dir / d).mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_file = Path(root) / fname
            dst_file = target_dir / fname
            tmp_dst = dst_file.with_suffix(dst_file.suffix + ".tmp")
            shutil.copy2(src_file, tmp_dst)
            os.replace(tmp_dst, dst_file)


def is_drive_mounted(drive_dir: Path | None) -> bool:
    """Verify Google Drive is genuinely mounted when targeting /content/drive."""
    if drive_dir is None:
        return False
    s = str(drive_dir)
    if s.startswith("/content/drive"):
        return os.path.ismount("/content/drive") and drive_dir.parent.is_dir()
    return drive_dir.parent.is_dir()


def restore_from_drive(drive_dir: Path | None, local_dir: Path) -> bool:
    """Restore existing checkpoints, raw JSONL, profiles, and status files from Drive before resuming."""
    local_dir.mkdir(parents=True, exist_ok=True)
    if drive_dir is None or not is_drive_mounted(drive_dir):
        print(f"[v3-colab] Drive not mounted ({drive_dir}); skipping Drive restore.", flush=True)
        return False
    if not drive_dir.exists():
        print(f"[v3-colab] Drive dir {drive_dir} does not exist yet (fresh run).", flush=True)
        return True
    for sub in ("raw", "status", "checkpoints", "profiles", "reports"):
        src_sub = drive_dir / sub
        if src_sub.exists():
            _copy_tree_merge(src_sub, local_dir / sub)
    print(f"[v3-colab] Restored prior artifacts from {drive_dir} -> {local_dir}", flush=True)
    return True


def flush_to_drive(
    local_dir: Path,
    drive_dir: Path | None,
    *,
    require_mounted: bool = False,
) -> bool:
    """Flush completed artifacts to verified persistent Google Drive mount; returns True only if flushed."""
    if not is_drive_mounted(drive_dir):
        msg = f"Drive not mounted ({drive_dir}); artifacts persisted locally at {local_dir} only."
        if require_mounted:
            raise RuntimeError(f"Durable storage check failed: {msg}")
        print(f"[v3-colab] {msg}", flush=True)
        return False
    assert drive_dir is not None
    drive_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("raw", "status", "checkpoints", "logs", "profiles", "reports"):
        src_sub = local_dir / sub
        if src_sub.exists():
            _copy_tree_merge(src_sub, drive_dir / sub)
    for top_file in ("requirements-worker-lock-actual.txt", "v3_execution_manifest.json"):
        p = local_dir / top_file
        if p.is_file():
            tmp_dst = (drive_dir / top_file).with_suffix(p.suffix + ".tmp")
            shutil.copy2(p, tmp_dst)
            os.replace(tmp_dst, drive_dir / top_file)
    print(f"[v3-colab] Flushed artifacts -> {drive_dir}", flush=True)
    return True


def _parse_iso_utc_epoch(ts_str: Any) -> float | None:
    if not isinstance(ts_str, str) or not ts_str.strip():
        return None
    s = ts_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(UTC).timestamp()


def _parse_valid_cu(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def write_budget_status_snapshot(
    path: Path,
    *,
    balance_cu: float,
    session_id: str,
    sequence: int,
    source: str = "colab usage",
    observed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Atomically write a secret-free live budget status snapshot for LiveBudgetGuard."""
    bal = _parse_valid_cu(balance_cu)
    if bal is None:
        raise ValueError(f"Invalid balance_cu: {balance_cu!r}")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError(f"sequence must be a non-negative int, got {sequence!r}")
    payload: dict[str, Any] = {
        "observed_at_utc": observed_at_utc or utc_now_iso(),
        "balance_cu": round(bal, 4),
        "session_id": session_id.strip(),
        "source": source,
        "sequence": sequence,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)
    return payload


@dataclass
class LiveBudgetGuard:
    """Fail-closed Colab CU reserve and per-session spend guard."""

    min_reserve_cu: float = DEFAULT_MIN_RESERVE_CU
    safety_buffer_cu: float = DEFAULT_SAFETY_BUFFER_CU
    cu_fetcher: Callable[[], dict[str, Any]] | None = None
    status_file: Path | None = None
    max_session_cu: float | None = None
    initial_balance_cu: float | None = None
    expected_session_id: str | None = None
    max_snapshot_age_sec: float = DEFAULT_MAX_SNAPSHOT_AGE_SEC
    nominal_burn_cu_per_hr: float = 13.5
    history: list[dict[str, Any]] = field(default_factory=list)
    _last_sequence: int | None = field(default=None, init=False, repr=False)
    _last_observed_epoch: float | None = field(default=None, init=False, repr=False)

    def effective_floor(self) -> float:
        if self.max_session_cu is not None and self.initial_balance_cu is not None:
            return round(max(self.min_reserve_cu, self.initial_balance_cu - self.max_session_cu), 4)
        return round(self.min_reserve_cu, 4)

    def poll(self) -> dict[str, Any]:
        now_epoch = time.time()
        snap: dict[str, Any] = {
            "polled_at_utc": utc_now_iso(),
            "current_balance": None,
            "consumption_rate_hourly": None,
            "source": "unavailable",
            "valid": False,
            "error": None,
        }

        if self.cu_fetcher is not None:
            try:
                raw = self.cu_fetcher()
                if not isinstance(raw, dict):
                    raise ValueError(f"cu_fetcher returned non-dict: {type(raw).__name__}")
            except Exception as exc:
                snap["error"] = f"cu_fetcher_error:{type(exc).__name__}:{exc}"
            else:
                bal_raw = raw.get("balance_cu") if "balance_cu" in raw else raw.get("current_balance")
                bal = _parse_valid_cu(bal_raw)
                rate = _parse_valid_cu(raw.get("consumption_rate_hourly"))
                src = str(raw.get("source", "live_api") or "").strip()
                sid = raw.get("session_id")
                obs_utc = raw.get("observed_at_utc")
                seq = raw.get("sequence")

                if bal is None:
                    snap["error"] = "invalid_or_unknown_balance"
                elif not src or src == "unavailable" or raw.get("read_ok") is False:
                    snap["error"] = "source_read_failed"
                elif self.expected_session_id is not None and sid != self.expected_session_id:
                    snap["error"] = f"session_id_mismatch:got={sid!r},expected={self.expected_session_id!r}"
                else:
                    obs_epoch = now_epoch
                    if obs_utc is not None:
                        parsed_epoch = _parse_iso_utc_epoch(obs_utc)
                        if parsed_epoch is None:
                            snap["error"] = f"invalid_timestamp:{obs_utc!r}"
                        else:
                            age = now_epoch - parsed_epoch
                            if age > self.max_snapshot_age_sec or age < -30.0:
                                snap["error"] = f"stale_status_snapshot:age_sec={age:.2f}>max={self.max_snapshot_age_sec:.2f}"
                            elif self._last_observed_epoch is not None and parsed_epoch < self._last_observed_epoch:
                                snap["error"] = "stale_timestamp_regression"
                            else:
                                obs_epoch = parsed_epoch
                    if snap["error"] is None and seq is not None:
                        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
                            snap["error"] = f"invalid_sequence:{seq!r}"
                        elif self._last_sequence is not None and seq < self._last_sequence:
                            snap["error"] = f"stale_non_monotonic_sequence:{seq}<{self._last_sequence}"
                    if snap["error"] is None:
                        if seq is not None:
                            self._last_sequence = seq
                        self._last_observed_epoch = obs_epoch
                        if self.initial_balance_cu is None:
                            self.initial_balance_cu = bal
                        snap.update(
                            {
                                "current_balance": round(bal, 4),
                                "consumption_rate_hourly": round(rate, 3) if rate is not None else None,
                                "source": src,
                                "session_id": sid,
                                "sequence": seq,
                                "observed_at_utc": obs_utc or snap["polled_at_utc"],
                                "valid": True,
                            }
                        )
        elif self.status_file is not None:
            if not self.status_file.is_file():
                snap["error"] = f"status_file_missing:{self.status_file}"
            else:
                try:
                    raw = json.loads(self.status_file.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict):
                        raise ValueError("status snapshot JSON must be an object")
                except Exception as exc:
                    snap["error"] = f"status_file_unreadable:{type(exc).__name__}:{exc}"
                else:
                    bal_raw = raw.get("balance_cu") if "balance_cu" in raw else raw.get("current_balance")
                    bal = _parse_valid_cu(bal_raw)
                    src = str(raw.get("source") or "").strip()
                    sid = raw.get("session_id")
                    obs_utc = raw.get("observed_at_utc")
                    seq = raw.get("sequence")
                    obs_epoch = _parse_iso_utc_epoch(obs_utc)

                    if bal is None:
                        snap["error"] = "invalid_or_unknown_balance"
                    elif not src or src == "unavailable" or raw.get("read_ok") is False:
                        snap["error"] = "source_read_failed"
                    elif not isinstance(sid, str) or not sid.strip():
                        snap["error"] = "missing_session_id"
                    elif self.expected_session_id is not None and sid != self.expected_session_id:
                        snap["error"] = f"session_id_mismatch:got={sid!r},expected={self.expected_session_id!r}"
                    elif obs_epoch is None:
                        snap["error"] = f"missing_or_invalid_timestamp:{obs_utc!r}"
                    elif (now_epoch - obs_epoch) > self.max_snapshot_age_sec or (now_epoch - obs_epoch) < -30.0:
                        age = now_epoch - obs_epoch
                        snap["error"] = f"stale_status_snapshot:age_sec={age:.2f}>max={self.max_snapshot_age_sec:.2f}"
                    elif isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
                        snap["error"] = f"missing_or_invalid_sequence:{seq!r}"
                    elif self._last_sequence is not None and seq < self._last_sequence:
                        snap["error"] = f"stale_non_monotonic_sequence:{seq}<{self._last_sequence}"
                    elif self._last_observed_epoch is not None and obs_epoch < self._last_observed_epoch:
                        snap["error"] = "stale_timestamp_regression"
                    else:
                        self._last_sequence = seq
                        self._last_observed_epoch = obs_epoch
                        if self.initial_balance_cu is None:
                            self.initial_balance_cu = bal
                        age_sec = round(max(0.0, now_epoch - obs_epoch), 2)
                        snap.update(
                            {
                                "current_balance": round(bal, 4),
                                "source": src,
                                "session_id": sid,
                                "sequence": seq,
                                "observed_at_utc": obs_utc,
                                "snapshot_age_sec": age_sec,
                                "valid": True,
                            }
                        )
        else:
            snap["error"] = "no_live_budget_source"

        bal_val = snap["current_balance"]
        eff_floor = self.effective_floor()
        snap["min_reserve_cu"] = self.min_reserve_cu
        snap["max_session_cu"] = self.max_session_cu
        snap["initial_balance_cu"] = self.initial_balance_cu
        snap["effective_floor_cu"] = eff_floor
        snap["cumulative_spend_cu"] = (
            round(max(0.0, self.initial_balance_cu - bal_val), 4)
            if (bal_val is not None and self.initial_balance_cu is not None)
            else None
        )
        snap["usable_budget_cu"] = (
            round(max(0.0, bal_val - eff_floor), 4) if bal_val is not None else None
        )
        return snap

    def check_can_continue(
        self,
        next_step_label: str,
        *,
        estimated_step_cu: float = 2.0,
    ) -> tuple[bool, dict[str, Any]]:
        snap = self.poll()
        snap["next_step"] = next_step_label
        snap["estimated_step_cu"] = estimated_step_cu
        bal = snap["current_balance"]
        if not snap.get("valid") or bal is None:
            # FAIL-CLOSED: never allow continuation when live balance is missing, unreadable, stale, or invalid.
            snap["allowed"] = False
            snap["reason"] = f"fail_closed:{snap.get('error') or 'cu_balance_unavailable'}"
        elif isinstance(estimated_step_cu, bool) or not math.isfinite(estimated_step_cu) or estimated_step_cu < 0.0:
            snap["allowed"] = False
            snap["reason"] = f"fail_closed:invalid_estimated_step_cu={estimated_step_cu!r}"
        else:
            eff_floor = float(snap["effective_floor_cu"])
            cum_spend = float(snap["cumulative_spend_cu"] or 0.0)
            margin = max(self.safety_buffer_cu, estimated_step_cu)
            snap["margin_cu"] = margin
            if self.max_session_cu is not None and cum_spend >= self.max_session_cu:
                snap["allowed"] = False
                snap["reason"] = (
                    f"cumulative_spend {cum_spend:.2f} CU >= max_session_cu {self.max_session_cu:.2f} CU "
                    f"(effective floor {eff_floor:.2f} CU, hard reserve {self.min_reserve_cu:.2f} CU)"
                )
            elif self.max_session_cu is not None and (cum_spend + estimated_step_cu) > self.max_session_cu:
                snap["allowed"] = False
                snap["reason"] = (
                    f"insufficient_session_headroom: spend {cum_spend:.2f} + est {estimated_step_cu:.2f} "
                    f"> max_session_cu {self.max_session_cu:.2f} CU"
                )
            elif (bal - margin) <= eff_floor:
                snap["allowed"] = False
                snap["reason"] = (
                    f"balance {bal:.2f} CU - margin {margin:.2f} CU <= effective floor {eff_floor:.2f} CU "
                    f"(hard reserve {self.min_reserve_cu:.2f} CU)"
                )
            else:
                snap["allowed"] = True
                snap["reason"] = "ok"
        self.history.append(snap)
        return bool(snap["allowed"]), snap


def is_replicate_completed(
    local_dir: Path,
    drive_dir: Path | None,
    experiment_id: str,
    run_index: int,
) -> bool:
    """Return True if (experiment_id, run_index) already finished cleanly in local or Drive status/*.json."""
    candidate_paths: list[Path] = [
        local_dir / "status" / "replicates" / f"{experiment_id}_r{run_index}.json",
        local_dir / "status" / f"{experiment_id}.json",
    ]
    if drive_dir is not None and is_drive_mounted(drive_dir):
        candidate_paths.extend(
            [
                drive_dir / "status" / "replicates" / f"{experiment_id}_r{run_index}.json",
                drive_dir / "status" / f"{experiment_id}.json",
            ]
        )
    for path in candidate_paths:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        outcome = data.get("outcome")
        if outcome == "UNSUPPORTED":
            return True
        if outcome == "COMPLETED":
            if path.parent.name == "replicates" and data.get("run_index") == run_index:
                return True
            tiers = data.get("completed_tiers") or []
            if any(str(t).startswith(f"r{run_index}:") for t in tiers) and int(data.get("run_index", 0)) >= run_index:
                return True
    return False


def run_v3_jobs_resilient(
    jobs: Sequence[JobSpec],
    *,
    repo_dir: Path,
    local_dir: Path,
    drive_dir: Path | None,
    py_bin: Path,
    hardware_target: str = "A100-80GB",
    gpu_memory_utilization: float = 0.90,
    dry_run: bool = False,
    max_requests_override: int | None = None,
    budget_guard: LiveBudgetGuard | None = None,
    on_step_complete: Callable[[str, int, Path], None] | None = None,
    cache_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute V3 jobs cell-by-cell and replicate-by-replicate with hot cache preservation, budget guard, and flush."""
    if not dry_run and budget_guard is None:
        raise BudgetGuardError(
            "Live GPU execution requires an explicit fail-closed LiveBudgetGuard; budget_guard=None is prohibited."
        )
    restore_from_drive(drive_dir, local_dir)
    registry_path = repo_dir / "reports" / "model_registry.json"

    env = os.environ.copy()
    env["PATH"] = f"{py_bin.parent}:{env.get('PATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"

    completed: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    budget_stopped = False
    budget_stop_reason: str | None = None
    prev_model_repo: str | None = None

    for job in jobs:
        if not dry_run:
            assert budget_guard is not None
            allowed, snap = budget_guard.check_can_continue(f"pre_job:{job.job_id}", estimated_step_cu=2.5)
            if not allowed:
                budget_stopped = True
                budget_stop_reason = str(snap.get("reason"))
                print(f"[v3-colab] BUDGET STOP before job {job.job_id}: {budget_stop_reason}", flush=True)
                return {
                    "completed": completed,
                    "skipped": skipped,
                    "failed": failed,
                    "budget_stopped": budget_stopped,
                    "budget_stop_reason": budget_stop_reason,
                }
        print(f"\n[v3-colab] === Starting Job: {job.job_id} ({job.description}) ===", flush=True)
        for cell in job.cells:
            cell_spec: CellSpec = cell
            if not dry_run and prev_model_repo != cell_spec.model_repo:
                ev = ensure_hf_disk_headroom(
                    cell_spec.model_repo,
                    cell_spec.hf_commit_sha,
                    cell_spec.weight_size_gib,
                )
                if cache_events is not None:
                    cache_events.append(ev)
            prev_model_repo = cell_spec.model_repo

            for run_idx in range(1, cell_spec.replicates + 1):
                tag = f"{cell_spec.experiment_id}:r{run_idx}"
                if is_replicate_completed(local_dir, drive_dir, cell_spec.experiment_id, run_idx):
                    print(f"[v3-colab] SKIP already-completed replicate {tag}", flush=True)
                    skipped.append(tag)
                    continue

                if budget_guard is not None and not dry_run:
                    allowed, snap = budget_guard.check_can_continue(tag, estimated_step_cu=2.5)
                    if not allowed:
                        budget_stopped = True
                        budget_stop_reason = str(snap.get("reason"))
                        print(f"[v3-colab] BUDGET STOP before {tag}: {budget_stop_reason}", flush=True)
                        return {
                            "completed": completed,
                            "skipped": skipped,
                            "failed": failed,
                            "budget_stopped": budget_stopped,
                            "budget_stop_reason": budget_stop_reason,
                        }

                tier_ord = _resolve_cell_tier_order(cell_spec, run_idx)
                cmd = [
                    str(py_bin),
                    "-u",
                    "-m",
                    "bench.worker_cell",
                    "--experiment-id",
                    cell_spec.experiment_id,
                    "--job-id",
                    job.job_id,
                    "--run-index",
                    str(run_idx),
                    "--tier-order",
                    tier_ord,
                    "--model-repo",
                    cell_spec.model_repo,
                    "--model-family",
                    cell_spec.model_family,
                    "--hardware-target",
                    hardware_target,
                    "--quant-format",
                    cell_spec.quant_format,
                    "--kv-cache-dtype",
                    cell_spec.kv_cache_dtype,
                    "--output-dir",
                    str(local_dir),
                    "--model-registry",
                    str(registry_path),
                    "--gpu-memory-utilization",
                    str(gpu_memory_utilization),
                    "--cold-buckets",
                    *list(cell_spec.cold_buckets),
                    "--warm-buckets",
                    *list(cell_spec.warm_buckets),
                    "--modes",
                    *list(cell_spec.modes),
                ]
                if cell_spec.hf_commit_sha:
                    cmd.extend(["--hf-commit-sha", cell_spec.hf_commit_sha])
                if dry_run:
                    cmd.append("--dry-run")
                if max_requests_override is not None:
                    cmd.extend(["--max-requests-override", str(max_requests_override)])

                t0 = time.monotonic()
                print(f"[v3-colab] Running {tag} (tier_order={tier_ord})...", flush=True)
                proc = subprocess.run(cmd, env=env, check=False)
                elapsed = time.monotonic() - t0
                flushed = flush_to_drive(local_dir, drive_dir)
                flush_note = "flushed to Drive" if flushed else "saved locally only (Drive unmounted)"
                if proc.returncode == 0:
                    print(f"[v3-colab] COMPLETED {tag} in {elapsed:.1f}s ({flush_note}).", flush=True)
                    completed.append(tag)
                else:
                    print(f"[v3-colab] FAILED {tag} rc={proc.returncode} after {elapsed:.1f}s ({flush_note}).", flush=True)
                    failed.append(tag)

                if on_step_complete is not None:
                    on_step_complete(tag, proc.returncode, local_dir)

                if budget_guard is not None and not dry_run:
                    allowed, snap = budget_guard.check_can_continue(f"post:{tag}", estimated_step_cu=0.0)
                    if not allowed:
                        budget_stopped = True
                        budget_stop_reason = str(snap.get("reason"))
                        print(f"[v3-colab] BUDGET STOP after {tag}: {budget_stop_reason}", flush=True)
                        return {
                            "completed": completed,
                            "skipped": skipped,
                            "failed": failed,
                            "budget_stopped": budget_stopped,
                            "budget_stop_reason": budget_stop_reason,
                        }

        if not dry_run:
            assert budget_guard is not None
            allowed, snap = budget_guard.check_can_continue(f"post_job:{job.job_id}", estimated_step_cu=0.0)
            if not allowed:
                budget_stopped = True
                budget_stop_reason = str(snap.get("reason"))
                print(f"[v3-colab] BUDGET STOP after job {job.job_id}: {budget_stop_reason}", flush=True)
                return {
                    "completed": completed,
                    "skipped": skipped,
                    "failed": failed,
                    "budget_stopped": budget_stopped,
                    "budget_stop_reason": budget_stop_reason,
                }

    return {
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "budget_stopped": budget_stopped,
        "budget_stop_reason": budget_stop_reason,
    }


def unassign_colab_runtime_safe(*, skip: bool = False) -> None:
    """Terminate the Colab runtime cleanly in finally: to prevent idle GPU billing."""
    if skip:
        print("[v3-colab] --no-unassign set; leaving runtime alive.", flush=True)
        return
    try:
        from google.colab import runtime  # type: ignore

        print("[v3-colab] Calling google.colab.runtime.unassign() cleanly...", flush=True)
        sys.stdout.flush()
        runtime.unassign()
    except ImportError:
        print("[v3-colab] Not running inside Colab kernel (google.colab unavailable); skipping unassign.", flush=True)
    except Exception as exc:
        print(f"[v3-colab] WARNING: runtime.unassign() raised {type(exc).__name__}: {exc}", flush=True)
