"""Single-configuration benchmark worker cell (live vLLM or CPU --dry-run).

Handles:
- Explicit experiment IDs, sampling settings, and thinking-mode suppression.
- Cold prefill (prefix caching disabled) vs Warm shared-prefix RAG (prefix caching enabled).
- Streaming TTFT, TPOT, E2E latency, token counts, GPU memory sampling, and strict
  Pydantic v2 tool-call validation.
- Atomic JSONL measurement writes and resumable tier checkpoints.
- Explicit timeout handling, graceful SIGINT/SIGTERM cancellation, and per-cell cleanup.
- Recording UNSUPPORTED configurations with exact error text without silent substitution.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from bench.dataset import (
    COLD_PREFILL_SCHEDULE,
    DATASET_VERSION,
    WARM_RAG_BUCKETS,
    WARM_RAG_SCHEDULE,
    format_expected_json,
    generate_bucket_prompts,
    generate_disjoint_warm_rag_suite,
    select_prompts_for_tier,
)
from bench.schemas import (
    BenchmarkPrompt,
    CellOutcome,
    CellStatusRecord,
    ContextBucket,
    EnvironmentManifest,
    ExperimentMode,
    KvCacheDtype,
    QuantFormat,
    QuantImplementation,
    QuantizationMetadata,
    RequestMeasurement,
    SamplingConfig,
    TierOrder,
    utc_now_iso,
)
from bench.validator import validate_tool_call_response

UNSUPPORTED_ERROR_PATTERNS = (
    "not supported",
    "unsupported",
    "fp8 kv cache",
    "kv_cache_dtype",
    "compute capability",
    "out of memory",
    "cuda out of memory",
    "no available memory for the cache blocks",
    "cannot use prefix caching",
    "not implemented",
    "quantization method",
    "compressed-tensors",
    "marlin",
    "flash_attn",
    "head_dim",
)


@dataclass
class WorkerConfig:
    experiment_id: str
    job_id: str
    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    hardware_target: str
    quant_format: QuantFormat
    kv_cache_dtype: KvCacheDtype
    output_dir: Path
    hf_commit_sha: str | None = None
    seed: int = 42
    max_tokens: int = 256
    max_model_len: int = 20480
    cold_buckets: tuple[ContextBucket, ...] = ("2k", "8k", "16k")
    warm_buckets: tuple[ContextBucket, ...] = WARM_RAG_BUCKETS
    modes: tuple[ExperimentMode, ...] = ("cold_prefill", "warm_shared_prefix_rag")
    cold_concurrencies: tuple[int, ...] = tuple(COLD_PREFILL_SCHEDULE.keys())
    warm_concurrencies: tuple[int, ...] = tuple(WARM_RAG_SCHEDULE.keys())
    request_timeout_sec: float = 300.0
    server_startup_timeout_sec: float = 600.0
    cell_timeout_sec: float = 3600.0
    port: int = 8000
    gpu_memory_utilization: float = 0.90
    max_num_seqs: int = 64
    resume: bool = True
    dry_run: bool = False
    simulate_unsupported_reason: str | None = None
    config_json: dict[str, Any] | None = None
    quantize_config_json: dict[str, Any] | None = None
    max_requests_override: int | None = None
    extra_vllm_args: list[str] = field(default_factory=list)
    model_registry_path: Path | None = None
    clear_hf_cache_below_gib: float = 80.0
    run_index: int = 1
    tier_order: TierOrder = "ascending"
    steady_state_warmup_requests: int = 2


def deterministic_seed(base_seed: int, *parts: object) -> int:
    """PYTHONHASHSEED-independent 64-bit deterministic seed using SHA-256."""
    payload = "|".join(str(p) for p in (base_seed, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def tier_order_for_replicate(run_index: int) -> TierOrder:
    """Counterbalanced V3 tier order schedule: r1=ascending, r2=descending, r3=shuffled."""
    cycle: tuple[TierOrder, ...] = ("ascending", "descending", "shuffled")
    return cycle[(max(1, run_index) - 1) % len(cycle)]


def order_concurrencies(
    concurrencies: Sequence[int],
    tier_order: TierOrder,
    *,
    seed: int = 42,
    run_index: int = 1,
    experiment_id: str = "",
    mode: str = "",
    bucket: str = "",
) -> list[int]:
    """Return concurrency tiers ordered according to `tier_order` (deterministically for shuffled)."""
    asc = sorted(concurrencies)
    if tier_order == "ascending":
        return asc
    if tier_order == "descending":
        return list(reversed(asc))
    if len(asc) <= 1:
        return asc
    rng = random.Random(deterministic_seed(seed, "tier_order", run_index, experiment_id, mode, bucket))
    shuffled = list(asc)
    rng.shuffle(shuffled)
    if len(asc) >= 3 and (shuffled == asc or shuffled == list(reversed(asc))):
        for _ in range(16):
            rng.shuffle(shuffled)
            if shuffled != asc and shuffled != list(reversed(asc)):
                break
    return shuffled


def verify_hf_cache_snapshot(
    model_repo: str,
    expected_revision: str | None,
    hf_home: Path | None = None,
) -> dict[str, Any]:
    """Verify the actual resolved local Hugging Face cache snapshot SHA on disk.

    Inspects `$HF_HOME/hub/models--<org>--<name>/snapshots/<sha>` and `refs/` rather than
    relying solely on grepping `--revision` from vLLM CLI startup logs.
    """
    hub_candidates: list[Path] = []
    if hf_home is not None:
        hub_candidates.append(hf_home / "hub")
        hub_candidates.append(hf_home)
    else:
        env_hf_hub = os.environ.get("HF_HUB_CACHE")
        if env_hf_hub:
            hub_candidates.append(Path(env_hf_hub))
        env_hf_home = os.environ.get("HF_HOME")
        if env_hf_home:
            hub_candidates.append(Path(env_hf_home) / "hub")
        hub_candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    repo_folder_name = f"models--{model_repo.replace('/', '--')}"
    repo_cache_dir: Path | None = None
    for cand in hub_candidates:
        probe = cand / repo_folder_name
        if probe.is_dir():
            repo_cache_dir = probe
            break

    resolved_sha: str | None = None
    snapshot_dir: Path | None = None
    ref_main_sha: str | None = None
    has_config = False
    has_weights = False
    method = "hf_cache_snapshot_inspection"

    if repo_cache_dir is not None:
        refs_main = repo_cache_dir / "refs" / "main"
        if refs_main.is_file():
            try:
                ref_main_sha = refs_main.read_text(encoding="utf-8").strip()
            except OSError:
                ref_main_sha = None

        snapshots_root = repo_cache_dir / "snapshots"
        if expected_revision and (snapshots_root / expected_revision).is_dir():
            snapshot_dir = snapshots_root / expected_revision
            resolved_sha = expected_revision
        elif expected_revision and (repo_cache_dir / "refs" / expected_revision).is_file():
            try:
                ref_target = (repo_cache_dir / "refs" / expected_revision).read_text(encoding="utf-8").strip()
                if (snapshots_root / ref_target).is_dir():
                    snapshot_dir = snapshots_root / ref_target
                    resolved_sha = ref_target
            except OSError:
                pass
        elif snapshots_root.is_dir():
            snaps = sorted(
                [p for p in snapshots_root.iterdir() if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if snaps:
                snapshot_dir = snaps[0]
                resolved_sha = snaps[0].name

    if snapshot_dir is None and expected_revision:
        try:
            from huggingface_hub import try_to_load_from_cache  # type: ignore

            cache_dir_arg = str(hf_home / "hub") if hf_home is not None else None
            cached_cfg = try_to_load_from_cache(
                repo_id=model_repo,
                filename="config.json",
                revision=expected_revision,
                cache_dir=cache_dir_arg,
            )
            if isinstance(cached_cfg, str):
                cfg_path = Path(cached_cfg)
                if cfg_path.exists():
                    snapshot_dir = cfg_path.parent
                    resolved_sha = snapshot_dir.name
                    method = "huggingface_hub.try_to_load_from_cache"
        except Exception:
            pass

    if snapshot_dir is not None and snapshot_dir.is_dir():
        has_config = (snapshot_dir / "config.json").exists()
        has_weights = any(
            snapshot_dir.glob(pat)
            for pat in ("*.safetensors", "*.safetensors.index.json", "*.bin", "*.pt")
        )

    cache_verified = bool(
        expected_revision is not None
        and resolved_sha == expected_revision
        and snapshot_dir is not None
        and has_config
    )
    return {
        "model_repo": model_repo,
        "expected_revision": expected_revision,
        "resolved_snapshot_sha": resolved_sha,
        "refs_main_sha": ref_main_sha,
        "snapshot_dir": str(snapshot_dir) if snapshot_dir is not None else None,
        "snapshot_has_config": has_config,
        "snapshot_has_weights": has_weights,
        "cache_verified": cache_verified,
        "verification_method": method,
    }


def configure_local_scratch_hf_home(
    candidates: tuple[Path, ...] = (Path("/local-scratch"), Path("/tmp")),
) -> Path | None:
    """Auto-detect `/local-scratch` (or `/tmp` if larger than `~`) and set HF_HOME.

    Preserves an explicit caller-provided HF_HOME if already set in the environment.
    """
    existing = os.environ.get("HF_HOME")
    if existing:
        return Path(existing)

    # Prefer /local-scratch unconditionally when present and writable (e.g., 368 GB A100-80GB scratch)
    local_scratch = candidates[0] if candidates else Path("/local-scratch")
    if local_scratch.is_dir() and os.access(local_scratch, os.W_OK):
        hf_dir = local_scratch / "hf_cache"
        hf_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_dir)
        return hf_dir

    # Otherwise prefer /tmp only if it has materially more free space than HOME
    try:
        home_free = shutil.disk_usage(Path.home()).free
    except OSError:
        home_free = 0
    for cand in candidates[1:]:
        if cand.is_dir() and os.access(cand, os.W_OK):
            try:
                if shutil.disk_usage(cand).free > home_free * 1.25:
                    hf_dir = cand / "hf_cache"
                    hf_dir.mkdir(parents=True, exist_ok=True)
                    os.environ["HF_HOME"] = str(hf_dir)
                    return hf_dir
            except OSError:
                continue
    return None


class NvmlMemorySampler:
    """Background GPU memory sampler polling pynvml every 100 ms during a benchmark tier."""

    def __init__(self, interval_sec: float = 0.1, device_index: int = 0, dry_run: bool = False) -> None:
        self.interval_sec = interval_sec
        self.device_index = device_index
        self.dry_run = dry_run
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples_mib: list[float] = []
        self.backend: str = "disabled"

    def _read_used_mib(self, pynvml_mod: Any, handle: Any) -> float | None:
        if pynvml_mod is not None and handle is not None:
            try:
                info = pynvml_mod.nvmlDeviceGetMemoryInfo(handle)
                return float(info.used) / (1024.0 * 1024.0)
            except Exception:
                return None
        used, _ = _query_nvidia_smi_memory()
        return used

    def start(self) -> None:
        if self.dry_run:
            self.backend = "dry_run"
            return
        self._samples_mib.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="nvml-mem-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        pynvml_mod = None
        handle = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            pynvml_mod = pynvml
            self.backend = "pynvml"
        except Exception:
            self.backend = "nvidia-smi-fallback" if shutil.which("nvidia-smi") else "unavailable"

        try:
            while not self._stop.is_set():
                val = self._read_used_mib(pynvml_mod, handle)
                if val is not None:
                    self._samples_mib.append(val)
                self._stop.wait(self.interval_sec)
        finally:
            if pynvml_mod is not None:
                try:
                    pynvml_mod.nvmlShutdown()
                except Exception:
                    pass

    def stop(self) -> tuple[float | None, float | None, int]:
        """Stop sampling and return (peak_used_mib, mean_used_mib, sample_count)."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        if not self._samples_mib:
            return None, None, 0
        peak = round(max(self._samples_mib), 2)
        mean = round(sum(self._samples_mib) / len(self._samples_mib), 2)
        return peak, mean, len(self._samples_mib)


def parse_vllm_startup_log(log_text: str, expected_revision: str | None = None) -> dict[str, Any]:
    """Parse exact weight footprint, KV-cache pool size, blocks, and revision from vLLM startup logs."""
    telemetry: dict[str, Any] = {
        "loaded_weights_gib": None,
        "kv_cache_pool_gib": None,
        "gpu_kv_blocks": None,
        "mamba_cache_blocks": None,
        "loaded_revision": None,
        "revision_verified": None,
    }
    if not log_text:
        return telemetry

    weight_patterns = (
        r"Model loading took\s+([0-9]+(?:\.[0-9]+)?)\s*GiB",
        r"Loading model weights took\s+([0-9]+(?:\.[0-9]+)?)\s*GB",
        r"model weights.*?([0-9]+(?:\.[0-9]+)?)\s*GiB",
    )
    for pat in weight_patterns:
        m = re.search(pat, log_text, re.IGNORECASE)
        if m:
            telemetry["loaded_weights_gib"] = round(float(m.group(1)), 3)
            break

    kv_patterns = (
        r"Available KV cache memory:\s*([0-9]+(?:\.[0-9]+)?)\s*GiB",
        r"KV cache size:\s*([0-9]+(?:\.[0-9]+)?)\s*GiB",
    )
    for pat in kv_patterns:
        m = re.search(pat, log_text, re.IGNORECASE)
        if m:
            telemetry["kv_cache_pool_gib"] = round(float(m.group(1)), 3)
            break

    block_patterns = (
        r"#\s*GPU blocks:\s*([0-9]+)",
        r"GPU KV cache size:\s*([0-9,]+)\s*tokens",
    )
    m_blk = re.search(block_patterns[0], log_text, re.IGNORECASE)
    if m_blk:
        telemetry["gpu_kv_blocks"] = int(m_blk.group(1))

    m_mamba = re.search(r"Mamba cache blocks\s*\(?([0-9]+)\)?", log_text, re.IGNORECASE)
    if m_mamba:
        telemetry["mamba_cache_blocks"] = int(m_mamba.group(1))

    m_rev = re.search(r"(?:--revision[=\s]+|revision=)['\"]?([0-9a-fA-F]{7,40})['\"]?", log_text)
    if m_rev:
        telemetry["loaded_revision"] = m_rev.group(1)
    if expected_revision:
        telemetry["revision_verified"] = expected_revision in log_text

    return telemetry


class GracefulCancellation:
    """Captures SIGINT/SIGTERM so long-running benchmark cells shut down cleanly."""

    def __init__(self) -> None:
        self.cancelled = False
        self.signal_name: str | None = None

    def install(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._handler)
            except ValueError:
                # Signal handlers can only be registered from the main thread.
                pass

    def _handler(self, signum: int, _frame: Any) -> None:
        self.cancelled = True
        try:
            self.signal_name = signal.Signals(signum).name
        except Exception:
            self.signal_name = str(signum)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON with fsync + rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl_durable(path: Path, records: list[RequestMeasurement]) -> None:
    """Append JSONL records and fsync atomically per batch."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def classify_quant_implementation(
    quant_format: QuantFormat,
    compute_capability: str | None,
    config_json: dict[str, Any] | None,
    dry_run: bool = False,
) -> QuantImplementation:
    """Classify the exact quantization execution path without conflating HW FP8 and Marlin."""
    if dry_run:
        if quant_format == "bf16":
            return "bf16_native"
        if quant_format == "awq_compressed_tensors":
            return "compressed_tensors_int4_int8_marlin"
        if compute_capability and compute_capability.startswith("8.0"):
            return "software_fp8_marlin_w8a16"
        return "hardware_fp8_w8a8"

    if quant_format == "bf16":
        return "bf16_native"

    qcfg = (config_json or {}).get("quantization_config") or {}
    qmethod = qcfg.get("quant_method")

    if quant_format == "awq_compressed_tensors":
        return "compressed_tensors_int4_int8_marlin"

    sm_major_minor: tuple[int, int] | None = None
    if compute_capability and "." in compute_capability:
        try:
            parts = compute_capability.split(".")
            sm_major_minor = (int(parts[0]), int(parts[1]))
        except ValueError:
            sm_major_minor = None

    if quant_format == "fp8":
        if sm_major_minor is not None and sm_major_minor < (8, 9):
            return "software_fp8_marlin_w8a16"
        if qmethod == "compressed-tensors":
            return "compressed_tensors_fp8_dynamic"
        if sm_major_minor is not None and sm_major_minor >= (8, 9):
            return "hardware_fp8_w8a8"
    return "unknown"


def _query_nvidia_smi_memory() -> tuple[float | None, float | None]:
    """Return (used_mib, total_mib) from nvidia-smi, or (None, None) on CPU hosts."""
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None
        first_line = proc.stdout.strip().splitlines()[0]
        used_s, total_s = [x.strip() for x in first_line.split(",")[:2]]
        return float(used_s), float(total_s)
    except Exception:
        return None, None


def capture_environment_manifest(hardware_target: str, dry_run: bool) -> EnvironmentManifest:
    """Capture hardware and software versions for provenance."""
    if dry_run:
        sm = "8.0" if hardware_target.upper() == "A100" else "12.0"
        vram = 40960.0 if hardware_target.upper() == "A100" else 98304.0
        arch = "Ampere (simulated dry-run)" if hardware_target.upper() == "A100" else "Blackwell (simulated dry-run)"
        return EnvironmentManifest(
            hostname=platform.node(),
            os_platform=platform.platform(),
            python_version=platform.python_version(),
            gpu_model=f"{hardware_target} (DRY-RUN SIMULATED)",
            gpu_architecture=arch,
            compute_capability=sm,
            vram_total_mib=vram,
            cuda_version="dry-run",
            driver_version="dry-run",
            torch_version="dry-run",
            vllm_version="dry-run",
            is_dry_run=True,
        )

    gpu_model = "unknown"
    gpu_arch = "unknown"
    cc: str | None = None
    vram_mib: float | None = None
    cuda_ver: str | None = None
    driver_ver: str | None = None
    torch_ver: str | None = None
    vllm_ver: str | None = None

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    gpu_model, vram_s, driver_ver, cc = parts[:4]
                    vram_mib = float(vram_s)
                    if cc.startswith("8.0"):
                        gpu_arch = "Ampere"
                    elif cc.startswith("8.9"):
                        gpu_arch = "Ada Lovelace"
                    elif cc.startswith("9."):
                        gpu_arch = "Hopper"
                    elif cc.startswith(("10.", "12.")):
                        gpu_arch = "Blackwell"
        except Exception:
            pass

    try:
        import torch  # type: ignore

        torch_ver = getattr(torch, "__version__", None)
        cuda_ver = getattr(torch.version, "cuda", None)
        if cc is None and torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability(0)
            cc = f"{maj}.{mn}"
            gpu_model = torch.cuda.get_device_name(0)
    except Exception:
        pass

    try:
        import vllm  # type: ignore

        vllm_ver = getattr(vllm, "__version__", None)
    except Exception:
        pass

    return EnvironmentManifest(
        hostname=platform.node(),
        os_platform=platform.platform(),
        python_version=platform.python_version(),
        gpu_model=gpu_model,
        gpu_architecture=gpu_arch,
        compute_capability=cc,
        vram_total_mib=vram_mib,
        cuda_version=cuda_ver,
        driver_version=driver_ver,
        torch_version=torch_ver,
        vllm_version=vllm_ver,
        is_dry_run=False,
    )


def _probe_vllm_supported_flags() -> str:
    """Query `vllm.entrypoints.openai.api_server --help` once to avoid version-specific flag errors."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def build_vllm_serve_command(
    cfg: WorkerConfig,
    enable_prefix_caching: bool,
    supported_help_text: str | None = None,
) -> list[str]:
    """Build exact `vllm serve` CLI command for a benchmark mode."""
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        cfg.model_repo,
        "--host",
        "127.0.0.1",
        "--port",
        str(cfg.port),
        "--max-model-len",
        str(cfg.max_model_len),
        "--kv-cache-dtype",
        cfg.kv_cache_dtype,
        "--gpu-memory-utilization",
        str(cfg.gpu_memory_utilization),
        "--max-num-seqs",
        str(cfg.max_num_seqs),
        "--seed",
        str(cfg.seed),
    ]
    if cfg.hf_commit_sha:
        cmd.extend(["--revision", cfg.hf_commit_sha])
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")

    if cfg.kv_cache_dtype == "fp8" and (
        supported_help_text is None or "--calculate-kv-scales" in supported_help_text
    ):
        cmd.append("--calculate-kv-scales")

    # Save multimodal encoder profiling VRAM for text-only benchmark on VL models if supported
    if supported_help_text is None or "--limit-mm-per-prompt" in supported_help_text:
        cmd.extend(["--limit-mm-per-prompt", '{"image": 0, "video": 0}'])

    cmd.extend(cfg.extra_vllm_args)
    return cmd


def is_unsupported_error(error_text: str) -> bool:
    lowered = error_text.lower()
    return any(pat in lowered for pat in UNSUPPORTED_ERROR_PATTERNS)


def build_chat_payload(cfg: WorkerConfig, prompt: BenchmarkPrompt) -> dict[str, Any]:
    """Construct OpenAI-compatible streaming chat completion payload with thinking disabled."""
    payload: dict[str, Any] = {
        "model": cfg.model_repo,
        "messages": [
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": prompt.user_prompt},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": cfg.seed,
        "max_tokens": cfg.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if cfg.model_family == "qwen3_8":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif cfg.model_family == "gemma_4":
        # Omit <|think|> by explicitly setting enable_thinking=False in chat template
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


async def _wait_for_vllm_health(
    proc: subprocess.Popen[Any],
    log_path: Path,
    base_url: str,
    timeout_sec: float,
    cancel: GracefulCancellation,
) -> tuple[bool, str | None]:
    t0 = time.monotonic()
    deadline = t0 + timeout_sec
    last_beat = t0
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if cancel.cancelled:
                return False, f"Cancelled during server startup ({cancel.signal_name})"
            ret = proc.poll()
            if ret is not None:
                log_tail = ""
                try:
                    log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
                except OSError:
                    pass
                return False, f"vLLM exited with code {ret}\nSERVER_LOG_TAIL:\n{log_tail}"
            try:
                r = await client.get(f"{base_url}/health")
                if r.status_code == 200:
                    print(f"[worker] vLLM /health ready in {time.monotonic() - t0:.1f}s", flush=True)
                    return True, None
            except Exception:
                pass
            now = time.monotonic()
            if now - last_beat >= 15.0:
                print(f"[worker] Waiting for vLLM /health ({now - t0:.0f}s elapsed)...", flush=True)
                last_beat = now
            await asyncio.sleep(2.0)
    log_tail = ""
    try:
        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
    except OSError:
        pass
    return False, f"Timed out waiting {timeout_sec}s for vLLM /health\nSERVER_LOG_TAIL:\n{log_tail}"


def _terminate_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    except Exception:
        pass


async def _run_live_request(
    client: httpx.AsyncClient,
    base_url: str,
    cfg: WorkerConfig,
    prompt: BenchmarkPrompt,
    quant_impl: QuantImplementation,
    mode: ExperimentMode,
    concurrency: int,
    request_index: int,
    is_warmup: bool = False,
) -> RequestMeasurement:
    payload = build_chat_payload(cfg, prompt)
    sampling = SamplingConfig(
        temperature=0.0,
        top_p=1.0,
        seed=cfg.seed,
        max_tokens=cfg.max_tokens,
        max_model_len=cfg.max_model_len,
        enable_thinking=False,
    )
    t_start = time.perf_counter()
    first_token_t: float | None = None
    chunks: list[str] = []
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error_msg: str | None = None

    try:
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=cfg.request_timeout_sec,
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:1000]
                error_msg = f"HTTP {resp.status_code}: {body}"
            else:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    evt = json.loads(data_str)
                    usage = evt.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
                    choices = evt.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        delta = c0.get("delta") or {}
                        content = delta.get("content")
                        if content:
                            if first_token_t is None:
                                first_token_t = time.perf_counter()
                            chunks.append(content)
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((first_token_t - t_start) * 1000.0) if first_token_t is not None else None
    raw_output = "".join(chunks)

    if completion_tokens is None and raw_output:
        completion_tokens = max(1, len(raw_output) // 4)

    tpot_ms: float | None = None
    if ttft_ms is not None and completion_tokens is not None and completion_tokens > 1:
        tpot_ms = max(0.0, (e2e_ms - ttft_ms) / (completion_tokens - 1))

    cleaned_output = ""
    validation = None
    if error_msg is None:
        cleaned_output, validation = validate_tool_call_response(
            raw_output=raw_output,
            expected=prompt.expected_tool_call,
            finish_reason=finish_reason,
            completion_tokens=completion_tokens,
            max_tokens=cfg.max_tokens,
        )

    return RequestMeasurement(
        experiment_id=cfg.experiment_id,
        job_id=cfg.job_id,
        run_index=cfg.run_index,
        model_repo=cfg.model_repo,
        model_family=cfg.model_family,
        hf_commit_sha=cfg.hf_commit_sha,
        hardware_target=cfg.hardware_target,
        quant_format=cfg.quant_format,
        quant_implementation=quant_impl,
        kv_cache_dtype=cfg.kv_cache_dtype,
        mode=mode,
        prefix_caching_enabled=(mode == "warm_shared_prefix_rag"),
        context_bucket=prompt.context_bucket,
        concurrency=concurrency,
        prompt_id=prompt.prompt_id,
        prompt_sha256=prompt.prompt_sha256,
        shared_prefix_sha256=prompt.shared_prefix_sha256,
        dataset_seed=cfg.seed,
        dataset_version=DATASET_VERSION,
        tier_order=cfg.tier_order,
        request_index=request_index,
        is_warmup=is_warmup,
        ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
        tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
        e2e_latency_ms=round(e2e_ms, 3),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        error=error_msg,
        # Honest v2 telemetry: PyTorch EngineCore allocator metrics are not accessible from HTTP client;
        # real tier-level NVML peak/mean and vLLM startup weights/KV pool are attached per tier.
        gpu_mem_allocated_mib=None,
        gpu_mem_reserved_mib=None,
        gpu_mem_peak_mib=None,
        raw_output=raw_output,
        cleaned_output=cleaned_output,
        validation=validation,
        sampling=sampling,
        is_dry_run=False,
    )


def _simulate_dry_run_request(
    cfg: WorkerConfig,
    prompt: BenchmarkPrompt,
    quant_impl: QuantImplementation,
    mode: ExperimentMode,
    concurrency: int,
    request_index: int,
    rng: random.Random,
    is_warmup: bool = False,
) -> RequestMeasurement:
    """Deterministic CPU-only dry-run measurement generator for harness verification."""
    bucket_scale = {"2k": 1.0, "8k": 3.4, "16k": 7.1}[prompt.context_bucket]
    quant_speed = {
        "bf16_native": 1.0,
        "hardware_fp8_w8a8": 0.62,
        "compressed_tensors_fp8_dynamic": 0.66,
        "software_fp8_marlin_w8a16": 0.92,
        "compressed_tensors_int4_int8_marlin": 0.78,
    }.get(quant_impl, 1.0)
    kv_speed = 0.90 if cfg.kv_cache_dtype == "fp8" else 1.0
    prefix_factor = 0.22 if (mode == "warm_shared_prefix_rag" and not is_warmup) else 1.0
    conc_queue_factor = 1.0 + 0.045 * (concurrency - 1)

    ttft_ms = round(
        85.0 * bucket_scale * quant_speed * kv_speed * prefix_factor * conc_queue_factor * rng.uniform(0.92, 1.09),
        3,
    )
    tpot_ms = round(
        11.5 * quant_speed * kv_speed * (1.0 + 0.015 * (concurrency - 1)) * rng.uniform(0.93, 1.08),
        3,
    )
    expected_json = format_expected_json(prompt.expected_tool_call)
    completion_tokens = max(24, len(expected_json) // 4)
    e2e_ms = round(ttft_ms + tpot_ms * max(1, completion_tokens - 1), 3)

    # Inject deterministic rare quality degradation in quantized dry-run modes to test accuracy-delta plotting
    raw_output = expected_json
    if cfg.model_family == "gemma_4":
        raw_output = f"<|channel>thought\n<channel|>{expected_json}"
    elif cfg.model_family == "qwen3_8":
        raw_output = f"<think>\n\n</think>\n\n{expected_json}"

    fail_prob = {
        "bf16": 0.0,
        "fp8": 0.02 if cfg.kv_cache_dtype == "auto" else 0.04,
        "awq_compressed_tensors": 0.06 if cfg.kv_cache_dtype == "auto" else 0.09,
    }[cfg.quant_format]
    finish_reason = "stop"
    if not is_warmup and rng.random() < fail_prob:
        # Deterministically simulate an extra hallucinated field
        corrupted = prompt.expected_tool_call.model_dump()
        corrupted["arguments"]["hallucinated_confidence"] = 0.99
        raw_output = json.dumps(corrupted, separators=(",", ":"))

    cleaned, validation = validate_tool_call_response(
        raw_output=raw_output,
        expected=prompt.expected_tool_call,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        max_tokens=cfg.max_tokens,
    )

    base_vram_gib = {
        ("qwen3_8", "bf16"): 55.0,
        ("qwen3_8", "fp8"): 31.0,
        ("qwen3_8", "awq_compressed_tensors"): 22.5,
        ("gemma_4", "bf16"): 61.5,
        ("gemma_4", "fp8"): 33.5,
    }.get((cfg.model_family, cfg.quant_format), 32.0)
    kv_mem_gib = (0.14 if cfg.kv_cache_dtype == "auto" else 0.075) * bucket_scale * min(concurrency, 64) * 0.25
    peak_mib = round((base_vram_gib + kv_mem_gib) * 1024.0, 1)

    return RequestMeasurement(
        experiment_id=cfg.experiment_id,
        job_id=cfg.job_id,
        run_index=cfg.run_index,
        model_repo=cfg.model_repo,
        model_family=cfg.model_family,
        hf_commit_sha=cfg.hf_commit_sha,
        hardware_target=cfg.hardware_target,
        quant_format=cfg.quant_format,
        quant_implementation=quant_impl,
        kv_cache_dtype=cfg.kv_cache_dtype,
        mode=mode,
        prefix_caching_enabled=(mode == "warm_shared_prefix_rag"),
        context_bucket=prompt.context_bucket,
        concurrency=concurrency,
        prompt_id=prompt.prompt_id,
        prompt_sha256=prompt.prompt_sha256,
        shared_prefix_sha256=prompt.shared_prefix_sha256,
        dataset_seed=cfg.seed,
        dataset_version=DATASET_VERSION,
        tier_order=cfg.tier_order,
        request_index=request_index,
        is_warmup=is_warmup,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        e2e_latency_ms=e2e_ms,
        prompt_tokens=prompt.estimated_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        error=None,
        gpu_mem_allocated_mib=None,
        gpu_mem_reserved_mib=None,
        gpu_mem_peak_mib=peak_mib,
        nvml_peak_used_mib=peak_mib,
        nvml_mean_used_mib=round(peak_mib * 0.985, 1),
        nvml_sample_count=20,
        vllm_loaded_weights_gib=round(base_vram_gib, 2),
        vllm_kv_cache_pool_gib=round(max(2.0, 36.4 - base_vram_gib), 2),
        raw_output=raw_output,
        cleaned_output=cleaned,
        validation=validation,
        sampling=SamplingConfig(
            temperature=0.0,
            top_p=1.0,
            seed=cfg.seed,
            max_tokens=cfg.max_tokens,
            max_model_len=cfg.max_model_len,
            enable_thinking=False,
        ),
        is_dry_run=True,
    )


def _load_checkpoint(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return set(data.get("completed_tiers", []))
    except Exception:
        return set()


def _save_checkpoint(path: Path, completed_tiers: set[str], experiment_id: str) -> None:
    atomic_write_json(
        path,
        {
            "experiment_id": experiment_id,
            "updated_at_utc": utc_now_iso(),
            "completed_tiers": sorted(completed_tiers),
        },
    )


def _reconcile_raw_jsonl_with_checkpoint(raw_jsonl_path: Path, completed_tiers: set[str]) -> int:
    """Drop malformed/uncommitted lines and duplicate non-warmup rows on crash-resume.

    Returns the number of lines removed. Rewrites atomically only when changes are needed.
    """
    if not raw_jsonl_path.is_file():
        return 0
    raw_lines = raw_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    kept_lines: list[str] = []
    seen_non_warmup: set[tuple[Any, ...]] = set()
    removed = 0

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = RequestMeasurement.model_validate_json(stripped)
        except Exception:
            removed += 1
            continue
        if rec.is_warmup:
            kept_lines.append(stripped)
            continue
        tier_key = f"r{rec.run_index}:{rec.mode}:{rec.context_bucket}:c{rec.concurrency}"
        if tier_key not in completed_tiers:
            removed += 1
            continue
        dedup_key = (rec.run_index, rec.mode, rec.context_bucket, rec.concurrency, rec.request_index)
        if dedup_key in seen_non_warmup:
            removed += 1
            continue
        seen_non_warmup.add(dedup_key)
        kept_lines.append(stripped)

    if removed > 0:
        tmp = raw_jsonl_path.with_suffix(raw_jsonl_path.suffix + f".reconcile.{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            for ln in kept_lines:
                f.write(ln + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, raw_jsonl_path)
    return removed


def _load_model_configs_from_registry(
    registry_path: Path | None, model_repo: str
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any] | None]:
    if registry_path is None or not registry_path.exists():
        return None, None, None
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        for m in data.get("models", []):
            if m.get("repo_id") == model_repo:
                sha = m.get("sha")
                cfg_j = (m.get("config_json") or {}).get("content")
                qcfg_j = (m.get("quantize_config_json") or {}).get("content")
                return sha, cfg_j, qcfg_j
    except Exception:
        pass
    return None, None, None


async def _run_steady_state_gpu_warmup(
    base_url: str,
    cfg: WorkerConfig,
    mode: ExperimentMode,
) -> dict[str, Any]:
    """Standardized GPU steady-state pre-tier warmup (thermal/JIT/CUDA-graph stabilization).

    Uses unique non-polluting byte-0 nonces so Warm RAG prefix cache is never prematurely seeded,
    and is NOT appended to raw measurement JSONL.
    """
    n_req = max(0, int(cfg.steady_state_warmup_requests))
    if n_req == 0 or cfg.dry_run:
        return {
            "requests": n_req,
            "ok": n_req if cfg.dry_run else 0,
            "wall_sec": 0.0,
            "mode": mode,
            "dry_run": cfg.dry_run,
        }
    t0 = time.perf_counter()
    ok = 0
    async with httpx.AsyncClient(timeout=120.0) as client:
        for i in range(n_req):
            nonce = hashlib.sha256(
                f"STEADY_WARMUP|{cfg.experiment_id}|{cfg.run_index}|{mode}|{i}".encode()
            ).hexdigest()[:16]
            payload: dict[str, Any] = {
                "model": cfg.model_repo,
                "messages": [
                    {"role": "system", "content": f"[STEADY_WARMUP_SYS_{nonce}] Reply with OK."},
                    {
                        "role": "user",
                        "content": f"[STEADY_WARMUP_USR_{nonce}] GPU steady-state warmup probe #{i}. Reply OK.",
                    },
                ],
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": cfg.seed,
                "max_tokens": 16,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
                if resp.status_code == 200:
                    ok += 1
            except Exception:
                pass
    wall_sec = round(time.perf_counter() - t0, 3)
    print(
        f"[worker] Steady-state GPU warmup ({mode}, r{cfg.run_index}): {ok}/{n_req} ok in {wall_sec:.2f}s",
        flush=True,
    )
    return {"requests": n_req, "ok": ok, "wall_sec": wall_sec, "mode": mode, "dry_run": False}


async def run_worker_cell_async(cfg: WorkerConfig) -> CellStatusRecord:
    """Execute one full benchmark cell (across configured modes, buckets, concurrencies)."""
    started_at = utc_now_iso()
    t0 = time.monotonic()
    cancel = GracefulCancellation()
    cancel.install()

    if not cfg.dry_run:
        hf_home_path = configure_local_scratch_hf_home()
        if hf_home_path is not None:
            print(f"[worker] Configured HF_HOME={hf_home_path}", flush=True)

    if cfg.model_registry_path is not None:
        reg_sha, reg_cfg, reg_qcfg = _load_model_configs_from_registry(
            cfg.model_registry_path, cfg.model_repo
        )
        if cfg.hf_commit_sha is None:
            cfg.hf_commit_sha = reg_sha
        if cfg.config_json is None:
            cfg.config_json = reg_cfg
        if cfg.quantize_config_json is None:
            cfg.quantize_config_json = reg_qcfg

    env_manifest = capture_environment_manifest(cfg.hardware_target, dry_run=cfg.dry_run)
    quant_impl = classify_quant_implementation(
        quant_format=cfg.quant_format,
        compute_capability=env_manifest.compute_capability,
        config_json=cfg.config_json,
        dry_run=cfg.dry_run,
    )
    quant_meta = QuantizationMetadata(
        model_repo=cfg.model_repo,
        model_family=cfg.model_family,
        hf_commit_sha=cfg.hf_commit_sha,
        quant_format=cfg.quant_format,
        kv_cache_dtype=cfg.kv_cache_dtype,
        quant_implementation=quant_impl,
        config_json=cfg.config_json,
        quantize_config_json=cfg.quantize_config_json,
        calibration_metadata=(cfg.config_json or {}).get("quantization_config"),
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl_path = cfg.output_dir / "raw" / f"{cfg.experiment_id}.jsonl"
    checkpoint_path = cfg.output_dir / "checkpoints" / f"{cfg.experiment_id}.json"
    status_path = cfg.output_dir / "status" / f"{cfg.experiment_id}.json"

    completed_tiers = _load_checkpoint(checkpoint_path) if cfg.resume else set()
    if cfg.resume and raw_jsonl_path.is_file():
        dropped = _reconcile_raw_jsonl_with_checkpoint(raw_jsonl_path, completed_tiers)
        if dropped > 0:
            print(
                f"[worker] Reconciled {raw_jsonl_path.name} against checkpoint: removed {dropped} partial/duplicate line(s).",
                flush=True,
            )
    outcome: CellOutcome = "COMPLETED"
    exact_error: str | None = None

    if cfg.simulate_unsupported_reason:
        record = CellStatusRecord(
            experiment_id=cfg.experiment_id,
            job_id=cfg.job_id,
            run_index=cfg.run_index,
            tier_order=cfg.tier_order,
            model_repo=cfg.model_repo,
            model_family=cfg.model_family,
            hardware_target=cfg.hardware_target,
            quant_format=cfg.quant_format,
            quant_implementation=quant_impl,
            kv_cache_dtype=cfg.kv_cache_dtype,
            outcome="UNSUPPORTED",
            started_at_utc=started_at,
            wall_time_sec=round(time.monotonic() - t0, 3),
            exact_error=cfg.simulate_unsupported_reason,
            completed_tiers=sorted(completed_tiers),
            quantization_metadata=quant_meta,
            environment=env_manifest,
            is_dry_run=cfg.dry_run,
        )
        atomic_write_json(status_path, record.model_dump())
        atomic_write_json(
            cfg.output_dir / "status" / "replicates" / f"{cfg.experiment_id}_r{cfg.run_index}.json",
            record.model_dump(),
        )
        return record

    rng = random.Random(deterministic_seed(cfg.seed, cfg.experiment_id, cfg.run_index))
    startup_telemetry_by_mode: dict[str, Any] = {}

    for mode in cfg.modes:
        if cancel.cancelled:
            outcome = "CANCELLED"
            exact_error = f"Cancelled by signal {cancel.signal_name}"
            break
        if time.monotonic() - t0 > cfg.cell_timeout_sec:
            outcome = "TIMED_OUT"
            exact_error = f"Cell wall-clock timeout ({cfg.cell_timeout_sec}s) exceeded"
            break

        buckets = cfg.cold_buckets if mode == "cold_prefill" else cfg.warm_buckets
        concurrencies = cfg.cold_concurrencies if mode == "cold_prefill" else cfg.warm_concurrencies

        # Check if all tiers for this mode + run_index are already completed (resume optimization)
        pending_mode_tiers = [
            f"r{cfg.run_index}:{mode}:{b}:c{c}"
            for b in buckets
            for c in concurrencies
            if f"r{cfg.run_index}:{mode}:{b}:c{c}" not in completed_tiers
        ]
        if not pending_mode_tiers:
            continue

        vllm_proc: subprocess.Popen[Any] | None = None
        vllm_log_fh: Any = None
        mode_startup_telemetry: dict[str, Any] = {}
        base_url = f"http://127.0.0.1:{cfg.port}"

        try:
            if not cfg.dry_run:
                help_text = _probe_vllm_supported_flags()
                cmd = build_vllm_serve_command(
                    cfg,
                    enable_prefix_caching=(mode == "warm_shared_prefix_rag"),
                    supported_help_text=help_text,
                )
                log_dir = cfg.output_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / f"{cfg.experiment_id}_r{cfg.run_index}_{mode}.log"
                print(f"[worker] Starting vLLM ({mode}, run={cfg.run_index}): {' '.join(cmd)}", flush=True)
                vllm_log_fh = open(log_path, "w", encoding="utf-8")
                vllm_log_fh.write(f"[harness] launch_cmd: {' '.join(cmd)}\n")
                vllm_log_fh.flush()
                vllm_proc = subprocess.Popen(
                    cmd,
                    stdout=vllm_log_fh,
                    stderr=subprocess.STDOUT,
                )
                healthy, err = await _wait_for_vllm_health(
                    vllm_proc, log_path, base_url, cfg.server_startup_timeout_sec, cancel
                )
                if not healthy:
                    exact_error = f"[{mode}] {err or 'Unknown vLLM startup failure'}"
                    outcome = "UNSUPPORTED" if is_unsupported_error(exact_error) else "FAILED"
                    print(f"[worker] {cfg.experiment_id} {mode} -> {outcome}: {exact_error[-400:]}", flush=True)
                    break

                try:
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    mode_startup_telemetry = parse_vllm_startup_log(
                        log_text, expected_revision=cfg.hf_commit_sha
                    )
                    # Upgrade revision_verified to inspect actual resolved HF cache snapshot on disk
                    snap_info = verify_hf_cache_snapshot(cfg.model_repo, cfg.hf_commit_sha)
                    mode_startup_telemetry["cli_revision_present"] = mode_startup_telemetry.get(
                        "revision_verified"
                    )
                    mode_startup_telemetry["snapshot_provenance"] = snap_info
                    if snap_info["resolved_snapshot_sha"]:
                        mode_startup_telemetry["loaded_revision"] = snap_info["resolved_snapshot_sha"]
                    mode_startup_telemetry["revision_verified"] = bool(snap_info["cache_verified"])
                    mode_startup_telemetry["steady_state_warmup"] = await _run_steady_state_gpu_warmup(
                        base_url, cfg, mode
                    )
                    startup_telemetry_by_mode[mode] = mode_startup_telemetry
                    print(
                        f"[worker] Startup telemetry ({mode}): {json.dumps(mode_startup_telemetry)}",
                        flush=True,
                    )
                except OSError:
                    pass
            else:
                mode_startup_telemetry = {
                    "steady_state_warmup": await _run_steady_state_gpu_warmup(base_url, cfg, mode),
                    "tier_order": cfg.tier_order,
                }
                startup_telemetry_by_mode[mode] = mode_startup_telemetry

            for bucket in buckets:
                ordered_concurrencies = order_concurrencies(
                    concurrencies,
                    cfg.tier_order,
                    seed=cfg.seed,
                    run_index=cfg.run_index,
                    experiment_id=cfg.experiment_id,
                    mode=mode,
                    bucket=bucket,
                )
                mode_startup_telemetry.setdefault("tier_execution_order", {})[bucket] = ordered_concurrencies
                warm_tier_map: dict[int, list[BenchmarkPrompt]] = {}
                cold_prompts: list[BenchmarkPrompt] = []

                if mode == "warm_shared_prefix_rag":
                    # Always generate disjoint warm suite using canonical sorted concurrencies so
                    # prompt IDs & indices are invariant to tier execution order (true order-bias control)
                    warmup_prompt, warm_tier_map = generate_disjoint_warm_rag_suite(
                        context_bucket=bucket,
                        concurrencies=sorted(concurrencies),
                        seed=cfg.seed,
                        run_index=cfg.run_index,
                        max_requests_override=cfg.max_requests_override,
                    )
                    # Run dedicated unique warmup prompt once per bucket (never reused in any tier)
                    if any(
                        f"r{cfg.run_index}:{mode}:{bucket}:c{c}" not in completed_tiers
                        for c in ordered_concurrencies
                    ):
                        if cfg.dry_run:
                            warmup_rec = _simulate_dry_run_request(
                                cfg, warmup_prompt, quant_impl, mode, 1, 0, rng, is_warmup=True
                            )
                        else:
                            async with httpx.AsyncClient() as client:
                                warmup_rec = await _run_live_request(
                                    client, base_url, cfg, warmup_prompt, quant_impl, mode, 1, 0, is_warmup=True
                                )
                        append_jsonl_durable(raw_jsonl_path, [warmup_rec])
                else:
                    cold_prompts = generate_bucket_prompts(
                        mode=mode,
                        context_bucket=bucket,
                        count=64,
                        seed=cfg.seed,
                        run_index=cfg.run_index,
                    )

                for conc in ordered_concurrencies:
                    tier_key = f"r{cfg.run_index}:{mode}:{bucket}:c{conc}"
                    if tier_key in completed_tiers:
                        continue
                    if cancel.cancelled:
                        outcome = "CANCELLED"
                        exact_error = f"Cancelled by signal {cancel.signal_name}"
                        break
                    if time.monotonic() - t0 > cfg.cell_timeout_sec:
                        outcome = "TIMED_OUT"
                        exact_error = f"Cell wall-clock timeout ({cfg.cell_timeout_sec}s) exceeded"
                        break

                    if mode == "warm_shared_prefix_rag":
                        tier_prompts = warm_tier_map[conc]
                    else:
                        tier_prompts = select_prompts_for_tier(cold_prompts, mode=mode, concurrency=conc)
                        if cfg.max_requests_override is not None:
                            tier_prompts = tier_prompts[: cfg.max_requests_override]

                    batch_records: list[RequestMeasurement]
                    sampler = NvmlMemorySampler(interval_sec=0.1, dry_run=cfg.dry_run)
                    tier_start_ts = time.time()
                    tier_mono_t0 = time.perf_counter()
                    sampler.start()
                    try:
                        if cfg.dry_run:
                            batch_records = [
                                _simulate_dry_run_request(cfg, p, quant_impl, mode, conc, idx, rng)
                                for idx, p in enumerate(tier_prompts)
                            ]
                            # Deterministic simulated closed-loop batch wall-time for direct goodput testing
                            eff_c = max(1, min(conc, len(batch_records)))
                            sim_e2es = [r.e2e_latency_ms or 500.0 for r in batch_records]
                            tier_wall_sec = round(max(0.05, (sum(sim_e2es) / eff_c) / 1000.0), 4)
                            tier_end_ts = tier_start_ts + tier_wall_sec
                        else:
                            sem = asyncio.Semaphore(conc)
                            done_count = 0
                            total_count = len(tier_prompts)
                            async with httpx.AsyncClient(
                                limits=httpx.Limits(
                                    max_connections=max(64, conc + 8), max_keepalive_connections=conc
                                )
                            ) as client:

                                async def _bounded(
                                    i: int,
                                    pr: BenchmarkPrompt,
                                    _sem: asyncio.Semaphore = sem,
                                    _client: httpx.AsyncClient = client,
                                    _url: str = base_url,
                                    _mode: ExperimentMode = mode,
                                    _conc: int = conc,
                                    _tier: str = tier_key,
                                    _total: int = total_count,
                                ) -> RequestMeasurement:
                                    nonlocal done_count
                                    async with _sem:
                                        res = await _run_live_request(
                                            _client, _url, cfg, pr, quant_impl, _mode, _conc, i
                                        )
                                        done_count += 1
                                        if done_count % 8 == 0 or done_count == _total:
                                            print(
                                                f"[worker] {cfg.experiment_id} {_tier}: {done_count}/{_total}",
                                                flush=True,
                                            )
                                        return res

                                batch_records = list(
                                    await asyncio.gather(*[_bounded(i, p) for i, p in enumerate(tier_prompts)])
                                )
                            tier_wall_sec = round(max(1e-6, time.perf_counter() - tier_mono_t0), 4)
                            tier_end_ts = time.time()
                    finally:
                        nvml_peak_mib, nvml_mean_mib, nvml_samples = sampler.stop()

                    # Stamp exact tier wall-time, NVML telemetry, and parsed vLLM startup telemetry
                    for rec in batch_records:
                        rec.tier_start_ts = round(tier_start_ts, 4)
                        rec.tier_end_ts = round(tier_end_ts, 4)
                        rec.tier_wall_time_sec = tier_wall_sec
                        if not cfg.dry_run:
                            rec.nvml_peak_used_mib = nvml_peak_mib
                            rec.nvml_mean_used_mib = nvml_mean_mib
                            rec.nvml_sample_count = nvml_samples
                            rec.gpu_mem_peak_mib = nvml_peak_mib
                            rec.vllm_loaded_weights_gib = mode_startup_telemetry.get("loaded_weights_gib")
                            rec.vllm_kv_cache_pool_gib = mode_startup_telemetry.get("kv_cache_pool_gib")
                            rec.vllm_gpu_kv_blocks = mode_startup_telemetry.get("gpu_kv_blocks")
                            rec.vllm_mamba_cache_blocks = mode_startup_telemetry.get("mamba_cache_blocks")

                    append_jsonl_durable(raw_jsonl_path, batch_records)
                    completed_tiers.add(tier_key)
                    _save_checkpoint(checkpoint_path, completed_tiers, cfg.experiment_id)
                    n_ok = sum(1 for r in batch_records if r.error is None)
                    ok_toks = sum((r.completion_tokens or 0) for r in batch_records if r.error is None)
                    goodput = ok_toks / tier_wall_sec if tier_wall_sec > 0 else 0.0
                    print(
                        f"[worker] {cfg.experiment_id} completed {tier_key}: {n_ok}/{len(batch_records)} ok "
                        f"wall={tier_wall_sec:.2f}s goodput={goodput:.1f} tok/s nvml_peak={nvml_peak_mib} MiB "
                        f"({time.monotonic() - t0:.1f}s elapsed)",
                        flush=True,
                    )

                if outcome != "COMPLETED":
                    break
        finally:
            _terminate_process(vllm_proc)
            if vllm_log_fh is not None:
                try:
                    vllm_log_fh.close()
                except Exception:
                    pass
            if not cfg.dry_run:
                # Allow CUDA driver a moment to release VRAM cleanly before next mode/cell
                await asyncio.sleep(3.0)

        if outcome != "COMPLETED":
            break

    status_record = CellStatusRecord(
        experiment_id=cfg.experiment_id,
        job_id=cfg.job_id,
        run_index=cfg.run_index,
        tier_order=cfg.tier_order,
        model_repo=cfg.model_repo,
        model_family=cfg.model_family,
        hardware_target=cfg.hardware_target,
        quant_format=cfg.quant_format,
        quant_implementation=quant_impl,
        kv_cache_dtype=cfg.kv_cache_dtype,
        outcome=outcome,
        started_at_utc=started_at,
        wall_time_sec=round(time.monotonic() - t0, 3),
        exact_error=exact_error,
        completed_tiers=sorted(completed_tiers),
        vllm_startup_telemetry=startup_telemetry_by_mode or None,
        quantization_metadata=quant_meta,
        environment=env_manifest,
        is_dry_run=cfg.dry_run,
    )
    atomic_write_json(status_path, status_record.model_dump())
    atomic_write_json(
        cfg.output_dir / "status" / "replicates" / f"{cfg.experiment_id}_r{cfg.run_index}.json",
        status_record.model_dump(),
    )
    return status_record


def run_worker_cell(cfg: WorkerConfig) -> CellStatusRecord:
    return asyncio.run(run_worker_cell_async(cfg))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a single vLLM quantization benchmark cell.")
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--model-repo", required=True)
    p.add_argument("--model-family", required=True, choices=["qwen3_8", "gemma_4"])
    p.add_argument("--hardware-target", required=True)
    p.add_argument("--quant-format", required=True, choices=["bf16", "fp8", "awq_compressed_tensors"])
    p.add_argument("--kv-cache-dtype", required=True, choices=["auto", "fp8"])
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--hf-commit-sha", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=20480)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--cell-timeout-sec", type=float, default=3600.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--simulate-unsupported", default=None)
    p.add_argument("--max-requests-override", type=int, default=None)
    p.add_argument("--model-registry", type=Path, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--run-index", type=int, default=1)
    p.add_argument("--tier-order", choices=["ascending", "descending", "shuffled"], default="ascending")
    p.add_argument("--steady-state-warmup-requests", type=int, default=2)
    p.add_argument("--cold-buckets", nargs="*", default=None, choices=["2k", "8k", "16k"])
    p.add_argument("--warm-buckets", nargs="*", default=None, choices=["2k", "8k", "16k"])
    p.add_argument("--cold-concurrencies", nargs="*", type=int, default=None)
    p.add_argument("--warm-concurrencies", nargs="*", type=int, default=None)
    p.add_argument("--modes", nargs="*", default=None, choices=["cold_prefill", "warm_shared_prefix_rag"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = WorkerConfig(
        experiment_id=args.experiment_id,
        job_id=args.job_id,
        model_repo=args.model_repo,
        model_family=args.model_family,
        hardware_target=args.hardware_target,
        quant_format=args.quant_format,
        kv_cache_dtype=args.kv_cache_dtype,
        output_dir=args.output_dir,
        hf_commit_sha=args.hf_commit_sha,
        seed=args.seed,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        port=args.port,
        cell_timeout_sec=args.cell_timeout_sec,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        simulate_unsupported_reason=args.simulate_unsupported,
        max_requests_override=args.max_requests_override,
        model_registry_path=args.model_registry,
        gpu_memory_utilization=args.gpu_memory_utilization,
        run_index=args.run_index,
        tier_order=args.tier_order,
        steady_state_warmup_requests=args.steady_state_warmup_requests,
        cold_buckets=tuple(args.cold_buckets) if args.cold_buckets else ("2k", "8k", "16k"),
        warm_buckets=tuple(args.warm_buckets) if args.warm_buckets else WARM_RAG_BUCKETS,
        cold_concurrencies=tuple(args.cold_concurrencies) if args.cold_concurrencies else (1, 4, 8, 16, 32, 64),
        warm_concurrencies=tuple(args.warm_concurrencies) if args.warm_concurrencies else (1, 16, 64),
        modes=tuple(args.modes) if args.modes else ("cold_prefill", "warm_shared_prefix_rag"),
    )
    rec = run_worker_cell(cfg)
    print(json.dumps({"experiment_id": rec.experiment_id, "outcome": rec.outcome, "tiers": len(rec.completed_tiers)}))
    return 0 if rec.outcome in ("COMPLETED", "UNSUPPORTED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
