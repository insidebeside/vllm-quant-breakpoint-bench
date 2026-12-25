"""Pydantic v2 schemas for vLLM quantization breakpoint benchmarks."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ContextBucket = Literal["2k", "8k", "16k"]
ExperimentMode = Literal["cold_prefill", "warm_shared_prefix_rag"]
QuantFormat = Literal["bf16", "fp8", "awq_compressed_tensors"]
KvCacheDtype = Literal["auto", "fp8"]
TierOrder = Literal["ascending", "descending", "shuffled"]
QuantImplementation = Literal[
    "bf16_native",
    "hardware_fp8_w8a8",
    "software_fp8_marlin_w8a16",
    "compressed_tensors_int4_int8_marlin",
    "compressed_tensors_fp8_dynamic",
    "dry_run_simulated",
    "unknown",
]
CellOutcome = Literal[
    "COMPLETED",
    "UNSUPPORTED",
    "SKIPPED_HARDWARE_UNAVAILABLE",
    "FAILED",
    "TIMED_OUT",
    "CANCELLED",
]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# Strict deterministic tool-call schemas (NO LLM-as-a-judge)
# ---------------------------------------------------------------------------


class LookupIncidentSlaArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(..., pattern=r"^INC-\d{4,6}$")
    region: Literal["us-east-1", "eu-central-1", "ap-northeast-1", "uk-london-1"]
    severity: Literal["SEV1", "SEV2", "SEV3"]
    max_ack_minutes: int = Field(..., ge=1, le=1440)
    page_oncall: bool


class ScheduleGpuMaintenanceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster_id: str = Field(..., pattern=r"^CLU-[A-Z0-9]{4,8}$")
    node_count: int = Field(..., ge=1, le=512)
    window_utc: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z$")
    drain_timeout_sec: int = Field(..., ge=30, le=7200)
    allow_preemption: bool


class ComputeKvBudgetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_alias: str = Field(..., min_length=3, max_length=64)
    context_tokens: int = Field(..., ge=512, le=262144)
    concurrency: int = Field(..., ge=1, le=256)
    kv_dtype: Literal["bf16", "fp8_e4m3", "fp8_e5m2"]
    max_vram_gib: float = Field(..., gt=0.0, le=1024.0)


class RouteAlertEscalationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_code: str = Field(..., pattern=r"^ALT-\d{4,6}$")
    service_tier: Literal["tier0", "tier1", "tier2"]
    target_queue: Literal["infra-gpu", "ml-serving", "sec-ops", "storage-dr"]
    breach_count: int = Field(..., ge=0, le=10000)
    auto_mitigate: bool


class LookupIncidentSlaCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: Literal["lookup_incident_sla"]
    arguments: LookupIncidentSlaArgs


class ScheduleGpuMaintenanceCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: Literal["schedule_gpu_maintenance"]
    arguments: ScheduleGpuMaintenanceArgs


class ComputeKvBudgetCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: Literal["compute_kv_budget"]
    arguments: ComputeKvBudgetArgs


class RouteAlertEscalationCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: Literal["route_alert_escalation"]
    arguments: RouteAlertEscalationArgs


ToolCallPayload = Annotated[
    LookupIncidentSlaCall | ScheduleGpuMaintenanceCall | ComputeKvBudgetCall | RouteAlertEscalationCall,
    Field(discriminator="tool_name"),
]


class ExpectedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: Literal[
        "lookup_incident_sla",
        "schedule_gpu_maintenance",
        "compute_kv_budget",
        "route_alert_escalation",
    ]
    arguments: dict[str, Any]


# ---------------------------------------------------------------------------
# Dataset prompt records
# ---------------------------------------------------------------------------


class BenchmarkPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    mode: ExperimentMode
    context_bucket: ContextBucket
    bucket_index: int = Field(..., ge=0)
    seed: int
    target_tokens: int
    estimated_tokens: int
    shared_prefix_id: str | None = None
    shared_prefix_sha256: str | None = None
    prompt_sha256: str
    system_prompt: str
    user_prompt: str
    expected_tool_call: ExpectedToolCall


# ---------------------------------------------------------------------------
# Validation results
# ---------------------------------------------------------------------------


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    json_parsed: bool
    schema_compliant: bool
    exact_tool_match: bool
    exact_arg_match: bool
    hallucinated_field: bool
    truncated: bool
    stripped_empty_thought_wrapper: bool = False
    thinking_leak_detected: bool = False
    extracted_from_code_fence: bool = False
    parsed_tool_name: str | None = None
    hallucinated_fields: list[str] = Field(default_factory=list)
    mismatched_args: list[str] = Field(default_factory=list)
    validation_error: str | None = None


# ---------------------------------------------------------------------------
# Generation, environment, quantization, and measurement records
# ---------------------------------------------------------------------------


class SamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    max_tokens: int = 256
    max_model_len: int = 20480
    enable_thinking: bool = False
    determinism_disclaimer: str = (
        "temperature=0.0 and seed=42 reduce sampling variance but do not guarantee "
        "bit-exact GPU determinism across kernels, batching, or hardware."
    )


class QuantizationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    hf_commit_sha: str | None = None
    quant_format: QuantFormat
    kv_cache_dtype: KvCacheDtype
    quant_implementation: QuantImplementation
    config_json: dict[str, Any] | None = None
    quantize_config_json: dict[str, Any] | None = None
    calibration_metadata: dict[str, Any] | None = None


class EnvironmentManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    captured_at_utc: str = Field(default_factory=utc_now_iso)
    hostname: str
    os_platform: str
    python_version: str
    gpu_model: str
    gpu_architecture: str
    compute_capability: str | None = None
    vram_total_mib: float | None = None
    cuda_version: str | None = None
    driver_version: str | None = None
    torch_version: str | None = None
    vllm_version: str | None = None
    is_dry_run: bool = False


class RequestMeasurement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "3.0.0"
    experiment_id: str
    job_id: str
    run_index: int = Field(default=1, ge=1)
    timestamp_utc: str = Field(default_factory=utc_now_iso)
    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    hf_commit_sha: str | None = None
    hardware_target: str
    quant_format: QuantFormat
    quant_implementation: QuantImplementation
    kv_cache_dtype: KvCacheDtype
    mode: ExperimentMode
    prefix_caching_enabled: bool
    context_bucket: ContextBucket
    concurrency: int = Field(..., ge=1)
    prompt_id: str
    # Self-proving V3 dataset provenance (optional for V1/V2 backward compatibility)
    prompt_sha256: str | None = None
    shared_prefix_sha256: str | None = None
    dataset_seed: int | None = None
    dataset_version: str | None = None
    tier_order: TierOrder | None = None
    request_index: int = Field(..., ge=0)
    is_warmup: bool = False
    tier_start_ts: float | None = None
    tier_end_ts: float | None = None
    tier_wall_time_sec: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    error: str | None = None
    # Legacy v1 fields (kept optional for backward compatibility; v2 leaves allocated/reserved None
    # rather than aliasing a single nvidia-smi snapshot across PyTorch allocator metrics)
    gpu_mem_allocated_mib: float | None = None
    gpu_mem_reserved_mib: float | None = None
    gpu_mem_peak_mib: float | None = None
    # Honest v2 NVML background-sampled telemetry (100 ms interval per tier)
    nvml_peak_used_mib: float | None = None
    nvml_mean_used_mib: float | None = None
    nvml_sample_count: int | None = None
    # Parsed vLLM EngineCore startup telemetry
    vllm_loaded_weights_gib: float | None = None
    vllm_kv_cache_pool_gib: float | None = None
    vllm_gpu_kv_blocks: int | None = None
    vllm_mamba_cache_blocks: int | None = None
    raw_output: str = ""
    cleaned_output: str = ""
    validation: ValidationResult | None = None
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    is_dry_run: bool = False


class CellStatusRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    job_id: str
    run_index: int = Field(default=1, ge=1)
    tier_order: TierOrder | None = None
    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    hardware_target: str
    quant_format: QuantFormat
    quant_implementation: QuantImplementation
    kv_cache_dtype: KvCacheDtype
    outcome: CellOutcome
    started_at_utc: str
    finished_at_utc: str = Field(default_factory=utc_now_iso)
    wall_time_sec: float
    exact_error: str | None = None
    completed_tiers: list[str] = Field(default_factory=list)
    vllm_startup_telemetry: dict[str, Any] | None = None
    quantization_metadata: QuantizationMetadata | None = None
    environment: EnvironmentManifest | None = None
    is_dry_run: bool = False


class BootstrapCI(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estimate: float
    ci_low: float
    ci_high: float
    n_samples: int
    n_bootstrap: int = 2000


class ClusterBootstrapCI(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estimate: float
    ci_low: float
    ci_high: float
    n_replicates: int
    n_bootstrap: int = 2000


class ReplicateMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_index: int = Field(..., ge=1)
    tier_order: TierOrder | None = None
    n_success: int
    tier_wall_time_sec: float | None = None
    goodput_tok_per_sec: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    tpot_p50_ms: float | None = None


class TierSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    model_repo: str
    model_family: Literal["qwen3_8", "gemma_4"]
    hardware_target: str
    quant_format: QuantFormat
    quant_implementation: QuantImplementation
    kv_cache_dtype: KvCacheDtype
    mode: ExperimentMode
    context_bucket: ContextBucket
    concurrency: int
    workload_model: str = "closed_loop_fixed_concurrency_batching"
    run_indices: list[int] = Field(default_factory=lambda: [1])
    n_total: int
    n_success: int
    n_errors: int
    ttft_p50_ms: BootstrapCI | None = None
    ttft_p95_ms: BootstrapCI | None = None
    ttft_p99_ms: BootstrapCI | None = None
    tpot_p50_ms: BootstrapCI | None = None
    tpot_p95_ms: BootstrapCI | None = None
    tpot_p99_ms: BootstrapCI | None = None
    e2e_p50_ms: BootstrapCI | None = None
    e2e_p95_ms: BootstrapCI | None = None
    e2e_p99_ms: BootstrapCI | None = None
    p99_suppressed_reason: str | None = None
    # Explicit V3 separation of within-tier request-level CI vs replicate-level cluster bootstrap CI
    request_level_ci: dict[str, BootstrapCI | None] | None = None
    cluster_bootstrap_ci: dict[str, ClusterBootstrapCI | None] | None = None
    cluster_bootstrap_suppressed_reason: str | None = None
    replicate_metrics: list[ReplicateMetric] = Field(default_factory=list)
    replicate_goodput_spread_tok_s: float | None = None
    replicate_goodput_cv_pct: float | None = None
    tier_wall_time_sec: float | None = None
    goodput_tok_per_sec: float | None = None
    throughput_method: Literal["direct_wall_time_goodput", "legacy_littles_law_fallback"] = (
        "direct_wall_time_goodput"
    )
    output_throughput_tok_s: float | None = None
    request_throughput_req_s: float | None = None
    peak_gpu_mem_gib: float | None = None
    nvml_peak_used_gib: float | None = None
    nvml_mean_used_gib: float | None = None
    json_parse_rate: float | None = None
    schema_compliance_rate: float | None = None
    exact_tool_match_rate: float | None = None
    exact_arg_match_rate: float | None = None
    hallucinated_field_rate: float | None = None
    truncation_rate: float | None = None
    thinking_leak_rate: float | None = None
    exact_arg_delta_vs_bf16: float | None = None


class ResourceAccountingEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str = Field(default_factory=utc_now_iso)
    job_id: str
    runtime_type: str
    action: Literal["PREFLIGHT", "START", "COMPLETE", "FAILED", "TERMINATED", "DRY_RUN"]
    wall_minutes: float = 0.0
    cumulative_gpu_minutes: float = 0.0
    cu_balance_before: float | None = None
    cu_balance_after: float | None = None
    cu_consumed_observed: float | None = None
    active_runtimes_after: int = 0
    notes: str | None = None
