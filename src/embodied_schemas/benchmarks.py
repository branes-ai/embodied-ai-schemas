"""Benchmark result schemas for performance measurements.

Defines data structures for storing and querying benchmark results
from model execution on various hardware platforms.
"""

import math
from enum import Enum
from pydantic import BaseModel, Field, model_validator


class Verdict(str, Enum):
    """Verdict for a benchmark or analysis result."""

    PASS = "PASS"
    FAIL = "FAIL"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


class Confidence(str, Enum):
    """Confidence level in a result."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Backend(str, Enum):
    """The compute backend a benchmark ran on.

    The kind of API, as MTL5's build options name them (`MTL5_WITH_CUDA`, ...):
    a vendor's library under a backend (cuBLAS, MPS, rocBLAS) is recorded in
    `BenchmarkConditions.runtime_version`, not here.
    """

    CPU = "cpu"
    CUDA = "cuda"
    HIP = "hip"
    METAL = "metal"
    VULKAN = "vulkan"
    KPU = "kpu"


class MemorySpace(str, Enum):
    """Where a benchmark's operands live, and so what its time includes.

    The four spaces of MTL5's `mtl5_bench` accel entries.
    """

    HOST = "host"
    """Host memory, the host path."""
    DEVICE = "device"
    """Device memory: the device operation only."""
    SHARED = "shared"
    """Shared (managed or unified) memory: the device operation, with any page migration."""
    COPY = "copy"
    """Host memory, copied to the device and back inside the timed region."""


class PowerSource(str, Enum):
    """The instrument an energy or power number was read from."""

    INA3221 = "ina3221"
    """On-module INA3221 monitors (Jetson)."""
    INA232 = "ina232"
    """An INA232 monitor on the board's supply input (Arduino Ventuno Q)."""
    RAPL = "rapl"
    """Intel RAPL, or AMD's equivalent through the same interface."""
    POWERMETRICS = "powermetrics"
    """macOS powermetrics."""
    EXTERNAL_METER = "external_meter"
    """An external USB-C or DC power meter on the board's supply."""
    ESTIMATE = "estimate"
    """A model's estimate, not a measurement."""


class PowerScope(str, Enum):
    """What part of the machine a power number covers."""

    BOARD = "board"
    """The whole board, at its supply."""
    MODULE = "module"
    """A system-on-module's input rail."""
    PACKAGE = "package"
    """A processor package (CPU, or SoC) only."""
    RAIL = "rail"
    """One named rail, such as a GPU or CPU rail; `PowerMetrics.rail` names it."""


class Server(str, Enum):
    """The resource that executes a workload's bottleneck operator."""

    CPU = "cpu"
    """The FP and vector pipes of all of the machine's CPU cores, whatever number the run
    used: scalar and SIMD floating point execute on the same pipes."""
    MATRIX = "matrix"
    """The CPU's matrix units, separate from its cores' pipes: Apple's AMX (one per CPU
    cluster), Arm SME, Intel AMX. A run that uses them, such as Accelerate's BLAS on
    Apple silicon, has them as its server, with their own peak."""
    GPU = "gpu"
    """The GPU."""
    NPU = "npu"
    """A neural processing unit."""
    KPU = "kpu"
    """A knowledge processing unit (domain-flow array)."""


class UtilizationSource(str, Enum):
    """Where a utilization number was read from."""

    PROCESS_CPU_TIME = "process_cpu_time"
    """The process's CPU time (user and system) over the timed window."""
    DRM_FDINFO = "drm_fdinfo"
    """The process's GPU engine time in its DRM file's fdinfo (drm-engine-*), Linux."""
    KGSL_GPUBUSY = "kgsl_gpubusy"
    """The Qualcomm KGSL driver's busy and total counters (gpubusy), device-wide."""
    TEGRA_GPU_LOAD = "tegra_gpu_load"
    """The Jetson GPU's load in sysfs, sampled, device-wide."""
    POWERMETRICS = "powermetrics"
    """macOS powermetrics: the GPU's active residency, sampled, device-wide."""
    COUNTERS = "counters"
    """The device's own busy counters, read by the workload."""
    GPU_TIMESTAMPS = "gpu_timestamps"
    """The GPU's timestamps before and after each of the workload's own dispatches, summed
    (MTL5's Vulkan profile, for one): busy_s is the time the GPU spent in them, and
    `busy_by_kernel` splits it by kernel."""
    ESTIMATE = "estimate"
    """A model's estimate, not a measurement."""


class LatencyMetrics(BaseModel):
    """Latency measurement results."""

    mean_ms: float = Field(..., description="Mean latency in milliseconds")
    std_ms: float | None = Field(default=None, description="Standard deviation in ms")
    min_ms: float | None = Field(default=None, description="Minimum latency in ms")
    max_ms: float | None = Field(default=None, description="Maximum latency in ms")
    p50_ms: float | None = Field(default=None, description="50th percentile (median) in ms")
    p90_ms: float | None = Field(default=None, description="90th percentile in ms")
    p95_ms: float | None = Field(default=None, description="95th percentile in ms")
    p99_ms: float | None = Field(default=None, description="99th percentile in ms")


class ThroughputMetrics(BaseModel):
    """Throughput measurement results."""

    fps: float = Field(..., description="Frames per second")
    samples_per_second: float | None = Field(
        default=None, description="Samples processed per second"
    )
    tokens_per_second: float | None = Field(
        default=None, description="Tokens per second (for LLMs)"
    )
    batch_size: int = Field(1, description="Batch size used for measurement")


class PowerMetrics(BaseModel):
    """Power consumption measurements."""

    mean_watts: float = Field(..., description="Mean power consumption in watts")
    peak_watts: float | None = Field(default=None, description="Peak power consumption in watts")
    idle_watts: float | None = Field(default=None, description="Idle power consumption in watts")
    energy_per_inference_mj: float | None = Field(
        default=None, description="Energy per inference in millijoules"
    )
    energy_per_token_mj: float | None = Field(
        default=None, description="Energy per token in millijoules (for LLMs)"
    )
    source: PowerSource | None = Field(
        default=None, description="The instrument the power was read from"
    )
    scope: PowerScope | None = Field(
        default=None, description="What part of the machine the power covers"
    )
    rail: str | None = Field(
        default=None, description="The rail measured, when scope is rail: VDD_GPU_SOC, ..."
    )
    idle_subtracted: bool | None = Field(
        default=None,
        description="Whether energy_per_inference_mj has the idle power subtracted",
    )


class MemoryMetrics(BaseModel):
    """Memory usage measurements."""

    model_mb: float = Field(..., description="Model size in memory in MB")
    peak_mb: float | None = Field(default=None, description="Peak memory usage in MB")
    allocated_mb: float | None = Field(default=None, description="Allocated memory in MB")
    reserved_mb: float | None = Field(default=None, description="Reserved memory in MB")
    gpu_utilization_percent: float | None = Field(
        default=None, description="GPU utilization percentage"
    )


class ThermalMetrics(BaseModel):
    """Thermal measurements."""

    start_temp_c: float | None = Field(default=None, description="Starting temperature in Celsius")
    end_temp_c: float | None = Field(default=None, description="Ending temperature in Celsius")
    peak_temp_c: float | None = Field(default=None, description="Peak temperature in Celsius")
    throttled: bool = Field(False, description="Whether thermal throttling occurred")
    throttle_time_percent: float | None = Field(
        default=None, description="Percentage of time spent throttled"
    )


class AccuracyMetrics(BaseModel):
    """Accuracy verification results."""

    dataset: str = Field(..., description="Dataset used for verification")
    samples: int | None = Field(default=None, description="Number of samples evaluated")
    map_50: float | None = Field(default=None, description="mAP@0.5")
    map_50_95: float | None = Field(default=None, description="mAP@0.5:0.95")
    expected_map_50: float | None = Field(default=None, description="Expected mAP@0.5")
    accuracy_delta: float | None = Field(default=None, description="Delta from expected accuracy")
    within_tolerance: bool | None = Field(
        default=None, description="Whether accuracy is within acceptable tolerance"
    )


class PrecisionMetrics(BaseModel):
    """Error of a result against a reference computed in a higher precision.

    For a numerical workload run in one number format: the error of its
    output against the same computation in a wider format (for example f32
    against double-double). For a quantized model: the agreement of its
    output with the same model in F32. `AccuracyMetrics` is the dataset
    accuracy of a model; this is the numerical error of one run.
    """

    number_format: str = Field(
        ..., description="Format the result was computed in: f64, f32, f16, bf16, posit32, Q4_K"
    )
    reference_format: str = Field(
        ..., description="Format of the reference: f128, double-double, f64, F32 model"
    )
    max_abs_error: float | None = Field(default=None, description="Largest absolute error")
    max_rel_error: float | None = Field(
        default=None, description="Largest relative error, normwise or elementwise as `norm` says"
    )
    rms_rel_error: float | None = Field(default=None, description="Root-mean-square relative error")
    norm: str | None = Field(
        default=None, description="How the errors are measured: elementwise, frobenius, inf, ..."
    )
    cosine_similarity: float | None = Field(
        default=None,
        description="Cosine similarity of the output with the reference's (embeddings)",
    )
    kl_divergence: float | None = Field(
        default=None,
        description="KL divergence of the reference's output distribution from this one's",
    )
    tolerance: float | None = Field(default=None, description="The workload's accuracy target")
    within_tolerance: bool | None = Field(
        default=None, description="Whether the error is within the tolerance"
    )

    model_config = {"extra": "forbid"}


class UtilizationMetrics(BaseModel):
    """What a throughput, utilization and efficiency (XUE) analysis needs from one run.

    The server is the resource that executes the workload's bottleneck
    operator, such as the FMA units of the CPU or the GPU. Over the timed
    window, X = work_per_update times the updates, divided by window_s, and
    U = busy_s / (window_s * server_units). The efficiency E = X / the
    server's peak throughput at 100% utilization; the peak is a property of
    the hardware, not of the run, so it is not recorded here.
    """

    operator: str = Field(..., description="The bottleneck operator: fma, mac, ...")
    work_per_update: float = Field(
        ..., ge=0, description="The operator's work in one update, in flops (an FMA counts two)"
    )
    server: Server = Field(..., description="The resource that executes the operator")
    server_units: int | None = Field(
        default=None,
        ge=1,
        description="Units of the server the busy time is counted in: the machine's CPU cores, "
        "required for a CPU; its matrix units, required for a matrix server; 1 for any other "
        "server when not given",
    )
    window_s: float = Field(..., gt=0, description="The timed window, in seconds")
    busy_s: float = Field(
        ..., ge=0, description="Busy time of the server over the window, in unit-seconds"
    )
    utilization: float = Field(
        ...,
        ge=0,
        description="U = busy_s / (window_s * server_units), to a relative 1e-6: a sampled "
        "source gives busy_s as its mean busy fraction times window_s. Nominally at most 1, "
        "but stored as read",
    )
    source: UtilizationSource = Field(..., description="Where the busy time was read from")
    busy_by_kernel: dict[str, float] | None = Field(
        default=None,
        description="The busy time split by the kernel that ran (a shader, or a library "
        "routine such as sgemm), in unit-seconds over the window. The parts sum to at most "
        "busy_s, and to busy_s itself (to a relative 1e-6) for gpu_timestamps, which times "
        "only these kernels",
    )

    # Every measurement is finite: an infinite busy time would make the quotient
    # infinite too, and pass the check below against any utilization.
    model_config = {"extra": "forbid", "allow_inf_nan": False}

    @model_validator(mode="after")
    def _units_and_quotient(self) -> "UtilizationMetrics":
        if self.server_units is None:
            if self.server is Server.CPU:
                # A CPU's server is all of the machine's cores: a default of one
                # would let a 1-core run on 12 cores claim U = 100%.
                raise ValueError("server_units is required for a CPU: the machine's cores")
            if self.server is Server.MATRIX:
                # Likewise all of its matrix units: an M2 has two, one per cluster.
                raise ValueError("server_units is required for a matrix server: its units")
            self.server_units = 1
        capacity = self.window_s * self.server_units
        quotient = self.busy_s / capacity
        # Finite inputs can still overflow here (busy 1e308 over a window of 1e-308),
        # and an infinite quotient would pass the comparison below.
        if not (math.isfinite(capacity) and math.isfinite(quotient)):
            raise ValueError(
                "busy_s / (window_s * server_units) overflows: %r / %r" % (self.busy_s, capacity)
            )
        # Relative 1e-6, as the field says, at any size: a zero quotient takes a
        # zero utilization exactly (the producers compute U from the same division).
        if abs(self.utilization - quotient) > 1e-6 * quotient:
            raise ValueError(
                "utilization %r is not busy_s / (window_s * server_units) = %r"
                % (self.utilization, quotient)
            )
        if self.busy_by_kernel is not None:
            for kernel, busy in self.busy_by_kernel.items():
                if not kernel:
                    raise ValueError("busy_by_kernel: a kernel needs a name")
                if busy < 0:
                    raise ValueError("busy_by_kernel[%r] is negative: %r" % (kernel, busy))
            try:
                total = math.fsum(self.busy_by_kernel.values())
            except OverflowError:
                # Finite parts can still sum past the float range (1e308 twice).
                raise ValueError("busy_by_kernel's parts sum past the float range") from None
            if total > self.busy_s * (1 + 1e-6):
                raise ValueError(
                    "busy_by_kernel sums to %r, more than busy_s %r" % (total, self.busy_s)
                )
            if (
                self.source is UtilizationSource.GPU_TIMESTAMPS
                and abs(total - self.busy_s) > 1e-6 * self.busy_s
            ):
                raise ValueError(
                    "gpu_timestamps times only its kernels: busy_by_kernel sums to %r, not busy_s %r"
                    % (total, self.busy_s)
                )
        return self


class BenchmarkConditions(BaseModel):
    """Conditions under which benchmark was run."""

    power_mode: str | None = Field(
        default=None, description="Power mode used: 10W, 15W, MAX-N, etc."
    )
    batch_size: int = Field(1, description="Batch size")
    input_shape: list[int] | None = Field(default=None, description="Input shape used")
    warmup_iterations: int = Field(50, description="Number of warmup iterations")
    test_iterations: int = Field(1000, description="Number of test iterations")
    ambient_temp_c: float | None = Field(default=None, description="Ambient temperature in Celsius")
    cooling: str | None = Field(default=None, description="Cooling method: passive, active, liquid")
    os_version: str | None = Field(default=None, description="Operating system version")
    driver_version: str | None = Field(default=None, description="GPU/NPU driver version")
    runtime_version: str | None = Field(default=None, description="Inference runtime version")
    backend: Backend | None = Field(
        default=None, description="Compute backend the benchmark ran on"
    )
    memory_space: MemorySpace | None = Field(
        default=None, description="Where the operands live, and so what the time includes"
    )
    parameters: dict[str, int | float | str] | None = Field(
        default=None,
        description="The workload's size parameters, by name: horizon, d_model, seq_len, ...",
    )
    compiler: str | None = Field(
        default=None, description="Compiler and version: gcc 13.3, clang 18.1"
    )
    compiler_flags: str | None = Field(default=None, description="Compiler flags of the build")
    threads: int | None = Field(default=None, description="Number of host threads used")
    cpu_governor: str | None = Field(default=None, description="CPU frequency governor")
    clocks: str | None = Field(
        default=None, description="Clock settings: fixed CPU, GPU and memory clocks, if any"
    )


class Reproducibility(BaseModel):
    """Information for reproducing the benchmark."""

    script: str | None = Field(default=None, description="Script path or command")
    commit: str | None = Field(default=None, description="Git commit hash")
    repository: str | None = Field(default=None, description="Repository URL")
    container_image: str | None = Field(default=None, description="Container image used")
    environment_file: str | None = Field(default=None, description="Environment file path")
    dependencies: dict[str, str] | None = Field(
        default=None,
        description="Libraries measured, each with its commit or version: {'mtl5': '89c5920'}",
    )


class BenchmarkResult(BaseModel):
    """Complete benchmark result entry."""

    # Identity
    id: str = Field(..., description="Unique benchmark ID")
    model_id: str = Field(
        ...,
        description="Model ID from model catalog, or the workload's ID for an operator workload",
    )
    hardware_id: str = Field(..., description="Hardware ID from hardware catalog")
    variant: str = Field(
        ..., description="Model variant or number format: fp32, fp16, int8, Q4_K, etc."
    )

    # Conditions
    conditions: BenchmarkConditions = Field(..., description="Benchmark conditions")

    # Results
    latency: LatencyMetrics | None = Field(default=None, description="Latency measurements")
    throughput: ThroughputMetrics | None = Field(
        default=None, description="Throughput measurements"
    )
    power: PowerMetrics | None = Field(default=None, description="Power measurements")
    memory: MemoryMetrics | None = Field(default=None, description="Memory measurements")
    thermal: ThermalMetrics | None = Field(default=None, description="Thermal measurements")
    accuracy: AccuracyMetrics | None = Field(default=None, description="Accuracy verification")
    precision: PrecisionMetrics | None = Field(
        default=None, description="Numerical error against a higher-precision reference"
    )
    utilization: UtilizationMetrics | None = Field(
        default=None, description="The bottleneck operator's work and its server's busy time (XUE)"
    )

    # Verdict (for use case matching)
    verdict: Verdict | None = Field(
        default=None, description="Overall verdict against requirements"
    )
    confidence: Confidence = Field(Confidence.HIGH, description="Confidence in the results")
    summary: str | None = Field(default=None, description="One-line summary of the result")
    suggestion: str | None = Field(default=None, description="Suggestion if verdict is not PASS")

    # Reproducibility
    reproducibility: Reproducibility | None = Field(
        default=None, description="Reproducibility information"
    )

    # Metadata
    timestamp: str = Field(..., description="Benchmark timestamp (ISO 8601)")
    benchmark_version: str = Field("1.0.0", description="Benchmark harness version")
    notes: str | None = Field(default=None, description="Additional notes")

    model_config = {"extra": "forbid"}


class AnalysisResult(BaseModel):
    """Result from an analysis tool (estimated, not measured).

    Used for tool outputs before actual benchmarking.
    """

    # What was analyzed
    model_id: str = Field(..., description="Model ID")
    hardware_id: str = Field(..., description="Hardware ID")
    variant: str | None = Field(default=None, description="Model variant if applicable")

    # Verdict
    verdict: Verdict = Field(..., description="Analysis verdict")
    confidence: Confidence = Field(..., description="Confidence in the analysis")
    summary: str = Field(..., description="One-line summary")

    # Metric (the specific thing analyzed)
    metric: str = Field(..., description="Metric name: latency, power, memory, etc.")
    measured: float | None = Field(default=None, description="Measured or estimated value")
    required: float | None = Field(default=None, description="Required value (from use case)")
    unit: str = Field(..., description="Unit: ms, watts, mb, etc.")
    margin: str | None = Field(
        default=None, description="Margin from requirement: +35.7%, -10.2%, etc."
    )

    # Evidence
    evidence: str | None = Field(default=None, description="How this was determined")

    # Next steps
    suggestion: str | None = Field(default=None, description="Actionable suggestion if not PASS")

    model_config = {"extra": "forbid"}
