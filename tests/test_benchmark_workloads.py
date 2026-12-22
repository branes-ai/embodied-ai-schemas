"""Operator-workload results in BenchmarkResult (0.39.0).

embodied-ai-workloads measures linear algebra workloads (state estimation,
MPC, a transformer stage) on each machine, backend and memory space, and
writes one BenchmarkResult per run. These tests pin the fields it needs:
the backend and memory space as enums, the workload's size parameters, the
error against a higher-precision reference, the source of a power number,
and the commits of the libraries measured.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from embodied_schemas import (
    Backend,
    BenchmarkConditions,
    BenchmarkResult,
    LatencyMetrics,
    MemorySpace,
    PowerMetrics,
    PowerScope,
    PowerSource,
    PrecisionMetrics,
    Reproducibility,
    Server,
    UtilizationMetrics,
    UtilizationSource,
)


def _workload_result() -> BenchmarkResult:
    return BenchmarkResult(
        id="ekf15/jetson/cuda/shared/f32/2026-12-12T10-00-00Z",
        model_id="ekf15",
        hardware_id="nvidia_jetson_orin_nano_8gb",
        variant="f32",
        conditions=BenchmarkConditions(
            power_mode="25W",
            warmup_iterations=100,
            test_iterations=10000,
            backend=Backend.CUDA,
            memory_space=MemorySpace.SHARED,
            parameters={"states": 15, "measurements": 6, "rate_hz": 400.0},
            compiler="gcc 13.3",
            compiler_flags="-O3 -march=native",
            threads=1,
            cpu_governor="performance",
        ),
        latency=LatencyMetrics(mean_ms=0.12, p50_ms=0.11, p90_ms=0.14, p99_ms=0.2, max_ms=0.9),
        power=PowerMetrics(
            mean_watts=6.1,
            idle_watts=4.0,
            energy_per_inference_mj=5.2,
            source=PowerSource.INA3221,
            scope=PowerScope.MODULE,
            idle_subtracted=True,
        ),
        precision=PrecisionMetrics(
            number_format="f32",
            reference_format="double-double",
            max_rel_error=3.1e-6,
            norm="elementwise",
            tolerance=1e-4,
            within_tolerance=True,
        ),
        reproducibility=Reproducibility(
            script="ew-run ekf15 --backend cuda --space shared",
            commit="9970a8e",
            repository="https://github.com/branes-ai/embodied-ai-workloads",
            dependencies={"mtl5": "f7fe667d", "synapse": "0123abcd"},
        ),
        timestamp="2026-12-12T10:00:00Z",
    )


def test_workload_result_round_trips_through_json():
    result = _workload_result()
    again = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert again == result
    assert again.conditions.backend is Backend.CUDA
    assert again.conditions.memory_space is MemorySpace.SHARED
    assert again.conditions.parameters == {"states": 15, "measurements": 6, "rate_hz": 400.0}
    assert again.power.source is PowerSource.INA3221
    assert again.precision.reference_format == "double-double"
    assert again.reproducibility.dependencies["mtl5"] == "f7fe667d"


def test_enums_serialize_as_their_values():
    data = _workload_result().model_dump(mode="json")
    assert data["conditions"]["backend"] == "cuda"
    assert data["conditions"]["memory_space"] == "shared"
    assert data["power"]["source"] == "ina3221"
    assert data["power"]["scope"] == "module"


@pytest.mark.parametrize("space", ["host", "device", "shared", "copy"])
def test_memory_spaces_are_mtl5s_four(space):
    assert BenchmarkConditions(memory_space=space).memory_space.value == space


def test_unknown_backend_and_space_are_rejected():
    with pytest.raises(ValidationError):
        BenchmarkConditions(backend="opencl")
    with pytest.raises(ValidationError):
        BenchmarkConditions(memory_space="pinned")


def test_precision_needs_both_formats_and_forbids_extras():
    with pytest.raises(ValidationError):
        PrecisionMetrics(number_format="f32")
    with pytest.raises(ValidationError):
        PrecisionMetrics(number_format="f32", reference_format="f64", ulps=3)


def test_quantized_model_precision():
    p = PrecisionMetrics(
        number_format="Q4_K", reference_format="F32 model", cosine_similarity=0.997
    )
    assert p.kl_divergence is None


def test_new_fields_are_optional():
    """A pre-0.39 result, with none of the new fields, still validates."""
    result = BenchmarkResult(
        id="bench_001",
        model_id="yolov8s",
        hardware_id="jetson_nano",
        variant="fp16",
        conditions=BenchmarkConditions(),
        latency=LatencyMetrics(mean_ms=45.2),
        power=PowerMetrics(mean_watts=10.0),
        timestamp="2024-12-01T12:00:00Z",
    )
    assert result.precision is None
    assert result.conditions.backend is None
    assert result.power.source is None


def test_ina232_board_power():
    p = PowerMetrics(mean_watts=12.0, source="ina232", scope="board")
    assert p.source is PowerSource.INA232 and p.scope is PowerScope.BOARD


def _utilization(**over) -> UtilizationMetrics:
    fields = dict(
        operator="fma",
        work_per_update=2 * 512**3,
        server=Server.CPU,
        server_units=12,
        window_s=10.0,
        busy_s=118.0,
        utilization=118.0 / (10.0 * 12),
        source=UtilizationSource.PROCESS_CPU_TIME,
    )
    fields.update(over)
    return UtilizationMetrics(**fields)


def test_utilization_round_trips_and_serializes_enums_as_values():
    """A run records its bottleneck operator's work and its server's busy time (0.45.0)."""
    result = _workload_result()
    result.utilization = _utilization()
    data = json.loads(result.model_dump_json())
    assert data["utilization"]["server"] == "cpu"
    assert data["utilization"]["source"] == "process_cpu_time"
    again = BenchmarkResult.model_validate(data)
    assert again.utilization == result.utilization


def test_gpu_utilization_from_the_drivers_counters():
    u = _utilization(
        server=Server.GPU,
        server_units=1,
        busy_s=9.5,
        utilization=0.95,
        source=UtilizationSource.DRM_FDINFO,
    )
    assert u.server_units == 1 and u.source is UtilizationSource.DRM_FDINFO


def test_a_gpu_counts_one_unit_by_default_and_a_cpu_must_name_its_cores():
    u = UtilizationMetrics(
        operator="fma",
        work_per_update=1.0,
        server=Server.GPU,
        window_s=10.0,
        busy_s=9.5,
        utilization=0.95,
        source=UtilizationSource.KGSL_GPUBUSY,
    )
    assert u.server_units == 1
    # A 1-core run on a 12-core machine must not claim U = 100% by leaving the cores out.
    with pytest.raises(ValidationError, match="server_units is required for a CPU"):
        UtilizationMetrics(
            operator="fma",
            work_per_update=1.0,
            server=Server.CPU,
            window_s=10.0,
            busy_s=10.0,
            utilization=1.0,
            source=UtilizationSource.PROCESS_CPU_TIME,
        )


def test_a_matrix_server_must_name_its_units():
    """Apple's AMX units are a server of their own, beside the cores' pipes (0.49.0)."""
    u = _utilization(server=Server.MATRIX, server_units=2, busy_s=10.0, utilization=0.5)
    assert u.server is Server.MATRIX and u.server_units == 2
    assert json.loads(u.model_dump_json())["server"] == "matrix"
    with pytest.raises(ValidationError, match="server_units is required for a matrix server"):
        UtilizationMetrics(
            operator="fma",
            work_per_update=1.0,
            server=Server.MATRIX,
            window_s=10.0,
            busy_s=10.0,
            utilization=1.0,
            source=UtilizationSource.PROCESS_CPU_TIME,
        )


def test_utilization_must_be_the_quotient_of_its_inputs():
    with pytest.raises(ValidationError, match="is not busy_s"):
        _utilization(utilization=0.2)  # 118 / (10 * 12) = 0.983
    # A sampled reading stores busy_s as its fraction times the window: within 1e-6.
    _utilization(utilization=118.0 / 120.0 * (1 + 5e-7))


@pytest.mark.parametrize(
    "bad",
    [
        dict(work_per_update=-1.0),
        dict(window_s=0.0),
        dict(busy_s=-0.1, utilization=-0.1 / 120),
        dict(utilization=-0.01, busy_s=-1.2),
        dict(server_units=0),
        dict(server="dsp"),
        dict(source="guess"),
    ],
)
def test_utilization_rejects_impossible_values(bad):
    with pytest.raises(ValidationError):
        _utilization(**bad)


def test_utilization_forbids_extras_and_needs_its_measurements():
    with pytest.raises(ValidationError):
        _utilization(efficiency=0.5)  # E needs the hardware's peak: not a run's field
    with pytest.raises(ValidationError):
        UtilizationMetrics(
            operator="fma",
            work_per_update=1.0,
            server=Server.GPU,
            window_s=1.0,
            utilization=0.5,
            source=UtilizationSource.COUNTERS,
        )


def test_a_result_without_utilization_still_validates():
    assert _workload_result().utilization is None


@pytest.mark.parametrize("field", ["work_per_update", "window_s", "busy_s", "utilization"])
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_utilization_measurements_must_be_finite(field, value):
    # An infinite busy time made the quotient infinite, and inf > inf let any
    # utilization through.
    gpu = dict(server=Server.GPU, server_units=None, window_s=10.0, busy_s=9.0, utilization=0.9)
    _utilization(**gpu)  # valid as it is
    gpu[field] = value
    if field == "busy_s":
        gpu["utilization"] = 0.0
    with pytest.raises(ValidationError):
        _utilization(**gpu)


def test_the_utilization_tolerance_is_relative_below_one_too():
    # 1e-6 * max(1, quotient) was an absolute 1e-6 below 1: at a quotient of 0.001
    # it accepted 0.0010009, 900 times the stated relative tolerance.
    gpu = dict(server=Server.GPU, server_units=None, window_s=10.0, busy_s=0.01)
    _utilization(utilization=0.001 * (1 + 5e-7), **gpu)
    with pytest.raises(ValidationError):
        _utilization(utilization=0.0010009, **gpu)
    _utilization(**dict(gpu, busy_s=0.0), utilization=0.0)
    with pytest.raises(ValidationError):  # an absolute floor let 1e-12 through
        _utilization(**dict(gpu, busy_s=0.0), utilization=1e-12)


@pytest.mark.parametrize(
    "window_s, busy_s", [(1e-308, 1e308), (1e308, 1e308)]  # quotient, then capacity, overflow
)
def test_utilization_rejects_an_overflowing_quotient(window_s, busy_s):
    with pytest.raises(ValidationError, match="overflows"):
        _utilization(
            server=Server.GPU,
            server_units=None if window_s < 1 else 12,
            window_s=window_s,
            busy_s=busy_s,
            utilization=0.0,
        )


def _gpu_timestamps(**over):
    fields = dict(
        server=Server.GPU,
        server_units=1,
        busy_s=6.0,
        utilization=0.6,
        source=UtilizationSource.GPU_TIMESTAMPS,
        busy_by_kernel={"sblockgemm": 4.5, "srownorm": 1.0, "sepilogue": 0.5},
    )
    fields.update(over)
    return _utilization(**fields)


def test_gpu_timestamps_split_the_busy_time_by_kernel_and_round_trip():
    """A GPU run's own timestamps give its busy time, kernel by kernel (0.71.0)."""
    result = _workload_result()
    result.utilization = _gpu_timestamps()
    data = json.loads(result.model_dump_json())
    assert data["utilization"]["source"] == "gpu_timestamps"
    assert data["utilization"]["busy_by_kernel"]["sblockgemm"] == 4.5
    again = BenchmarkResult.model_validate(data)
    assert again.utilization == result.utilization


def test_gpu_timestamps_busy_time_is_its_kernels_sum():
    # The timestamps time only the kernels, so the parts are the whole.
    with pytest.raises(ValidationError, match="sums to 5.5, not busy_s 6.0"):
        _gpu_timestamps(busy_by_kernel={"sblockgemm": 4.5, "srownorm": 1.0})
    _gpu_timestamps(busy_by_kernel={"sblockgemm": 4.5, "srownorm": 1.0, "sepilogue": 0.5 + 1e-7})


def test_a_split_from_another_source_may_cover_part_of_the_busy_time():
    # The driver's counters see more than the workload's kernels: the split is a part.
    u = _utilization(
        server=Server.GPU,
        server_units=1,
        busy_s=9.5,
        utilization=0.95,
        source=UtilizationSource.KGSL_GPUBUSY,
        busy_by_kernel={"sgemm": 7.0},
    )
    assert u.busy_by_kernel == {"sgemm": 7.0}
    with pytest.raises(ValidationError, match="more than busy_s"):
        _utilization(
            server=Server.GPU,
            server_units=1,
            busy_s=9.5,
            utilization=0.95,
            source=UtilizationSource.KGSL_GPUBUSY,
            busy_by_kernel={"sgemm": 7.0, "srownorm": 3.0},
        )


@pytest.mark.parametrize(
    "split, message",
    [
        ({"sgemm": -1.0, "srownorm": 7.0}, "is negative"),
        ({"": 6.0}, "needs a name"),
        ({"sgemm": float("nan")}, "finite"),
        ({"sgemm": float("inf")}, "finite"),
        ({"sgemm": 1e308, "srownorm": 1e308}, "past the float range"),
    ],
)
def test_busy_by_kernel_rejects_impossible_parts(split, message):
    with pytest.raises(ValidationError, match=message):
        _gpu_timestamps(busy_by_kernel=split)


def test_a_utilization_without_a_split_still_validates():
    assert _utilization().busy_by_kernel is None
