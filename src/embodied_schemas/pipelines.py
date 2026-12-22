"""Pipeline schemas: a robot's autonomy pipeline, stage by stage at its loop rates.

A ``PipelineEntry`` (catalog data, ``data/pipelines/``) defines a pipeline: its stages, each
stage's rate and size, and the workload that measures it. Producers and consumers of
pipeline numbers share these names and rates: embodied-ai-workloads publishes each stage's
latency and energy, and mission-capability's energy and endurance model reads them.

A ``PipelineResult`` records one machine's pipeline in one placement: each measured stage's
latency against its deadline, its compute time per second and its power at the mission rate,
and the ``BenchmarkResult`` ids it is composed from. A result is either composed from each
stage's stand-alone runs, or measured with all stages running at once (``PipelineMethod``).

The derived numbers are computed, not stored, so they cannot disagree with the inputs:

- a stage's deadline is its period, 1000 / rate ms, and it meets it when its p99 is within it;
- a stage's budget is its share of that period, share x deadline ms: on a machine that runs
  the whole pipeline, the time its compute may take each period;
- its compute time per second is its mean latency times its rate, in ms per second;
- its power at the mission rate is its energy per update above idle times its rate, in W.
"""

from __future__ import annotations

import math
from enum import Enum

from pydantic import BaseModel, Field, computed_field, model_validator

from embodied_schemas.benchmarks import (
    Backend,
    LatencyMetrics,
    PowerMetrics,
    PowerScope,
    PowerSource,
    Reproducibility,
)

STAGE_KEY_PATTERN = r"^[a-z][a-z0-9_]*$"


class StageCoverage(str, Enum):
    """Whether a stage of a pipeline definition has a workload that measures it."""

    MEASURED = "measured"  # a workload measures it; results carry its numbers
    PLANNED = "planned"  # a workload will measure it, not yet
    NOT_COVERED = "not_covered"  # not measured by a workload (not linear algebra, say)


class StagePlacement(str, Enum):
    """Where a stage runs: the host CPU, or a device backend (with its host glue)."""

    CPU = "cpu"
    DEVICE = "device"


class PipelinePlacement(str, Enum):
    """How a pipeline result places its stages."""

    CPU = "cpu"  # every stage on the CPU
    DEVICE = "device"  # every stage on a device backend, but those in cpu_fallback
    BEST_PER_STAGE = "best_per_stage"  # each stage where it does best, by picked_by
    MIXED = "mixed"  # any other assignment, as a concurrent run was configured


class PipelineMethod(str, Enum):
    """How a pipeline result was obtained."""

    COMPOSED = "composed"  # from each stage's stand-alone results
    CONCURRENT = "concurrent"  # all stages run at their rates at once


class PickCriterion(str, Enum):
    """What a composed result picked each stage's run by."""

    LATENCY = "latency"  # the run of least median latency
    ENERGY = "energy"  # the run of least energy per update


def _deadline_ms(rate_hz: float | None) -> float | None:
    return None if rate_hz is None else 1000.0 / rate_hz


class PipelineStage(BaseModel):
    """One stage of a pipeline definition."""

    key: str = Field(
        ..., pattern=STAGE_KEY_PATTERN, description="The stage's id within its pipeline: imu, vio"
    )
    name: str = Field(..., description="Human-readable name: IMU propagation and update")
    rate_hz: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="The rate the stage runs at, and is measured and checked at, in Hz",
    )
    rate_range_hz: tuple[float, float] | None = Field(
        default=None,
        description="The range of rates the stage may run at, in Hz, for a stage given as a "
        "range (detection at 10-30 Hz); rate_hz, if given too, lies in it",
    )
    coverage: StageCoverage = Field(..., description="Whether a workload measures the stage")
    workload: str | None = Field(
        default=None,
        description="The BenchmarkResult model_id of the workload that measures the stage",
    )
    parameters: dict[str, int | float | str] | None = Field(
        default=None,
        description="The stage's size, as the workload's BenchmarkConditions.parameters: "
        "a run is the stage's when its parameters include these",
    )
    size: str | None = Field(default=None, description="The stage's size in words")
    share: float | None = Field(
        default=None,
        gt=0,
        le=1,
        allow_inf_nan=False,
        description="The fraction of the stage's period its compute may take on a machine "
        "that runs the whole pipeline, the rest going to the other stages: its budget is "
        "share x deadline_ms. A stage at share s keeps the machine busy s of the time, at "
        "any rate. None when the pipeline does not divide the machine",
    )
    note: str | None = Field(
        default=None, description="Where a stage not measured yet will come from, or other notes"
    )

    @model_validator(mode="after")
    def _check(self) -> "PipelineStage":
        if self.rate_hz is None and self.rate_range_hz is None:
            raise ValueError(f"stage {self.key!r} needs rate_hz or rate_range_hz")
        if self.rate_range_hz is not None:
            lo, hi = self.rate_range_hz
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
                raise ValueError(
                    f"stage {self.key!r}: rate_range_hz must be 0 < low <= high, got {lo}, {hi}"
                )
            if self.rate_hz is not None and not lo <= self.rate_hz <= hi:
                raise ValueError(
                    f"stage {self.key!r}: rate_hz {self.rate_hz} is outside rate_range_hz "
                    f"{lo}-{hi}"
                )
        if self.coverage == StageCoverage.MEASURED:
            missing = [f for f in ("rate_hz", "workload", "parameters") if getattr(self, f) is None]
            if missing:
                raise ValueError(
                    f"measured stage {self.key!r} needs {', '.join(missing)}: its results are "
                    "found by workload and parameters, and checked at rate_hz"
                )
        elif self.coverage == StageCoverage.NOT_COVERED and self.workload is not None:
            raise ValueError(f"stage {self.key!r} is not_covered but names a workload")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def deadline_ms(self) -> float | None:
        """The stage's deadline, its period at rate_hz, in ms."""
        return _deadline_ms(self.rate_hz)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def budget_ms(self) -> float | None:
        """The stage's share of its period, in ms; None without a share or a rate_hz."""
        d = self.deadline_ms
        return None if d is None or self.share is None else self.share * d


def _unique_keys(keys: list[str], what: str) -> None:
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"{what}: duplicate stage keys {', '.join(dup)}")


class PipelineEntry(BaseModel):
    """A pipeline definition: its stages, their rates and sizes, and their workloads."""

    id: str = Field(..., description="Unique pipeline id: isr_quadrotor")
    name: str = Field(..., description="Human-readable name: ISR quadrotor")
    description: str | None = Field(default=None, description="What the pipeline is for")
    platform: str | None = Field(
        default=None, description="The platform it flies or drives: quadrotor"
    )
    stages: list[PipelineStage] = Field(..., min_length=1, description="The stages, in order")
    reserved_share: float | None = Field(
        default=None,
        ge=0,
        lt=1,
        allow_inf_nan=False,
        description="The fraction of the machine kept for what the pipeline does not list "
        "(image capture, ISP, feature detection, the operating system); with the stages' "
        "shares it adds up to at most 1",
    )
    references: list[str] = Field(
        default_factory=list, description="Where the pipeline is defined or discussed (URLs)"
    )
    last_updated: str | None = Field(
        default=None, description="Date of the last change (YYYY-MM-DD)"
    )

    @model_validator(mode="after")
    def _check(self) -> "PipelineEntry":
        _unique_keys([s.key for s in self.stages], f"pipeline {self.id!r}")
        shares = [s.share for s in self.stages if s.share is not None]
        if self.reserved_share is not None and not shares:
            raise ValueError(f"pipeline {self.id!r}: reserved_share without stage shares")
        if shares:
            bare = [s.key for s in self.stages if s.share is None]
            if bare:
                raise ValueError(
                    f"pipeline {self.id!r} divides the machine, so every stage needs a share; "
                    f"{', '.join(bare)} has none"
                )
            total = sum(shares) + (self.reserved_share or 0.0)
            if total > 1.0 + 1e-9:
                raise ValueError(
                    f"pipeline {self.id!r}: the shares and reserved_share add up to "
                    f"{total:.3g}, more than the whole machine"
                )
        return self

    def stage(self, key: str) -> PipelineStage:
        """The stage with this key; KeyError if there is none."""
        for s in self.stages:
            if s.key == key:
                return s
        raise KeyError(f"pipeline {self.id!r} has no stage {key!r}")

    def measured(self) -> list[PipelineStage]:
        """The stages a workload measures."""
        return [s for s in self.stages if s.coverage == StageCoverage.MEASURED]


class PipelineStageResult(BaseModel):
    """One measured stage of a pipeline result, on one machine and backend.

    It repeats the stage's rate, workload and parameters, so the result stands on its own;
    ``PipelineResult.check_against`` holds them to the definition.
    """

    key: str = Field(..., pattern=STAGE_KEY_PATTERN, description="The stage's key")
    rate_hz: float = Field(
        ..., gt=0, allow_inf_nan=False, description="The rate the stage was checked at, in Hz"
    )
    workload: str = Field(..., description="The workload's BenchmarkResult model_id")
    parameters: dict[str, int | float | str] = Field(
        ...,
        description="The stage's run's parameters: they include the definition's, and may "
        "name more (eliminate: qr, batch: stacked)",
    )
    placement: StagePlacement = Field(..., description="Where the stage ran")
    backend: Backend | None = Field(
        default=None, description="The compute backend of the stage's run"
    )
    variant: str | None = Field(default=None, description="The run's number format: f32, f64")
    result_ids: list[str] = Field(
        default_factory=list,
        description="The BenchmarkResult ids the stage's numbers come from: its stand-alone "
        "run in a composed result; in a concurrent one, the runs its energy is taken from",
    )
    latency: LatencyMetrics = Field(
        ..., description="The stage's latency per update (under contention, if concurrent)"
    )
    energy_per_update_mj: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Energy per update above idle, in mJ; from the stand-alone run even in a "
        "concurrent result, since one rail cannot split the energy of stages running at once",
    )
    power_source: PowerSource | None = Field(default=None, description="The energy's instrument")
    power_scope: PowerScope | None = Field(
        default=None, description="What the energy reading covers"
    )

    @model_validator(mode="after")
    def _check_latency(self) -> "PipelineStageResult":
        # LatencyMetrics takes any float; a stage's latencies are summed and compared with
        # its deadline, so a negative or non-finite one would pass an impossible placement.
        lat = self.latency
        for name in ("mean_ms", "min_ms", "max_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms"):
            v = getattr(lat, name)
            if v is not None and not (math.isfinite(v) and v >= 0):
                raise ValueError(
                    f"stage {self.key!r}: latency {name} must be finite and >= 0, got {v}"
                )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def deadline_ms(self) -> float:
        """The stage's deadline, its period, in ms."""
        return 1000.0 / self.rate_hz

    @computed_field  # type: ignore[prop-decorator]
    @property
    def meets_deadline(self) -> bool | None:
        """Whether its p99 latency is within the deadline; None without a p99."""
        p99 = self.latency.p99_ms
        return None if p99 is None else p99 <= self.deadline_ms

    @computed_field  # type: ignore[prop-decorator]
    @property
    def compute_ms_per_s(self) -> float:
        """The time its executor is busy each second: the mean latency times the rate."""
        return self.latency.mean_ms * self.rate_hz

    @computed_field  # type: ignore[prop-decorator]
    @property
    def power_w(self) -> float | None:
        """Its power above idle at the mission rate, in W; a reading at or below idle is 0."""
        e = self.energy_per_update_mj
        return None if e is None else max(e, 0.0) * self.rate_hz / 1000.0


class PipelineResult(BaseModel):
    """A pipeline on one machine, in one placement: its measured stages and their totals."""

    id: str = Field(..., description="Unique result id")
    pipeline_id: str = Field(..., description="The PipelineEntry id")
    hardware_id: str = Field(..., description="Hardware id from the catalog")
    power_mode: str | None = Field(
        default=None,
        description="The power mode the stages' runs share (BenchmarkConditions.power_mode): "
        "25W; None when it is not recorded",
    )
    clocks: str | None = Field(
        default=None,
        description="The clock setting the stages' runs share (BenchmarkConditions.clocks): "
        "fixed when the CPU and accelerator clocks were pinned (jetson_clocks), dvfs when "
        "the governors scaled them; None when it is not recorded",
    )
    method: PipelineMethod = Field(..., description="Composed or measured concurrently")
    placement: PipelinePlacement = Field(..., description="How the stages are placed")
    picked_by: PickCriterion | None = Field(
        default=None, description="What each stage's run was picked by; composed results only"
    )
    stages: list[PipelineStageResult] = Field(
        ..., min_length=1, description="The measured stages' results"
    )
    not_measured: list[str] = Field(
        default_factory=list,
        description="The keys of the pipeline's stages with no result here, which add "
        "nothing to the totals",
    )
    cpu_fallback: list[str] = Field(
        default_factory=list,
        description="For a device placement: the keys of the stages on the CPU because "
        "their workload has no device run on the machine (a CPU-only workload), so the "
        "placement still covers every stage. Empty for any other placement",
    )
    measured_power: PowerMetrics | None = Field(
        default=None, description="The whole pipeline's power, read during a concurrent run"
    )
    reproducibility: Reproducibility | None = Field(default=None, description="How to reproduce it")
    timestamp: str = Field(..., description="When the result was made (ISO 8601)")
    notes: str | None = Field(default=None, description="Additional notes")

    @model_validator(mode="after")
    def _check(self) -> "PipelineResult":
        keys = [s.key for s in self.stages]
        _unique_keys(keys + self.not_measured, f"pipeline result {self.id!r}")
        if self.method == PipelineMethod.COMPOSED:
            if self.picked_by is None:
                raise ValueError("a composed result needs picked_by")
            bare = [s.key for s in self.stages if not s.result_ids]
            if bare:
                raise ValueError(
                    f"a composed result names the run of every stage; {', '.join(bare)} "
                    "has no result_ids"
                )
            if self.measured_power is not None:
                raise ValueError("measured_power is read in a concurrent run only")
            if self.placement == PipelinePlacement.MIXED:
                raise ValueError("a composed result is cpu, device or best_per_stage, not mixed")
        else:
            if self.picked_by is not None:
                raise ValueError("picked_by is for composed results only")
            if self.placement == PipelinePlacement.BEST_PER_STAGE:
                raise ValueError("a concurrent run's placement is cpu, device or mixed")
        if self.cpu_fallback and self.placement != PipelinePlacement.DEVICE:
            raise ValueError("cpu_fallback is for a device placement only")
        _unique_keys(self.cpu_fallback, f"pipeline result {self.id!r} cpu_fallback")
        unknown = [k for k in self.cpu_fallback if k not in keys]
        if unknown:
            raise ValueError(f"cpu_fallback names {', '.join(unknown)}, not a stage here")
        for whole in (StagePlacement.CPU, StagePlacement.DEVICE):
            if self.placement.value == whole.value:
                off = [
                    s.key
                    for s in self.stages
                    if s.placement != whole and s.key not in self.cpu_fallback
                ]
                if off:
                    raise ValueError(
                        f"placement {whole.value} puts every stage there; {', '.join(off)} "
                        "is elsewhere"
                    )
                astray = [
                    s.key
                    for s in self.stages
                    if s.key in self.cpu_fallback and s.placement != StagePlacement.CPU
                ]
                if astray:
                    raise ValueError(
                        f"cpu_fallback stages are on the CPU; {', '.join(astray)} is not"
                    )
        return self

    def stage(self, key: str) -> PipelineStageResult:
        """The stage result with this key; KeyError if there is none."""
        for s in self.stages:
            if s.key == key:
                return s
        raise KeyError(f"pipeline result {self.id!r} has no stage {key!r}")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def compute_ms_per_s(self) -> dict[str, float]:
        """Each executor's busy time per second, summed over its stages, by placement."""
        busy: dict[str, float] = {}
        for s in self.stages:
            busy[s.placement.value] = busy.get(s.placement.value, 0.0) + s.compute_ms_per_s
        return busy

    @computed_field  # type: ignore[prop-decorator]
    @property
    def power_w(self) -> float | None:
        """The measured stages' power at the mission rate, summed; None if one has none."""
        watts = [s.power_w for s in self.stages if s.power_w is not None]
        return sum(watts) if len(watts) == len(self.stages) else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def keeps_rates(self) -> bool | None:
        """Whether the measured stages keep their rates: False when one misses its deadline
        or an executor is busy more than 1000 ms a second, True when every stage meets its
        deadline and none is, else None (a stage without a p99).

        The 1000 ms budget takes the stages on one executor to run one at a time, as a
        composed result does: stages on separate cores could share more, so False is the
        safe answer, not a proof that no core assignment keeps the rates."""
        if any(v > 1000.0 for v in self.compute_ms_per_s.values()):
            return False
        met = [s.meets_deadline for s in self.stages]
        if any(m is False for m in met):
            return False
        return None if any(m is None for m in met) else True

    def check_against(self, entry: PipelineEntry) -> list[str]:
        """How this result disagrees with its pipeline definition; empty when it agrees.

        Every measured stage of the result is a measured stage of the definition at its
        rate and workload, at parameters that include the definition's, and the result
        accounts for every stage of the definition, in stages or in not_measured.
        """
        errors: list[str] = []
        if self.pipeline_id != entry.id:
            errors.append(f"result is for pipeline {self.pipeline_id!r}, not {entry.id!r}")
        known = {s.key: s for s in entry.stages}
        for s in self.stages:
            d = known.get(s.key)
            if d is None:
                errors.append(f"stage {s.key!r} is not in pipeline {entry.id!r}")
                continue
            if d.coverage != StageCoverage.MEASURED:
                errors.append(f"stage {s.key!r} is {d.coverage.value} in the definition")
                continue
            if s.rate_hz != d.rate_hz:
                errors.append(f"stage {s.key!r} at {s.rate_hz} Hz, defined at {d.rate_hz} Hz")
            if s.workload != d.workload:
                errors.append(f"stage {s.key!r} measured by {s.workload!r}, not {d.workload!r}")
            want = d.parameters or {}
            if any(k not in s.parameters or s.parameters[k] != v for k, v in want.items()):
                errors.append(
                    f"stage {s.key!r} at parameters {s.parameters}, defined at {d.parameters}"
                )
        for k in self.not_measured:
            if k not in known:
                errors.append(f"not_measured stage {k!r} is not in pipeline {entry.id!r}")
        accounted = {s.key for s in self.stages} | set(self.not_measured)
        missing = [s.key for s in entry.stages if s.key not in accounted]
        if missing:
            errors.append(f"stages {', '.join(missing)} are neither in stages nor not_measured")
        return errors
