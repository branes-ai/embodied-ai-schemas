"""Pipeline definitions and results (0.60.0).

embodied-ai-workloads composes a drone autonomy pipeline from its workloads'
results, stage by stage at the loop rates, and mission-capability reads the
per-stage latency and energy (embodied-ai-workloads#47). These tests pin the
ISR pipeline's stage keys, rates and sizes, the numbers a result derives
(deadline, compute time per second, power at the mission rate), and the
rules that keep a result consistent with its definition.
"""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from embodied_schemas import (
    Backend,
    LatencyMetrics,
    PickCriterion,
    PipelineEntry,
    PipelineMethod,
    PipelinePlacement,
    PipelineResult,
    PipelineStage,
    PipelineStageResult,
    PowerMetrics,
    PowerScope,
    PowerSource,
    StageCoverage,
    StagePlacement,
    load_pipelines,
)


@pytest.fixture(scope="module")
def isr() -> PipelineEntry:
    return load_pipelines()["isr_quadrotor"]


def _stage(key, rate, workload, params, mean, p99, energy=None, placement="cpu", rid=True):
    return PipelineStageResult(
        key=key,
        rate_hz=rate,
        workload=workload,
        parameters=params,
        placement=placement,
        backend=Backend.CPU if placement == "cpu" else Backend.CUDA,
        variant="f64",
        result_ids=[f"{workload}/run"] if rid else [],
        latency=LatencyMetrics(mean_ms=mean, p50_ms=mean, p99_ms=p99),
        energy_per_update_mj=energy,
        power_source=PowerSource.RAPL if energy is not None else None,
        power_scope=PowerScope.PACKAGE if energy is not None else None,
    )


def _isr_cpu(**kw) -> PipelineResult:
    stages = kw.pop(
        "stages",
        [
            _stage("imu", 200, "eskf", {"landmarks": 32}, 0.05, 0.08, energy=1.0),
            _stage("vio", 20, "msckf", {"features": 100, "window": 10}, 1.0, 1.5, energy=20.0),
            _stage("track", 20, "mtt", {"targets": 32}, 0.3, 0.4, energy=5.0),
        ],
    )
    args = dict(
        id="isr_quadrotor/intel_core_i7_12700k/composed/cpu/latency",
        pipeline_id="isr_quadrotor",
        hardware_id="intel_core_i7_12700k",
        method=PipelineMethod.COMPOSED,
        placement=PipelinePlacement.CPU,
        picked_by=PickCriterion.LATENCY,
        stages=stages,
        not_measured=["detect", "map", "control"],
        timestamp="2026-12-15T12:00:00Z",
    )
    args.update(kw)
    return PipelineResult(**args)


# The catalog's ISR pipeline


def test_the_isr_pipeline_is_in_the_catalog_with_its_six_stages(isr):
    assert [s.key for s in isr.stages] == ["imu", "vio", "detect", "track", "map", "control"]


def test_the_isr_measured_stages_match_embodied_ai_workloads(isr):
    """The keys, rates, workloads and sizes eaw's results_page.py PIPELINES composes."""
    got = {s.key: (s.rate_hz, s.workload, s.parameters) for s in isr.measured()}
    assert got == {
        "imu": (200, "eskf", {"landmarks": 32}),
        "vio": (20, "msckf", {"features": 100, "window": 10}),
        "track": (20, "mtt", {"targets": 32}),
        "detect": (30, "encoder", {"model": "smolvlm-256m-mmproj"}),
        "map": (1, "posegraph", {"poses": 5000}),
        "control": (100, "mpc", {"horizon": 20}),
    }


def test_the_isr_stages_are_all_measured(isr):
    """Detection and mapping are measured since embodied-ai-workloads#98."""
    assert [s.key for s in isr.stages if s.coverage != StageCoverage.MEASURED] == []


def test_detection_is_measured_at_its_target_within_its_range(isr):
    detect = isr.stage("detect")
    assert detect.rate_hz == 30 and detect.rate_range_hz == (10, 30)


def test_a_stage_deadline_is_its_period(isr):
    assert isr.stage("imu").deadline_ms == pytest.approx(5.0)
    assert isr.stage("detect").deadline_ms == pytest.approx(1000 / 30)
    with pytest.raises(KeyError):
        isr.stage("lidar")


def test_the_isr_stages_share_the_machine(isr):
    """Each stage's share of its period, and what is kept for the unlisted front end."""
    got = {s.key: s.share for s in isr.stages}
    assert got == {
        "imu": 0.05,
        "vio": 0.15,
        "detect": 0.3,
        "track": 0.05,
        "map": 0.05,
        "control": 0.1,
    }
    assert isr.reserved_share == 0.2
    assert sum(got.values()) + isr.reserved_share <= 1.0


def test_a_stage_budget_is_its_share_of_the_period(isr):
    assert isr.stage("imu").budget_ms == pytest.approx(0.25)  # 5% of 5 ms
    assert isr.stage("control").budget_ms == pytest.approx(1.0)  # 10% of 10 ms
    assert isr.stage("detect").budget_ms == pytest.approx(10.0)  # 30% of 33.3 ms
    assert isr.stage("map").budget_ms == pytest.approx(50.0)  # 5% of 1000 ms
    assert PipelineStage(key="x", name="X", rate_hz=10, coverage="planned").budget_ms is None


def _entry(shares, reserved=None):
    return PipelineEntry(
        id="p",
        name="P",
        reserved_share=reserved,
        stages=[
            PipelineStage(key=f"s{i}", name="S", rate_hz=10, coverage="planned", share=sh)
            for i, sh in enumerate(shares)
        ],
    )


def test_the_shares_add_up_to_at_most_the_machine():
    assert _entry([0.5, 0.3], reserved=0.2).reserved_share == 0.2
    with pytest.raises(ValidationError, match="add up to 1.1, more than the whole machine"):
        _entry([0.5, 0.4], reserved=0.2)


def test_a_divided_machine_gives_every_stage_a_share():
    assert _entry([None, None]).reserved_share is None  # no shares at all is fine
    with pytest.raises(ValidationError, match="every stage needs a share; s1 has none"):
        _entry([0.5, None])
    with pytest.raises(ValidationError, match="reserved_share without stage shares"):
        _entry([None], reserved=0.2)


@pytest.mark.parametrize("share", [0.0, -0.1, 1.5, math.inf])
def test_a_share_is_a_fraction_above_zero(share):
    with pytest.raises(ValidationError):
        PipelineStage(key="x", name="X", rate_hz=10, coverage="planned", share=share)


# Definition rules


def test_a_stage_needs_a_rate():
    with pytest.raises(ValidationError, match="needs rate_hz or rate_range_hz"):
        PipelineStage(key="x", name="X", coverage="planned")


@pytest.mark.parametrize("rng", [(30, 10), (0, 10)])
def test_a_rate_range_runs_low_to_high_above_zero(rng):
    with pytest.raises(ValidationError, match="0 < low <= high"):
        PipelineStage(key="x", name="X", coverage="planned", rate_range_hz=rng)


def test_a_rate_lies_in_its_range():
    with pytest.raises(ValidationError, match="outside rate_range_hz"):
        PipelineStage(key="x", name="X", coverage="planned", rate_hz=40, rate_range_hz=(10, 30))


@pytest.mark.parametrize("missing", ["rate_hz", "workload", "parameters"])
def test_a_measured_stage_names_its_rate_workload_and_size(missing):
    args = dict(
        key="x", name="X", coverage="measured", rate_hz=20, workload="w", parameters={"n": 1}
    )
    args.pop(missing)
    if missing == "rate_hz":
        args["rate_range_hz"] = (10, 30)
    with pytest.raises(ValidationError, match=f"needs {missing}"):
        PipelineStage(**args)


def test_a_not_covered_stage_names_no_workload():
    with pytest.raises(ValidationError, match="not_covered but names a workload"):
        PipelineStage(key="x", name="X", coverage="not_covered", rate_hz=30, workload="w")


def test_stage_keys_are_unique_and_lowercase():
    s = dict(name="X", coverage="planned", rate_hz=1)
    with pytest.raises(ValidationError, match="duplicate stage keys a"):
        PipelineEntry(id="p", name="P", stages=[dict(key="a", **s), dict(key="a", **s)])
    with pytest.raises(ValidationError):
        PipelineStage(key="IMU", **s)


@pytest.mark.parametrize("rng", [(10, math.inf), (math.nan, 10)])
def test_a_rate_range_is_finite(rng):
    with pytest.raises(ValidationError, match="0 < low <= high"):
        PipelineStage(key="x", name="X", coverage="planned", rate_range_hz=rng)


def test_a_definition_rate_is_finite():
    with pytest.raises(ValidationError, match="finite"):
        PipelineStage(key="x", name="X", coverage="planned", rate_hz=math.inf)


# Derived numbers


def test_a_stage_result_derives_its_deadline_duty_and_power():
    s = _stage("imu", 200, "eskf", {"landmarks": 32}, mean=0.05, p99=0.08, energy=1.0)
    assert s.deadline_ms == pytest.approx(5.0)
    assert s.meets_deadline is True
    assert s.compute_ms_per_s == pytest.approx(10.0)  # 0.05 ms x 200 Hz
    assert s.power_w == pytest.approx(0.2)  # 1 mJ x 200 Hz


def test_a_reading_below_idle_is_no_power_and_a_missing_one_is_unknown():
    assert _stage("t", 20, "mtt", {}, 1.0, 1.0, energy=-0.5).power_w == 0.0
    assert _stage("t", 20, "mtt", {}, 1.0, 1.0).power_w is None


def test_a_stage_past_its_deadline_and_one_without_a_p99():
    late = _stage("vio", 20, "msckf", {}, mean=40.0, p99=60.0)
    assert late.meets_deadline is False
    late.latency.p99_ms = None
    assert late.meets_deadline is None


def test_the_totals_add_up_per_executor():
    r = _isr_cpu()
    # 0.05 x 200 + 1.0 x 20 + 0.3 x 20 = 10 + 20 + 6
    assert r.compute_ms_per_s == {"cpu": pytest.approx(36.0)}
    # 1 x 200 + 20 x 20 + 5 x 20 mJ/s = 0.2 + 0.4 + 0.1 W
    assert r.power_w == pytest.approx(0.7)
    assert r.keeps_rates is True


def test_the_power_total_needs_every_stage():
    stages = _isr_cpu().stages
    stages[2].energy_per_update_mj = None
    assert _isr_cpu(stages=stages).power_w is None


def test_a_busy_executor_or_a_late_stage_does_not_keep_the_rates():
    busy = _stage("imu", 200, "eskf", {"landmarks": 32}, mean=4.0, p99=4.5)  # 800 ms/s
    vio = _stage("vio", 20, "msckf", {"features": 100, "window": 10}, mean=12.0, p99=14.0)
    r = _isr_cpu(stages=[busy, vio], not_measured=["detect", "track", "map", "control"])
    assert r.compute_ms_per_s["cpu"] == pytest.approx(1040.0)
    assert all(s.meets_deadline for s in r.stages) and r.keeps_rates is False
    late = _stage("vio", 20, "msckf", {}, mean=40.0, p99=60.0)
    assert _isr_cpu(stages=[late], not_measured=[]).keeps_rates is False


def test_a_stage_without_a_p99_leaves_keeping_the_rates_unknown():
    s = _stage("imu", 200, "eskf", {"landmarks": 32}, mean=0.05, p99=0.08)
    s.latency.p99_ms = None
    assert _isr_cpu(stages=[s], not_measured=[]).keeps_rates is None


def test_mixed_placements_split_the_busy_time():
    stages = [
        _stage("imu", 200, "eskf", {"landmarks": 32}, 0.05, 0.08),
        _stage("vio", 20, "msckf", {"features": 100, "window": 10}, 2.0, 3.0, placement="device"),
    ]
    r = _isr_cpu(
        stages=stages,
        placement=PipelinePlacement.BEST_PER_STAGE,
        not_measured=["detect", "track", "map", "control"],
    )
    assert r.compute_ms_per_s == {"cpu": pytest.approx(10.0), "device": pytest.approx(40.0)}


@pytest.mark.parametrize(
    "mean, p99", [(-10.0, -10.0), (1.0, -1.0), (math.nan, 1.0), (1.0, math.inf)]
)
def test_a_stage_latency_is_finite_and_not_negative(mean, p99):
    """A negative mean would cancel another stage's busy time, and a NaN one compares
    False with the 1000 ms budget, so either would pass an impossible placement."""
    with pytest.raises(ValidationError, match="must be finite and >= 0"):
        _stage("vio", 20, "msckf", {}, mean, p99)


def test_a_zero_latency_is_valid():
    assert _stage("vio", 20, "msckf", {}, 0.0, 0.0).compute_ms_per_s == 0.0


@pytest.mark.parametrize(
    "field, value", [("rate_hz", math.inf), ("energy", math.nan), ("energy", math.inf)]
)
def test_a_stage_rate_and_energy_are_finite(field, value):
    with pytest.raises(ValidationError, match="finite"):
        if field == "rate_hz":
            _stage("vio", value, "msckf", {}, 1.0, 1.0)
        else:
            _stage("vio", 20, "msckf", {}, 1.0, 1.0, energy=value)


# Result rules


def test_a_composed_result_names_how_it_picked_and_every_run():
    with pytest.raises(ValidationError, match="needs picked_by"):
        _isr_cpu(picked_by=None)
    stages = _isr_cpu().stages
    stages[1].result_ids = []
    with pytest.raises(ValidationError, match="vio has no result_ids"):
        _isr_cpu(stages=stages)


def test_measured_power_and_a_mixed_placement_are_for_concurrent_runs():
    with pytest.raises(ValidationError, match="concurrent run only"):
        _isr_cpu(measured_power=PowerMetrics(mean_watts=12.0))
    with pytest.raises(ValidationError, match="not mixed"):
        _isr_cpu(placement=PipelinePlacement.MIXED)


def test_a_concurrent_run_has_no_pick_and_no_best_per_stage():
    base = dict(
        method=PipelineMethod.CONCURRENT,
        picked_by=None,
        measured_power=PowerMetrics(mean_watts=12.0, source=PowerSource.RAPL),
    )
    r = _isr_cpu(**base)
    assert r.measured_power.mean_watts == 12.0
    with pytest.raises(ValidationError, match="composed results only"):
        _isr_cpu(**{**base, "picked_by": PickCriterion.ENERGY})
    with pytest.raises(ValidationError, match="cpu, device or mixed"):
        _isr_cpu(**{**base, "placement": PipelinePlacement.BEST_PER_STAGE})


def test_a_concurrent_stage_may_have_no_stand_alone_run():
    s = _stage("imu", 200, "eskf", {"landmarks": 32}, 0.06, 0.1, rid=False)
    r = _isr_cpu(
        stages=[s],
        not_measured=["vio", "detect", "track", "map", "control"],
        method=PipelineMethod.CONCURRENT,
        picked_by=None,
    )
    assert r.stage("imu").result_ids == []


def test_a_whole_placement_puts_every_stage_there():
    stages = _isr_cpu().stages
    stages[0].placement = StagePlacement.DEVICE
    with pytest.raises(ValidationError, match="placement cpu puts every stage there; imu"):
        _isr_cpu(stages=stages)
    with pytest.raises(ValidationError, match="placement device"):
        _isr_cpu(placement=PipelinePlacement.DEVICE)


def _isr_device(fallback):
    """The ISR CPU stages on the device, but for the stages in fallback."""
    stages = [
        s.model_copy(
            update={"placement": StagePlacement.CPU if s.key in fallback else StagePlacement.DEVICE}
        )
        for s in _isr_cpu().stages
    ]
    return stages


def test_a_device_placement_keeps_a_cpu_only_stage_on_the_cpu_when_it_says_so():
    r = _isr_cpu(
        stages=_isr_device({"track"}),
        placement=PipelinePlacement.DEVICE,
        cpu_fallback=["track"],
    )
    assert r.cpu_fallback == ["track"]
    with pytest.raises(ValidationError, match="placement device puts every stage there; track"):
        _isr_cpu(stages=_isr_device({"track"}), placement=PipelinePlacement.DEVICE)


def test_cpu_fallback_names_cpu_stages_of_a_device_placement():
    with pytest.raises(ValidationError, match="cpu_fallback is for a device placement only"):
        _isr_cpu(cpu_fallback=["track"])
    with pytest.raises(ValidationError, match="cpu_fallback names map, not a stage here"):
        _isr_cpu(
            stages=_isr_device(set()), placement=PipelinePlacement.DEVICE, cpu_fallback=["map"]
        )
    with pytest.raises(ValidationError, match="cpu_fallback stages are on the CPU; track is not"):
        _isr_cpu(
            stages=_isr_device(set()), placement=PipelinePlacement.DEVICE, cpu_fallback=["track"]
        )
    with pytest.raises(ValidationError, match="duplicate stage keys track"):
        _isr_cpu(
            stages=_isr_device({"track"}),
            placement=PipelinePlacement.DEVICE,
            cpu_fallback=["track", "track"],
        )


def test_a_stage_is_listed_once():
    with pytest.raises(ValidationError, match="duplicate stage keys vio"):
        _isr_cpu(not_measured=["vio", "detect", "map", "control"])


# Against the definition


def test_a_result_agrees_with_its_definition(isr):
    assert _isr_cpu().check_against(isr) == []


def test_a_result_may_name_more_parameters_than_its_definition(isr):
    stages = _isr_cpu().stages
    stages[1].parameters = {"features": 100, "window": 10, "eliminate": "qr"}
    assert _isr_cpu(stages=stages).check_against(isr) == []
    stages[1].parameters = {"features": 100}  # window missing
    assert ["'vio' at parameters" in e for e in _isr_cpu(stages=stages).check_against(isr)] == [
        True
    ]


def test_check_against_names_each_disagreement(isr):
    stages = [
        _stage("imu", 100, "eskf", {"landmarks": 32}, 0.05, 0.08),  # wrong rate
        _stage("vio", 20, "msckf", {"features": 50, "window": 10}, 1.0, 1.5),  # wrong size
        _stage("track", 20, "jpdaf", {"targets": 32}, 0.3, 0.4),  # wrong workload
        _stage("map", 1, "posegraph", {"poses": 100}, 5.0, 6.0),  # wrong size
        _stage("lidar", 10, "icp", {}, 5.0, 6.0),  # unknown stage
    ]
    r = _isr_cpu(stages=stages, not_measured=["sonar"], pipeline_id="scout")
    errors = r.check_against(isr)
    want = [
        "for pipeline 'scout', not 'isr_quadrotor'",
        "'imu' at 100.0 Hz, defined at 200.0 Hz",
        "'vio' at parameters",
        "'track' measured by 'jpdaf', not 'mtt'",
        "'map' at parameters",
        "'lidar' is not in pipeline",
        "not_measured stage 'sonar'",
        "stages detect, control are neither",
    ]
    assert len(errors) == len(want)
    for e, w in zip(errors, want):
        assert w in e


def test_check_against_refuses_a_stage_the_definition_has_not_measured(isr):
    """Every ISR stage is measured now, so a definition with a planned stage stands in."""
    planned = isr.model_copy(
        update={
            "stages": [
                (
                    s
                    if s.key != "map"
                    else s.model_copy(
                        update={
                            "coverage": StageCoverage.PLANNED,
                            "workload": None,
                            "parameters": None,
                        }
                    )
                )
                for s in isr.stages
            ]
        }
    )
    r = _isr_cpu(
        stages=[_stage("map", 1, "posegraph", {"poses": 5000}, 5.0, 6.0)],
        not_measured=["imu", "vio", "detect", "track", "control"],
    )
    assert r.check_against(planned) == ["stage 'map' is planned in the definition"]


# Serialization


def test_a_result_round_trips_through_json_with_its_derived_numbers():
    r = _isr_cpu()
    data = json.loads(r.model_dump_json())
    assert data["power_w"] == pytest.approx(0.7)
    assert data["keeps_rates"] is True
    assert data["stages"][0]["deadline_ms"] == pytest.approx(5.0)
    back = PipelineResult.model_validate(data)  # the derived keys are read back as extras
    assert back == r


def test_a_result_names_the_run_conditions_its_stages_share():
    r = _isr_cpu(power_mode="25W", clocks="fixed")
    assert (r.power_mode, r.clocks) == ("25W", "fixed")
    back = PipelineResult.model_validate(r.model_dump(mode="json"))
    assert (back.power_mode, back.clocks) == ("25W", "fixed")


def test_the_run_conditions_are_optional():
    r = _isr_cpu()
    assert r.power_mode is None and r.clocks is None
    assert "clocks" not in r.model_dump(mode="json", exclude_none=True)
