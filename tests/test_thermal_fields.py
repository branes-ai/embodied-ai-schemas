"""Thermal-network fields (branes-ai/embodied-ai-schemas#122).

Leakage vs junction temperature on ProcessNodeEntry, package thermal specs on
Packaging, and resistance-vs-airflow / heat capacity / TIM on
CoolingSolutionEntry. All additive: unset fields stay out of dumps.
"""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from embodied_schemas import (
    CoolingSolutionEntry,
    PackageThermalSpec,
    ProcessNodeEntry,
    load_compute_products,
    load_cooling_solutions,
    load_process_nodes,
)
from embodied_schemas.compute_product import Packaging

SV = {"basis": "datasheet", "confidence": "theoretical", "source": "test"}

NEW_NODE_FIELDS = ("leakage_ref_temp_c", "leakage_doubling_temp_c", "leakage_temp_source")
NEW_COOLING_FIELDS = (
    "sink_to_ambient",
    "convection_correlation",
    "thermal_capacitance_j_per_c",
    "material",
    "tim_resistance_c_per_w",
    "tim_specific_resistance_k_cm2_per_w",
)


def _sv(v: float) -> dict:
    return {"value": v, **SV}


# ---------------------------------------------------------------------------
# Unset fields stay out of dumps (graphs' goldens must not change)
# ---------------------------------------------------------------------------


def test_catalog_dumps_unchanged():
    for node in load_process_nodes(include_overlay=False).values():
        dumped = node.model_dump(mode="json")
        assert not set(NEW_NODE_FIELDS) & set(dumped), node.id
    for cs in load_cooling_solutions().values():
        dumped = cs.model_dump(mode="json")
        assert not set(NEW_COOLING_FIELDS) & set(dumped), cs.id
    for product in load_compute_products().values():
        assert "thermal" not in product.model_dump(mode="json")["packaging"], product.id


# ---------------------------------------------------------------------------
# ProcessNodeEntry: leakage vs temperature
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def node_raw() -> dict:
    return next(iter(load_process_nodes(include_overlay=False).values())).model_dump(mode="json")


def test_no_temperature_model_is_a_gap(node_raw):
    node = ProcessNodeEntry.model_validate(node_raw)
    assert node.leakage_temp_factor(100.0) is None


def test_leakage_doubles_per_doubling_temp(node_raw):
    node = ProcessNodeEntry.model_validate(
        {
            **node_raw,
            "leakage_ref_temp_c": 25.0,
            "leakage_doubling_temp_c": 20.0,
            "leakage_temp_source": "test",
        }
    )
    assert node.leakage_temp_factor(25.0) == pytest.approx(1.0)
    assert node.leakage_temp_factor(45.0) == pytest.approx(2.0)
    assert node.leakage_temp_factor(105.0) == pytest.approx(16.0)
    assert node.leakage_temp_factor(5.0) == pytest.approx(0.5)
    again = ProcessNodeEntry.model_validate(node.model_dump(mode="json"))
    assert again.leakage_doubling_temp_c == 20.0


def test_doubling_needs_reference_and_source(node_raw):
    with pytest.raises(ValidationError, match="needs leakage_ref_temp_c"):
        ProcessNodeEntry.model_validate(
            {**node_raw, "leakage_doubling_temp_c": 20.0, "leakage_temp_source": "t"}
        )
    with pytest.raises(ValidationError, match="needs leakage_temp_source"):
        ProcessNodeEntry.model_validate(
            {**node_raw, "leakage_doubling_temp_c": 20.0, "leakage_ref_temp_c": 25.0}
        )


def test_doubling_must_be_positive(node_raw):
    with pytest.raises(ValidationError):
        ProcessNodeEntry.model_validate(
            {
                **node_raw,
                "leakage_ref_temp_c": 25.0,
                "leakage_doubling_temp_c": 0.0,
                "leakage_temp_source": "t",
            }
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("leakage_doubling_temp_c", float("inf")),
        ("leakage_ref_temp_c", float("nan")),
        ("leakage_ref_temp_c", float("inf")),
    ],
)
def test_leakage_temperature_fields_finite(node_raw, field, value):
    raw = {
        **node_raw,
        "leakage_ref_temp_c": -40.0,  # a finite negative reference is fine
        "leakage_doubling_temp_c": 20.0,
        "leakage_temp_source": "t",
    }
    ProcessNodeEntry.model_validate(raw)
    with pytest.raises(ValidationError):
        ProcessNodeEntry.model_validate({**raw, field: value})


# ---------------------------------------------------------------------------
# Packaging.thermal
# ---------------------------------------------------------------------------


def test_package_thermal_round_trip():
    pkg = Packaging.model_validate(
        {
            "kind": "monolithic",
            "thermal": {
                "theta_jc_c_per_w": _sv(0.2),
                "theta_jb_c_per_w": _sv(3.5),
                "thermal_capacitance_j_per_c": _sv(1.8),
            },
        }
    )
    assert pkg.thermal.theta_jc_c_per_w.value == 0.2
    assert Packaging.model_validate(pkg.model_dump(mode="json")) == pkg


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_package_thermal_rejects_non_positive(value):
    with pytest.raises(ValidationError, match="theta_jc_c_per_w"):
        PackageThermalSpec.model_validate({"theta_jc_c_per_w": _sv(value)})


# ---------------------------------------------------------------------------
# CoolingSolutionEntry thermal network
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cooling_raw() -> dict:
    return load_cooling_solutions()["passive_heatsink_small"].model_dump(mode="json")


def _curve(*pairs: tuple[float, float]) -> list[dict]:
    return [{"airflow_m_s": a, "resistance_c_per_w": _sv(r)} for a, r in pairs]


def test_airflow_curve_and_interpolation(cooling_raw):
    cs = CoolingSolutionEntry.model_validate(
        {**cooling_raw, "sink_to_ambient": _curve((0.0, 9.0), (1.0, 8.0), (2.5, 4.9))}
    )
    assert cs.sink_resistance_at(0.0) == pytest.approx(9.0)
    assert cs.sink_resistance_at(0.5) == pytest.approx(8.5)
    assert cs.sink_resistance_at(1.75) == pytest.approx(6.45)
    assert cs.sink_resistance_at(5.0) == pytest.approx(4.9)  # held at the last point


@pytest.mark.parametrize("airflow", [float("nan"), float("inf"), -1.0])
def test_airflow_query_must_be_finite_non_negative(cooling_raw, airflow):
    cs = CoolingSolutionEntry.model_validate(
        {**cooling_raw, "sink_to_ambient": _curve((0.0, 9.0), (1.0, 8.0))}
    )
    with pytest.raises(ValueError, match="airflow"):
        cs.sink_resistance_at(airflow)


def test_no_data_below_lowest_airflow(cooling_raw):
    cs = CoolingSolutionEntry.model_validate(
        {**cooling_raw, "sink_to_ambient": _curve((1.0, 8.0), (2.5, 4.9))}
    )
    assert cs.sink_resistance_at(0.0) is None
    plain = CoolingSolutionEntry.model_validate(cooling_raw)
    assert plain.sink_resistance_at(1.0) is None


def test_airflow_must_increase(cooling_raw):
    with pytest.raises(ValidationError, match="strictly increasing"):
        CoolingSolutionEntry.model_validate(
            {**cooling_raw, "sink_to_ambient": _curve((1.0, 8.0), (1.0, 7.0))}
        )


def test_resistance_must_not_rise_with_airflow(cooling_raw):
    with pytest.raises(ValidationError, match="rises"):
        CoolingSolutionEntry.model_validate(
            {**cooling_raw, "sink_to_ambient": _curve((0.0, 8.0), (1.0, 9.0))}
        )


def test_resistance_point_positive(cooling_raw):
    with pytest.raises(ValidationError, match="resistance_c_per_w"):
        CoolingSolutionEntry.model_validate({**cooling_raw, "sink_to_ambient": _curve((0.0, 0.0))})


def test_infinite_resistance_rejected(cooling_raw):
    with pytest.raises(ValidationError, match="finite"):
        CoolingSolutionEntry.model_validate(
            {**cooling_raw, "sink_to_ambient": _curve((0.0, math.inf), (1.0, 8.0))}
        )


def test_tim_one_form_only(cooling_raw):
    CoolingSolutionEntry.model_validate({**cooling_raw, "tim_resistance_c_per_w": _sv(0.3)})
    with pytest.raises(ValidationError, match="not both"):
        CoolingSolutionEntry.model_validate(
            {
                **cooling_raw,
                "tim_resistance_c_per_w": _sv(0.3),
                "tim_specific_resistance_k_cm2_per_w": _sv(0.1),
            }
        )


def test_material_and_capacitance_round_trip(cooling_raw):
    cs = CoolingSolutionEntry.model_validate(
        {
            **cooling_raw,
            "material": "aluminum_6063",
            "thermal_capacitance_j_per_c": _sv(25.0),
            "convection_correlation": "natural_convection",
        }
    )
    again = CoolingSolutionEntry.model_validate(cs.model_dump(mode="json"))
    assert again.material.value == "aluminum_6063"
    assert again.thermal_capacitance_j_per_c.value == 25.0
