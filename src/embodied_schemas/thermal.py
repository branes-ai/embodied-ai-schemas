"""Thermal-network building blocks shared by packages and cooling solutions.

A lumped thermal model of a compute module needs, per element, a resistance
(C/W) and a heat capacity (J/C) (branes-ai/embodied-ai-schemas#122, for the
compute module SWaP estimator tracked in branes-ai/graphs#360):

- the package: junction-to-case and junction-to-board resistance, and the
  heat capacity of die and package (``PackageThermalSpec``, on
  ``Packaging.thermal``);
- the cooling solution: sink-to-ambient resistance as a function of airflow
  (``AirflowResistancePoint`` list), its heat capacity or material, and the
  thermal interface between package and sink (on ``CoolingSolutionEntry``);
- the process node: how leakage grows with junction temperature (on
  ``ProcessNodeEntry``), which closes the power / temperature loop.

Every figure is a ``SourcedValue``. A figure no source states stays unset;
the estimator then reports the element as a gap or derives it with a named
model (e.g. heat capacity from mass x specific heat of ``material``).
"""

from __future__ import annotations

import math
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from embodied_schemas.swapc2 import SourcedValue


def check_positive(sv: SourcedValue | None, name: str) -> None:
    """Reject a non-positive, NaN or infinite value."""
    if sv is not None and not (sv.value > 0 and math.isfinite(sv.value)):
        raise ValueError(f"{name} must be finite and > 0, got {sv.value}")


class HeatsinkMaterial(str, Enum):
    """Bulk material of a heatsink or spreader, so a consumer can derive heat
    capacity from mass (specific heat) when none is stated."""

    ALUMINUM = "aluminum"  # alloy unspecified
    ALUMINUM_6063 = "aluminum_6063"
    ALUMINUM_1050 = "aluminum_1050"
    COPPER = "copper"
    GRAPHITE = "graphite"
    MAGNESIUM = "magnesium"
    OTHER = "other"


class AirflowResistancePoint(BaseModel):
    """Sink-to-ambient thermal resistance at one approach airflow. An
    ``airflow_m_s`` of 0 is natural convection (still air)."""

    airflow_m_s: float = Field(
        ..., ge=0, allow_inf_nan=False, description="Approach air velocity; 0 = natural"
    )
    resistance_c_per_w: SourcedValue

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _positive(self) -> AirflowResistancePoint:
        check_positive(self.resistance_c_per_w, "resistance_c_per_w")
        return self


def check_airflow_curve(points: list[AirflowResistancePoint]) -> None:
    """Airflow strictly increasing; resistance never rises with more air."""
    for a, b in zip(points, points[1:]):
        if not b.airflow_m_s > a.airflow_m_s:
            raise ValueError(
                f"sink_to_ambient airflow must be strictly increasing, got "
                f"{a.airflow_m_s} then {b.airflow_m_s}"
            )
        if b.resistance_c_per_w.value > a.resistance_c_per_w.value:
            raise ValueError(
                f"sink_to_ambient resistance rises from {a.resistance_c_per_w.value} to "
                f"{b.resistance_c_per_w.value} C/W with more airflow"
            )


def interpolate_airflow_curve(
    points: list[AirflowResistancePoint], airflow_m_s: float
) -> float | None:
    """Resistance at ``airflow_m_s``: linear between points; the last point's
    value above the highest airflow (conservative, since resistance only
    falls with more air); None below the lowest airflow (no data).
    Raises ValueError for a NaN, infinite or negative query."""
    if not math.isfinite(airflow_m_s) or airflow_m_s < 0:
        raise ValueError(f"airflow must be a finite, non-negative m/s, got {airflow_m_s}")
    if not points or airflow_m_s < points[0].airflow_m_s:
        return None
    for a, b in zip(points, points[1:]):
        if airflow_m_s <= b.airflow_m_s:
            t = (airflow_m_s - a.airflow_m_s) / (b.airflow_m_s - a.airflow_m_s)
            ra, rb = a.resistance_c_per_w.value, b.resistance_c_per_w.value
            return ra + t * (rb - ra)
    return points[-1].resistance_c_per_w.value


class PackageThermalSpec(BaseModel):
    """Thermal facts of a chip package, at the package's own boundary."""

    theta_jc_c_per_w: SourcedValue | None = Field(
        default=None, description="Junction to case top (the face a heatsink sits on), C/W"
    )
    theta_jb_c_per_w: SourcedValue | None = Field(
        default=None, description="Junction to board (conduction into the PCB), C/W"
    )
    thermal_capacitance_j_per_c: SourcedValue | None = Field(
        default=None, description="Heat capacity of die + package, J/C"
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _positive(self) -> PackageThermalSpec:
        check_positive(self.theta_jc_c_per_w, "theta_jc_c_per_w")
        check_positive(self.theta_jb_c_per_w, "theta_jb_c_per_w")
        check_positive(self.thermal_capacitance_j_per_c, "thermal_capacitance_j_per_c")
        return self
