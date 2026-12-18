"""DRAM device power data: rail voltages and IDD currents (graphs#373).

A memory energy model computes device power as a sum over rails of current x
voltage, per power state (JEDEC IDD states). This module holds the data such
a model reads, as a datasheet states it:

- the rails and their voltages (``RailVoltage``): LPDDR5 has VDD1, VDD2H,
  VDD2L and VDDQ; LPDDR4X has VDD1, VDD2 and VDDQ;
- the IDD current of each state on each rail (``IddCurrent``), per die, at
  the datasheet's speed bin and temperature grade. Self-refresh currents
  depend on temperature, so they carry one.

The numbers are the datasheet's: maxima over process, voltage and
temperature unless ``statistic`` says ``typical``. Nothing is derived here.
A state a datasheet does not give is absent, never filled.
"""

from __future__ import annotations

import math
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class DramRail(str, Enum):
    """A DRAM supply rail."""

    VDD1 = "vdd1"  # core / array high voltage (LPDDR4X, LPDDR5)
    VDD2 = "vdd2"  # core (LPDDR4X)
    VDD2H = "vdd2h"  # core, high (LPDDR5)
    VDD2L = "vdd2l"  # core, low (LPDDR5)
    VDDQ = "vddq"  # I/O


class IddState(str, Enum):
    """JEDEC LPDDR IDD measurement states.

    ``S`` variants are with the clock stopped; ``AB`` / ``PB`` are all-bank /
    per-bank refresh; ``DS`` is deep sleep."""

    IDD0 = "idd0"  # one-bank activate-precharge
    IDD2P = "idd2p"  # precharge power-down
    IDD2PS = "idd2ps"
    IDD2N = "idd2n"  # precharge standby
    IDD2NS = "idd2ns"
    IDD3P = "idd3p"  # active power-down
    IDD3PS = "idd3ps"
    IDD3N = "idd3n"  # active standby
    IDD3NS = "idd3ns"
    IDD4R = "idd4r"  # burst read
    IDD4W = "idd4w"  # burst write
    IDD5 = "idd5"  # burst refresh
    IDD5AB = "idd5ab"  # all-bank refresh, average
    IDD5PB = "idd5pb"  # per-bank refresh, average
    IDD6 = "idd6"  # self refresh
    IDD6DS = "idd6ds"  # deep-sleep self refresh


class IddStatistic(str, Enum):
    MAX = "max"  # worst case over process, voltage and temperature
    TYPICAL = "typical"


def _finite_positive(x: float, what: str) -> None:
    if not (math.isfinite(x) and x > 0):
        raise ValueError(f"{what} must be finite and > 0, got {x}")


class RailVoltage(BaseModel):
    """A rail's nominal voltage and its operating range, in V."""

    rail: DramRail
    nominal_v: float
    min_v: float | None = None
    max_v: float | None = None

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _range(self) -> "RailVoltage":
        _finite_positive(self.nominal_v, f"{self.rail.value} nominal_v")
        for name in ("min_v", "max_v"):
            v = getattr(self, name)
            if v is not None:
                _finite_positive(v, f"{self.rail.value} {name}")
        if self.min_v is not None and self.min_v > self.nominal_v:
            raise ValueError(f"{self.rail.value}: min_v {self.min_v} > nominal_v {self.nominal_v}")
        if self.max_v is not None and self.max_v < self.nominal_v:
            raise ValueError(f"{self.rail.value}: max_v {self.max_v} < nominal_v {self.nominal_v}")
        return self


class IddCurrent(BaseModel):
    """One IDD current: a state on a rail, per die, in mA."""

    state: IddState
    rail: DramRail
    current_ma: float = Field(..., ge=0, allow_inf_nan=False)
    statistic: IddStatistic = IddStatistic.MAX
    temperature_c: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Case temperature the value is stated at (self refresh); None = the grade's range",
    )

    model_config = {"extra": "forbid"}


class DramPowerSpec(BaseModel):
    """A DRAM device's rails and IDD currents, as its datasheet states them.

    Currents are per die (``scope``); a package's power multiplies by the
    dies in the state, which ``MemoryDeviceSpec.dies`` and ``ranks`` give."""

    scope: str = Field("die", pattern="^die$", description="Currents are per die")
    data_rate_mtps: float = Field(
        ..., gt=0, allow_inf_nan=False, description="Speed bin of the table"
    )
    temperature_grade: str = Field(..., min_length=1, description="e.g. AIT (-40 to 95 C)")
    rails: list[RailVoltage] = Field(..., min_length=1)
    currents: list[IddCurrent] = Field(..., min_length=1)
    conditions: str = Field("", description="The table's test conditions (mode, burst length, DBI)")
    source: str = Field(..., min_length=1)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _consistent(self) -> "DramPowerSpec":
        rails = [r.rail for r in self.rails]
        if len(set(rails)) != len(rails):
            raise ValueError("a rail is listed twice")
        known = set(rails)
        seen = set()
        for c in self.currents:
            if c.rail not in known:
                raise ValueError(f"{c.state.value} on {c.rail.value}: rail not in rails")
            key = (c.state, c.rail, c.temperature_c)
            if key in seen:
                raise ValueError(
                    f"{c.state.value} on {c.rail.value} at {c.temperature_c} C is listed twice"
                )
            seen.add(key)
        return self

    def rail_voltage(self, rail: DramRail) -> RailVoltage | None:
        return next((r for r in self.rails if r.rail == rail), None)

    def current(
        self, state: IddState, rail: DramRail, temperature_c: float | None = None
    ) -> IddCurrent | None:
        """The current for ``state`` on ``rail`` (at ``temperature_c`` for a
        temperature-dependent state), or None when the datasheet gives none."""
        return next(
            (
                c
                for c in self.currents
                if c.state == state and c.rail == rail and c.temperature_c == temperature_c
            ),
            None,
        )
