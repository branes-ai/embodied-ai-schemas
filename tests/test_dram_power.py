"""DRAM device power data: rails and IDD currents (graphs#373)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_schemas import (
    DramPowerSpec,
    DramRail,
    IddState,
    IddStatistic,
    MemoryDeviceSpec,
    RailVoltage,
)
from embodied_schemas.loaders import load_board_components

LPDDR5_RAILS = {DramRail.VDD1, DramRail.VDD2H, DramRail.VDD2L, DramRail.VDDQ}
MICRON = ("micron_mt62f1g64d8ek", "micron_mt62f512m64d4ek")


def _spec(**over) -> dict:
    d = {
        "data_rate_mtps": 6400,
        "temperature_grade": "AIT",
        "rails": [{"rail": "vdd1", "nominal_v": 1.8}, {"rail": "vdd2h", "nominal_v": 1.05}],
        "currents": [{"state": "idd0", "rail": "vdd1", "current_ma": 2.9}],
        "source": "a datasheet",
    }
    d.update(over)
    return d


def test_a_minimal_spec_validates_and_looks_up():
    s = DramPowerSpec(**_spec())
    assert s.scope == "die"
    assert s.rail_voltage(DramRail.VDD1).nominal_v == 1.8
    assert s.rail_voltage(DramRail.VDDQ) is None
    c = s.current(IddState.IDD0, DramRail.VDD1)
    assert c.current_ma == 2.9 and c.statistic == IddStatistic.MAX
    assert s.current(IddState.IDD4R, DramRail.VDD1) is None


@pytest.mark.parametrize(
    "over, match",
    [
        (
            {"rails": [{"rail": "vdd1", "nominal_v": 1.8}, {"rail": "vdd1", "nominal_v": 1.8}]},
            "listed twice",
        ),
        ({"currents": [{"state": "idd0", "rail": "vddq", "current_ma": 1}]}, "not in rails"),
        (
            {
                "currents": [
                    {"state": "idd0", "rail": "vdd1", "current_ma": 1},
                    {"state": "idd0", "rail": "vdd1", "current_ma": 2},
                ]
            },
            "listed twice",
        ),
        ({"rails": [{"rail": "vdd1", "nominal_v": 1.8, "min_v": 1.9}]}, "min_v"),
        ({"rails": [{"rail": "vdd1", "nominal_v": 1.8, "max_v": 1.7}]}, "max_v"),
        ({"rails": [{"rail": "vdd1", "nominal_v": 0}]}, "finite and > 0"),
        ({"currents": [{"state": "idd0", "rail": "vdd1", "current_ma": -1}]}, "greater than"),
        ({"scope": "package"}, "pattern"),
        ({"source": ""}, "at least 1"),
        ({"currents": []}, "at least 1"),
    ],
)
def test_bad_specs_are_refused(over, match):
    with pytest.raises(ValidationError, match=match):
        DramPowerSpec(**_spec(**over))


def test_one_state_may_repeat_at_different_temperatures():
    s = DramPowerSpec(
        **_spec(
            currents=[
                {"state": "idd6", "rail": "vdd1", "current_ma": 0.25, "temperature_c": 25},
                {"state": "idd6", "rail": "vdd1", "current_ma": 3.6, "temperature_c": 95},
            ]
        )
    )
    assert s.current(IddState.IDD6, DramRail.VDD1, 95).current_ma == 3.6
    assert s.current(IddState.IDD6, DramRail.VDD1) is None


def test_rail_voltage_needs_no_range():
    assert RailVoltage(rail="vddq", nominal_v=0.5).min_v is None


def test_dram_fields_are_dram_only():
    with pytest.raises(ValidationError, match="DRAM fields"):
        MemoryDeviceSpec(flash_type="emmc", dies=2)
    with pytest.raises(ValidationError, match="DRAM fields"):
        MemoryDeviceSpec(flash_type="emmc", power=DramPowerSpec(**_spec()))
    m = MemoryDeviceSpec(dram_type="lpddr5", dies=4, ranks=1, power=DramPowerSpec(**_spec()))
    assert m.power.data_rate_mtps == 6400


# ---------------------------------------------------------------------------
# Catalog data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def components():
    return load_board_components()


@pytest.mark.parametrize("cid", MICRON)
def test_micron_lpddr5_has_every_state_on_every_rail(components, cid):
    m = components[cid].memory
    p = m.power
    assert p is not None and p.data_rate_mtps == m.max_data_rate_mtps == 6400
    assert {r.rail for r in p.rails} == LPDDR5_RAILS
    # Table 7: every state but self refresh on all four rails, once each.
    for state in IddState:
        if state in (IddState.IDD6, IddState.IDD6DS):
            continue
        for rail in LPDDR5_RAILS:
            assert p.current(state, rail) is not None, (state, rail)
    # Table 8: self refresh at 25, 95, 105 and 125 C.
    for state in (IddState.IDD6, IddState.IDD6DS):
        for t in (25, 95, 105, 125):
            for rail in LPDDR5_RAILS:
                assert p.current(state, rail, t) is not None, (state, rail, t)
    assert len(p.currents) == 14 * 4 + 2 * 4 * 4


@pytest.mark.parametrize("cid", MICRON)
def test_micron_lpddr5_spot_values(components, cid):
    """Spot checks against the datasheet (Rev. G 10/2023, Tables 7 and 8)."""
    p = components[cid].memory.power
    v = lambda s, r, t=None: p.current(s, r, t).current_ma  # noqa: E731
    assert v(IddState.IDD0, DramRail.VDD2H) == 45.0
    assert v(IddState.IDD2P, DramRail.VDD2H) == 2.5
    assert v(IddState.IDD3N, DramRail.VDD2H) == 39.0
    assert v(IddState.IDD4R, DramRail.VDD2H) == 372.0
    assert v(IddState.IDD4W, DramRail.VDD2H) == 310.0
    assert v(IddState.IDD5, DramRail.VDD1) == 23.0
    assert v(IddState.IDD6, DramRail.VDD2H, 95) == 14.5
    # IDD4RQ is the table's one typical value.
    rq = p.current(IddState.IDD4R, DramRail.VDDQ)
    assert rq.current_ma == 106.0 and rq.statistic == IddStatistic.TYPICAL
    # Table 8, note 1: self refresh at 25 C is typical, reference only; at
    # 95 C and above it is the guaranteed maximum.
    sr25 = [c for c in p.currents if c.temperature_c == 25]
    assert len(sr25) == 8
    typical = [c for c in p.currents if c.statistic == IddStatistic.TYPICAL]
    assert typical == [rq, *sr25]
    hot = [c for c in p.currents if c.temperature_c is not None and c.temperature_c >= 95]
    assert len(hot) == 24 and all(c.statistic == IddStatistic.MAX for c in hot)
    assert p.rail_voltage(DramRail.VDD2H).nominal_v == 1.05
    assert p.rail_voltage(DramRail.VDDQ).nominal_v == 0.5


@pytest.mark.parametrize("cid, dies, ranks", [(MICRON[0], 8, 2), (MICRON[1], 4, 1)])
def test_micron_package_organization(components, cid, dies, ranks):
    """Table 2: one x16 die per channel per rank, 8 Gb per die."""
    m = components[cid].memory
    assert (m.dies, m.ranks) == (dies, ranks)
    assert m.dies == m.channels * m.ranks
    assert m.capacity_gbit / m.dies == 8


# ---------------------------------------------------------------------------
# Micron Y52P LPDDR5X (MT62F1G64D4EK-023 WT:C), the T64 modules' stand-in
# ---------------------------------------------------------------------------

LPDDR5X = "micron_mt62f1g64d4ek"


def test_micron_lpddr5x_has_every_state_on_every_rail(components):
    m = components[LPDDR5X].memory
    p = m.power
    assert p is not None and p.data_rate_mtps == m.max_data_rate_mtps == 8533
    assert p.temperature_grade == "WT"
    assert {r.rail for r in p.rails} == LPDDR5_RAILS
    # Table 18: every state but self refresh on all four rails, once each.
    for state in IddState:
        if state in (IddState.IDD6, IddState.IDD6DS):
            continue
        for rail in LPDDR5_RAILS:
            assert p.current(state, rail) is not None, (state, rail)
    # Table 20: self refresh at 25, 45, 65 and 85 C.
    for state in (IddState.IDD6, IddState.IDD6DS):
        for t in (25, 45, 65, 85):
            for rail in LPDDR5_RAILS:
                assert p.current(state, rail, t) is not None, (state, rail, t)
    assert len(p.currents) == 14 * 4 + 2 * 4 * 4


def test_micron_lpddr5x_spot_values(components):
    """Spot checks against the Y52P datasheet (Rev. H 03/2025): Table 18's
    x16 Mode, 8533 Mb/s column, and Table 20."""
    p = components[LPDDR5X].memory.power
    v = lambda s, r, t=None: p.current(s, r, t).current_ma  # noqa: E731
    assert v(IddState.IDD0, DramRail.VDD2H) == 53.0
    assert v(IddState.IDD2N, DramRail.VDD2H) == 32.5
    assert v(IddState.IDD3N, DramRail.VDD2H) == 40.0
    assert v(IddState.IDD4R, DramRail.VDD2H) == 430.0
    assert v(IddState.IDD4R, DramRail.VDD1) == 20.5
    assert v(IddState.IDD4W, DramRail.VDD2H) == 280.0
    assert v(IddState.IDD5, DramRail.VDD2H) == 205.0
    assert v(IddState.IDD5AB, DramRail.VDD2H) == 47.0
    # Table 20 states VDD2L and VDDQ below 85 C in uA: 2 uA and 30 uA.
    assert v(IddState.IDD6, DramRail.VDD2L, 25) == 0.002
    assert v(IddState.IDD6, DramRail.VDDQ, 65) == 0.03
    assert v(IddState.IDD6, DramRail.VDD2H, 85) == 21.0
    rq = p.current(IddState.IDD4R, DramRail.VDDQ)
    assert rq.current_ma == 121.0 and rq.statistic == IddStatistic.TYPICAL
    # Table 20, note 1: 25, 45 and 65 C are typical; 85 C is the maximum.
    cool = [c for c in p.currents if c.temperature_c is not None and c.temperature_c < 85]
    assert len(cool) == 24
    typical = [c for c in p.currents if c.statistic == IddStatistic.TYPICAL]
    assert typical == [rq, *cool]
    hot = [c for c in p.currents if c.temperature_c == 85]
    assert len(hot) == 8 and all(c.statistic == IddStatistic.MAX for c in hot)


def test_micron_lpddr5x_package_organization(components):
    """Array configuration "1Gb x 64 (1Gbx16 x 1 Die x 4Ch x 1R)": one x16 die
    per channel, 16 Gb per die."""
    m = components[LPDDR5X].memory
    assert (m.dies, m.channels, m.ranks) == (4, 4, 1)
    assert m.capacity_gbit / m.dies == 16
