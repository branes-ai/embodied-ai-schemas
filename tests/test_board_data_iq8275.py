"""Qualcomm Dragonwing IQ-8275, its EVK and the Arduino Ventuno Q
(branes-ai/embodied-ai-schemas#124).

Stated figures are pinned to their sources; unpublished SWaP-C2 values stay
unset, and the SoC's schema-required estimates are named in its notes.
"""

from __future__ import annotations

import pytest

from embodied_schemas import load_compute_products
from embodied_schemas.swapc2 import resolve_swapc2

BOARDS = ("qualcomm_iq8275_evk", "arduino_ventuno_q")


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def soc(products):
    return products["qualcomm_iq8275"]


def test_soc_stated_figures(soc):
    assert soc.kind.value == "chip"
    assert soc.sku.part_number == "QCS8275-0-AA"
    assert soc.performance.int8_tops == 40.0
    assert soc.dies[0].clocks.boost_clock_mhz == 2350.0
    block = soc.dies[0].blocks[0]
    assert [f.num_units for f in block.compute_fabrics] == [2, 4]  # HMX x2, HVX x4
    assert block.theoretical_performance.peak_ops_per_sec_by_precision["int8"] == 40e12
    assert (soc.memory.memory_gb, soc.memory.memory_type) == (32.0, "LPDDR5")
    assert soc.environmental.operating_temp_c == [-40.0, 125.0]
    assert (soc.interfaces.pcie_lanes, soc.interfaces.pcie_gen) == (6, 4)


def test_soc_fabrics_reproduce_the_stated_tops(soc):
    block = soc.dies[0].blocks[0]
    clock_hz = block.clock_domain.sustained_hz
    total = sum(
        f.num_units * f.ops_per_unit_per_clock["int8"] * clock_hz for f in block.compute_fabrics
    )
    assert total == pytest.approx(40e12, rel=0.001)


def test_soc_derived_bandwidth(soc):
    # 4 x 16-bit channels at 6400 MT/s
    assert soc.memory.memory_bandwidth_gbps == pytest.approx(64 / 8 * 6.4)


def test_soc_notes_name_the_estimates(soc):
    for word in ("process node", "die size", "transistor", "power envelope", "placeholder"):
        assert word in soc.notes
    assert soc.swapc2.size is None  # package height is not published


def test_boards_contain_the_soc(products):
    for pid in BOARDS:
        board = products[pid]
        assert board.kind.value == "board"
        assert [r.id for r in board.contains] == ["qualcomm_iq8275"]
        assert board.performance.int8_tops == 40.0
    # The EVK has no public CAD model; the Ventuno Q has its PCB outline only.
    assert products["qualcomm_iq8275_evk"].board is None
    layout = products["arduino_ventuno_q"].board
    assert layout.components == [] and layout.placements == []


@pytest.mark.parametrize("pid", BOARDS)
def test_boards_leave_unpublished_values_unset(products, pid):
    s = products[pid].swapc2
    assert s.weight is None
    assert s.cost is None


def test_evk_figures(products):
    evk = products["qualcomm_iq8275_evk"]
    d = evk.swapc2.size.dimensions_mm
    assert (d.length_mm, d.width_mm, d.height_mm) == (106.0, 106.0, 46.0)
    assert d.basis.value == "datasheet"
    assert evk.swapc2.power.input_voltage_v == (12.0, 36.0)
    assert evk.memory.memory_gb == 12.0
    assert evk.sku.part_number == "EVK-IQ8275-STARTER-1.0"


def test_ventuno_q_figures(products):
    v = products["arduino_ventuno_q"]
    d = v.swapc2.size.dimensions_mm
    assert (d.length_mm, d.width_mm, d.height_mm) == (160.72, 103.0, 34.15)
    assert d.basis.value == "derived" and "ABX00181-step" in d.source
    assert "160 x 95 x 35" in d.notes and "160 x 100 x 25.8" in d.notes
    pcb = v.board.pcb.outline_mm
    assert (pcb.length_mm, pcb.width_mm, pcb.height_mm) == (160.0, 100.0, 2.0)
    assert v.memory.memory_gb == 16.0
    assert v.vendor == "arduino"
    i = v.interfaces
    assert (i.displayport, i.pcie_gen, i.pcie_lanes) == (1, 4, 4)
    assert v.swapc2.power.input_voltage_v == (7.0, 24.0)


@pytest.mark.parametrize("pid", BOARDS)
def test_board_cooling_is_not_counted_twice(products, pid):
    # Each board's size already includes its heatsink and fan, so the bound
    # cooling is integral (0 mass / volume / cost) and the resolved envelope
    # is the board's own size, not size + a separate cooler on top.
    board = products[pid]
    assert board.power.thermal_profiles[0].cooling_solution_id == f"{pid}_integral_fan"
    r = resolve_swapc2(board, products=products)
    d = board.swapc2.size.dimensions_mm
    e = r.envelope
    assert (e.length_mm, e.width_mm, e.height_mm) == (d.length_mm, d.width_mm, d.height_mm)
