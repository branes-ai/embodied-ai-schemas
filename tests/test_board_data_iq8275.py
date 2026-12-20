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
    assert "2.35 GHz" in soc.notes  # CPU boost: stated, but not a die clock pair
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


def test_soc_leaves_unpublished_die_and_power_unset(soc):
    # #134: unpublished figures are gaps, not estimates.
    die = soc.dies[0]
    for field in (
        "process_node_id",
        "die_size_mm2",
        "transistors_billion",
        "silicon_bin",
        "clocks",
    ):
        assert getattr(die, field) is None, field
    assert soc.power is None
    assert soc.swapc2 is None  # no die cost without a die size; no package height
    for word in ("process node", "die size", "power envelope", "#134", "placeholder"):
        assert word in soc.notes


def test_boards_contain_the_soc(products):
    for pid in BOARDS:
        board = products[pid]
        assert board.kind.value == "board"
        assert [r.id for r in board.contains][0] == "qualcomm_iq8275"
        # The Ventuno Q's STM32H5F5 runs embodied-ai-workloads' MCU results (#79).
        mcu = ["stmicro_stm32h5f5"] if pid == "arduino_ventuno_q" else []
        assert [r.id for r in board.contains][1:] == mcu
        assert board.performance.int8_tops == 40.0
        # The SoC is not placed on either board: neither source locates it.
        assert all(p.product_id is None for p in board.board.placements)


def test_ventuno_q_layout_from_the_step_model(products):
    layout = products["arduino_ventuno_q"].board
    placed = {p.instance_id: p for p in layout.placements}
    assert all(p.fidelity.value == "exact" for p in placed.values())
    # Spot checks against the STEP extract (schema frame: x along the 160 mm length).
    assert (placed["J_M2"].x_mm, placed["J_M2"].y_mm) == (34.17, 72.5)
    assert placed["J_MEDIA"].side.value == "bottom"
    assert placed["J_TB"].quantity == 3 and placed["J_TB"].region_mm == (25.5, 8.1)
    listed = {r.component_id: r.count for r in layout.components}
    assert listed["generic_resistor_0201"] == 379 and listed["generic_capacitor_0201"] == 258
    assert listed["hirose_tf31_22s_0_5sh"] == 3


def test_evk_layout_is_illustrative(products):
    layout = products["qualcomm_iq8275_evk"].board
    assert layout.pcb.outline_mm.basis.value == "estimated"
    assert all(p.fidelity.value == "illustrative" for p in layout.placements)
    placed = {p.instance_id for p in layout.placements}
    assert {"JEXP1", "JEXP4", "J_PCIE1", "J_ETH", "J_DC", "M2_WLAN", "U_FTDI"} <= placed
    listed = {r.component_id: r.count for r in layout.components}
    assert listed["ti_hd3ss3220irnht"] == 2 and listed["qualcomm_qca8081"] == 1


def test_board_layouts_pass_the_catalog_check(products):
    from embodied_schemas.board_layout import check_board_layout
    from embodied_schemas.loaders import load_board_components

    sub = {pid: products[pid] for pid in BOARDS}
    assert check_board_layout(sub, load_board_components()) == ([], [])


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
def test_boards_have_no_power_to_resolve(products, pid):
    # Neither board publishes power, so there is no thermal profile to bind
    # cooling, and resolve_swapc2 says so instead of guessing.
    board = products[pid]
    assert board.power is None
    with pytest.raises(ValueError, match="no power envelope"):
        resolve_swapc2(board, products=products)
