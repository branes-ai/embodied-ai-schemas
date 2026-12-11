"""Board data for ModalAI VOXL 2 and the Jetson Orin NX / Nano modules
(branes-ai/embodied-ai-schemas#123).

VOXL 2's layout comes from ModalAI's STEP model; the Jetson parts lists use
stand-in LPDDR5 packages matching the datasheet memory configuration.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from embodied_schemas import (
    check_board_layout,
    load_board_components,
    load_compute_products,
)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def components():
    return load_board_components()


@pytest.fixture(scope="module")
def voxl2(products):
    return products["modalai_voxl2"]


def test_catalog_layouts_are_clean(products, components):
    assert check_board_layout(products, components) == ([], [])


# ---------------------------------------------------------------------------
# VOXL 2
# ---------------------------------------------------------------------------


def test_voxl2_swapc2(voxl2):
    assert voxl2.kind.value == "module"
    assert [r.id for r in voxl2.contains] == ["qualcomm_qrb5165"]
    d = voxl2.swapc2.size.dimensions_mm
    assert (d.length_mm, d.width_mm) == (70.0, 36.0)
    assert voxl2.swapc2.weight.mass_g.value == 16.0
    assert voxl2.swapc2.weight.mass_g.basis.value == "datasheet"


def test_voxl2_pcb_matches_module_outline(voxl2):
    pcb = voxl2.board.pcb
    assert (pcb.outline_mm.length_mm, pcb.outline_mm.width_mm) == (70.0, 36.0)
    assert pcb.outline_mm.height_mm == pytest.approx(1.002)
    assert pcb.layers is None  # not stated: a gap


def test_voxl2_parts_list(voxl2):
    counts = {r.component_id: r.count for r in voxl2.board.components}
    passives = sum(n for cid, n in counts.items() if cid.startswith("generic_"))
    assert passives == 370  # 225 C + 145 R in the CAD model
    assert counts["hirose_df40c_60dp_0_4v_51"] == 3


def test_voxl2_placements(voxl2):
    placed = {p.instance_id: p for p in voxl2.board.placements}
    assert set(placed) == {
        "U1",
        "J2",
        "J3",
        "J4",
        "J5",
        "J6",
        "J7",
        "J8",
        "J9",
        "J10",
        "J18",
        "J19",
    }
    u1 = placed["U1"]
    assert u1.product_id == "qualcomm_qrb5165" and u1.side.value == "bottom"
    assert (u1.body_mm.length_mm, u1.body_mm.width_mm) == (26.8, 14.9)
    assert all(p.fidelity.value == "exact" for p in placed.values())
    assert {i for i, p in placed.items() if p.overhangs_edge} == {"J4", "J9"}


def test_voxl2_placed_parts_have_bodies(voxl2, components):
    for p in voxl2.board.placements:
        if p.component_id is not None:
            assert components[p.component_id].dimensions_mm is not None, p.instance_id


#: Part masses a manufacturer document states (Murata datasheets, per piece).
SOURCED_MASSES_G = {
    "generic_capacitor_0402": 0.0016,
    "generic_capacitor_0603": 0.0063,
    "generic_capacitor_0805": 0.019,
}


def test_only_sourced_masses_are_seeded(components):
    """Masses come from a manufacturer document or stay gaps."""
    seeded = {cid: c.mass_g for cid, c in components.items() if c.mass_g is not None}
    assert {cid: m.value for cid, m in seeded.items()} == SOURCED_MASSES_G
    for m in seeded.values():
        assert m.basis.value == "datasheet" and "Murata" in m.source and "1 piece" in m.source


def test_capacitor_masses_are_ceramic_density(components):
    """Mass / body volume near MLCC density (~6 g/cm3) guards unit slips."""
    for cid, grams in SOURCED_MASSES_G.items():
        d = components[cid].dimensions_mm
        density = grams / (d.length_mm * d.width_mm * d.height_mm / 1000.0)
        assert 3.0 < density < 9.0, (cid, density)


# ---------------------------------------------------------------------------
# Jetson parts lists
# ---------------------------------------------------------------------------

JETSON_BOARDS = {
    "nvidia_jetson_orin_nx_16gb": ("micron_mt62f1g64d8ek", 2),
    "nvidia_jetson_orin_nx_8gb": ("micron_mt62f512m64d4ek", 2),
    "nvidia_jetson_orin_nano_8gb": ("micron_mt62f512m64d4ek", 2),
    "nvidia_jetson_orin_nano_4gb": ("micron_mt62f512m64d4ek", 1),
}


@pytest.mark.parametrize("pid, expected", JETSON_BOARDS.items())
def test_jetson_memory_matches_datasheet(products, components, pid, expected):
    product = products[pid]
    (ref,) = product.board.components
    assert (ref.component_id, ref.count) == expected
    part = components[ref.component_id]
    capacity_gb = part.memory.capacity_gbit * ref.count / 8
    assert capacity_gb == product.memory.memory_gb
    assert product.board.placements == []


# Module size 69.6 x 45 mm and the drawing's 1.20 mm PCB (DS-11105-001 and
# DS-10712-001).
PCB_SOURCES = {
    "nvidia_jetson_orin_nano_8gb": "nvidia_jetson_orin_nano_ds",
    "nvidia_jetson_orin_nano_4gb": "nvidia_jetson_orin_nano_ds",
    "nvidia_jetson_orin_nx_16gb": "nvidia_jetson_orin_nx_ds_v1_0",
    "nvidia_jetson_orin_nx_8gb": "nvidia_jetson_orin_nx_ds_v1_0",
}


@pytest.mark.parametrize("pid, source", PCB_SOURCES.items())
def test_pcb_is_the_datasheet_outline(products, pid, source):
    pcb = products[pid].board.pcb
    out = pcb.outline_mm
    assert (out.length_mm, out.width_mm, out.height_mm) == (69.6, 45.0, 1.2)
    assert out.basis.value == "datasheet"
    assert f"{pid}.height.pcb_thickness@{source}" in out.source
    assert pcb.layers is None and pcb.material is None  # not stated: gaps


@pytest.mark.parametrize("pid", PCB_SOURCES)
def test_pcb_thickness_is_not_the_module_height(products, pid):
    """The PCB thickness is a variant of ``height``. It must not become the
    module's envelope height, which no source states for these modules."""
    assert products[pid].swapc2.size is None


def test_jetson_bus_widths(products, components):
    widths = {"nvidia_jetson_orin_nano_4gb": 64}
    for pid in JETSON_BOARDS:
        (ref,) = products[pid].board.components
        width = components[ref.component_id].memory.bus_width_bits * ref.count
        assert width == widths.get(pid, 128), pid


def test_agx_has_no_board_yet(products):
    assert products["nvidia_jetson_agx_orin_64gb"].board is None


def test_jetson_generator_is_in_sync():
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "generate_jetson_skus.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stdout + result.stderr
