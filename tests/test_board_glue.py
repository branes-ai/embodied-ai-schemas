"""Board glue from published BOMs (#189): each board's listed components are held to
the BOM lines recorded in ``data/sources/observations/board_glue.yaml``."""

from __future__ import annotations

import csv
from collections import defaultdict

import pytest

from embodied_schemas.board_component import BoardComponentCategory
from embodied_schemas.compute_product import ComputeProduct
from embodied_schemas.loaders import load_board_components, load_compute_products
from embodied_schemas.sources import SourceDB, load_source_db

BOARDS = ["beagleboard_beaglebone_ai_64", "beagleboard_beagley_ai"]


@pytest.fixture(scope="module")
def db() -> SourceDB:
    return load_source_db()


@pytest.fixture(scope="module")
def products() -> dict[str, ComputeProduct]:
    return load_compute_products()


def _bom_counts(db: SourceDB, board: str) -> dict[str, int]:
    """Component id -> parts, summed over the board's recorded BOM lines."""
    counts: dict[str, int] = defaultdict(int)
    for obs in db.observations.values():
        if obs.subject == board and obs.quantity == "part_count":
            counts[str(obs.conditions["component_id"])] += int(obs.value)
    return dict(counts)


@pytest.mark.parametrize("board", BOARDS)
def test_listed_counts_are_the_bom_lines(db: SourceDB, products, board: str) -> None:
    listed = {ref.component_id: ref.count for ref in products[board].board.components}
    assert listed == _bom_counts(db, board)


@pytest.mark.parametrize("board", BOARDS)
def test_bom_quotes_are_fitted_rows(db: SourceDB, board: str) -> None:
    for key, obs in db.observations.items():
        if obs.subject == board and obs.quantity == "part_count":
            assert ",DNP," not in obs.quote, key
            assert obs.variant == f"bom_item_{obs.quote.split(',', 1)[0]}", key


def test_bbai64_power_tree(products) -> None:
    """The figures graphs' glue model (PM-3) fits to, as the BOM states them."""
    components = load_board_components()
    listed = {ref.component_id: ref.count for ref in products[BOARDS[0]].board.components}
    by_category: dict[BoardComponentCategory, int] = defaultdict(int)
    for cid, n in listed.items():
        by_category[components[cid].category] += n
    assert by_category[BoardComponentCategory.PMIC] == 2  # two TPS6594-Q1
    assert by_category[BoardComponentCategory.REGULATOR] == 4  # TPS62813, LM5141, 2x TPS74801
    assert by_category[BoardComponentCategory.INDUCTOR] == 12
    assert listed["generic_resistor_0201"] == 275
    assert listed["generic_capacitor_0201"] == 264
    pmic = components["ti_tps65941111rwerq1"]
    assert pmic.converter.output_rails == 9  # '5 buck & 4 LDO'
    assert pmic.pin_count == 56


def test_bbai64_mass_and_outline(db: SourceDB, products) -> None:
    board = products[BOARDS[0]]
    mass = board.swapc2.weight.mass_g
    assert mass.value == db.observations[mass.observations[0]].value == 192.0
    outline = board.board.pcb.outline_mm
    assert (outline.length_mm, outline.width_mm, outline.height_mm) == (102.5, 80.0, 2.0)


def test_beagley_ai_power_tree(products) -> None:
    components = load_board_components()
    listed = {ref.component_id: ref.count for ref in products[BOARDS[1]].board.components}
    by_category: dict[BoardComponentCategory, int] = defaultdict(int)
    for cid, n in listed.items():
        by_category[components[cid].category] += n
    assert by_category[BoardComponentCategory.PMIC] == 1  # TPS6521910
    assert by_category[BoardComponentCategory.REGULATOR] == 4  # TPS62872, TPS62A06, 2x TPS74801
    assert by_category[BoardComponentCategory.INDUCTOR] == 5
    assert listed["generic_resistor_0201"] == 233
    assert listed["generic_capacitor_0201"] == 220
    assert components["ti_tps6521910rsmr"].converter.output_rails == 7  # '3x DC-DC and 4x LDO'
    assert products[BOARDS[1]].board.pcb.layers.value == 14


@pytest.mark.parametrize("board", BOARDS)
def test_bom_counts_are_the_quoted_quantities(db: SourceDB, board: str) -> None:
    """Each line's count is its quoted row's Quantity column (the second field)."""
    for key, obs in db.observations.items():
        if obs.subject == board and obs.quantity == "part_count":
            row = next(csv.reader([obs.quote]))
            assert int(row[1]) == obs.value, key


@pytest.mark.parametrize("board", BOARDS)
def test_pcb_observations_match_the_outline(db: SourceDB, products, board: str) -> None:
    outline = products[board].board.pcb.outline_mm
    for key in outline.observations:
        axis = key.split(".")[1]
        assert db.observations[key].value == getattr(outline, f"{axis}_mm"), key


def test_am67a_cpu_block_has_its_own_peak(products) -> None:
    """The 4 TOPS headline is the accelerators': the CPU block must not take it."""
    peak = products["ti_am67a"].performance_by_aggregation
    assert "ti_am67a" not in peak.headline_fallback
    assert peak.max["int8"] == pytest.approx(4 * 8 * 1.4e9)
    assert peak.max["fp32"] == pytest.approx(4 * 4 * 1.4e9)
