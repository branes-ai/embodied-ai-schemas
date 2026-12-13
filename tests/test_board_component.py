"""Board-component schema (branes-ai/embodied-ai-schemas#120).

Covers the entry's validators (sub-specs only on their categories, generic
vs specific parts, figure ranges), the mating-reference check, and the
loader / integrity wiring.
"""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from embodied_schemas import (
    BoardComponentCategory,
    BoardComponentEntry,
    check_board_component_references,
    load_board_components,
)
from embodied_schemas.loaders import validate_data_integrity

SV = {"basis": "datasheet", "confidence": "theoretical", "source": "test datasheet"}


def _sv(value: float) -> dict:
    return {"value": value, **SV}


def _entry(**overrides) -> dict:
    base = {
        "id": "generic_cap_0402",
        "name": "0402 ceramic capacitor",
        "category": "passive",
        "package": "0402",
        "source": "test",
        "last_updated": "2026-12-09",
    }
    base.update(overrides)
    return base


def _connector(cid: str, mates: list[str]) -> dict:
    return _entry(
        id=cid,
        name=cid,
        category="connector",
        connector={"kind": "board_to_board", "positions": 100, "mates_with": mates},
    )


# ---------------------------------------------------------------------------
# Entry validators
# ---------------------------------------------------------------------------


def test_minimal_generic_entry():
    e = BoardComponentEntry.model_validate(_entry())
    assert e.category is BoardComponentCategory.PASSIVE
    assert e.is_generic
    assert e.footprint_mm2 is None  # no dimensions: a gap, not zero


def test_specific_part_needs_vendor():
    with pytest.raises(ValidationError, match="needs its vendor"):
        BoardComponentEntry.model_validate(_entry(part_number="GRM155R71C104KA88D"))
    e = BoardComponentEntry.model_validate(
        _entry(part_number="GRM155R71C104KA88D", vendor="murata")
    )
    assert not e.is_generic


def test_id_pattern():
    with pytest.raises(ValidationError):
        BoardComponentEntry.model_validate(_entry(id="Bad-Id"))


def test_dimensions_give_footprint():
    e = BoardComponentEntry.model_validate(
        _entry(
            dimensions_mm={"length_mm": 1.0, "width_mm": 0.5, "height_mm": 0.5, **SV},
            mass_g=_sv(0.001),
        )
    )
    assert e.footprint_mm2 == pytest.approx(0.5)


def test_mass_must_be_positive():
    with pytest.raises(ValidationError, match="mass_g"):
        BoardComponentEntry.model_validate(_entry(mass_g=_sv(0.0)))


def test_die_cost_rejected():
    with pytest.raises(ValidationError, match="die_cost_usd"):
        BoardComponentEntry.model_validate(_entry(cost={"die_cost_usd": _sv(1.0)}))
    e = BoardComponentEntry.model_validate(_entry(cost={"unit_price_1k_usd": _sv(0.002)}))
    assert e.cost.unit_price_1k_usd.value == 0.002


def test_dram_needs_dram_type():
    with pytest.raises(ValidationError, match="dram_type"):
        BoardComponentEntry.model_validate(
            _entry(id="generic_x", category="dram", memory={"flash_type": "emmc"})
        )
    e = BoardComponentEntry.model_validate(
        _entry(
            id="generic_lpddr5",
            category="dram",
            memory={"dram_type": "lpddr5", "capacity_gbit": 64, "bus_width_bits": 64},
        )
    )
    assert e.memory.capacity_gbit == 64


def test_memory_needs_exactly_one_technology():
    with pytest.raises(ValidationError, match="exactly one"):
        BoardComponentEntry.model_validate(_entry(id="generic_x", category="dram", memory={}))
    with pytest.raises(ValidationError, match="exactly one"):
        BoardComponentEntry.model_validate(
            _entry(
                id="generic_x",
                category="dram",
                memory={"dram_type": "lpddr5", "flash_type": "emmc"},
            )
        )


def test_memory_spec_not_on_other_categories():
    with pytest.raises(ValidationError, match="memory spec only"):
        BoardComponentEntry.model_validate(_entry(memory={"dram_type": "lpddr5"}))


def test_pop_memory_takes_no_board_area():
    e = BoardComponentEntry.model_validate(
        _entry(
            id="generic_lpddr5_pop",
            category="dram",
            dimensions_mm={"length_mm": 12.0, "width_mm": 12.0, "height_mm": 0.6, **SV},
            memory={"dram_type": "lpddr5", "package_on_package": True},
        )
    )
    assert e.footprint_mm2 is None


def test_connector_needs_spec():
    with pytest.raises(ValidationError, match="needs a connector spec"):
        BoardComponentEntry.model_validate(_entry(category="connector"))
    with pytest.raises(ValidationError, match="connector spec only"):
        BoardComponentEntry.model_validate(_entry(connector={"kind": "fpc"}))


def test_converter_only_on_pmic_and_regulator():
    with pytest.raises(ValidationError, match="converter spec only"):
        BoardComponentEntry.model_validate(_entry(converter={"output_rails": 1}))
    e = BoardComponentEntry.model_validate(
        _entry(
            id="generic_buck",
            category="regulator",
            converter={"input_voltage_v": (3.0, 17.0), "efficiency": _sv(0.9)},
        )
    )
    assert e.converter.efficiency.value == 0.9


@pytest.mark.parametrize("eff", [0.0, 1.2])
def test_converter_efficiency_range(eff):
    with pytest.raises(ValidationError, match="efficiency"):
        BoardComponentEntry.model_validate(
            _entry(id="generic_buck", category="pmic", converter={"efficiency": _sv(eff)})
        )


def test_converter_voltage_range():
    with pytest.raises(ValidationError, match="input_voltage_v"):
        BoardComponentEntry.model_validate(
            _entry(id="generic_buck", category="pmic", converter={"input_voltage_v": (12.0, 5.0)})
        )


def test_nan_power_rejected():
    with pytest.raises(ValidationError, match="active_w"):
        BoardComponentEntry.model_validate(_entry(power={"active_w": _sv(float("nan"))}))


def test_negative_power_rejected():
    with pytest.raises(ValidationError, match="idle_w"):
        BoardComponentEntry.model_validate(_entry(power={"idle_w": _sv(-0.1)}))


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        BoardComponentEntry.model_validate(_entry(weight_g=1.0))


# ---------------------------------------------------------------------------
# Mating references
# ---------------------------------------------------------------------------


def _components(*raw: dict) -> dict[str, BoardComponentEntry]:
    entries = [BoardComponentEntry.model_validate(r) for r in raw]
    return {e.id: e for e in entries}


def test_symmetric_mates_are_clean():
    comps = _components(_connector("plug_a", ["socket_a"]), _connector("socket_a", ["plug_a"]))
    assert check_board_component_references(comps) == []


def test_missing_mate_reported():
    errors = check_board_component_references(_components(_connector("plug_a", ["nope"])))
    assert errors == ["plug_a: mates_with 'nope' is not a board component"]


def test_mate_must_be_connector():
    comps = _components(_connector("plug_a", ["generic_cap_0402"]), _entry())
    assert check_board_component_references(comps) == [
        "plug_a: mates_with 'generic_cap_0402' is not a connector"
    ]


def test_asymmetric_mate_reported():
    comps = _components(_connector("plug_a", ["socket_a"]), _connector("socket_a", []))
    assert check_board_component_references(comps) == [
        "plug_a: mates_with 'socket_a', but socket_a does not list plug_a"
    ]


# ---------------------------------------------------------------------------
# Loader and integrity wiring
# ---------------------------------------------------------------------------


def _write(path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_loader_reads_category_subdirectories(tmp_path):
    _write(tmp_path / "board-components" / "passive" / "cap.yaml", _entry())
    _write(
        tmp_path / "board-components" / "connector" / "plug.yaml",
        _connector("plug_a", ["socket_a"]),
    )
    comps = load_board_components(tmp_path)
    assert set(comps) == {"generic_cap_0402", "plug_a"}


def test_integrity_reports_bad_mate(tmp_path):
    _write(tmp_path / "board-components" / "connector" / "plug.yaml", _connector("plug_a", ["x"]))
    errors = validate_data_integrity(tmp_path)
    assert any("mates_with 'x'" in e for e in errors)


def test_integrity_reports_duplicate_id(tmp_path):
    # The later file would replace the earlier one and hide its bad mate.
    _write(tmp_path / "board-components" / "connector" / "a.yaml", _connector("plug_a", ["x"]))
    _write(tmp_path / "board-components" / "connector" / "b.yaml", _connector("plug_a", []))
    errors = validate_data_integrity(tmp_path)
    assert any("duplicate id 'plug_a'" in e for e in errors)


def test_integrity_reports_invalid_file(tmp_path):
    _write(tmp_path / "board-components" / "passive" / "bad.yaml", _entry(category="widget"))
    errors = validate_data_integrity(tmp_path)
    assert any("bad.yaml" in e for e in errors)


def test_catalog_components_are_valid():
    """Whatever the packaged catalog holds loads and cross-checks clean."""
    comps = load_board_components()
    assert check_board_component_references(comps) == []


# ---------------------------------------------------------------------------
# Seed catalog (only sourced figures; unsourced ones stay unset)
# ---------------------------------------------------------------------------

SEED_IDS = {
    "micron_mt62f512m64d4ek",
    "micron_mt62f1g64d8ek",
    "micron_mt62f1g64d4ek",
    "micron_mtfc64gbcaqtc",
    "te_2309413_1",
    "samtec_qsh_030_01_l_d_k_tr",
    "samtec_qth_030_01_l_d_a_k_tr",
    "hirose_df40c_60dp_0_4v_51",
    "hirose_df40c_60ds_0_4v",
}


@pytest.fixture(scope="module")
def catalog() -> dict[str, BoardComponentEntry]:
    return load_board_components()


def test_seed_entries_present(catalog):
    assert SEED_IDS <= set(catalog)


@pytest.mark.parametrize(
    "cid, gbit", [("micron_mt62f512m64d4ek", 32), ("micron_mt62f1g64d8ek", 64)]
)
def test_lpddr5_x64_packages(catalog, cid, gbit):
    e = catalog[cid]
    assert e.memory.dram_type.value == "lpddr5"
    assert e.memory.capacity_gbit == gbit
    assert e.memory.bus_width_bits == 64
    assert e.footprint_mm2 == pytest.approx(196.0)  # 14 x 14 mm TFBGA-441
    assert e.dimensions_mm.basis.value == "datasheet"


def test_lpddr5x_x64_package(catalog):
    e = catalog["micron_mt62f1g64d4ek"]
    assert e.memory.dram_type.value == "lpddr5x"
    assert e.memory.capacity_gbit == 64
    assert e.memory.bus_width_bits == 64
    assert (e.memory.channels, e.memory.dies, e.memory.ranks) == (4, 4, 1)
    assert e.memory.max_data_rate_mtps == 8533
    assert e.footprint_mm2 == pytest.approx(196.0)  # 14 x 14 mm TFBGA-441
    assert e.dimensions_mm.basis.value == "datasheet"


def test_emmc_package(catalog):
    e = catalog["micron_mtfc64gbcaqtc"]
    assert e.memory.flash_type.value == "emmc"
    assert e.footprint_mm2 == pytest.approx(149.5)  # 11.5 x 13 mm LFBGA-153


def test_voxl2_connector_pairs_mate(catalog):
    assert catalog["samtec_qsh_030_01_l_d_k_tr"].connector.mates_with == [
        "samtec_qth_030_01_l_d_a_k_tr"
    ]
    assert catalog["hirose_df40c_60dp_0_4v_51"].connector.pitch_mm == 0.4


def test_unsourced_figures_stay_unset(catalog):
    """No seed source states a mass, a dated price or the SO-DIMM stack
    height; they are gaps, not guesses."""
    for cid in SEED_IDS:
        assert catalog[cid].mass_g is None, cid
        assert catalog[cid].cost is None, cid
    assert catalog["te_2309413_1"].connector.mated_height_mm is None
