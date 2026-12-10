"""Board layout on modules (branes-ai/embodied-ai-schemas#121).

Covers PCBSpec / Placement / BoardLayout validators, the ComputeProduct
``board`` field (allowed only off silicon, omitted from dumps while unset),
and the catalog-level ``check_board_layout`` geometry checks.
"""

from __future__ import annotations

import copy

import pytest
import yaml
from pydantic import ValidationError

from embodied_schemas import (
    BoardComponentEntry,
    BoardLayout,
    ComputeProduct,
    PCBSpec,
    Placement,
    check_board_layout,
    load_compute_products,
)
from embodied_schemas.loaders import validate_data_integrity

SV = {"basis": "datasheet", "confidence": "theoretical", "source": "test drawing"}


def _sv(v: float) -> dict:
    return {"value": v, **SV}


def _dims(length: float, width: float, height: float) -> dict:
    return {"length_mm": length, "width_mm": width, "height_mm": height, **SV}


PCB = {"outline_mm": _dims(70.0, 36.0, 1.0)}


def _part(cid: str, length: float = 10.0, width: float = 10.0, height: float = 1.0) -> dict:
    return {
        "id": cid,
        "name": cid,
        "category": "dram",
        "memory": {"dram_type": "lpddr5"},
        "dimensions_mm": _dims(length, width, height),
        "source": "test",
        "last_updated": "2026-12-09",
    }


def _place(iid: str, x: float, y: float, cid: str = "part_a", **kw) -> dict:
    return {"instance_id": iid, "component_id": cid, "x_mm": x, "y_mm": y, **kw}


def _board(placements: list[dict], count: int = 4, pcb: dict | None = PCB) -> dict:
    out = {"components": [{"component_id": "part_a", "count": count}], "placements": placements}
    if pcb is not None:
        out["pcb"] = pcb
    return out


# ---------------------------------------------------------------------------
# PCBSpec
# ---------------------------------------------------------------------------


def test_pcb_minimal():
    pcb = PCBSpec.model_validate(PCB)
    assert pcb.outline_mm.footprint_mm2 == pytest.approx(70.0 * 36.0)
    assert pcb.layers is None  # a gap, not a default


def test_pcb_layers_whole_and_positive():
    PCBSpec.model_validate({**PCB, "layers": _sv(10)})
    with pytest.raises(ValidationError, match="whole number"):
        PCBSpec.model_validate({**PCB, "layers": _sv(9.5)})
    with pytest.raises(ValidationError, match="layers"):
        PCBSpec.model_validate({**PCB, "layers": _sv(0)})


def test_pcb_rejects_nan_mass():
    with pytest.raises(ValidationError, match="mass_g"):
        PCBSpec.model_validate({**PCB, "mass_g": _sv(float("nan"))})


def test_mounting_hole_inside_outline():
    PCBSpec.model_validate({**PCB, "mounting_holes": [{"x_mm": 3, "y_mm": 3, "diameter_mm": 2.2}]})
    with pytest.raises(ValidationError, match="mounting hole"):
        PCBSpec.model_validate(
            {**PCB, "mounting_holes": [{"x_mm": 71, "y_mm": 3, "diameter_mm": 2.2}]}
        )


def test_mounting_hole_radius_inside_outline():
    PCBSpec.model_validate(
        {**PCB, "mounting_holes": [{"x_mm": 1.1, "y_mm": 3, "diameter_mm": 2.2}]}
    )
    with pytest.raises(ValidationError, match="mounting hole"):
        PCBSpec.model_validate(
            {**PCB, "mounting_holes": [{"x_mm": 0.5, "y_mm": 3, "diameter_mm": 2.2}]}
        )


def test_tangent_mounting_hole_survives_rounding():
    pcb = {"outline_mm": _dims(64.3, 36.0, 1.0)}
    PCBSpec.model_validate(
        {**pcb, "mounting_holes": [{"x_mm": 63.2, "y_mm": 3, "diameter_mm": 2.2}]}
    )
    with pytest.raises(ValidationError, match="mounting hole"):
        PCBSpec.model_validate(
            {**pcb, "mounting_holes": [{"x_mm": 63.3, "y_mm": 3, "diameter_mm": 2.2}]}
        )


def test_keep_out_inside_outline():
    ko = {"x_mm": 60, "y_mm": 0, "length_mm": 20, "width_mm": 5}
    with pytest.raises(ValidationError, match="keep-out"):
        PCBSpec.model_validate({**PCB, "keep_outs": [ko]})


# ---------------------------------------------------------------------------
# Placement and BoardLayout
# ---------------------------------------------------------------------------


def test_placement_needs_exactly_one_ref():
    with pytest.raises(ValidationError, match="exactly one"):
        Placement.model_validate({"instance_id": "U1", "x_mm": 1, "y_mm": 1})
    with pytest.raises(ValidationError, match="exactly one"):
        Placement.model_validate(
            {"instance_id": "U1", "component_id": "a", "product_id": "b", "x_mm": 1, "y_mm": 1}
        )


def test_die_placement_and_body():
    p = Placement.model_validate(
        {"instance_id": "U1", "die_id": "d0", "x_mm": 5, "y_mm": 5, "body_mm": _dims(20, 20, 2)}
    )
    assert p.ref_id == "d0"
    with pytest.raises(ValidationError, match="body_mm is for a placed die or product"):
        Placement.model_validate(_place("U1", 5, 5, body_mm=_dims(1, 1, 1)))
    p = Placement.model_validate(
        {"instance_id": "U1", "product_id": "p", "x_mm": 5, "y_mm": 5, "body_mm": _dims(9, 9, 1)}
    )
    assert p.body_mm.length_mm == 9
    with pytest.raises(ValidationError, match="exactly one"):
        Placement.model_validate(
            {"instance_id": "U1", "die_id": "d0", "component_id": "a", "x_mm": 1, "y_mm": 1}
        )


def test_group_needs_region():
    with pytest.raises(ValidationError, match="region_mm"):
        Placement.model_validate(_place("C1", 5, 5, quantity=120))
    p = Placement.model_validate(_place("C1", 5, 5, quantity=120, region_mm=(8.0, 4.0)))
    assert p.ref_id == "part_a"


def test_single_part_rejects_region():
    with pytest.raises(ValidationError, match="region_mm is for groups"):
        Placement.model_validate(_place("U1", 5, 5, region_mm=(2.0, 2.0)))


def test_package_board_spec_is_still_the_gpu_class():
    import embodied_schemas

    assert embodied_schemas.BoardSpec.__module__ == "embodied_schemas.gpu"
    assert embodied_schemas.__all__.count("BoardSpec") == 1


def test_rotation_range():
    with pytest.raises(ValidationError):
        Placement.model_validate(_place("U1", 5, 5, rotation_deg=360))


def test_board_spec_valid():
    b = BoardLayout.model_validate(_board([_place("U1", 10, 10), _place("U2", 30, 10)]))
    assert [p.instance_id for p in b.placements] == ["U1", "U2"]


def test_parts_list_without_layout():
    """A concept module states its parts before anyone places them."""
    b = BoardLayout.model_validate(_board([], pcb=None))
    assert b.pcb is None and b.components[0].count == 4


def test_duplicate_instance_id():
    with pytest.raises(ValidationError, match="more than once"):
        BoardLayout.model_validate(_board([_place("U1", 10, 10), _place("U1", 30, 10)]))


def test_component_listed_twice():
    raw = _board([])
    raw["components"].append({"component_id": "part_a"})
    with pytest.raises(ValidationError, match="listed twice"):
        BoardLayout.model_validate(raw)


def test_placed_component_must_be_listed():
    with pytest.raises(ValidationError, match="not on the parts list"):
        BoardLayout.model_validate(_board([_place("U1", 10, 10, cid="other")]))


def test_more_placed_than_listed():
    with pytest.raises(ValidationError, match="3 of 'part_a' placed"):
        BoardLayout.model_validate(
            _board([_place("U1", 10, 10), _place("C1", 30, 10, quantity=2, region_mm=(4, 4))], 2)
        )


def test_placements_need_pcb():
    with pytest.raises(ValidationError, match="need a pcb"):
        BoardLayout.model_validate(_board([_place("U1", 10, 10)], pcb=None))


def test_center_inside_outline():
    with pytest.raises(ValidationError, match="outside the outline"):
        BoardLayout.model_validate(_board([_place("U1", 80, 10)]))


# ---------------------------------------------------------------------------
# ComputeProduct.board
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def catalog() -> dict[str, ComputeProduct]:
    return load_compute_products()


def _a_module(catalog) -> ComputeProduct:
    return next(p for p in catalog.values() if p.kind.value == "module")


def _a_chip(catalog) -> ComputeProduct:
    return next(p for p in catalog.values() if p.kind.value == "chip")


def test_board_omitted_from_dumps_while_unset(catalog):
    for product in catalog.values():
        if product.board is None:
            assert "board" not in product.model_dump(mode="json"), product.id


def test_board_on_module_round_trips(catalog):
    raw = _a_module(catalog).model_dump(mode="json")
    raw["board"] = _board([_place("U1", 10, 10)])
    product = ComputeProduct.model_validate(raw)
    again = ComputeProduct.model_validate(product.model_dump(mode="json"))
    assert again.board == product.board


def test_board_rejected_on_chip(catalog):
    raw = _a_chip(catalog).model_dump(mode="json")
    raw["board"] = _board([], pcb=None)
    with pytest.raises(ValidationError, match="has no board"):
        ComputeProduct.model_validate(raw)


# ---------------------------------------------------------------------------
# check_board_layout
# ---------------------------------------------------------------------------


def _check(catalog, board: dict, parts: list[dict] | None = None, contains=None):
    raw = copy.deepcopy(_a_module(catalog).model_dump(mode="json"))
    raw["board"] = board
    if contains is not None:
        raw["contains"] = contains
    product = ComputeProduct.model_validate(raw)
    comps = {
        e.id: e
        for e in (
            BoardComponentEntry.model_validate(p)
            for p in (parts if parts is not None else [_part("part_a")])
        )
    }
    products = {**catalog, product.id: product}  # contained products resolve
    return _own(check_board_layout(products, comps), product.id)


def _own(result: tuple[list[str], list[str]], pid: str) -> tuple[list[str], list[str]]:
    """Findings for one product only; catalog modules may carry boards too."""
    errors, warnings = result
    return [e for e in errors if e.startswith(f"{pid}:")], [
        w for w in warnings if w.startswith(f"{pid}:")
    ]


def test_clean_layout(catalog):
    assert _check(catalog, _board([_place("U1", 10, 10), _place("U2", 30, 10)])) == ([], [])


def test_unknown_component(catalog):
    errors, _ = _check(catalog, _board([]), parts=[])
    assert any("'part_a' is not a board component" in e for e in errors)


def test_overlap_exact_is_error_illustrative_is_warning(catalog):
    exact = [
        _place("U1", 10, 10, fidelity="exact"),
        _place("U2", 15, 10, fidelity="exact"),
    ]
    errors, warnings = _check(catalog, _board(exact))
    assert errors == [f"{_a_module(catalog).id}: U1 and U2 overlap on the top side"]
    assert warnings == []
    errors, warnings = _check(catalog, _board([_place("U1", 10, 10), _place("U2", 15, 10)]))
    assert errors == [] and len(warnings) == 1


def test_opposite_sides_do_not_overlap(catalog):
    placements = [
        _place("U1", 10, 10, fidelity="exact"),
        _place("U2", 10, 10, side="bottom", fidelity="exact"),
    ]
    assert _check(catalog, _board(placements)) == ([], [])


def test_rotation_changes_extent(catalog):
    parts = [_part("part_a", length=20.0, width=4.0)]
    # A 20 x 4 mm body at (12, 18) spans x 2..22: inside. Rotated 90 degrees at
    # (12, 5) it spans y -5..15: outside.
    assert _check(catalog, _board([_place("U1", 12, 18, fidelity="exact")]), parts) == ([], [])
    errors, _ = _check(
        catalog, _board([_place("U1", 12, 5, rotation_deg=90, fidelity="exact")]), parts
    )
    assert any("extends outside the outline" in e for e in errors)


def test_keep_out_height(catalog):
    pcb = {
        **PCB,
        "keep_outs": [
            {"x_mm": 0, "y_mm": 0, "length_mm": 20, "width_mm": 20, "max_height_mm": 0.5}
        ],
    }
    errors, _ = _check(catalog, _board([_place("U1", 10, 10, fidelity="exact")], pcb=pcb))
    assert any("1.0 mm tall in a keep-out limited to 0.5 mm" in e for e in errors)
    pcb["keep_outs"][0]["side"] = "bottom"
    assert _check(catalog, _board([_place("U1", 10, 10, fidelity="exact")], pcb=pcb)) == ([], [])


def test_no_parts_keep_out(catalog):
    pcb = {**PCB, "keep_outs": [{"x_mm": 0, "y_mm": 0, "length_mm": 20, "width_mm": 20}]}
    errors, _ = _check(catalog, _board([_place("U1", 10, 10, fidelity="exact")], pcb=pcb))
    assert any("no-parts keep-out" in e for e in errors)


def test_unknown_dimensions_are_skipped(catalog):
    part = _part("part_a")
    del part["dimensions_mm"]
    placements = [_place("U1", 10, 10, fidelity="exact"), _place("U2", 10, 10, fidelity="exact")]
    assert _check(catalog, _board(placements), parts=[part]) == ([], [])


def test_pop_memory_takes_no_area(catalog):
    part = _part("part_a")
    part["memory"]["package_on_package"] = True
    placements = [_place("U1", 10, 10, fidelity="exact"), _place("U2", 10, 10, fidelity="exact")]
    assert _check(catalog, _board(placements), parts=[part]) == ([], [])


def test_group_uses_region(catalog):
    placements = [
        _place("U1", 10, 10, fidelity="exact"),
        _place("C1", 25, 10, quantity=3, region_mm=(30.0, 4.0), fidelity="exact"),
    ]
    errors, _ = _check(catalog, _board(placements))
    assert any("U1 and C1 overlap" in e for e in errors)


def test_placed_product_must_be_contained(catalog):
    module = _a_module(catalog)
    contained = module.contains[0].id if module.contains else None
    board = _board([{"instance_id": "U9", "product_id": "not_contained", "x_mm": 5, "y_mm": 5}])
    errors, _ = _check(catalog, board)
    assert any("'not_contained', not in contains" in e for e in errors)
    if contained:
        board = _board(
            [
                {"instance_id": "U9", "product_id": contained, "x_mm": 5, "y_mm": 5},
                {"instance_id": "U8", "product_id": contained, "x_mm": 50, "y_mm": 5},
            ]
        )
        errors, _ = _check(catalog, board, contains=[{"id": contained, "count": 1}])
        assert any(f"2 of {contained!r} placed" in e for e in errors)


def test_integrity_reports_layout_errors(tmp_path, catalog):
    raw = _a_module(catalog).model_dump(mode="json")
    raw["board"] = _board([_place("U1", 10, 10)])
    raw["contains"] = []
    raw["dies"] = _a_chip(catalog).model_dump(mode="json")["dies"]
    path = tmp_path / "compute_products" / "x" / "m.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    errors = validate_data_integrity(tmp_path)
    assert any("'part_a' is not a board component" in e for e in errors)


def test_rotated_bodies_apart_do_not_overlap(catalog):
    """Bounding boxes of two 45-degree bodies overlap; the bodies do not."""
    parts = [_part("part_a", length=20.0, width=2.0)]
    placements = [
        _place("U1", 20, 10, rotation_deg=45, fidelity="exact"),
        _place("U2", 20, 14, rotation_deg=45, fidelity="exact"),
    ]
    assert _check(catalog, _board(placements), parts) == ([], [])
    placements[1]["y_mm"] = 11
    errors, _ = _check(catalog, _board(placements), parts)
    assert any("U1 and U2 overlap" in e for e in errors)


def test_rotated_body_clear_of_keep_out(catalog):
    parts = [_part("part_a", length=20.0, width=2.0)]
    ko = {"x_mm": 0, "y_mm": 0, "length_mm": 4, "width_mm": 4}
    pcb = {**PCB, "keep_outs": [ko]}
    # 45-degree body at (12, 12): its bounding box reaches (4.2, 4.2) but the
    # body itself stays clear of the 4 x 4 corner.
    placed = [_place("U1", 12, 12, rotation_deg=135, fidelity="exact")]
    assert _check(catalog, _board(placed, pcb=pcb), parts) == ([], [])


def test_pop_group_is_skipped(catalog):
    part = _part("part_a")
    part["memory"]["package_on_package"] = True
    placements = [
        _place("U1", 10, 10, fidelity="exact"),
        _place("M1", 10, 10, quantity=2, region_mm=(10.0, 10.0), fidelity="exact"),
    ]
    assert _check(catalog, _board(placements), parts=[part]) == ([], [])


def test_product_group_uses_product_height(catalog):
    module = _a_module(catalog)
    child = next(
        p
        for p in catalog.values()
        if p.swapc2 and p.swapc2.size and p.swapc2.size.dimensions_mm and p.id != module.id
    )
    h = child.swapc2.size.dimensions_mm.height_mm
    ko = {"x_mm": 0, "y_mm": 0, "length_mm": 70, "width_mm": 36, "max_height_mm": h / 2}
    board = _board(
        [
            {
                "instance_id": "G1",
                "product_id": child.id,
                "x_mm": 35,
                "y_mm": 18,
                "quantity": 2,
                "region_mm": (10.0, 10.0),
                "fidelity": "exact",
            }
        ],
        pcb={**PCB, "keep_outs": [ko]},
    )
    errors, _ = _check(catalog, board, contains=[{"id": child.id, "count": 2}])
    assert any("G1 is" in e and "keep-out limited" in e for e in errors)


def test_repeated_contains_refs_sum(catalog):
    module = _a_module(catalog)
    child = next(p.id for p in catalog.values() if p.id != module.id)
    board = _board(
        [
            {"instance_id": "S1", "product_id": child, "x_mm": 5, "y_mm": 5},
            {"instance_id": "S2", "product_id": child, "x_mm": 50, "y_mm": 5},
        ]
    )
    contains = [{"id": child, "slot": 1}, {"id": child, "slot": 2}]
    errors, _ = _check(catalog, board, contains=contains)
    assert not any("placed, but contains" in e for e in errors)


def _a_module_with_dies(catalog) -> ComputeProduct:
    return next(p for p in catalog.values() if p.kind.value == "module" and p.dies)


def test_die_placement_must_name_own_die(catalog):
    module = _a_module_with_dies(catalog)
    raw = module.model_dump(mode="json")
    die_id = module.dies[0].die_id
    raw["board"] = {
        "pcb": PCB,
        "placements": [{"instance_id": "U1", "die_id": die_id, "x_mm": 30, "y_mm": 18}],
    }
    ComputeProduct.model_validate(raw)
    raw["board"]["placements"][0]["die_id"] = "no_such_die"
    with pytest.raises(ValidationError, match="not one of the product's dies"):
        ComputeProduct.model_validate(raw)


def test_die_placed_no_more_than_the_product_has(catalog):
    module = _a_module_with_dies(catalog)
    raw = module.model_dump(mode="json")
    die_id = module.dies[0].die_id
    n = sum(d.die_id == die_id for d in module.dies)
    raw["board"] = {
        "pcb": PCB,
        "placements": [
            {"instance_id": f"U{i}", "die_id": die_id, "x_mm": 5 + 5 * i, "y_mm": 18}
            for i in range(n + 1)
        ],
    }
    with pytest.raises(ValidationError, match="placed"):
        ComputeProduct.model_validate(raw)


def test_die_body_is_checked_against_outline(catalog):
    module = _a_module_with_dies(catalog)
    raw = module.model_dump(mode="json")
    die_id = module.dies[0].die_id
    raw["board"] = {
        "pcb": PCB,
        "placements": [
            {
                "instance_id": "U1",
                "die_id": die_id,
                "x_mm": 5,
                "y_mm": 18,
                "body_mm": _dims(20, 20, 2),
                "fidelity": "exact",
            }
        ],
    }
    product = ComputeProduct.model_validate(raw)
    errors, _ = _own(check_board_layout({**catalog, product.id: product}, {}), product.id)
    assert any("U1 extends outside the outline" in e for e in errors)


def test_product_body_mm_overrides_catalog(catalog):
    module = _a_module(catalog)
    child = next(p.id for p in catalog.values() if p.id != module.id)
    board = _board(
        [
            {
                "instance_id": "U1",
                "product_id": child,
                "x_mm": 3,
                "y_mm": 18,
                "body_mm": _dims(20, 4, 1),
                "fidelity": "exact",
            }
        ]
    )
    errors, _ = _check(catalog, board, contains=[{"id": child}])
    assert any("U1 extends outside the outline" in e for e in errors)


def test_edge_overhang_is_allowed_when_declared(catalog):
    parts = [_part("part_a", length=8.0, width=12.0)]
    placed = _place("J4", 68, 11, fidelity="exact")  # spans x 64..72 on a 70 mm board
    errors, _ = _check(catalog, _board([placed]), parts)
    assert any("J4 extends outside the outline" in e for e in errors)
    placed["overhangs_edge"] = True
    assert _check(catalog, _board([placed]), parts) == ([], [])
