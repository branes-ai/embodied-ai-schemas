"""Chips without die figures say why (#4 exit criterion).

#4's backfill of die sizes and transistor counts takes only figures the chip's vendor states
(owner's decision, 2026-12-23). A chip whose dies have no die size, or neither figure, keeps them
unset (``None`` = not published), and its ``notes`` must say why.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products

RULE = "the catalog takes only vendor-stated die figures (#4, owner's decision, 2026-12-23)"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


def _chips(products):
    return [p for p in products.values() if p.kind == ProductKind.CHIP and p.dies]


def _notes(product) -> str:
    return " ".join(product.notes.split())


def _expected_reason(product) -> str | None:
    """The reason the notes must give, or None when the dies carry their figures."""
    no_size = all(d.die_size_mm2 is None for d in product.dies)
    no_count = all(d.transistors_billion is None for d in product.dies)
    if no_size and no_count:
        return "Die size and transistor count unset: no "
    if no_size:
        return "Die size unset: "
    return None


def test_every_chip_without_die_figures_says_why(products):
    missing = [
        p.id
        for p in _chips(products)
        if (reason := _expected_reason(p)) is not None
        and not (reason in _notes(p) and RULE in _notes(p))
    ]
    assert missing == []


def test_a_chip_with_die_figures_does_not_claim_they_are_unset(products):
    wrong = [
        p.id
        for p in _chips(products)
        if _expected_reason(p) is None and "only vendor-stated die figures" in _notes(p)
    ]
    assert wrong == []


def test_the_reason_names_the_case():
    """Neither figure, and a count without an area, are told apart."""

    class Die:
        def __init__(self, size, count):
            self.die_size_mm2, self.transistors_billion = size, count

    class Chip:
        def __init__(self, *dies):
            self.dies = dies

    assert _expected_reason(Chip(Die(None, None))) == "Die size and transistor count unset: no "
    assert _expected_reason(Chip(Die(None, 55.0))) == "Die size unset: "
    assert _expected_reason(Chip(Die(600.0, 80.0))) is None
    assert _expected_reason(Chip(Die(600.0, None))) is None


def test_some_chips_are_covered(products):
    """Guard against the check passing vacuously: some chips have no figures today."""
    assert any(_expected_reason(p) is not None for p in _chips(products))
