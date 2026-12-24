"""Chips without die figures say why (#4 exit criterion).

#4's backfill of unset die sizes and transistor counts takes only figures the chip's vendor
states (owner's decision, 2026-12-23); the die figures already in the catalog, estimates among
them, are not affected. A chip whose dies have no die size, or neither figure, keeps them unset
(``None`` = not published), and its ``notes`` must say so, with the reason.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products

RULE = (
    "#4's backfill of unset die figures takes only vendor-stated ones "
    "(owner's decision, 2026-12-23)"
)
NEITHER = "Die size and transistor count unset:"
NO_AREA = "Die size unset:"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


def _chips(products):
    return [p for p in products.values() if p.kind == ProductKind.CHIP and p.dies]


def _notes(product) -> str:
    return " ".join(product.notes.split())


def _expected_claim(dies) -> str | None:
    """The unset claim the dies call for, or None when they carry a die size."""
    no_size = all(d.die_size_mm2 is None for d in dies)
    no_count = all(d.transistors_billion is None for d in dies)
    if no_size and no_count:
        return NEITHER
    if no_size:
        return NO_AREA
    return None


BOTH_CLAIMS = "both unset claims"


def _claim_in(notes: str) -> str | None:
    """The unset claim the notes make, whatever else they say."""
    if NEITHER in notes and NO_AREA in notes:
        return BOTH_CLAIMS  # contradictory: matches no dies
    if NEITHER in notes:
        return NEITHER
    if NO_AREA in notes:
        return NO_AREA
    return None


def _problem(dies, notes: str) -> str | None:
    """Why the notes do not match the dies, or None when they do."""
    expected, claimed = _expected_claim(dies), _claim_in(notes)
    if claimed != expected:
        return f"notes claim {claimed!r}, dies call for {expected!r}"
    if expected is not None and RULE not in notes:
        return "the unset claim does not name the rule"
    return None


def test_every_chips_notes_match_its_die_figures(products):
    problems = {p.id: why for p in _chips(products) if (why := _problem(p.dies, _notes(p)))}
    assert problems == {}


class _Die:
    def __init__(self, size, count):
        self.die_size_mm2, self.transistors_billion = size, count


UNSET = [_Die(None, None)]
COUNT_ONLY = [_Die(None, 55.0)]
BOTH = [_Die(600.0, 80.0)]
REASON = f"{NEITHER} no Qualcomm document found states either, and {RULE}."
COUNT_ONLY_REASON = f"{NO_AREA} AWS states the transistor count but no die area, and {RULE}."


@pytest.mark.parametrize(
    "dies, notes, ok",
    [
        (UNSET, REASON, True),
        (
            COUNT_ONLY,
            f"{NO_AREA} AWS states the transistor count but no die area, and {RULE}.",
            True,
        ),
        (BOTH, "Stated: 600 mm2, 80 billion.", True),
        (UNSET, "No die figures.", False),  # no claim
        (UNSET, f"{NEITHER} not published.", False),  # a claim without the rule
        (COUNT_ONLY, REASON, False),  # the wrong case
        (BOTH, f"{NEITHER} no Qualcomm document found states either.", False),  # stale, no rule
        (BOTH, REASON, False),  # stale, with the rule
        (BOTH, f"Stated: 600 mm2. {RULE}.", True),  # the rule alone claims nothing unset
        (UNSET, f"{REASON} {COUNT_ONLY_REASON}", False),  # both claims, the right one first
        (COUNT_ONLY, f"{REASON} {COUNT_ONLY_REASON}", False),  # both claims
    ],
)
def test_problem_detects_each_case(dies, notes, ok):
    assert (_problem(dies, notes) is None) is ok


def test_some_chips_make_the_claim(products):
    """Guard against the check passing vacuously: some chips have no figures today."""
    assert any(_expected_claim(p.dies) is not None for p in _chips(products))
