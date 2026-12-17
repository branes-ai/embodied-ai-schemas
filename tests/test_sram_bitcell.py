"""SRAM densities are bitcell densities and cannot exceed their bitcell (graphs#371).

An array of bitcells alone, with no decoders, sense amps or I/O, reaches
bitcell_transistors / bitcell_um2. A recorded density above that is
physically impossible; consumers apply the macro's array efficiency.
"""

import pytest
from pydantic import ValidationError

from embodied_schemas import load_process_nodes
from embodied_schemas.process_node import CircuitClass, DataConfidence, LibraryDensity

SRAM = (CircuitClass.SRAM_HD, CircuitClass.SRAM_HC, CircuitClass.SRAM_HP)

#: Nodes whose HD bitcell has no public figure yet.
NO_PUBLISHED_BITCELL = {"gf_12fdx"}


def _sram(mtx, cell, cls=CircuitClass.SRAM_HD, transistors=6):
    return LibraryDensity(
        circuit_class=cls,
        mtx_per_mm2=mtx,
        bitcell_um2=cell,
        bitcell_transistors=transistors,
        confidence=DataConfidence.THEORETICAL,
        source="test",
    )


def test_a_density_above_its_bitcell_is_rejected():
    with pytest.raises(ValidationError, match="exceeds its 0.027 um\\^2 bitcell"):
        _sram(280.0, 0.027)  # tsmc_n7's figure before graphs#371


def test_a_density_at_its_bitcell_is_accepted():
    assert _sram(222.2, 0.027).mtx_per_mm2 == 222.2
    assert _sram(296.2, 0.027, transistors=8).bitcell_transistors == 8


def test_a_bitcell_is_for_sram_only():
    with pytest.raises(ValidationError, match="for SRAM and register-file libraries only"):
        _sram(90.0, 0.027, cls=CircuitClass.BALANCED_LOGIC)


def test_a_bitcell_count_alone_is_for_sram_only():
    """An explicit transistor count off SRAM is rejected too. A library
    without one leaves it unset, so it survives a JSON round trip."""
    with pytest.raises(ValidationError, match="bitcell_transistors is for SRAM"):
        LibraryDensity(
            circuit_class=CircuitClass.BALANCED_LOGIC,
            mtx_per_mm2=90.0,
            bitcell_transistors=8,
            confidence=DataConfidence.THEORETICAL,
            source="test",
        )
    logic = LibraryDensity(
        circuit_class=CircuitClass.BALANCED_LOGIC,
        mtx_per_mm2=90.0,
        confidence=DataConfidence.THEORETICAL,
        source="test",
    )
    assert logic.bitcell_transistors is None
    again = LibraryDensity.model_validate(logic.model_dump(mode="json"))
    assert again == logic
    assert _sram(200.0, 0.027, transistors=None).transistors_per_bitcell == 6


@pytest.mark.parametrize("node_id", sorted(load_process_nodes(include_overlay=False)))
def test_every_hd_sram_names_its_bitcell(node_id):
    node = load_process_nodes(include_overlay=False)[node_id]
    hd = node.densities.get(CircuitClass.SRAM_HD)
    if hd is None or node_id in NO_PUBLISHED_BITCELL:
        pytest.skip(f"{node_id}: no HD SRAM bitcell")
    assert hd.bitcell_um2 is not None
    # The convention: the density is the bitcell's own, to 0.1 Mtx/mm^2.
    limit = hd.transistors_per_bitcell / hd.bitcell_um2
    assert limit - 0.1 <= hd.mtx_per_mm2 <= limit


@pytest.mark.parametrize("node_id", sorted(load_process_nodes(include_overlay=False)))
def test_no_sram_density_exceeds_its_bitcell(node_id):
    for cls, d in load_process_nodes(include_overlay=False)[node_id].densities.items():
        if cls in SRAM and d.bitcell_um2:
            assert d.mtx_per_mm2 <= d.transistors_per_bitcell / d.bitcell_um2 + 1e-9
