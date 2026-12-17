"""A process node's manufacturing description (embodied-ai-schemas#142): the metal
stack, the logic libraries' track heights and gate densities, a bitcell per family, the
I/O pad and the gate delays."""

import json

import pytest
from pydantic import ValidationError

from embodied_schemas import load_process_nodes
from embodied_schemas.process_node import (
    BITCELL_CLASSES,
    LOGIC_CLASSES,
    BacksidePower,
    CircuitClass,
    Corner,
    CornerDelay,
    DataConfidence,
    GateDelays,
    IOPad,
    LibraryDensity,
    MetalStack,
    PadArrangement,
    ProcessNodeEntry,
)

T = DataConfidence.THEORETICAL


def _lib(cls, mtx=90.0, **kw):
    return LibraryDensity(circuit_class=cls, mtx_per_mm2=mtx, confidence=T, source="t", **kw)


@pytest.mark.parametrize("cls", sorted(LOGIC_CLASSES, key=lambda c: c.value))
def test_a_logic_library_takes_a_track_height_and_a_gate_density(cls):
    lib = _lib(cls, track_height=6.0, mgates_per_mm2=20.0)
    assert (lib.track_height, lib.mgates_per_mm2) == (6.0, 20.0)


@pytest.mark.parametrize("cls", [CircuitClass.SRAM_HD, CircuitClass.REGISTER_FILE, CircuitClass.IO])
@pytest.mark.parametrize("field", ["track_height", "mgates_per_mm2"])
def test_a_track_height_or_gate_density_is_for_logic_only(cls, field):
    with pytest.raises(ValidationError, match="for logic libraries only"):
        _lib(cls, 50.0, **{field: 6.0})


def test_a_register_file_takes_a_bitcell():
    assert CircuitClass.REGISTER_FILE in BITCELL_CLASSES
    rf = _lib(CircuitClass.REGISTER_FILE, 100.0, bitcell_um2=0.06, bitcell_transistors=8)
    assert rf.transistors_per_bitcell == 8
    with pytest.raises(ValidationError, match="exceeds"):
        _lib(CircuitClass.REGISTER_FILE, 200.0, bitcell_um2=0.06, bitcell_transistors=8)


def test_unset_additions_stay_out_of_dumps():
    """A library or node that sets none of the new fields dumps as it did before them,
    so downstream goldens do not move (``serialization``)."""
    lib = _lib(CircuitClass.BALANCED_LOGIC)
    assert "track_height" not in lib.model_dump() and "mgates_per_mm2" not in lib.model_dump()
    node = next(iter(load_process_nodes(include_overlay=False).values()))
    bare = node.model_copy(update={"metal_stack": None, "io_pad": None, "delay": None})
    dump = bare.model_dump()
    assert not {"metal_stack", "io_pad", "delay"} & set(dump)


def test_the_description_round_trips():
    node = next(iter(load_process_nodes(include_overlay=False).values()))
    full = node.model_copy(
        update={
            "metal_stack": MetalStack(
                layers=13,
                stack="1x M1-M4",
                backside_power=BacksidePower.NONE,
                confidence=T,
                source="t",
            ),
            "io_pad": IOPad(
                pitch_um=40.0,
                arrangement=PadArrangement.STAGGERED,
                bump_pitch_um=130.0,
                confidence=T,
                source="t",
            ),
            "delay": GateDelays(
                fo4_inverter_ps=10.0,
                nand2_fo4={Corner.TT: CornerDelay(ps=12.0, vdd_v=0.75, temp_c=25.0)},
                confidence=T,
                source="t",
            ),
        }
    )
    back = ProcessNodeEntry.model_validate(json.loads(full.model_dump_json()))
    assert back == full
    assert back.delay.nand2_fo4[Corner.TT].vdd_v == 0.75


def test_a_metal_stack_and_a_pad_need_a_source():
    with pytest.raises(ValidationError):
        MetalStack(layers=10, confidence=T)
    with pytest.raises(ValidationError):
        IOPad(pitch_um=40.0, confidence=T)
    with pytest.raises(ValidationError):
        MetalStack(layers=0, confidence=T, source="t")


def test_every_catalog_node_states_its_backside_power_with_a_source():
    """No node in the catalog has backside power: it first ships at the 2 nm class. Each
    says so, with the source, and a layer count only where a public source gives one."""
    nodes = load_process_nodes(include_overlay=False)
    for node_id, node in nodes.items():
        assert node.metal_stack is not None, node_id
        assert node.metal_stack.backside_power is BacksidePower.NONE, node_id
        assert node.metal_stack.source, node_id
    assert nodes["tsmc_n7"].metal_stack.layers == 12
    assert nodes["intel_3"].metal_stack.layers == 21


def test_n7s_balanced_library_is_the_6_track_h240_cell():
    """Its 91 Mtx/mm^2 is the H240 cell's, which is 6 tracks; it was labelled 7.5T."""
    lib = load_process_nodes(include_overlay=False)["tsmc_n7"].density_for(
        CircuitClass.BALANCED_LOGIC
    )
    assert lib.track_height == 6.0 and "6T" in lib.library_name


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_measurement_must_be_finite(bad):
    """A NaN or an infinity would dump as null and not load back: every new measurement
    rejects them. A finite negative temperature is fine."""
    assert CornerDelay(ps=12.0, vdd_v=0.75, temp_c=-40.0).temp_c == -40.0
    for make in (
        lambda: CornerDelay(ps=12.0, vdd_v=0.75, temp_c=bad),
        lambda: CornerDelay(ps=bad, vdd_v=0.75, temp_c=25.0),
        lambda: CornerDelay(ps=12.0, vdd_v=bad, temp_c=25.0),
        lambda: GateDelays(fo4_inverter_ps=bad, confidence=T, source="t"),
        lambda: IOPad(pitch_um=bad, confidence=T, source="t"),
        lambda: IOPad(width_um=bad, confidence=T, source="t"),
        lambda: IOPad(height_um=bad, confidence=T, source="t"),
        lambda: IOPad(bump_pitch_um=bad, confidence=T, source="t"),
        lambda: _lib(CircuitClass.HP_LOGIC, track_height=bad),
        lambda: _lib(CircuitClass.HP_LOGIC, mgates_per_mm2=bad),
    ):
        with pytest.raises(ValidationError):
            make()


@pytest.mark.parametrize(
    ("node_id", "bitcell_um2"),
    [("intel_7", 0.0441), ("tsmc_n5", 0.025), ("gf_12lp", 0.080)],
)
def test_a_published_high_current_bitcell_sets_its_density(node_id, bitcell_um2):
    """Where a node's single-port high-current 6T cell is published, the family's density
    is that cell's own (6 / area, rounded down as the HD entries are), not a ratio to HD."""
    lib = load_process_nodes(include_overlay=False)[node_id].density_for(CircuitClass.SRAM_HC)
    assert lib.bitcell_um2 == bitcell_um2
    assert 0 <= 6 / bitcell_um2 - lib.mtx_per_mm2 < 0.1
    assert "scaled from the HD cell" in lib.notes  # the earlier value, kept on record
