"""Energy per instruction on CPU cores (#29): ``CPUComputeFabric.instruction_energy``
and the measurements in ``data/sources/observations/cpu_instruction_energy.yaml``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_schemas import (
    CPUComputeFabric,
    CPUISAExtension,
    InstructionEnergy,
    InstructionEnergyScope,
)
from embodied_schemas.compute_product import ComputeProduct
from embodied_schemas.cpu_block import CPUBlock
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.process_node import CircuitClass, DataConfidence
from embodied_schemas.sources import SourceDB, load_source_db
from embodied_schemas.swapc2 import SourcedValue, ValueBasis

KNC = "@shao_brooks_2013_xeon_phi_epi"
HASWELL = "@fagan_2016_anl_cots_precision"

# The papers' tables, as read: (observation key, nJ per instruction).
TABLE_FIGURES = [
    (f"intel_xeon_phi_knc.instruction_energy.scalar_reg{KNC}", 0.45),
    (f"intel_xeon_phi_knc.instruction_energy.vector512_reg{KNC}", 1.00),
    (f"intel_core_i7_4770.instruction_energy.int_add_scalar{HASWELL}", 2.0),
    (f"intel_core_i7_4770.instruction_energy.fp32_add_scalar{HASWELL}", 4.9),
    (f"intel_core_i7_4770.instruction_energy.fp64_add_scalar{HASWELL}", 5.0),
    (f"intel_core_i7_4770.instruction_energy.fp32_add_vector128{HASWELL}", 7.5),
    (f"intel_core_i7_4770.instruction_energy.fp32_add_vector256{HASWELL}", 9.0),
    (f"intel_core_i7_4770.instruction_energy.nop{HASWELL}", 1.4),
]


@pytest.fixture(scope="module")
def db() -> SourceDB:
    return load_source_db()


def _energy(
    value: float = 1.0,
    lanes: int = 16,
    keys: list[str] | None = None,
    basis: ValueBasis = ValueBasis.MEASURED,
):
    return InstructionEnergy(
        energy_nj=SourcedValue(
            value=value,
            basis=basis,
            confidence=DataConfidence.CALIBRATED,
            source="test",
            observations=keys or [],
        ),
        fp32_lanes=lanes,
        scope=InstructionEnergyScope.DYNAMIC,
    )


def _fabric(**kw) -> CPUComputeFabric:
    return CPUComputeFabric(
        isa_extension=CPUISAExtension.AVX512,
        circuit_class=CircuitClass.HP_LOGIC,
        ops_per_core_per_clock={"fp32": 32},
        energy_per_flop_fp32_pj=1.0,
        **kw,
    )


@pytest.mark.parametrize(("key", "value"), TABLE_FIGURES)
def test_observations_hold_the_table_figures(db: SourceDB, key: str, value: float) -> None:
    obs = db.observations[key]
    assert obs.value == pytest.approx(value)
    assert obs.unit == "nj"


def test_scope_is_recorded_per_source(db: SourceDB) -> None:
    # Shao and Brooks subtract idle power; Fagan et al. read RAPL without naming
    # the domain (package or cores), so their scope is unresolved.
    for key, _ in TABLE_FIGURES:
        expected = "dynamic" if key.endswith(KNC) else "unresolved"
        assert db.observations[key].conditions["scope"] == expected, key


def test_a_vector_instruction_costs_under_its_lane_count(db: SourceDB) -> None:
    """The finding #29 rests on: a vector instruction costs 1.5x to 2.2x a scalar
    one while working on 4 to 16 FP32 lanes, so SIMD amortizes the overhead."""
    obs = db.observations
    knc = (
        obs[f"intel_xeon_phi_knc.instruction_energy.vector512_reg{KNC}"].value
        / obs[f"intel_xeon_phi_knc.instruction_energy.scalar_reg{KNC}"].value
    )
    scalar = obs[f"intel_core_i7_4770.instruction_energy.fp32_add_scalar{HASWELL}"].value
    v128 = obs[f"intel_core_i7_4770.instruction_energy.fp32_add_vector128{HASWELL}"].value
    v256 = obs[f"intel_core_i7_4770.instruction_energy.fp32_add_vector256{HASWELL}"].value
    for ratio, lanes in ((knc, 16), (v128 / scalar, 4), (v256 / scalar, 8)):
        assert 1.5 <= ratio <= 2.25
        assert ratio < lanes


def test_lane_energy_spreads_the_instruction() -> None:
    assert _energy(1.0, 16).fp32_lane_energy_nj == pytest.approx(0.0625)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_energy_must_be_positive(value: float) -> None:
    with pytest.raises(ValidationError):
        _energy(value)


def test_lanes_must_be_at_least_one() -> None:
    with pytest.raises(ValidationError):
        _energy(lanes=0)


def test_unset_field_is_left_out_of_dumps() -> None:
    assert "instruction_energy" not in _fabric().model_dump()
    set_ = _fabric(instruction_energy=_energy()).model_dump()
    assert set_["instruction_energy"]["fp32_lanes"] == 16


def test_fabric_round_trips_with_instruction_energy() -> None:
    fabric = _fabric(instruction_energy=_energy(keys=[TABLE_FIGURES[1][0]]))
    again = CPUComputeFabric.model_validate(fabric.model_dump(mode="json"))
    assert again == fabric


def _borrowed(product: ComputeProduct) -> list[str]:
    """Instruction energies on ``product`` that cite another chip's measurement.
    An observation's subject must be the product or one of its dies."""
    own = {product.id} | {d.die_id for d in product.dies}
    found = []
    for die in product.dies:
        for block in die.blocks:
            if not isinstance(block, CPUBlock):
                continue
            for cluster in block.core_clusters:
                for fabric in cluster.compute_fabrics:
                    energy = fabric.instruction_energy
                    if energy is None:
                        continue
                    for key in energy.energy_nj.observations:
                        if key.split(".", 1)[0] not in own:
                            found.append(f"{product.id}: {key}")
    return found


def test_no_catalog_cpu_borrows_another_cores_measurement() -> None:
    products = load_compute_products()
    assert [b for p in products.values() for b in _borrowed(p)] == []


def test_a_borrowed_measurement_is_caught() -> None:
    product = load_compute_products()["intel_core_i7_12700k"].model_copy(deep=True)
    block = next(b for d in product.dies for b in d.blocks if isinstance(b, CPUBlock))
    fabric = block.core_clusters[0].compute_fabrics[0]
    fabric.instruction_energy = _energy(keys=[TABLE_FIGURES[1][0]])  # Xeon Phi's figure
    assert _borrowed(product) == [f"intel_core_i7_12700k: {TABLE_FIGURES[1][0]}"]


@pytest.mark.parametrize("basis", [ValueBasis.ESTIMATED, ValueBasis.DERIVED, ValueBasis.DATASHEET])
def test_energy_must_be_measured(basis: ValueBasis) -> None:
    """The field holds a measurement on the core: an estimate, a figure derived
    from others or a vendor's claim is refused."""
    with pytest.raises(ValidationError, match="measured"):
        _energy(basis=basis)
