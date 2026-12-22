"""A KPU with no DRAM: ``memory_controllers: 0`` (branes-ai/embodied-ai-soc-generator#206).

A test chip with no pins, PHY or memory-controller IP for DRAM keeps its L3 and has its
host fill it. Its memory subsystem then has no DRAM type, size, bus or bandwidth. With one
controller or more, those four stay required and positive, as before.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_schemas import KPUMemorySubsystem
from embodied_schemas.gpu import MemoryType

DRAM = {
    "memory_type": MemoryType.LPDDR5,
    "memory_size_gb": 2.0,
    "memory_bus_bits": 64,
    "memory_bandwidth_gbps": 64.0,
}


def test_no_memory_controller_and_no_dram_is_valid() -> None:
    m = KPUMemorySubsystem(memory_controllers=0, l3_kib_per_tile=64)
    assert m.memory_controllers == 0
    assert m.memory_type is None
    assert (m.memory_size_gb, m.memory_bus_bits, m.memory_bandwidth_gbps) == (0, 0, 0)
    assert m.l3_kib_per_tile == 64


def test_no_dram_round_trips_through_its_dump() -> None:
    m = KPUMemorySubsystem(memory_controllers=0, l3_kib_per_tile=64, l2_kib_per_tile=16)
    assert KPUMemorySubsystem.model_validate(m.model_dump()) == m
    assert KPUMemorySubsystem.model_validate_json(m.model_dump_json()) == m


def test_zero_figures_stated_explicitly_are_valid() -> None:
    m = KPUMemorySubsystem(
        memory_controllers=0,
        memory_size_gb=0,
        memory_bus_bits=0,
        memory_bandwidth_gbps=0,
        l3_kib_per_tile=64,
    )
    assert m.memory_type is None


def test_no_memory_controller_with_a_dram_type_is_refused() -> None:
    with pytest.raises(ValidationError, match="memory_type 'lpddr5' with no memory controller"):
        KPUMemorySubsystem(memory_controllers=0, memory_type=MemoryType.LPDDR5, l3_kib_per_tile=64)


@pytest.mark.parametrize("field", ["memory_size_gb", "memory_bus_bits", "memory_bandwidth_gbps"])
def test_no_memory_controller_with_a_dram_figure_is_refused(field: str) -> None:
    with pytest.raises(ValidationError, match=f"{field} with no memory controller"):
        KPUMemorySubsystem(memory_controllers=0, l3_kib_per_tile=64, **{field: 1})


def test_a_negative_controller_count_is_refused() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        KPUMemorySubsystem(memory_controllers=-1, l3_kib_per_tile=64)


def test_memory_controllers_is_still_required() -> None:
    with pytest.raises(ValidationError, match="memory_controllers"):
        KPUMemorySubsystem(l3_kib_per_tile=64, **DRAM)


def test_a_controller_with_its_dram_is_valid_as_before() -> None:
    m = KPUMemorySubsystem(memory_controllers=2, l3_kib_per_tile=64, **DRAM)
    assert m.memory_type is MemoryType.LPDDR5


def test_a_controller_without_a_dram_type_is_refused() -> None:
    d = {k: v for k, v in DRAM.items() if k != "memory_type"}
    with pytest.raises(ValidationError, match="2 memory controllers and no memory_type"):
        KPUMemorySubsystem(memory_controllers=2, l3_kib_per_tile=64, **d)


@pytest.mark.parametrize("field", ["memory_size_gb", "memory_bus_bits", "memory_bandwidth_gbps"])
@pytest.mark.parametrize("value", [0, None])
def test_a_controller_with_a_zero_or_missing_dram_figure_is_refused(
    field: str, value: int | None
) -> None:
    d = dict(DRAM)
    if value is None:
        del d[field]
    else:
        d[field] = value
    with pytest.raises(ValidationError, match=f"{field} must be positive with 1 memory"):
        KPUMemorySubsystem(memory_controllers=1, l3_kib_per_tile=64, **d)


def test_the_catalog_still_loads() -> None:
    # Every KPU in the catalog has DRAM: the relaxed fields must not change one of them.
    from embodied_schemas import load_compute_products

    products = load_compute_products()
    assert products
