"""Microcontroller CPUs (#4, the STM32H7): external memory is optional, and a
core may have no L2.

A CPU's external memory is optional: the STM32H7 runs from on-chip SRAM.

The five off-chip fields are set together or not at all; a CPU with none
states its on-chip SRAM. Unset fields are left out of dumps, so the catalog's
existing CPUs dump as before.
"""

import pytest
from pydantic import ValidationError

from embodied_schemas.cpu_block import (
    CoreClusterSpec,
    CPUComputeFabric,
    CPUISAExtension,
    CPUMemorySubsystem,
    L2Layout,
)
from embodied_schemas.gpu import MemoryType
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.process_node import CircuitClass

EXTERNAL = {
    "memory_type": MemoryType.LPDDR4,
    "memory_size_gb": 4.0,
    "memory_bus_bits": 32,
    "memory_bandwidth_gbps": 16.0,
    "memory_controllers": 1,
}


def test_mcu_needs_no_external_memory() -> None:
    mem = CPUMemorySubsystem(on_chip_sram_kib=1024, l3_present=False)
    assert not mem.has_external_memory
    dumped = mem.model_dump()
    assert dumped["on_chip_sram_kib"] == 1024
    assert not set(EXTERNAL) & set(dumped)
    assert CPUMemorySubsystem.model_validate(dumped) == mem


@pytest.mark.parametrize("missing", sorted(EXTERNAL))
def test_external_memory_is_all_or_nothing(missing: str) -> None:
    partial = {k: v for k, v in EXTERNAL.items() if k != missing}
    with pytest.raises(ValidationError, match="set together"):
        CPUMemorySubsystem(**partial, l3_present=False)


def test_no_memory_at_all_is_refused() -> None:
    with pytest.raises(ValidationError, match="on_chip_sram_kib"):
        CPUMemorySubsystem(l3_present=False)


def test_external_memory_still_validates() -> None:
    mem = CPUMemorySubsystem(**EXTERNAL, l3_present=False)
    assert mem.has_external_memory
    dumped = mem.model_dump()
    assert {k: dumped[k] for k in EXTERNAL} == {
        **EXTERNAL,
        "memory_type": MemoryType.LPDDR4,
    }
    assert "on_chip_sram_kib" not in dumped


def test_catalog_cpus_with_dram_dump_unchanged() -> None:
    """Every catalog CPU with external memory dumps all five fields and no
    on_chip_sram_kib, as before the fields became optional."""
    for pid, cp in load_compute_products().items():
        for die in cp.dies:
            for block in die.blocks:
                if block.kind != "cpu" or not block.memory.has_external_memory:
                    continue
                dumped = block.memory.model_dump()
                assert set(EXTERNAL) <= set(dumped), pid
                assert "on_chip_sram_kib" not in dumped, pid


def _cluster(**l2) -> CoreClusterSpec:
    return CoreClusterSpec(
        cluster_kind="homogeneous",
        num_cores=1,
        smt_threads=1,
        aggregate_weight=1.0,
        compute_fabrics=[
            CPUComputeFabric(
                isa_extension=CPUISAExtension.SCALAR_ARM,
                circuit_class=CircuitClass.BALANCED_LOGIC,
                ops_per_core_per_clock={"fp32": 2},
                energy_per_flop_fp32_pj=4.0,
            )
        ],
        l1_kib_per_core=16,
        **l2,
    )


def test_a_core_may_have_no_l2() -> None:
    assert _cluster(l2_layout=L2Layout.NONE).l2_layout is L2Layout.NONE


@pytest.mark.parametrize("field", ["l2_kib_per_core", "l2_kib_shared"])
def test_no_l2_means_zero_l2(field: str) -> None:
    with pytest.raises(ValidationError, match="l2_layout=NONE"):
        _cluster(l2_layout=L2Layout.NONE, **{field: 256})
