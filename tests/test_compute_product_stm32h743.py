"""STMicroelectronics STM32H743, migrated from the legacy CPU catalog (#4).

The catalog's first microcontroller: a Cortex-M7 that runs from on-chip SRAM,
with no external memory and no L2. Its stated figures equal their source-DB
observations (``data/sources/observations/embedded_cpus.yaml``).
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.cpu_block import L2Layout
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

STM32 = "stmicro_stm32h743"


@pytest.fixture(scope="module")
def chip():
    return load_compute_products()[STM32]


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _obs(db, quantity: str, variant: str | None = None) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == STM32 and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


def test_mcu_has_no_external_memory_and_no_l2(chip) -> None:
    assert chip.kind is ProductKind.CHIP
    (die,) = chip.dies
    (cpu,) = die.blocks
    assert not cpu.memory.has_external_memory
    assert cpu.core_clusters[0].l2_layout is L2Layout.NONE
    assert not cpu.memory.l3_present


def test_on_chip_sram_is_the_stated_parts(chip, db) -> None:
    """192 KB TCM + 864 KB user SRAM + 4 KB backup SRAM ('Up to 1 Mbyte of RAM')."""
    parts = sum(_obs(db, "sram_capacity", v) for v in ("tcm", "user_sram", "backup_sram"))
    assert chip.dies[0].blocks[0].memory.on_chip_sram_kib == parts == 1060


def test_stated_core_figures(chip, db) -> None:
    cpu = chip.dies[0].blocks[0]
    assert cpu.total_effective_cores == _obs(db, "cpu_cores")
    assert cpu.core_clusters[0].l1_kib_per_core == _obs(db, "cache_capacity", "l1d_per_core")


def test_peak_is_the_fabric_at_the_stated_clock(chip, db) -> None:
    cpu = chip.dies[0].blocks[0]
    (fabric,) = cpu.core_clusters[0].compute_fabrics
    hz = _obs(db, "frequency", "cpu_max") * 1e6
    peak = chip.performance_by_aggregation
    for precision, ops in fabric.ops_per_core_per_clock.items():
        assert peak.max[precision] == pytest.approx(ops * hz)
    assert chip.performance.fp32_tflops == pytest.approx(peak.max["fp32"] / 1e12)
    assert chip.performance.int8_tops == pytest.approx(peak.max["int8"] / 1e12)
