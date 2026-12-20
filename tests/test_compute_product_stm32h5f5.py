"""STMicroelectronics STM32H5F5, the Arduino Ventuno Q's microcontroller.

A Cortex-M33 that runs from on-chip SRAM, with no external memory, no L2 and a
single-precision FPU only. Its stated figures equal their source-DB observations
(``data/sources/observations/embedded_cpus.yaml``, ST's DS14972 Rev 1).
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.cpu_block import L2Layout
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

MCU = "stmicro_stm32h5f5"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def chip(products):
    return products[MCU]


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _obs(db, quantity: str, variant: str | None = None) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == MCU and o.quantity == quantity and o.variant == variant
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
    """1536 KB contiguous SRAM + 4 KB backup SRAM ('1.5 MB RAM')."""
    parts = sum(_obs(db, "sram_capacity", v) for v in ("user_sram", "backup_sram"))
    assert chip.dies[0].blocks[0].memory.on_chip_sram_kib == parts == 1540


def test_l1_is_the_art_accelerator_data_cache(chip, db) -> None:
    """The data cache, as the catalog's other CPUs state theirs; the 16 KB
    instruction cache is recorded as an observation only."""
    cpu = chip.dies[0].blocks[0]
    assert cpu.total_effective_cores == _obs(db, "cpu_cores")
    assert cpu.core_clusters[0].l1_kib_per_core == _obs(db, "cache_capacity", "dcache") == 8
    assert _obs(db, "cache_capacity", "icache") == 16


def test_no_fp64_alu(chip) -> None:
    """The Cortex-M33's FPU is single precision: f64 is software."""
    cpu = chip.dies[0].blocks[0]
    assert "fp64" not in [str(getattr(p, "value", p)) for p in cpu.multi_precision_alu]
    (fabric,) = cpu.core_clusters[0].compute_fabrics
    assert "fp64" not in {str(getattr(k, "value", k)) for k in fabric.ops_per_core_per_clock}


def test_peak_is_the_fabric_at_the_stated_clock(chip, db) -> None:
    cpu = chip.dies[0].blocks[0]
    (fabric,) = cpu.core_clusters[0].compute_fabrics
    peaks = {str(getattr(k, "value", k)): v
             for k, v in cpu.theoretical_performance.peak_ops_per_sec_by_precision.items()}
    clock = _obs(db, "frequency", "cpu_max") * 1e6
    for fmt, ops in fabric.ops_per_core_per_clock.items():
        fmt = str(getattr(fmt, "value", fmt))
        assert peaks[fmt] == pytest.approx(cpu.total_effective_cores * ops * clock)


def test_the_ventuno_q_contains_it(products) -> None:
    board = products["arduino_ventuno_q"]
    assert [(c.id, c.role) for c in board.contains if c.id == MCU] == [(MCU, "microcontroller")]
