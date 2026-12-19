"""NXP i.MX 93 and i.MX 8M Plus, migrated from the legacy CPU catalog (#4).

1. Structure: chips with a CPU block only (D1); the CPU block states its own
   peak, so the NPU's INT8 headline is not assigned to it.
2. The stated figures equal their source-DB observations
   (``data/sources/observations/embedded_cpus.yaml``).
3. The i.MX 93's INT8 headline is derived from its stated NPU MACs and clock.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

IMX93, IMX8MP = "nxp_imx93", "nxp_imx8m_plus"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _obs(db, subject: str, quantity: str, variant: str | None = None) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == subject and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


@pytest.mark.parametrize("chip", [IMX93, IMX8MP])
def test_chip_has_a_cpu_block_only(products, chip):
    cp = products[chip]
    (die,) = cp.dies
    assert cp.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu"]


@pytest.mark.parametrize("chip", [IMX93, IMX8MP])
def test_stated_figures_match_the_source_db(products, db, chip):
    cpu = products[chip].dies[0].blocks[0]
    assert cpu.total_effective_cores == _obs(db, chip, "cpu_cores")
    assert cpu.memory.memory_bus_bits == _obs(db, chip, "memory_bus_width")


@pytest.mark.parametrize(
    "chip, ops_per_core",
    [(IMX93, {"fp32": 8, "int8": 32}), (IMX8MP, {"fp32": 4, "int8": 8})],
)
def test_cpu_peak_is_its_own(products, db, chip, ops_per_core):
    """The CPU block's peak is cores x ops x the stated clock, not the NPU's TOPS."""
    cp = products[chip]
    cpu = cp.dies[0].blocks[0]
    hz = _obs(db, chip, "frequency", "cpu_max") * 1e6
    peak = cp.performance_by_aggregation
    assert chip not in peak.headline_fallback
    for precision, ops in ops_per_core.items():
        assert peak.max[precision] == pytest.approx(cpu.total_effective_cores * ops * hz)
    assert cp.performance.fp32_tflops == pytest.approx(peak.max["fp32"] / 1e12)


def test_imx93_headline_is_its_npu(products, db):
    macs = _obs(db, IMX93, "mac_units", "npu")
    hz = _obs(db, IMX93, "frequency", "npu_max") * 1e6
    assert products[IMX93].performance.int8_tops == pytest.approx(macs * 2 * hz / 1e12)
    assert products[IMX93].dies[0].blocks[0].memory.memory_size_gb == _obs(
        db, IMX93, "memory_capacity", "max"
    )


def test_imx8m_plus_headline_is_stated(products, db):
    assert products[IMX8MP].performance.int8_tops == _obs(db, IMX8MP, "ai_throughput", "npu_int8")
