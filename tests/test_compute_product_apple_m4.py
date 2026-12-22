"""Apple M4 Pro and M4 Max, migrated from the legacy CPU catalog (#4).

1. The stated figures equal their observations from Apple's announcement
   (``data/sources/observations/mobile_socs.yaml``): the core counts, the unified memory
   capacity and bandwidth.
2. Apple states no clock, cache, memory type or bus width: the bus is an estimate that must
   still give the stated bandwidth at LPDDR5X-8533.
3. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19).
4. The peak sums each cluster at its estimated clock: 4.5 GHz performance, 2.8 GHz efficiency.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

PRO, MAX = "apple_m4_pro", "apple_m4_max"
CHIPS = [PRO, MAX]

# Estimated cluster clocks (Apple states none): the legacy entries' maxima.
CLOCK_HZ = {"performance": 4.5e9, "efficient": 2.8e9}

# Estimated LPDDR5X data rate (Apple states no memory type or rate).
DATA_RATE_MTS = 8533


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


def _cpu(products, chip):
    return products[chip].dies[0].blocks[0]


def _cores(cpu, kind: str) -> int:
    return sum(c.num_cores for c in cpu.core_clusters if c.cluster_kind.value == kind)


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_has_a_cpu_block_only(products, chip):
    cp = products[chip]
    (die,) = cp.dies
    assert cp.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu"]


@pytest.mark.parametrize("chip", CHIPS)
def test_core_counts_match_apple(products, db, chip):
    cpu = _cpu(products, chip)
    performance = _obs(db, chip, "cpu_cores", "performance")
    efficiency = _obs(db, chip, "cpu_cores", "efficiency")
    assert _cores(cpu, "performance") == performance
    assert _cores(cpu, "efficient") == efficiency
    assert cpu.max_concurrent_threads == performance + efficiency
    assert all(c.smt_threads == 1 for c in cpu.core_clusters)


@pytest.mark.parametrize("chip", CHIPS)
def test_memory_matches_apple(products, db, chip):
    memory = _cpu(products, chip).memory
    assert memory.memory_size_gb == _obs(db, chip, "memory_capacity", "max")
    assert memory.memory_bandwidth_gbps == _obs(db, chip, "memory_bandwidth", "max")


@pytest.mark.parametrize("chip", CHIPS)
def test_estimated_bus_gives_the_stated_bandwidth(products, chip):
    memory = _cpu(products, chip).memory
    derived = memory.memory_bus_bits * DATA_RATE_MTS / 8 / 1000
    assert derived == pytest.approx(memory.memory_bandwidth_gbps, rel=0.005)


@pytest.mark.parametrize("chip", CHIPS)
def test_fma_counts_as_two_ops(products, chip):
    for cluster in _cpu(products, chip).core_clusters:
        (fabric,) = cluster.compute_fabrics
        rates = fabric.ops_per_core_per_clock
        pipes = 4 if cluster.cluster_kind.value == "performance" else 2
        assert rates["fp32"] == pipes * 128 // 32 * 2
        assert rates["fp64"] == rates["fp32"] // 2
        assert rates["fp16"] == rates["fp32"] * 2
        assert rates["int8"] == rates["fp32"] * 4  # SDOT: 4 INT8 MACs per 32-bit lane


@pytest.mark.parametrize("chip", CHIPS)
def test_peak_sums_clusters_at_their_clocks(products, chip):
    cp = products[chip]
    cpu = _cpu(products, chip)
    peak = cp.performance_by_aggregation.max
    for precision in ("fp64", "fp32", "fp16", "int8"):
        expected = sum(
            c.num_cores
            * c.compute_fabrics[0].ops_per_core_per_clock[precision]
            * CLOCK_HZ[c.cluster_kind.value]
            for c in cpu.core_clusters
        )
        assert peak[precision] == pytest.approx(expected)
    assert cp.performance.fp32_tflops == pytest.approx(peak["fp32"] / 1e12)
    assert cp.performance.int8_tops == pytest.approx(peak["int8"] / 1e12)


def test_max_doubles_the_pro_memory(products):
    pro, mx = _cpu(products, PRO).memory, _cpu(products, MAX).memory
    assert mx.memory_bandwidth_gbps == 2 * pro.memory_bandwidth_gbps
    assert mx.memory_bus_bits == 2 * pro.memory_bus_bits
