"""Intel Core Ultra 9 285K, Core Ultra 7 268V and Xeon 6766E, migrated from the legacy CPU
catalog (#4).

1. The stated figures equal their Intel ARK observations
   (``data/sources/observations/desktop_cpus.yaml``).
2. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19).
3. The peak sums each core type at its stated clock: the max turbo per core type for the Core
   Ultra parts, the all-core turbo for the Xeon.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.cpu_block import CoreClusterKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

U9, U7, XEON = "intel_core_ultra_9_285k", "intel_core_ultra_7_268v", "intel_xeon_6766e"
CHIPS = [U9, U7, XEON]

# The ARK clock each cluster's peak uses, by cluster kind.
PEAK_CLOCK = {
    U9: {CoreClusterKind.PERFORMANCE: "p_max_turbo", CoreClusterKind.EFFICIENT: "e_max_turbo"},
    U7: {CoreClusterKind.PERFORMANCE: "p_max_turbo", CoreClusterKind.EFFICIENT: "lpe_max_turbo"},
    XEON: {CoreClusterKind.HOMOGENEOUS: "all_core_turbo"},
}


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


# The Core Ultras carry their NPU at ARK's stated peak (owner's decision, 2026-12-23); the
# Xeon 6766E has none. tests/test_compute_product_integrated_npus.py holds the NPU blocks.
BLOCKS = {U9: ["cpu", "npu"], U7: ["cpu", "npu"], XEON: ["cpu"]}


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_blocks(products, chip):
    cp = products[chip]
    (die,) = cp.dies
    assert cp.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == BLOCKS[chip]


@pytest.mark.parametrize("chip", CHIPS)
def test_cores_threads_and_clocks_match_ark(products, db, chip):
    cpu = _cpu(products, chip)
    assert sum(c.num_cores for c in cpu.core_clusters) == _obs(db, chip, "cpu_cores")
    assert all(c.smt_threads == 1 for c in cpu.core_clusters)  # ARK: no Hyper-Threading
    assert cpu.max_concurrent_threads == _obs(db, chip, "cpu_cores")
    clocks = products[chip].dies[0].clocks
    assert clocks.boost_clock_mhz == _obs(db, chip, "frequency", "max_turbo")


@pytest.mark.parametrize("chip", CHIPS)
def test_cache_memory_and_power_match_ark(products, db, chip):
    cp = products[chip]
    memory = _cpu(products, chip).memory
    assert memory.l3_total_kib == _obs(db, chip, "cache_capacity", "l3")
    assert memory.memory_size_gb == _obs(db, chip, "memory_capacity", "max")
    assert memory.memory_controllers == _obs(db, chip, "memory_controllers")
    rate = _obs(db, chip, "memory_data_rate", "max")
    assert memory.memory_bandwidth_gbps == pytest.approx(memory.memory_bus_bits * rate / 8 / 1000)
    assert cp.power.tdp_watts == _obs(db, chip, "power", "base")


def test_285k_l2_adds_up_to_ark_total(products, db):
    clusters = _cpu(products, U9).core_clusters
    l2 = sum(c.num_cores * c.l2_kib_per_core + c.l2_kib_shared for c in clusters)
    assert l2 == _obs(db, U9, "cache_capacity", "l2_total")


@pytest.mark.parametrize("chip", CHIPS)
def test_each_shared_l2_serves_one_4_core_module(products, chip):
    """An E-core L2 is shared within one 4-core module, so each module is its own cluster."""
    shared = [
        c for c in _cpu(products, chip).core_clusters if c.l2_layout.value == "shared_per_cluster"
    ]
    assert shared and all(c.num_cores == 4 and c.l2_kib_shared == 4096 for c in shared)


@pytest.mark.parametrize("chip", [U9, U7])
def test_effective_cores_weigh_e_cores_once_at_0_6(products, chip):
    clusters = _cpu(products, chip).core_clusters
    p = sum(c.num_cores for c in clusters if c.cluster_kind is CoreClusterKind.PERFORMANCE)
    e = sum(c.num_cores for c in clusters if c.cluster_kind is CoreClusterKind.EFFICIENT)
    assert _cpu(products, chip).total_effective_cores == p + int(e * 0.6)


def test_268v_minimum_assured_power(products, db):
    assert products[U7].power.min_power_watts == _obs(db, U7, "power", "min_assured")


def test_xeon_on_intel_3(products):
    assert products[XEON].dies[0].process_node_id == "intel_3"


# FP32 ops per core per clock with an FMA counted as 2 ops: a Lion Cove P-core is 2 x 256-bit
# FMA (2 x 8 lanes x 2 = 32); a Skymont E-core 4 x 128-bit (4 x 4 x 2 = 32); a Crestmont E-core
# 2 x 128-bit (2 x 4 x 2 = 16).
FP32_RATE = {
    U9: {CoreClusterKind.PERFORMANCE: 32, CoreClusterKind.EFFICIENT: 32},
    U7: {CoreClusterKind.PERFORMANCE: 32, CoreClusterKind.EFFICIENT: 32},
    XEON: {CoreClusterKind.HOMOGENEOUS: 16},
}


@pytest.mark.parametrize("chip", CHIPS)
def test_fma_counts_as_two_ops(products, chip):
    """The absolute FP32 rate pins the FMA rule: the ratios alone would also hold at half rate."""
    for cluster in _cpu(products, chip).core_clusters:
        (fabric,) = cluster.compute_fabrics
        rates = fabric.ops_per_core_per_clock
        assert rates["fp32"] == FP32_RATE[chip][cluster.cluster_kind]
        assert rates["fp64"] == rates["fp32"] // 2
        assert rates["int8"] == rates["fp32"] * 4


@pytest.mark.parametrize("chip", CHIPS)
def test_peak_sums_core_types_at_their_stated_clock(products, db, chip):
    cp = products[chip]
    peak = cp.performance_by_aggregation
    cpu_peak = _cpu(products, chip).theoretical_performance.peak_ops_per_sec_by_precision
    for precision in ("fp64", "fp32", "int8"):
        expected = 0.0
        for cluster in _cpu(products, chip).core_clusters:
            hz = _obs(db, chip, "frequency", PEAK_CLOCK[chip][cluster.cluster_kind]) * 1e6
            rate = cluster.compute_fabrics[0].ops_per_core_per_clock[precision]
            expected += cluster.num_cores * rate * hz
        assert cpu_peak[precision] == pytest.approx(expected)
    assert cp.performance.fp32_tflops == pytest.approx(peak.max["fp32"] / 1e12, rel=1e-4)
    assert cp.performance.int8_tops == pytest.approx(peak.max["int8"] / 1e12, rel=1e-4)
