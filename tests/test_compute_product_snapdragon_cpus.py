"""Qualcomm Snapdragon 8 Gen 3 and Snapdragon X Elite X1E-84-100, migrated from the legacy CPU
catalog (#4).

1. The stated figures equal their product-brief observations
   (``data/sources/observations/mobile_socs.yaml``).
2. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19).
3. The peak sums each cluster at its stated clock: each core type's maximum on the 8 Gen 3, the
   max multithread frequency on the X Elite.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

G3, XE = "qualcomm_snapdragon_8_gen3", "qualcomm_snapdragon_x_elite_x1e_84_100"
CHIPS = [G3, XE]

# Per cluster, in YAML order: the brief's core-count variant and the clock its peak uses.
CLUSTERS = {
    G3: [
        ("prime", "prime_max"),
        ("performance", "performance_max"),
        ("efficiency", "efficiency_max"),
    ],
    XE: [(None, "all_core")] * 3,
}

# FP32 ops per core per clock with an FMA counted as 2 ops (all estimates; Qualcomm states no
# SIMD units): 4 x 128-bit FMA = 32, 2 x 128-bit = 16, 1 x 128-bit = 8.
FP32_RATE = {G3: [32, 16, 8], XE: [32, 32, 32]}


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


# The X Elite carries its Hexagon NPU at the brief's 45 TOPS (owner's decision, 2026-12-23); the
# 8 Gen 3's brief states no NPU peak, so it stays CPU-only (D1).
# tests/test_compute_product_integrated_npus.py holds the NPU block.
BLOCKS = {G3: ["cpu"], XE: ["cpu", "npu"]}


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_blocks(products, chip):
    cp = products[chip]
    (die,) = cp.dies
    assert cp.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == BLOCKS[chip]


def test_8_gen_3_core_counts_match_the_brief(products, db):
    clusters = _cpu(products, G3).core_clusters
    assert [c.num_cores for c in clusters] == [
        _obs(db, G3, "cpu_cores", variant) for variant, _ in CLUSTERS[G3]
    ]


def test_x_elite_core_count_matches_the_brief(products, db):
    assert sum(c.num_cores for c in _cpu(products, XE).core_clusters) == _obs(db, XE, "cpu_cores")


@pytest.mark.parametrize("chip", CHIPS)
def test_one_thread_per_core(products, chip):
    cpu = _cpu(products, chip)
    assert all(c.smt_threads == 1 for c in cpu.core_clusters)
    assert cpu.max_concurrent_threads == sum(c.num_cores for c in cpu.core_clusters)


@pytest.mark.parametrize("chip", CHIPS)
def test_die_clocks_unset_without_a_stated_base(products, chip):
    """The briefs state maxima only: a maximum is never stored as ``base_clock_mhz``."""
    assert products[chip].dies[0].clocks is None


def test_stated_maxima_are_in_the_source_db(db):
    assert [_obs(db, G3, "frequency", clock) for _, clock in CLUSTERS[G3]] == [3400, 3200, 2300]
    assert _obs(db, XE, "frequency", "all_core") == 3800
    assert _obs(db, XE, "frequency", "boost") == 4200


def test_8_gen_3_effective_cores_weigh_efficiency_cores_at_0_6(products):
    clusters = _cpu(products, G3).core_clusters
    big = sum(c.num_cores for c in clusters if c.cluster_kind.value == "big")
    little = sum(c.num_cores for c in clusters if c.cluster_kind.value == "little")
    assert _cpu(products, G3).total_effective_cores == big + int(little * 0.6)


def test_8_gen_3_memory_matches_the_brief(products, db):
    memory = _cpu(products, G3).memory
    assert memory.memory_size_gb == _obs(db, G3, "memory_capacity", "max")
    mt_per_s = 2 * _obs(db, G3, "frequency", "memory_clock")  # LPDDR: two transfers per clock
    assert memory.memory_bandwidth_gbps == pytest.approx(memory.memory_bus_bits * mt_per_s / 8000)


def test_x_elite_memory_matches_the_brief(products, db):
    memory = _cpu(products, XE).memory
    assert memory.memory_size_gb == _obs(db, XE, "memory_capacity", "max")
    assert memory.memory_controllers == _obs(db, XE, "memory_controllers")
    assert memory.memory_bus_bits == memory.memory_controllers * _obs(
        db, XE, "memory_bus_width", "per_channel"
    )
    assert memory.memory_bandwidth_gbps == _obs(db, XE, "memory_bandwidth")
    rate = _obs(db, XE, "memory_data_rate", "max")
    assert memory.memory_bandwidth_gbps == pytest.approx(
        memory.memory_bus_bits * rate / 8000, rel=0.01
    )


def test_x_elite_caches_add_up_to_the_stated_total(products, db):
    cpu = _cpu(products, XE)
    l2 = sum(c.num_cores * c.l2_kib_per_core + c.l2_kib_shared for c in cpu.core_clusters)
    assert l2 + cpu.memory.l3_total_kib == _obs(db, XE, "cache_capacity", "total")


@pytest.mark.parametrize("chip", CHIPS)
def test_fma_counts_as_two_ops(products, chip):
    """The absolute FP32 rate pins the FMA rule: the ratios alone would also hold at half rate."""
    for cluster, fp32 in zip(_cpu(products, chip).core_clusters, FP32_RATE[chip], strict=True):
        (fabric,) = cluster.compute_fabrics
        rates = fabric.ops_per_core_per_clock
        assert rates["fp32"] == fp32
        assert rates["fp64"] == fp32 // 2
        assert rates["fp16"] == fp32 * 2
        assert rates["int8"] == fp32 * 4


@pytest.mark.parametrize("chip", CHIPS)
def test_peak_sums_clusters_at_their_stated_clock(products, db, chip):
    cp = products[chip]
    peak = cp.performance_by_aggregation
    cpu_peak = _cpu(products, chip).theoretical_performance.peak_ops_per_sec_by_precision
    clusters = _cpu(products, chip).core_clusters
    for precision in ("fp64", "fp32", "fp16", "int8"):
        expected = 0.0
        for cluster, (_, clock) in zip(clusters, CLUSTERS[chip], strict=True):
            hz = _obs(db, chip, "frequency", clock) * 1e6
            expected += (
                cluster.num_cores
                * cluster.compute_fabrics[0].ops_per_core_per_clock[precision]
                * hz
            )
        assert cpu_peak[precision] == pytest.approx(expected)
    assert cp.performance.fp32_tflops == pytest.approx(peak.max["fp32"] / 1e12, rel=1e-4)
    assert cp.performance.int8_tops == pytest.approx(peak.max["int8"] / 1e12, rel=1e-4)


@pytest.mark.parametrize("chip", CHIPS)
def test_no_foundry_is_named(products, chip):
    """The briefs state '4 nm' but name no foundry, so the node stays unset."""
    assert products[chip].dies[0].process_node_id is None
