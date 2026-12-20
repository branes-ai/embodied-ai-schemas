"""Intel Core i3-14100, i5-14600K, i7-14700K and i9-14900K (Raptor Lake desktop), migrated
from the legacy CPU catalog (#4).

1. The stated figures equal their Intel ARK observations
   (``data/sources/observations/desktop_cpus.yaml``).
2. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19).
3. The peak is each core type's cores x rate x its stated max turbo, summed.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.cpu_block import CoreClusterKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

CHIPS = [
    "intel_core_i3_14100",
    "intel_core_i5_14600k",
    "intel_core_i7_14700k",
    "intel_core_i9_14900k",
]
HYBRID = CHIPS[1:]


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


def _clusters(products, chip):
    """(the P-cluster, the E-clusters): one E-cluster per 4 E-cores, each sharing its own L2."""
    clusters = _cpu(products, chip).core_clusters
    (p,) = [
        c
        for c in clusters
        if c.cluster_kind in (CoreClusterKind.PERFORMANCE, CoreClusterKind.HOMOGENEOUS)
    ]
    return p, [c for c in clusters if c.cluster_kind is CoreClusterKind.EFFICIENT]


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_has_a_cpu_block_only(products, chip):
    cp = products[chip]
    (die,) = cp.dies
    assert cp.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu"]
    assert die.process_node_id == "intel_7"


@pytest.mark.parametrize("chip", CHIPS)
def test_cores_match_ark(products, db, chip):
    p, e = _clusters(products, chip)
    e_cores = sum(c.num_cores for c in e)
    assert p.num_cores + e_cores == _obs(db, chip, "cpu_cores")
    assert p.num_cores == _obs(db, chip, "cpu_cores", "performance")
    if e:
        assert e_cores == _obs(db, chip, "cpu_cores", "efficient")
    threads = p.num_cores * p.smt_threads + e_cores
    assert _cpu(products, chip).max_concurrent_threads == threads


@pytest.mark.parametrize("chip", CHIPS)
def test_caches_match_ark(products, db, chip):
    """The L3 is ARK's Smart Cache; the P-core and E-core L2 add up to ARK's total."""
    cpu = _cpu(products, chip)
    p, e = _clusters(products, chip)
    assert cpu.memory.l3_total_kib == _obs(db, chip, "cache_capacity", "l3")
    l2 = p.num_cores * p.l2_kib_per_core + sum(c.l2_kib_shared for c in e)
    assert l2 == _obs(db, chip, "cache_capacity", "l2_total")


@pytest.mark.parametrize("chip", HYBRID)
def test_each_e_cluster_is_four_cores_sharing_its_l2(products, chip):
    """An L2 is shared within one 4-core E cluster, not across all the E-cores."""
    _, e = _clusters(products, chip)
    assert e and all(c.num_cores == 4 and c.l2_kib_shared == 4096 for c in e)


@pytest.mark.parametrize("chip", CHIPS)
def test_memory_and_power_match_ark(products, db, chip):
    cp = products[chip]
    memory = _cpu(products, chip).memory
    assert memory.memory_size_gb == _obs(db, chip, "memory_capacity", "max")
    assert memory.memory_controllers == _obs(db, chip, "memory_controllers")
    assert memory.memory_bandwidth_gbps == _obs(db, chip, "memory_bandwidth", "max")
    rate = _obs(db, chip, "memory_data_rate", "max")
    assert memory.memory_bandwidth_gbps == pytest.approx(memory.memory_bus_bits * rate / 8 / 1000)
    assert cp.power.tdp_watts == _obs(db, chip, "power", "base")
    assert cp.power.max_power_watts == _obs(db, chip, "power", "max_turbo")


@pytest.mark.parametrize("chip", CHIPS)
def test_clocks_match_ark(products, db, chip):
    clocks = products[chip].dies[0].clocks
    assert clocks.base_clock_mhz == _obs(db, chip, "frequency", "p_base")
    assert clocks.boost_clock_mhz == _obs(db, chip, "frequency", "max_turbo")


@pytest.mark.parametrize("chip", CHIPS)
def test_fma_counts_as_two_ops(products, chip):
    """AVX2: a P-core has 2 x 256-bit FMA, an E-core 2 x 128-bit; VNNI does 4 MACs per lane."""
    p, e = _clusters(products, chip)
    for cluster, fp32 in [(p, 2 * 8 * 2)] + [(c, 2 * 4 * 2) for c in e]:
        (fabric,) = cluster.compute_fabrics
        rates = fabric.ops_per_core_per_clock
        assert rates["fp32"] == fp32
        assert rates["fp64"] == fp32 // 2
        assert rates["int8"] == fp32 * 4


@pytest.mark.parametrize("chip", CHIPS)
def test_peak_sums_core_types_at_their_max_turbo(products, db, chip):
    cp = products[chip]
    p, e = _clusters(products, chip)
    p_hz = _obs(db, chip, "frequency", "p_max_turbo") * 1e6
    e_hz = _obs(db, chip, "frequency", "e_max_turbo") * 1e6 if e else 0.0
    peak = cp.performance_by_aggregation
    for precision in ("fp64", "fp32", "int8"):
        expected = p.num_cores * p.compute_fabrics[0].ops_per_core_per_clock[precision] * p_hz
        for c in e:
            expected += c.num_cores * c.compute_fabrics[0].ops_per_core_per_clock[precision] * e_hz
        assert peak.max[precision] == pytest.approx(expected)
    assert cp.performance.fp32_tflops == pytest.approx(peak.max["fp32"] / 1e12, rel=1e-4)
    assert cp.performance.int8_tops == pytest.approx(peak.max["int8"] / 1e12, rel=1e-4)


@pytest.mark.parametrize("chip", HYBRID)
def test_effective_cores_weigh_e_cores_at_0_6(products, chip):
    """The 0.6 weight is applied once, over all the E-cores, then rounded down."""
    p, e = _clusters(products, chip)
    assert all(c.aggregate_weight == 0.6 for c in e)
    e_cores = sum(c.num_cores for c in e)
    assert _cpu(products, chip).total_effective_cores == p.num_cores + int(e_cores * 0.6)
