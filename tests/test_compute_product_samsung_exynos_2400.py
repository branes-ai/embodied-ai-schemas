"""Samsung Exynos 2400, migrated from the legacy CPU catalog (#4).

1. The stated figures equal their observations from Samsung Semiconductor's product page
   (``data/sources/observations/mobile_socs.yaml``): the core counts and their clocks.
2. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19).
3. The peak sums each cluster at its stated clock.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

CHIP = "samsung_exynos_2400"

# Per cluster, in YAML order: the core-count variant, the clock variant and the estimated
# 128-bit NEON FMA pipes per core (Samsung states no per-core rate).
CLUSTERS = [
    ("prime", "prime_max", 4),  # Cortex-X4
    ("performance", "performance_max", 2),  # Cortex-A720
    ("efficiency", "efficiency_max", 1),  # Cortex-A520
]


@pytest.fixture(scope="module")
def chip():
    return load_compute_products()[CHIP]


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _obs(db, quantity: str, variant: str | None = None) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == CHIP and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


def _cpu(chip):
    return chip.dies[0].blocks[0]


def test_chip_has_a_cpu_block_only(chip):
    (die,) = chip.dies
    assert chip.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu"]


def test_core_counts_match_samsung(chip, db):
    clusters = _cpu(chip).core_clusters
    assert [c.num_cores for c in clusters] == [_obs(db, "cpu_cores", v) for v, _, _ in CLUSTERS]
    assert sum(c.num_cores for c in clusters) == _obs(db, "cpu_cores")
    assert _cpu(chip).max_concurrent_threads == _obs(db, "cpu_cores")


def test_package_and_memory_type_as_stated(chip):
    assert chip.packaging.package_type == "fowlp"
    assert _cpu(chip).memory.memory_type.value == "lpddr5x"


def test_fma_counts_as_two_ops(chip):
    for cluster, (_, _, pipes) in zip(_cpu(chip).core_clusters, CLUSTERS):
        (fabric,) = cluster.compute_fabrics
        rates = fabric.ops_per_core_per_clock
        assert rates["fp32"] == pipes * 128 // 32 * 2
        assert rates["fp64"] == rates["fp32"] // 2
        assert rates["fp16"] == rates["fp32"] * 2
        assert rates["int8"] == rates["fp32"] * 4  # SDOT: 4 INT8 MACs per 32-bit lane


def test_peak_sums_clusters_at_their_stated_clocks(chip, db):
    clusters = _cpu(chip).core_clusters
    peak = chip.performance_by_aggregation.max
    for precision in ("fp64", "fp32", "fp16", "int8"):
        expected = sum(
            c.num_cores
            * c.compute_fabrics[0].ops_per_core_per_clock[precision]
            * _obs(db, "frequency", clock)
            * 1e6
            for c, (_, clock, _) in zip(clusters, CLUSTERS)
        )
        assert peak[precision] == pytest.approx(expected)
    assert chip.performance.fp32_tflops == pytest.approx(peak["fp32"] / 1e12)
    assert chip.performance.int8_tops == pytest.approx(peak["int8"] / 1e12)
