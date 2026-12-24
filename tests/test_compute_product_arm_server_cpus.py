"""Arm server CPUs migrated from the legacy CPU catalog (#4): Ampere Altra Max M128-30, AWS
Graviton3 and Graviton4, NVIDIA Grace.

1. The stated figures equal their source-DB observations
   (``data/sources/observations/server_cpus.yaml``).
2. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19): the FP32 rate is the
   SIMD width in bits / 32 x 2.
3. The peak is cores x the fabric's ops per clock x the die's clock.
4. A die size or transistor count is set only where the vendor states it (owner's decision,
   2026-12-23): AWS states Graviton3's and Graviton4's transistors; no vendor states any of
   these die areas.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

ALTRA, G3, G4, GRACE = (
    "ampere_altra_max_m128_30",
    "aws_graviton3",
    "aws_graviton4",
    "nvidia_grace_cpu",
)
CHIPS = [ALTRA, G3, G4, GRACE]

# Total SIMD bits per core, as each source states it.
SIMD_BITS = {ALTRA: 2 * 128, G3: 2 * 256, G4: 4 * 128, GRACE: 4 * 128}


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


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_is_one_cpu_block(products, chip):
    cp = products[chip]
    (die,) = cp.dies
    assert cp.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu"]


@pytest.mark.parametrize("chip", CHIPS)
def test_cores_and_caches_match_the_source_db(products, db, chip):
    cpu = _cpu(products, chip)
    (cluster,) = cpu.core_clusters
    assert cpu.total_effective_cores == _obs(db, chip, "cpu_cores")
    assert cluster.num_cores == cpu.total_effective_cores
    assert cluster.smt_threads == 1
    assert cluster.l1_kib_per_core == _obs(db, chip, "cache_capacity", "l1d_per_core")
    assert cluster.l2_kib_per_core == _obs(db, chip, "cache_capacity", "l2_per_core")


@pytest.mark.parametrize("chip", CHIPS)
def test_fma_counts_as_two_ops(products, chip):
    (fabric,) = _cpu(products, chip).core_clusters[0].compute_fabrics
    rates = fabric.ops_per_core_per_clock
    assert rates["fp32"] == SIMD_BITS[chip] // 32 * 2
    assert rates["fp64"] == rates["fp32"] // 2
    assert rates["int8"] == rates["fp32"] * 4  # SDOT: 4 INT8 MACs per 32-bit lane


@pytest.mark.parametrize("chip", CHIPS)
def test_peak_is_cores_times_rate_times_clock(products, chip):
    cp = products[chip]
    cpu = _cpu(products, chip)
    (fabric,) = cpu.core_clusters[0].compute_fabrics
    hz = cp.dies[0].clocks.boost_clock_mhz * 1e6
    peak = cp.performance_by_aggregation
    for precision, ops in fabric.ops_per_core_per_clock.items():
        assert peak.max[precision] == pytest.approx(cpu.total_effective_cores * ops * hz)
    assert cp.performance.fp32_tflops == pytest.approx(peak.max["fp32"] / 1e12)
    assert cp.performance.int8_tops == pytest.approx(peak.max["int8"] / 1e12)


@pytest.mark.parametrize("chip", [ALTRA, G3])
def test_stated_clock(products, db, chip):
    variant = "sustained"
    assert products[chip].dies[0].clocks.boost_clock_mhz == _obs(db, chip, "frequency", variant)


@pytest.mark.parametrize("chip", [ALTRA, G3, G4])
def test_memory_channels_match_the_source_db(products, db, chip):
    memory = _cpu(products, chip).memory
    assert memory.memory_controllers == _obs(db, chip, "memory_controllers")
    assert memory.memory_bus_bits == memory.memory_controllers * 64


@pytest.mark.parametrize("chip", [ALTRA, G4])
def test_bandwidth_is_bus_width_times_data_rate(products, db, chip):
    memory = _cpu(products, chip).memory
    rate = _obs(db, chip, "memory_data_rate", "max")
    assert memory.memory_bandwidth_gbps == pytest.approx(memory.memory_bus_bits * rate / 8 / 1000)


def test_altra_memory_capacity(products, db):
    assert _cpu(products, ALTRA).memory.memory_size_gb == _obs(db, ALTRA, "memory_capacity", "max")


@pytest.mark.parametrize("chip", [ALTRA, GRACE])
def test_stated_l3_matches_the_source_db(products, db, chip):
    """Ampere and NVIDIA state the chip-wide cache; AWS does not (Graviton's L3 is an estimate)."""
    assert _cpu(products, chip).memory.l3_total_kib == _obs(db, chip, "cache_capacity", "l3")


def test_grace_l3_and_memory_option(products, db):
    """Grace is modeled with the 240 GB option, the largest at 512 GB/s."""
    memory = _cpu(products, GRACE).memory
    assert memory.l3_total_kib == _obs(db, GRACE, "cache_capacity", "l3")
    assert memory.memory_size_gb == 240
    assert memory.memory_bandwidth_gbps == _obs(db, GRACE, "memory_bandwidth", "lpddr5x_240gb")
    assert memory.memory_size_gb < _obs(db, GRACE, "memory_capacity", "max")


@pytest.mark.parametrize("chip", [G3, G4])
def test_graviton_transistors_are_aws_stated(products, db, chip):
    (die,) = products[chip].dies
    assert die.transistors_billion == _obs(db, chip, "transistors")
    assert die.die_size_mm2 is None  # AWS states none


@pytest.mark.parametrize("chip", [ALTRA, GRACE])
def test_unstated_die_figures_stay_unset(products, chip):
    """No vendor states these chips' die area or transistor count."""
    for die in products[chip].dies:
        assert die.die_size_mm2 is None
        assert die.transistors_billion is None
