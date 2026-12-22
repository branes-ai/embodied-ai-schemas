"""Intel Xeon w9-3595X (Sapphire Rapids workstation), migrated from the legacy CPU catalog (#4).

1. The stated figures equal their Intel ARK observations
   (``data/sources/observations/desktop_cpus.yaml``).
2. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19); the AVX-512 rate follows
   from ARK's 2 FMA units. The AMX and AVX-512 rates equal Intel's AMX solution brief, which
   counts the same way (its 64 FP32 ops per cycle are 2 units x 16 lanes x 2).
3. The peak is 60 cores x the faster fabric's rate x the max turbo, ARK's only turbo figure.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.cpu_block import CoreClusterKind, CPUISAExtension
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

W9 = "intel_xeon_w9_3595x"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


@pytest.fixture(scope="module")
def chip(products):
    return products[W9]


@pytest.fixture(scope="module")
def cpu(chip):
    return chip.dies[0].blocks[0]


CORE = "intel_sapphire_rapids_core"  # the AMX brief's per-core rates


def _obs(db, quantity: str, variant: str | None = None, subject: str = W9) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == subject and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


def _fabric(cpu, isa: CPUISAExtension):
    (cluster,) = cpu.core_clusters
    (fabric,) = [f for f in cluster.compute_fabrics if f.isa_extension is isa]
    return fabric.ops_per_core_per_clock


def test_chip_has_a_cpu_block_only(chip):
    (die,) = chip.dies
    assert chip.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu"]
    assert die.process_node_id == "intel_7"


def test_cores_and_threads_match_ark(cpu, db):
    (cluster,) = cpu.core_clusters
    assert cluster.cluster_kind is CoreClusterKind.HOMOGENEOUS
    assert cluster.num_cores == _obs(db, "cpu_cores") == _obs(db, "cpu_cores", "performance")
    assert cluster.num_cores * cluster.smt_threads == _obs(db, "cpu_threads")
    assert cpu.max_concurrent_threads == _obs(db, "cpu_threads")
    assert cpu.total_effective_cores == cluster.num_cores


def test_clocks_match_ark(chip, db):
    clocks = chip.dies[0].clocks
    assert clocks.base_clock_mhz == _obs(db, "frequency", "base")
    assert clocks.boost_clock_mhz == _obs(db, "frequency", "max_turbo")
    assert chip.power.default_profile.clock_mhz == _obs(db, "frequency", "base")


def test_cache_memory_and_io_match_ark(chip, cpu, db):
    memory = cpu.memory
    assert memory.l3_total_kib == _obs(db, "cache_capacity", "l3")
    assert memory.memory_size_gb == _obs(db, "memory_capacity", "max")
    assert memory.memory_controllers == _obs(db, "memory_controllers")
    rate = _obs(db, "memory_data_rate", "max")
    assert memory.memory_bandwidth_gbps == pytest.approx(memory.memory_bus_bits * rate / 8 / 1000)
    assert chip.interfaces.pcie_lanes == _obs(db, "pcie_lanes")


def test_power_matches_ark(chip, db):
    assert chip.power.tdp_watts == _obs(db, "power", "base")
    assert chip.power.max_power_watts == _obs(db, "power", "max_turbo")


def test_avx512_rate_follows_from_ark_fma_units(cpu, db):
    """FP32 = units x 16 lanes x 2 ops: 64, not the legacy catalog's FMA-as-1 figure of 32."""
    rates = _fabric(cpu, CPUISAExtension.AVX512_BF16)
    assert rates["fp32"] == _obs(db, "mac_units", "avx512_fma") * 16 * 2 == 64
    assert rates["fp32"] == _obs(db, "ops_per_clock", "avx512_fp32", CORE)
    assert rates["int8"] == _obs(db, "ops_per_clock", "avx512_vnni_int8", CORE)
    assert rates["fp64"] == rates["fp32"] // 2
    assert rates["fp16"] == rates["bf16"] == rates["fp32"] * 2


def test_amx_rates_match_intel_amx_brief(cpu, db):
    """Intel states operations, already counting an FMA as 2: 1024 BF16 and 2048 INT8 per cycle.
    Doubling them again (2048 / 4096) is the error this pins."""
    rates = _fabric(cpu, CPUISAExtension.AMX_BF16)
    assert set(rates) == {"bf16", "int8"}  # AMX-FP16 came later, with Granite Rapids
    assert rates["bf16"] == _obs(db, "ops_per_clock", "amx_bf16", CORE) == 1024
    assert rates["int8"] == _obs(db, "ops_per_clock", "amx_int8", CORE) == 2048


def test_peak_is_the_faster_fabric_at_max_turbo(chip, cpu, db):
    hz = _obs(db, "frequency", "max_turbo") * 1e6
    (cluster,) = cpu.core_clusters
    peak = chip.performance_by_aggregation.max
    for precision in ("fp64", "fp32", "fp16", "bf16", "int8"):
        rate = max(f.ops_per_core_per_clock.get(precision, 0) for f in cluster.compute_fabrics)
        assert peak[precision] == pytest.approx(cluster.num_cores * rate * hz)
    assert chip.performance.fp32_tflops == pytest.approx(peak["fp32"] / 1e12)
    assert chip.performance.bf16_tflops == pytest.approx(peak["bf16"] / 1e12)
    assert chip.performance.int8_tops == pytest.approx(peak["int8"] / 1e12)
