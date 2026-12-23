"""Intel Core Ultra 7 155H (Meteor Lake), with a CPU block and an NPU block, migrated from the
legacy NPU catalog (``data/npus/intel/npu_meteor_lake.yaml``, #4).

The Meteor Lake NPU is not a product of its own: it is modeled in its Core Ultra chip, beside the
CPU (owner's decision, 2026-12-22).

1. The stated figures equal their Intel ARK observations
   (``data/sources/observations/desktop_cpus.yaml``).
2. The NPU's INT8 peak is ARK's 'NPU Peak TOPS (Int8) 11', and it is the chip's INT8 headline.
3. Ops per clock count an FMA as 2 ops (owner's decision, 2026-12-19); the CPU's peak sums each
   core type at its ARK max turbo.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

CHIP = "intel_core_ultra_7_155h"

# The CPU clusters in YAML order: the stored cluster_kind, the core type as ARK names its core
# counts and max turbo clocks, and the estimated FMA width per core (P: 2 x 256-bit, E and LP E:
# 2 x 128-bit). The schema has no low-power kind, so the LP E pair is an efficient cluster.
CLUSTER_TYPES = {
    0: ("performance", "performance", "p_max_turbo", 2 * 256),
    1: ("efficient", "efficient", "e_max_turbo", 2 * 128),
    2: ("efficient", "efficient", "e_max_turbo", 2 * 128),
    3: ("efficient", "low_power_efficient", "lpe_max_turbo", 2 * 128),
}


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


def _block(chip, kind: str):
    (block,) = [b for b in chip.dies[0].blocks if b.kind == kind]
    return block


def test_chip_has_a_cpu_and_an_npu_block(chip):
    (die,) = chip.dies
    assert chip.kind is ProductKind.CHIP
    assert [b.kind for b in die.blocks] == ["cpu", "npu"]


def test_clusters_are_in_the_expected_order(chip):
    """The positional tables above match the YAML's stored cluster kinds."""
    clusters = _block(chip, "cpu").core_clusters
    assert [c.cluster_kind.value for c in clusters] == [t[0] for t in CLUSTER_TYPES.values()]


def test_cores_and_threads_match_ark(chip, db):
    cpu = _block(chip, "cpu")
    clusters = cpu.core_clusters
    for i, c in enumerate(clusters):
        assert c.cluster_kind.value == CLUSTER_TYPES[i][0]
    for variant in ("performance", "efficient", "low_power_efficient"):
        cores = sum(c.num_cores for i, c in enumerate(clusters) if CLUSTER_TYPES[i][1] == variant)
        assert cores == _obs(db, "cpu_cores", variant)
    assert sum(c.num_cores for c in clusters) == _obs(db, "cpu_cores")
    threads = sum(c.num_cores * c.smt_threads for c in clusters)
    assert threads == cpu.max_concurrent_threads == _obs(db, "cpu_threads")


def test_clocks_cache_memory_and_io_match_ark(chip, db):
    clocks = chip.dies[0].clocks
    assert clocks.base_clock_mhz == _obs(db, "frequency", "p_base")
    assert clocks.boost_clock_mhz == _obs(db, "frequency", "max_turbo")
    memory = _block(chip, "cpu").memory
    assert memory.l3_total_kib == _obs(db, "cache_capacity", "l3")
    # LPDDR5X is modeled, so the capacity is the brief's LPDDR5/X maximum, below ARK's 96 GB
    # (which is the DDR5 maximum).
    assert memory.memory_type.value == "lpddr5x"
    assert memory.memory_size_gb == _obs(db, "memory_capacity", "lpddr5x")
    assert memory.memory_size_gb < _obs(db, "memory_capacity", "max")
    assert memory.memory_controllers == _obs(db, "memory_controllers")
    rate = _obs(db, "memory_data_rate", "max")
    assert memory.memory_bandwidth_gbps == pytest.approx(memory.memory_bus_bits * rate / 8 / 1000)
    assert chip.interfaces.pcie_lanes == _obs(db, "pcie_lanes")


def test_power_matches_ark(chip, db):
    assert chip.power.tdp_watts == _obs(db, "power", "base")
    assert chip.power.max_power_watts == _obs(db, "power", "max_turbo")
    assert chip.power.min_power_watts == _obs(db, "power", "min_assured")


def test_cpu_fma_counts_as_two_ops(chip):
    for i, cluster in enumerate(_block(chip, "cpu").core_clusters):
        (fabric,) = cluster.compute_fabrics
        rates = fabric.ops_per_core_per_clock
        assert rates["fp32"] == CLUSTER_TYPES[i][3] // 32 * 2
        assert rates["fp64"] == rates["fp32"] // 2
        assert rates["int8"] == rates["fp32"] * 4  # VNNI: 4 INT8 MACs per 32-bit lane


def test_cpu_peak_sums_core_types_at_max_turbo(chip, db):
    cpu = _block(chip, "cpu")
    stated = cpu.theoretical_performance.peak_ops_per_sec_by_precision
    for precision in ("fp64", "fp32", "int8"):
        expected = sum(
            c.num_cores
            * c.compute_fabrics[0].ops_per_core_per_clock[precision]
            * _obs(db, "frequency", CLUSTER_TYPES[i][2])
            * 1e6
            for i, c in enumerate(cpu.core_clusters)
        )
        assert stated[precision] == pytest.approx(expected)


def test_npu_peak_is_arks(chip, db):
    npu = _block(chip, "npu")
    peak = npu.theoretical_performance.peak_ops_per_sec_by_precision
    assert peak["int8"] == _obs(db, "ai_throughput", "npu_int8") * 1e12
    assert set(npu.multi_precision_alu) == set(peak)


def test_npu_engines_match_the_brief(chip, db):
    npu = _block(chip, "npu")
    assert npu.num_dataflow_units == _obs(db, "compute_units", "npu_engines")
    assert npu.noc.unit_count == npu.num_dataflow_units


def test_npu_shares_the_chips_memory(chip):
    npu_mem = _block(chip, "npu").memory
    cpu_mem = _block(chip, "cpu").memory
    assert npu_mem.has_external_dram
    assert npu_mem.external_dram_size_gb == cpu_mem.memory_size_gb
    assert npu_mem.external_dram_bandwidth_gbps == cpu_mem.memory_bandwidth_gbps


def test_headlines_follow_the_faster_block(chip):
    peak = chip.performance_by_aggregation.max
    assert chip.performance.int8_tops == pytest.approx(peak["int8"] / 1e12)
    assert chip.performance.int8_tops == pytest.approx(
        _block(chip, "npu").theoretical_performance.peak_ops_per_sec_by_precision["int8"] / 1e12
    )
    assert chip.performance.fp32_tflops == pytest.approx(peak["fp32"] / 1e12)
