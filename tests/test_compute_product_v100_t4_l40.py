"""NVIDIA V100 SXM2 32GB, T4 and L40, migrated from the legacy GPU catalog (#4).

1. The stated figures equal their observations (``data/sources/observations/datacenter_gpus.yaml``):
   NVIDIA's datasheets and product briefs, and the Volta, Turing and Ada whitepapers.
2. Each per-unit rate x units x the stated boost clock gives the stated peak; each whitepaper
   says its peak rates are based on the GPU boost clock.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

V100, T4, L40 = "nvidia_v100_sxm2_32gb", "nvidia_t4", "nvidia_l40"
GPUS = [V100, T4, L40]
TF = 1e12

# (fabric, precision, quantity, variant) for each stated peak.
STATED_PEAKS = {
    V100: [
        ("cuda_core", "fp64", "fp64_throughput", "cuda_core"),
        ("cuda_core", "fp32", "fp32_throughput", "peak"),
        ("tensor_core", "fp16", "tensor_throughput", "fp16"),
    ],
    T4: [
        ("cuda_core", "fp32", "fp32_throughput", "peak"),
        ("cuda_core", "fp16", "fp16_throughput", "cuda_core"),
        ("tensor_core", "fp16", "tensor_throughput", "fp16"),
        ("tensor_core", "int8", "ai_throughput", "int8"),
    ],
    L40: [
        ("cuda_core", "fp32", "fp32_throughput", "peak"),
        ("tensor_core", "tf32", "tensor_throughput", "tf32"),
        ("tensor_core", "fp16", "tensor_throughput", "fp16"),
        ("tensor_core", "bf16", "tensor_throughput", "bf16"),
        ("tensor_core", "fp8", "tensor_throughput", "fp8"),
        ("tensor_core", "int8", "ai_throughput", "int8"),
    ],
}
CASES = [(gpu, *case) for gpu, cases in STATED_PEAKS.items() for case in cases]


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


def _gpu(products, gpu):
    return products[gpu].dies[0].blocks[0]


def _fabric(products, gpu, kind):
    (fabric,) = [f for f in _gpu(products, gpu).compute_fabrics if f.fabric_kind.value == kind]
    return fabric


def test_kinds(products):
    assert products[V100].kind is ProductKind.MODULE
    assert products[T4].kind is products[L40].kind is ProductKind.BOARD
    for gpu in GPUS:
        assert [b.kind for b in products[gpu].dies[0].blocks] == ["gpu"]
        assert products[gpu].datasheet_url


@pytest.mark.parametrize("gpu", GPUS)
def test_sm_structure_matches_the_source(products, db, gpu):
    block = _gpu(products, gpu)
    assert block.cuda_cores_per_sm == _obs(db, gpu, "cuda_cores_per_sm")
    assert block.tensor_cores_per_sm == _obs(db, gpu, "tensor_cores_per_sm")
    assert block.num_sms * block.cuda_cores_per_sm == _obs(db, gpu, "cuda_cores")
    assert block.num_sms * block.tensor_cores_per_sm == _obs(db, gpu, "tensor_cores")


@pytest.mark.parametrize("gpu", GPUS)
def test_die_and_l1_match_the_source(products, db, gpu):
    die = products[gpu].dies[0]
    assert die.die_size_mm2 == _obs(db, gpu, "area", "die")
    memory = _gpu(products, gpu).memory
    assert memory.l1_kib_per_sm == _obs(db, gpu, "cache_capacity", "l1_per_sm")


@pytest.mark.parametrize("gpu", [V100, L40])
def test_stated_l2(products, db, gpu):
    assert _gpu(products, gpu).memory.l2_total_kib == _obs(db, gpu, "cache_capacity", "l2")


def test_process_nodes(products):
    assert products[V100].dies[0].process_node_id == "tsmc_n12"  # '12 nm FFN'
    assert products[T4].dies[0].process_node_id == "tsmc_n12"
    assert products[L40].dies[0].process_node_id is None  # 'TSMC 4N' is not a catalog node


@pytest.mark.parametrize("gpu", GPUS)
def test_memory_matches_the_source(products, db, gpu):
    memory = _gpu(products, gpu).memory
    assert memory.memory_size_gb == _obs(db, gpu, "memory_capacity")
    assert memory.memory_bandwidth_gbps == _obs(db, gpu, "memory_bandwidth")


def test_memory_bus_widths(products, db):
    v100 = _gpu(products, V100).memory
    assert v100.memory_controllers == _obs(db, V100, "memory_controllers")
    assert v100.memory_bus_bits == v100.memory_controllers * 512
    for gpu in (T4, L40):
        assert _gpu(products, gpu).memory.memory_bus_bits == _obs(db, gpu, "memory_bus_width")


def test_clocks(products, db):
    assert products[V100].dies[0].clocks is None  # a boost clock only is stated
    for gpu in (T4, L40):
        clocks = products[gpu].dies[0].clocks
        assert clocks.base_clock_mhz == _obs(db, gpu, "frequency", "base")
        assert clocks.boost_clock_mhz == _obs(db, gpu, "frequency", "boost")


def test_power(products, db):
    assert products[V100].power.max_power_watts == _obs(db, V100, "power", "max")
    for gpu in (T4, L40):
        assert products[gpu].power.tdp_watts == _obs(db, gpu, "power", "default")
        assert products[gpu].power.max_power_watts == _obs(db, gpu, "power", "max")
    assert products[L40].power.min_power_watts == _obs(db, L40, "power", "min")


def test_t4_fp16_figures_are_filed_by_precision(db):
    # The non-Tensor FP16 rate is not an FP32 figure: one FP32 throughput per variant.
    (fp32,) = [
        o for o in db.observations.values() if o.subject == T4 and o.quantity == "fp32_throughput"
    ]
    assert fp32.value == 8.1
    assert _obs(db, T4, "fp16_throughput", "cuda_core") == 16.2


@pytest.mark.parametrize("gpu, kind, precision, quantity, variant", CASES)
def test_block_peak_is_the_stated_peak(products, db, gpu, kind, precision, quantity, variant):
    peak = _gpu(products, gpu).theoretical_performance.peak_ops_per_sec_by_precision
    stated = _obs(db, gpu, quantity, variant) * TF
    if (gpu, kind, precision) != (T4, "cuda_core", "fp16"):  # the Tensor FP16 rate is the peak
        assert peak[precision] == stated


@pytest.mark.parametrize("gpu, kind, precision, quantity, variant", CASES)
def test_rates_at_the_boost_clock_give_the_stated_peaks(
    products, db, gpu, kind, precision, quantity, variant
):
    hz = products[gpu].power.default_profile.clock_mhz * 1e6
    boost = _obs(db, gpu, "frequency", "boost")
    assert products[gpu].power.default_profile.clock_mhz == boost
    block, fabric = _gpu(products, gpu), _fabric(products, gpu, kind)
    derived = block.num_sms * fabric.units_per_sm * fabric.ops_per_unit_per_clock[precision] * hz
    assert derived == pytest.approx(_obs(db, gpu, quantity, variant) * TF, rel=0.01)


def test_l40_sparse_peaks_are_stated(products, db):
    perf = _gpu(products, L40).theoretical_performance
    for precision in ("tf32", "fp16", "fp8"):
        sparse = _obs(db, L40, "tensor_throughput", f"{precision}_sparse") * TF
        assert perf.sparse_peak_ops_per_sec_by_precision[precision] == sparse
    int8 = _obs(db, L40, "ai_throughput", "int8_sparse") * TF
    assert perf.sparse_peak_ops_per_sec_by_precision["int8"] == int8


@pytest.mark.parametrize("gpu", GPUS)
def test_headline_matches_the_block_peak(products, gpu):
    peak = _gpu(products, gpu).theoretical_performance.peak_ops_per_sec_by_precision
    perf = products[gpu].performance
    assert perf.fp32_tflops == pytest.approx(peak["fp32"] / TF)
    assert perf.int8_tops == pytest.approx(peak.get("int8", 0.0) / TF)
    assert perf.bf16_tflops == pytest.approx(peak.get("bf16", 0.0) / TF)
    assert products[gpu].performance_by_aggregation.max == peak
