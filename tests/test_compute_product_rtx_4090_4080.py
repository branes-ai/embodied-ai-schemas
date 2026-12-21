"""NVIDIA GeForce RTX 4090 and RTX 4080, migrated from the legacy GPU catalog (#4).

1. The stated figures equal their observations (``data/sources/observations/datacenter_gpus.yaml``):
   the Ada architecture whitepaper's Tables 2 and 3 and NVIDIA's product pages.
2. Each per-unit rate x units x the stated boost clock gives the stated peak; the whitepaper says
   'Peak rates are based on GPU Boost Clock.'
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

RTX_4090, RTX_4080 = "nvidia_rtx_4090", "nvidia_rtx_4080"
GPUS = [RTX_4090, RTX_4080]
TF = 1e12

# (fabric, precision, quantity, variant) for each stated dense peak. The block's peak takes the
# Tensor rate where a precision has one; the non-Tensor FP16 / BF16 rates are checked on the fabric.
TENSOR = [
    ("tensor_core", "tf32", "tensor_throughput", "tf32"),
    ("tensor_core", "fp16", "tensor_throughput", "fp16"),
    ("tensor_core", "bf16", "tensor_throughput", "bf16"),
    ("tensor_core", "fp8", "tensor_throughput", "fp8"),
    ("tensor_core", "int8", "ai_throughput", "int8"),
]
FABRIC_ONLY = [("cuda_core", "fp16", "fp16_throughput", "cuda_core")]
BLOCK_PEAKS = [("cuda_core", "fp32", "fp32_throughput", "peak"), *TENSOR]
PEAK_CASES = [(gpu, *case) for gpu in GPUS for case in BLOCK_PEAKS]
RATE_CASES = [(gpu, *case) for gpu in GPUS for case in BLOCK_PEAKS + FABRIC_ONLY]
SPARSE = [
    ("tf32", "tensor_throughput"),
    ("fp16", "tensor_throughput"),
    ("bf16", "tensor_throughput"),
    ("fp8", "tensor_throughput"),
    ("int8", "ai_throughput"),
]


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


@pytest.mark.parametrize("gpu", GPUS)
def test_kind(products, gpu):
    product = products[gpu]
    assert product.kind is ProductKind.BOARD
    assert [b.kind for b in product.dies[0].blocks] == ["gpu"]
    assert product.product_url
    assert product.dies[0].process_node_id is None  # 'TSMC 4N' is not a catalog node


@pytest.mark.parametrize("gpu", GPUS)
def test_sm_structure_matches_the_source(products, db, gpu):
    block = _gpu(products, gpu)
    assert block.cuda_cores_per_sm == _obs(db, gpu, "cuda_cores_per_sm")
    assert block.tensor_cores_per_sm == _obs(db, gpu, "tensor_cores_per_sm")
    assert block.num_sms * block.cuda_cores_per_sm == _obs(db, gpu, "cuda_cores")
    assert block.num_sms * block.tensor_cores_per_sm == _obs(db, gpu, "tensor_cores")


@pytest.mark.parametrize("gpu", GPUS)
def test_die_caches_and_memory_match_the_source(products, db, gpu):
    assert products[gpu].dies[0].die_size_mm2 == _obs(db, gpu, "area", "die")
    block = _gpu(products, gpu)
    memory = block.memory
    assert memory.l2_total_kib == _obs(db, gpu, "cache_capacity", "l2")
    assert memory.l1_kib_per_sm * block.num_sms == _obs(db, gpu, "cache_capacity", "l1_total")
    assert memory.memory_size_gb == _obs(db, gpu, "memory_capacity")
    assert memory.memory_bus_bits == _obs(db, gpu, "memory_bus_width")
    assert memory.memory_bandwidth_gbps == _obs(db, gpu, "memory_bandwidth")


def test_rtx_4080_memory_controllers(products, db):
    memory = _gpu(products, RTX_4080).memory
    assert memory.memory_controllers == _obs(db, RTX_4080, "memory_controllers")
    assert memory.memory_bus_bits == memory.memory_controllers * 32


@pytest.mark.parametrize("gpu", GPUS)
def test_clocks(products, db, gpu):
    clocks = products[gpu].dies[0].clocks
    assert clocks.base_clock_mhz == _obs(db, gpu, "frequency", "base")
    assert clocks.boost_clock_mhz == _obs(db, gpu, "frequency", "boost")
    assert products[gpu].power.default_profile.clock_mhz == clocks.boost_clock_mhz


@pytest.mark.parametrize("gpu", GPUS)
def test_power(products, db, gpu):
    power = products[gpu].power
    assert power.tdp_watts == power.max_power_watts == _obs(db, gpu, "power", "tgp")
    assert power.idle_power_watts == _obs(db, gpu, "power", "idle")


@pytest.mark.parametrize("gpu, kind, precision, quantity, variant", PEAK_CASES)
def test_block_peak_is_the_stated_peak(products, db, gpu, kind, precision, quantity, variant):
    peak = _gpu(products, gpu).theoretical_performance.peak_ops_per_sec_by_precision
    assert peak[precision] == _obs(db, gpu, quantity, variant) * TF


@pytest.mark.parametrize("gpu, precision, quantity", [(g, *s) for g in GPUS for s in SPARSE])
def test_sparse_peak_is_the_stated_peak(products, db, gpu, precision, quantity):
    perf = _gpu(products, gpu).theoretical_performance
    stated = _obs(db, gpu, quantity, f"{precision}_sparse") * TF
    assert perf.sparse_peak_ops_per_sec_by_precision[precision] == stated


@pytest.mark.parametrize("gpu, kind, precision, quantity, variant", RATE_CASES)
def test_rates_at_the_boost_clock_give_the_stated_peaks(
    products, db, gpu, kind, precision, quantity, variant
):
    hz = _obs(db, gpu, "frequency", "boost") * 1e6
    block, fabric = _gpu(products, gpu), _fabric(products, gpu, kind)
    derived = block.num_sms * fabric.units_per_sm * fabric.ops_per_unit_per_clock[precision] * hz
    assert derived == pytest.approx(_obs(db, gpu, quantity, variant) * TF, rel=0.01)


@pytest.mark.parametrize("gpu", GPUS)
def test_headline_matches_the_block_peak(products, gpu):
    peak = _gpu(products, gpu).theoretical_performance.peak_ops_per_sec_by_precision
    perf = products[gpu].performance
    assert perf.fp32_tflops == pytest.approx(peak["fp32"] / TF)
    assert perf.bf16_tflops == pytest.approx(peak["bf16"] / TF)
    assert perf.int8_tops == pytest.approx(peak["int8"] / TF)
    assert products[gpu].performance_by_aggregation.max == peak
