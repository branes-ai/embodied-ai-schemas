"""Intel Arc A770 (16GB), migrated from the legacy GPU catalog (#4).

1. The stated figures equal their observations (``data/sources/observations/datacenter_gpus.yaml``):
   Intel's ARK page and the Xe-HPG architecture white paper.
2. The per-unit rates (the white paper's Table 1) x units x 2100 MHz give the white paper's peaks
   for its 32-Xe-core configuration. ARK's 262 TOPS INT8 does not reconcile with them; a test
   records that it is the white paper's figure at 2000 MHz.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

A770 = "intel_arc_a770_16gb"
TF = 1e12

# (fabric, precision, quantity, variant) for each stated peak.
PEAKS = [
    ("cuda_core", "fp32", "fp32_throughput", "peak"),
    ("tensor_core", "fp16", "tensor_throughput", "fp16"),
    ("tensor_core", "int8", "ai_throughput", "int8"),
]


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _obs(db, quantity: str, variant: str | None = None) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == A770 and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


def _block(products):
    return products[A770].dies[0].blocks[0]


def _fabric(products, kind):
    (fabric,) = [f for f in _block(products).compute_fabrics if f.fabric_kind.value == kind]
    return fabric


def test_kind_and_node(products):
    product = products[A770]
    assert product.kind is ProductKind.BOARD
    assert [b.kind for b in product.dies[0].blocks] == ["gpu"]
    assert product.dies[0].process_node_id == "tsmc_n6"  # 'Lithography Type TSMC N6'
    assert product.dies[0].die_size_mm2 is None  # not stated by Intel
    assert product.dies[0].clocks is None  # no base / boost pair stated


def test_structure_matches_the_source(products, db):
    block = _block(products)
    assert block.num_sms == _obs(db, "compute_units")  # Xe-cores
    assert block.num_sms * block.tensor_cores_per_sm == _obs(db, "tensor_cores")  # XMX engines
    lanes_per_xve = 8  # Table 1: 16 FP32 FLOPs per XVE per clock (MAD)
    assert block.num_sms * block.cuda_cores_per_sm == _obs(db, "vector_engines") * lanes_per_xve


def test_caches_and_memory_match_the_source(products, db):
    memory = _block(products).memory
    assert memory.l1_kib_per_sm == _obs(db, "cache_capacity", "l1_per_xe_core")
    assert memory.l2_total_kib == _obs(db, "cache_capacity", "l2")
    assert memory.memory_size_gb == _obs(db, "memory_capacity")
    assert memory.memory_bus_bits == _obs(db, "memory_bus_width")
    assert memory.memory_bandwidth_gbps == _obs(db, "memory_bandwidth")


def test_clock_and_power(products, db):
    power = products[A770].power
    assert power.default_profile.clock_mhz == _obs(db, "frequency", "boost")
    assert _obs(db, "frequency", "graphics") == _obs(db, "frequency", "boost")
    assert power.tdp_watts == power.max_power_watts == _obs(db, "power", "tbp")


@pytest.mark.parametrize("kind, precision, quantity, variant", PEAKS)
def test_block_peak_is_the_stated_peak(products, db, kind, precision, quantity, variant):
    peak = _block(products).theoretical_performance.peak_ops_per_sec_by_precision
    assert peak[precision] == _obs(db, quantity, variant) * TF


@pytest.mark.parametrize("kind, precision, quantity, variant", PEAKS)
def test_rates_at_2100_mhz_give_the_stated_peaks(products, db, kind, precision, quantity, variant):
    block, fabric = _block(products), _fabric(products, kind)
    hz = products[A770].power.default_profile.clock_mhz * 1e6
    derived = block.num_sms * fabric.units_per_sm * fabric.ops_per_unit_per_clock[precision] * hz
    assert derived == pytest.approx(_obs(db, quantity, variant) * TF, rel=0.001)


def test_ark_int8_is_the_white_paper_figure_at_2000_mhz(db):
    """ARK's 262 TOPS is not the carried peak: it is 275.2 TOPS scaled to 2000 MHz."""
    ark, white_paper = _obs(db, "ai_throughput", "int8_ark"), _obs(db, "ai_throughput", "int8")
    assert ark != white_paper
    assert ark == pytest.approx(white_paper * 2000 / 2100, rel=0.001)


def test_bf16_peak_is_the_fp16_peak(products):
    """Table 1 states XMX BF16 at the FP16 rate (128 ops per XVE per clock)."""
    xmx = _fabric(products, "tensor_core").ops_per_unit_per_clock
    assert xmx["bf16"] == xmx["fp16"]
    peak = _block(products).theoretical_performance.peak_ops_per_sec_by_precision
    assert peak["bf16"] == peak["fp16"]


def test_headline_matches_the_block_peak(products):
    peak = _block(products).theoretical_performance.peak_ops_per_sec_by_precision
    perf = products[A770].performance
    assert perf.fp32_tflops == pytest.approx(peak["fp32"] / TF)
    assert perf.bf16_tflops == pytest.approx(peak["bf16"] / TF)
    assert perf.int8_tops == pytest.approx(peak["int8"] / TF)
    assert products[A770].performance_by_aggregation.max == peak
