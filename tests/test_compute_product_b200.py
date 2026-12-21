"""NVIDIA B200, migrated from the legacy GPU catalog (#4); the B100 is not (no NVIDIA source).

1. The stated figures equal their observations (``data/sources/observations/datacenter_gpus.yaml``):
   NVIDIA's Blackwell datasheet and HGX page. Dense peaks are half the stated sparse figures
   ('Specifications in sparse. Dense is one-half of the sparse spec shown.').
2. NVIDIA publishes no SM count or clock for the B200: the structure is an estimate (the owner's
   decision, 2026-12-21), held here to reproduce the stated peaks.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

B200 = "nvidia_b200_sxm_180gb"
TF = 1e12
CLOCK_MHZ = 1980.0  # estimate

# precision -> (quantity, sparse variant) for the Tensor peaks the datasheet states with sparsity.
SPARSE = {
    "tf32": ("tensor_throughput", "tf32_sparse"),
    "fp16": ("tensor_throughput", "fp16_sparse"),
    "bf16": ("tensor_throughput", "fp16_sparse"),  # the 'FP16/BF16 Tensor Core' row
    "fp8": ("tensor_throughput", "fp8_sparse"),
    "int8": ("ai_throughput", "int8_sparse"),
    "fp4": ("tensor_throughput", "fp4_sparse"),
}
# (fabric, precision, stated dense peak in TFLOPS / TOPS, relative tolerance)
RATE_CASES = [
    ("cuda_core", "fp32", "fp32", 0.001),
    ("cuda_core", "fp64", "fp64", 0.015),  # one FP64 op per core per clock gives 37.5
    *[("tensor_core", p, p, 0.001) for p in ("fp16", "bf16", "fp8", "int8", "fp4")],
    ("tensor_core", "tf32", "tf32_hgx", 0.001),  # the HGX total / 8; the datasheet rounds to 2.2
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
        if o.subject == B200 and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


def _block(products):
    return products[B200].dies[0].blocks[0]


def _dense(db) -> dict[str, float]:
    """The stated dense peaks, in TFLOPS / TOPS."""
    dense = {p: _obs(db, q, v) / 2 for p, (q, v) in SPARSE.items()}
    dense["fp32"] = _obs(db, "fp32_throughput", "peak")
    dense["fp64"] = _obs(db, "fp64_throughput", "peak")
    dense["tf32_hgx"] = _obs(db, "tensor_throughput", "tf32_sparse_hgx8") / 8 / 2
    return dense


def test_kind_and_packaging(products):
    product = products[B200]
    assert product.kind is ProductKind.MODULE
    assert product.packaging.num_dies == 2  # 'two reticle-limited dies' as one GPU
    assert [b.kind for b in product.dies[0].blocks] == ["gpu"]
    assert product.dies[0].process_node_id is None  # 'TSMC 4NP' is not a catalog node
    assert product.datasheet_url


def test_the_b100_is_not_migrated(products):
    assert not [p for p in products if "b100" in p]


@pytest.mark.parametrize("precision", sorted(SPARSE))
def test_sparse_peak_is_the_stated_figure(products, db, precision):
    perf = _block(products).theoretical_performance
    quantity, variant = SPARSE[precision]
    assert perf.sparse_peak_ops_per_sec_by_precision[precision] == _obs(db, quantity, variant) * TF


@pytest.mark.parametrize("precision", sorted(SPARSE) + ["fp32", "fp64"])
def test_dense_peak_is_the_stated_figure(products, db, precision):
    peak = _block(products).theoretical_performance.peak_ops_per_sec_by_precision
    assert peak[precision] == pytest.approx(_dense(db)[precision] * TF)


def test_hgx_totals_are_eight_gpus(db):
    assert _obs(db, "fp32_throughput", "peak_hgx8") / 8 == _obs(db, "fp32_throughput", "peak")
    assert _obs(db, "fp64_throughput", "peak_hgx8") / 8 == _obs(db, "fp64_throughput", "peak")


@pytest.mark.parametrize("kind, precision, stated, rel", RATE_CASES)
def test_estimated_structure_reproduces_the_stated_peaks(
    products, db, kind, precision, stated, rel
):
    block = _block(products)
    (fabric,) = [f for f in block.compute_fabrics if f.fabric_kind.value == kind]
    derived = (
        block.num_sms
        * fabric.units_per_sm
        * fabric.ops_per_unit_per_clock[precision]
        * CLOCK_MHZ
        * 1e6
    )
    assert derived == pytest.approx(_dense(db)[stated] * TF, rel=rel)


def test_profile_runs_at_the_estimated_clock(products):
    assert products[B200].power.default_profile.clock_mhz == CLOCK_MHZ
    assert products[B200].dies[0].clocks is None  # NVIDIA states no clock


def test_memory_and_power(products, db):
    memory = _block(products).memory
    assert memory.memory_size_gb == _obs(db, "memory_capacity")
    assert memory.memory_bandwidth_gbps == _obs(db, "memory_bandwidth")
    power = products[B200].power
    assert power.tdp_watts == power.max_power_watts == _obs(db, "power", "max")


def test_headline_matches_the_block_peak(products):
    peak = _block(products).theoretical_performance.peak_ops_per_sec_by_precision
    perf = products[B200].performance
    assert perf.fp32_tflops == pytest.approx(peak["fp32"] / TF)
    assert perf.bf16_tflops == pytest.approx(peak["bf16"] / TF)
    assert perf.int8_tops == pytest.approx(peak["int8"] / TF)
    assert products[B200].performance_by_aggregation.max == peak
