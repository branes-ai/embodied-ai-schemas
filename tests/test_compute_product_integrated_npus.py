"""NPU blocks of the Core Ultra 9 285K, Core Ultra 7 268V and Snapdragon X Elite X1E-84-100 (#4).

An integrated NPU whose vendor states its TOPS is modeled in its host chip as an NPU block, its
structure estimated (owner's decision, 2026-12-22 for the Core Ultra 7 155H, extended to these
three on 2026-12-23).

1. The NPU's INT8 peak is the vendor's stated TOPS (``data/sources/observations/``): ARK's
   'NPU Peak TOPS (Int8)' for the Core Ultras; the X Elite brief's 'NPU TOPS', which states no
   precision and is taken as INT8.
2. The NPU shares the chip's DRAM, the CPU block's memory.
3. The chip's INT8 headline is the faster block's peak: the NPU's on the 268V and the X Elite,
   the CPU's on the 285K, whose CPU peak (15.05 TOPS) is above its NPU's 13.
"""

import pytest

from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

U9, U7, XE = (
    "intel_core_ultra_9_285k",
    "intel_core_ultra_7_268v",
    "qualcomm_snapdragon_x_elite_x1e_84_100",
)
CHIPS = [U9, U7, XE]

# The observation variant that states each NPU's TOPS.
NPU_VARIANT = {U9: "npu_int8", U7: "npu_int8", XE: "npu"}

# The block whose INT8 peak is the chip's INT8 headline.
INT8_HEADLINE = {U9: "cpu", U7: "npu", XE: "npu"}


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


def _block(products, chip: str, kind: str):
    (block,) = [b for b in products[chip].dies[0].blocks if b.kind == kind]
    return block


def _peak(products, chip: str, kind: str) -> dict[str, float]:
    return _block(products, chip, kind).theoretical_performance.peak_ops_per_sec_by_precision


@pytest.mark.parametrize("chip", CHIPS)
def test_chip_has_a_cpu_then_an_npu_block(products, chip):
    """The CPU block stays first: tests and tools that read blocks[0] still get the CPU."""
    assert [b.kind for b in products[chip].dies[0].blocks] == ["cpu", "npu"]


@pytest.mark.parametrize("chip", CHIPS)
def test_npu_int8_peak_is_the_stated_tops(products, db, chip):
    stated = _obs(db, chip, "ai_throughput", NPU_VARIANT[chip])
    assert _peak(products, chip, "npu")["int8"] == stated * 1e12


@pytest.mark.parametrize("chip", CHIPS)
def test_npu_precisions_match_its_peak(products, chip):
    npu = _block(products, chip, "npu")
    peak = _peak(products, chip, "npu")
    assert set(npu.multi_precision_alu) == set(peak)
    assert peak["fp16"] == peak["int8"] / 2
    rates = npu.compute_fabrics[0].ops_per_unit_per_clock
    assert set(rates) == set(peak)
    assert rates["fp16"] == rates["int8"] // 2


@pytest.mark.parametrize("chip", CHIPS)
def test_npu_noc_serves_every_unit(products, chip):
    npu = _block(products, chip, "npu")
    assert npu.noc.unit_count == npu.num_dataflow_units


@pytest.mark.parametrize("chip", CHIPS)
def test_npu_shares_the_chips_memory(products, chip):
    npu_mem = _block(products, chip, "npu").memory
    cpu_mem = _block(products, chip, "cpu").memory
    assert npu_mem.has_external_dram
    assert npu_mem.external_dram_type == cpu_mem.memory_type.value
    assert npu_mem.external_dram_size_gb == cpu_mem.memory_size_gb
    assert npu_mem.external_dram_bandwidth_gbps == cpu_mem.memory_bandwidth_gbps


@pytest.mark.parametrize("chip", CHIPS)
def test_headlines_follow_the_faster_block(products, chip):
    cp = products[chip]
    peak = cp.performance_by_aggregation.max
    assert cp.performance.int8_tops == pytest.approx(peak["int8"] / 1e12)
    assert cp.performance.int8_tops == pytest.approx(
        _peak(products, chip, INT8_HEADLINE[chip])["int8"] / 1e12
    )
    assert cp.performance.fp32_tflops == pytest.approx(_peak(products, chip, "cpu")["fp32"] / 1e12)
