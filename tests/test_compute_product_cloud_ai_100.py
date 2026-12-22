"""Qualcomm Cloud AI 100 SoC and its AI 100 Pro card, migrated from the legacy GPU catalog (#4).

1. The stated figures equal their observations
   (``data/sources/observations/datacenter_accelerators.yaml``): the Cloud AI SDK architecture page
   and the product brief.
2. The tensor unit's MACs per core per clock (FMA = 2 ops) x 16 cores give the SoC's 400+ INT8 and
   200+ FP16 TOPS at one clock, 1526 MHz (an estimate), and the Pro card's 375 TOPS INT8 at its
   profile's 1430 MHz. The card's 125 TFLOPS FP16 does not reconcile at that clock; a test records
   that it would need 954 MHz, an inferred clock (Qualcomm states none).
"""

from pathlib import Path

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

SOC = "qualcomm_cloud_ai_100"
PRO = "qualcomm_cloud_ai_100_pro"
T = 1e12
SOC_MHZ = 1526.0  # estimate: the clock at which the SoC's stated peaks multiply out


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


def _block(products):
    return products[SOC].dies[0].blocks[0]


def _rates(products) -> dict[str, int]:
    (fabric,) = _block(products).compute_fabrics
    return fabric.ops_per_unit_per_clock


def _peak(products, precision: str, mhz: float) -> float:
    return _block(products).num_dataflow_units * _rates(products)[precision] * mhz * 1e6


def test_the_card_contains_the_soc(products):
    soc, pro = products[SOC], products[PRO]
    assert soc.kind is ProductKind.CHIP and pro.kind is ProductKind.BOARD
    assert [(ref.id, ref.role) for ref in pro.contains] == [(SOC, "compute")]
    assert [b.kind for b in soc.dies[0].blocks] == ["npu"]
    assert soc.dies[0].process_node_id is None  # the brief states '7nm', no foundry
    assert soc.dies[0].clocks is None  # no clock stated


def test_structure_matches_the_source(products, db):
    block = _block(products)
    assert block.num_dataflow_units == _obs(db, SOC, "compute_units")
    assert block.num_dataflow_units == _obs(db, PRO, "compute_units")
    rates = _rates(products)
    assert rates["int8"] == 2 * _obs(db, SOC, "mac_units", "tensor_int8")
    assert rates["fp16"] == 2 * _obs(db, SOC, "mac_units", "tensor_fp16")


def test_sram_matches_the_source(products, db):
    memory = _block(products).memory
    per_core = _obs(db, SOC, "sram_capacity", "per_core")
    assert per_core == _obs(db, SOC, "sram_capacity", "vtcm") + _obs(
        db, SOC, "cache_capacity", "l2"
    )
    assert memory.sram_kib_per_unit == per_core
    assert memory.shared_sram_kib == 0
    total = memory.sram_kib_per_unit * _block(products).num_dataflow_units
    assert total == _obs(db, PRO, "sram_capacity")  # 144 MB


def test_dram_and_fabric_match_the_source(products, db):
    block = _block(products)
    assert block.memory.external_dram_size_gb == _obs(db, PRO, "memory_capacity")
    assert block.memory.external_dram_bandwidth_gbps == _obs(db, SOC, "memory_bandwidth")
    # Qualcomm's 186 GB/s is the NoCs' data bandwidth, not a bisection figure: the NoC's bisection
    # and the SRAM bandwidth carry it as estimates (test_noc_bandwidths_are_labeled_estimates)
    assert block.noc.bisection_bandwidth_gbps == _obs(db, SOC, "fabric_bandwidth")
    assert block.memory.on_chip_bandwidth_gbps == _obs(db, SOC, "fabric_bandwidth")
    assert block.noc.confidence.value == "theoretical"
    pro = products[PRO]
    assert pro.memory.memory_gb == _obs(db, PRO, "memory_capacity")
    # 4 x 64-bit LPDDR4X; the SoC section's 136 GB/s and the SKU table's 137 are one figure rounded
    assert _obs(db, SOC, "memory_bus_width") == 256
    assert _obs(db, PRO, "memory_bandwidth") == pytest.approx(
        _obs(db, SOC, "memory_bandwidth"), abs=1
    )


@pytest.mark.parametrize(
    "precision, quantity", [("int8", "ai_throughput"), ("fp16", "tensor_throughput")]
)
def test_soc_peaks_multiply_out_at_one_clock(products, db, precision, quantity):
    stated = _obs(db, SOC, quantity, precision) * T
    assert _peak(products, precision, SOC_MHZ) == pytest.approx(stated, rel=0.001)
    assert products[SOC].performance.peak_ops_per_sec_by_precision[precision] == stated


def test_pro_int8_peak_at_its_profile_clock(products, db):
    mhz = products[PRO].power.default_profile.clock_mhz
    stated = _obs(db, PRO, "ai_throughput", "int8") * T
    assert _peak(products, "int8", mhz) == pytest.approx(stated, rel=0.001)


def test_pro_fp16_peak_is_at_a_lower_clock(products, db):
    """The card's 125 TFLOPS FP16 is not its INT8 clock's FP16 peak (187.5) at the modeled rate: it
    would need 954 MHz, a clock inferred from that rate, not a stated one. Both peaks are carried.
    """
    mhz = products[PRO].power.default_profile.clock_mhz
    stated = _obs(db, PRO, "tensor_throughput", "fp16") * T
    assert _peak(products, "fp16", mhz) == pytest.approx(187.5 * T, rel=0.001)
    assert _peak(products, "fp16", 954.0) == pytest.approx(stated, rel=0.001)


def test_pro_headline_is_the_stated_peaks(products, db):
    perf = products[PRO].performance
    assert perf.int8_tops == _obs(db, PRO, "ai_throughput", "int8")
    assert perf.peak_ops_per_sec_by_precision == {
        "int8": _obs(db, PRO, "ai_throughput", "int8") * T,
        "fp16": _obs(db, PRO, "tensor_throughput", "fp16") * T,
    }
    assert perf.bf16_tflops == 0.0  # not among the brief's precisions
    assert "bf16" not in _rates(products)


def test_pro_power_and_host_link(products, db):
    pro = products[PRO]
    assert pro.power.tdp_watts == pro.power.max_power_watts == _obs(db, PRO, "power", "tdp")
    assert pro.interfaces.pcie_lanes == _obs(db, PRO, "pcie_lanes")
    assert pro.interfaces.pcie_gen == 4


def test_noc_bandwidths_are_labeled_estimates():
    """The 186 GB/s is stated as the NoCs' data bandwidth; the fields that carry it, the NoC's
    bisection and the SRAM bandwidth, are marked as estimates in the YAML, not as stated."""
    yaml_path = (
        Path(__file__).parents[1]
        / "src/embodied_schemas/data/compute_products/qualcomm/qualcomm_cloud_ai_100.yaml"
    )
    lines = yaml_path.read_text().splitlines()
    for field in ("bisection_bandwidth_gbps:", "on_chip_bandwidth_gbps:"):
        (line,) = [ln for ln in lines if ln.strip().startswith(field)]
        assert "# estimate" in line, line
