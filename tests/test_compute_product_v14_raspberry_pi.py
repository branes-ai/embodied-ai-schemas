"""Raspberry Pi 4 / 5 boards and their Broadcom SoCs (RFC 0001 S3).

1. Structure: ``board`` products containing the BCM2711 / BCM2712 chips, which
   carry a CPU block only (D1, decided 2026-12-13: the VideoCore GPUs are not
   modeled).
2. Every SWaP-C² value equals its source-DB figure
   (``data/sources/observations/single_board_computers.yaml``).
3. What no source gives stays unset: board mass, the Pi 4 height, power
   envelopes, and the chips' die figures.
4. The corrected legacy ``HardwareEntry`` files agree with the products and
   hold no unsourced figures.
"""

import re

import pytest

from embodied_schemas import ProductKind, aggregate_peak, resolve_swapc2
from embodied_schemas.hardware import FormFactor
from embodied_schemas.loaders import load_compute_products, load_cooling_solutions, load_hardware
from embodied_schemas.sources import load_source_db

PI4, PI5 = "raspberry_pi_4_8gb", "raspberry_pi_5_8gb"
CHIP = {PI4: "broadcom_bcm2711", PI5: "broadcom_bcm2712"}
BRIEF = {PI4: "rpi4_product_brief", PI5: "rpi5_product_brief"}
DOCS = "rpi_docs_power_supplies"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


@pytest.fixture(scope="module")
def hw():
    return load_hardware()


class TestStructure:
    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_board_contains_its_soc(self, products, board):
        b = products[board]
        assert b.kind is ProductKind.BOARD and b.dies == []
        assert [r.id for r in b.contains] == [CHIP[board]]
        assert b.packaging.form_factor is FormFactor.STANDALONE

    @pytest.mark.parametrize("chip", CHIP.values())
    def test_soc_has_a_cpu_block_only(self, products, chip):
        """D1: the VideoCore GPU is not modeled, so the die has one CPU block."""
        (die,) = products[chip].dies
        assert [b.kind for b in die.blocks] == ["cpu"]
        assert die.blocks[0].total_effective_cores == 4

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_board_headline_is_the_socs(self, products, board):
        assert products[board].performance == products[CHIP[board]].performance
        agg = aggregate_peak(products[board], products)
        assert agg.headline_fallback == [CHIP[board]]
        assert agg.sum["fp32"] == pytest.approx(products[board].performance.fp32_tflops * 1e12)


class TestHeadlineDerivation:
    """The headline is derived from the (estimated) per-core ops at the
    clock the product brief states, so the two cannot drift apart."""

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_headline_is_cores_x_ops_x_stated_clock(self, products, db, board):
        chip = products[CHIP[board]]
        cluster = chip.dies[0].blocks[0].core_clusters[0]
        ops = cluster.compute_fabrics[0].ops_per_core_per_clock
        hz = db.value(f"{board}.frequency.cpu@{BRIEF[board]}") * 1e6
        n = cluster.num_cores
        assert chip.performance.fp32_tflops == pytest.approx(n * ops["fp32"] * hz / 1e12)
        assert chip.performance.int8_tops == pytest.approx(n * ops["int8"] * hz / 1e12)


class TestHeldToSourceDB:
    def test_pi5_dimensions(self, products, db):
        d = products[PI5].swapc2.size.dimensions_mm
        assert d.length_mm == db.value(f"{PI5}.length@rpi5_product_brief")
        assert d.width_mm == db.value(f"{PI5}.width@rpi5_product_brief")
        assert d.height_mm == db.value(f"{PI5}.height@rpi5_step_model")

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_price(self, products, db, board):
        price = products[board].swapc2.cost.unit_price_1_usd.value
        assert price == db.value(f"{board}.unit_price.qty_1@{BRIEF[board]}")

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_operating_temperature(self, products, db, board):
        lo = db.value(f"{board}.temperature.operating_min@{BRIEF[board]}")
        hi = db.value(f"{board}.temperature.operating_max@{BRIEF[board]}")
        assert products[board].environmental.operating_temp_c == [lo, hi]

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_supply_voltage(self, products, db, board):
        assert products[board].swapc2.power.input_voltage_v[1] == db.value(
            "raspberry_pi.input_voltage.supply@rpi_docs_power_supplies"
        )

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_every_cited_key_exists(self, products, db, board):
        keys = set(re.findall(r"[a-z0-9_.]+@[a-z0-9_]+", products[board].model_dump_json()))
        assert keys
        for key in keys:
            assert key in db.observations, key


class TestUnsourcedStaysUnset:
    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_no_mass_and_no_power_envelope(self, products, board):
        assert products[board].swapc2.weight is None
        assert products[board].power is None

    def test_pi4_has_no_size(self, products):
        """The drawing gives the footprint but no height, so there is no size."""
        assert products[PI4].swapc2.size is None

    @pytest.mark.parametrize("chip", CHIP.values())
    def test_soc_die_is_unpublished(self, products, chip):
        cp = products[chip]
        (die,) = cp.dies
        assert die.process_node_id is None  # BCM2712: 16nm stated, foundry not
        assert die.die_size_mm2 is None and die.transistors_billion is None
        assert die.silicon_bin is None and die.clocks is None
        assert cp.power is None

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_resolution_needs_an_envelope(self, products, board):
        with pytest.raises(ValueError):
            resolve_swapc2(products[board], cooling=load_cooling_solutions(), products=products)


class TestLegacyCorrected:
    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_legacy_agrees_with_product(self, hw, products, db, board):
        legacy, product = hw[board], products[board]
        assert legacy.cost_usd == product.swapc2.cost.unit_price_1_usd.value
        assert legacy.environmental.operating_temp_c == product.environmental.operating_temp_c
        assert legacy.physical.weight_grams is None
        assert legacy.power.tdp_watts is None
        assert legacy.capabilities.peak_tflops_fp32 == product.performance.fp32_tflops

    @pytest.mark.parametrize("board", [PI4, PI5])
    def test_legacy_typical_power_is_the_documented_current(self, hw, db, board):
        amps = db.value(f"{board}.current.typ_bare_board@{DOCS}")
        volts = db.value(f"raspberry_pi.input_voltage.supply@{DOCS}")
        power = hw[board].power
        assert power.typical_power_watts == pytest.approx(amps * volts)
        assert [m.name for m in power.power_modes] == ["Typical"]

    def test_legacy_dimensions(self, hw, products):
        assert hw[PI4].physical.dimensions_mm is None
        d = products[PI5].swapc2.size.dimensions_mm
        assert hw[PI5].physical.dimensions_mm == [d.length_mm, d.width_mm, d.height_mm]
