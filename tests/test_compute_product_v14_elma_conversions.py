"""The Elma-listed legacy entries, converted (RFC 0001 S3, 2026-12-13).

1. Structure: the ADLINK VPX3-TL ``board`` contains the Intel Xeon
   W-11865MRE; the Trident Raptor-X5 / R7x ``system``s contain the Intel Core
   i7-1185GRE. The chips carry a CPU block only (D1).
2. Every SWaP-C² value equals its source-DB figure
   (``data/sources/observations/rugged_systems.yaml``).
3. What no source gives stays unset: power envelopes of the board and
   systems, the board's mass and size.
4. The two Elma development chassis contain no compute, so they were dropped
   from the legacy catalog, not converted.
5. The corrected legacy ``HardwareEntry`` files agree with the products and
   hold no unsourced figures.
"""

import pytest

from embodied_schemas import ProductKind, aggregate_peak
from embodied_schemas.hardware import FormFactor
from embodied_schemas.loaders import load_compute_products, load_hardware
from embodied_schemas.sources import load_source_db

VPX = "adlink_vpx3_tl_w11865mre_m32"
X5, R7X = "trident_raptor_x5", "trident_raptor_r7x"
XEON, I7 = "intel_xeon_w_11865mre", "intel_core_i7_1185gre"
CHIP = {VPX: XEON, X5: I7, R7X: I7}
LEGACY = {
    VPX: "elma_vpx3_tl_xeon_w",
    X5: "elma_raptor_x5_vnxplus",
    R7X: "elma_raptor_r7x_vnxplus",
}
RAPTOR = "trident_raptor_page"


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
    def test_vpx3_tl_is_a_conduction_cooled_3u_vpx_board(self, products):
        b = products[VPX]
        assert (b.kind, b.vendor) == (ProductKind.BOARD, "adlink")
        assert b.packaging.form_factor is FormFactor.VPX_3U
        assert b.packaging.conduction_cooled and b.packaging.conformal_coated

    @pytest.mark.parametrize("system", [X5, R7X])
    def test_raptor_is_a_trident_system(self, products, system):
        s = products[system]
        assert (s.kind, s.vendor) == (ProductKind.SYSTEM, "trident")

    @pytest.mark.parametrize("product", [VPX, X5, R7X])
    def test_contains_its_processor_only(self, products, product):
        """The Raptors' Orin NX is a "GPGPU Option", so it is not contained."""
        p = products[product]
        assert p.dies == []
        assert [r.id for r in p.contains] == [CHIP[product]]

    @pytest.mark.parametrize("chip,cores", [(XEON, 8), (I7, 4)])
    def test_chip_has_a_cpu_block_only(self, products, chip, cores):
        (die,) = products[chip].dies
        assert [b.kind for b in die.blocks] == ["cpu"]
        assert die.blocks[0].total_effective_cores == cores

    @pytest.mark.parametrize("product", [VPX, X5, R7X])
    def test_headline_is_the_processors(self, products, product):
        assert products[product].performance == products[CHIP[product]].performance
        agg = aggregate_peak(products[product], products)
        assert agg.sum["fp32"] == pytest.approx(products[product].performance.fp32_tflops * 1e12)


class TestChips:
    """Intel ARK figures; the headline is derived at the default profile's
    stated base clock from the (estimated) per-core ops."""

    @pytest.mark.parametrize(
        "chip,tdp,lo,hi,clock",
        [(XEON, 45.0, 35.0, 45.0, 2600.0), (I7, 15.0, 12.0, 28.0, 1800.0)],
    )
    def test_power_envelope_is_arks(self, products, chip, tdp, lo, hi, clock):
        power = products[chip].power
        assert (power.tdp_watts, power.min_power_watts, power.max_power_watts) == (tdp, lo, hi)
        assert power.default_profile.clock_mhz == clock

    @pytest.mark.parametrize(
        "chip,doc,profiles",
        [
            (XEON, "intel_ark_xeon_w_11865mre", {"45W": "ctdp_up", "35W": "ctdp_down"}),
            (I7, "intel_ark_core_i7_1185gre", {"15W": "", "28W": "ctdp_up", "12W": "ctdp_down"}),
        ],
    )
    def test_profiles_are_arks_points(self, products, db, chip, doc, profiles):
        """Each thermal profile is an ARK (c)TDP point at its stated base clock."""
        p = products[chip]
        assert {t.name for t in p.power.thermal_profiles} == set(profiles)
        cores = p.dies[0].blocks[0].total_effective_cores
        assert cores == db.value(f"{chip}.cpu_cores@{doc}")
        for t in p.power.thermal_profiles:
            v = profiles[t.name]
            assert t.tdp_watts == db.value(f"{chip}.power.{v or 'tdp'}@{doc}")
            base = f"base_{v}" if v else "base"
            assert t.clock_mhz == db.value(f"{chip}.frequency.{base}@{doc}")

    @pytest.mark.parametrize("chip", [XEON, I7])
    def test_headline_is_cores_x_ops_x_base_clock(self, products, chip):
        p = products[chip]
        cluster = p.dies[0].blocks[0].core_clusters[0]
        ops = cluster.compute_fabrics[0].ops_per_core_per_clock
        hz = p.power.default_profile.clock_mhz * 1e6
        n = cluster.num_cores
        assert p.performance.fp32_tflops == pytest.approx(n * ops["fp32"] * hz / 1e12)
        assert p.performance.int8_tops == pytest.approx(n * ops["int8"] * hz / 1e12)
        assert p.performance.bf16_tflops == 0.0  # no AVX-512 BF16 on Tiger Lake

    @pytest.mark.parametrize("chip,price", [(XEON, 480.0), (I7, 490.0)])
    def test_unpublished_die_figures_unset(self, products, chip, price):
        p = products[chip]
        assert p.market.launch_msrp_usd == price
        (die,) = p.dies
        assert die.process_node_id is None
        assert die.die_size_mm2 is None and die.transistors_billion is None


class TestSourceFigures:
    @pytest.mark.parametrize("system", [X5, R7X])
    def test_size_and_mass(self, products, db, system):
        s = products[system].swapc2
        dims = s.size.dimensions_mm
        assert dims.length_mm == db.value(f"{system}.length@{RAPTOR}")
        assert dims.width_mm == db.value(f"{system}.width@{RAPTOR}")
        assert dims.height_mm == db.value(f"{system}.height@{RAPTOR}")
        assert s.weight.mass_g.value == db.value(f"{system}.mass.standard@{RAPTOR}")

    @pytest.mark.parametrize("system", [X5, R7X])
    def test_input_voltage_and_temperature(self, products, db, system):
        v = db.value(f"trident_raptor.input_voltage@{RAPTOR}")
        assert tuple(products[system].swapc2.power.input_voltage_v) == (v, v)
        assert products[system].environmental.operating_temp_c == [
            db.value(f"{system}.temperature.operating_min@{RAPTOR}"),
            db.value(f"{system}.temperature.operating_max@{RAPTOR}"),
        ]

    def test_vpx3_tl_environment(self, products, db):
        env = products[VPX].environmental
        ds = "adlink_vpx3_tl_ds"
        assert env.operating_temp_c == [
            db.value(f"adlink_vpx3_tl.temperature.operating_min@{ds}"),
            db.value(f"adlink_vpx3_tl.temperature.operating_max@{ds}"),
        ]
        assert env.storage_temp_c == [
            db.value(f"adlink_vpx3_tl.temperature.storage_min@{ds}"),
            db.value(f"adlink_vpx3_tl.temperature.storage_max@{ds}"),
        ]
        assert products[VPX].memory.memory_gb == db.value(f"adlink_vpx3_tl.memory_capacity@{ds}")


class TestUnpublishedStaysUnset:
    @pytest.mark.parametrize("product", [VPX, X5, R7X])
    def test_no_power_envelope(self, products, product):
        assert products[product].power is None

    @pytest.mark.parametrize("system", [X5, R7X])
    def test_raptor_cooling_class_unset(self, products, hw, system):
        """"With air-assist" qualifies the temperature range; it is no cooling
        classification. Nor are interfaces published."""
        assert products[system].packaging.conduction_cooled is None
        assert products[system].interfaces is None
        assert hw[LEGACY[system]].interfaces is None

    def test_vpx3_tl_has_no_swapc2(self, products):
        """No mass, outline, board power, input rails or price is published."""
        assert products[VPX].swapc2 is None


class TestLegacyAgreement:
    @pytest.mark.parametrize("product", [VPX, X5, R7X])
    def test_fp32_and_memory_agree(self, products, hw, product):
        old = hw[LEGACY[product]]
        assert old.capabilities.peak_tflops_fp32 == pytest.approx(
            products[product].performance.fp32_tflops
        )
        assert old.capabilities.memory_gb == products[product].memory.memory_gb

    @pytest.mark.parametrize("product", [VPX, X5, R7X])
    def test_no_unsourced_power(self, hw, product):
        power = hw[LEGACY[product]].power
        assert power.power_modes == []
        assert power.tdp_watts is None and power.typical_power_watts is None

    def test_vendors_corrected(self, hw):
        assert hw[LEGACY[VPX]].vendor == "adlink"
        assert hw[LEGACY[X5]].vendor == hw[LEGACY[R7X]].vendor == "trident"

    @pytest.mark.parametrize("system", [X5, R7X])
    def test_raptor_size_and_mass_agree(self, products, hw, system):
        old, s = hw[LEGACY[system]].physical, products[system].swapc2
        d = s.size.dimensions_mm
        assert old.dimensions_mm == [d.length_mm, d.width_mm, d.height_mm]
        assert old.weight_grams == s.weight.mass_g.value

    def test_vpx3_tl_pcie_lanes(self, products, hw):
        """XMC x8 (or 2x x4 to P2) + P1 Dataplane x4 + Expansion Plane x4."""
        assert products[VPX].interfaces.pcie_lanes == 16
        assert hw[LEGACY[VPX]].interfaces.pcie_lanes == 16

    def test_vpx3_tl_mass_and_size_unset(self, hw):
        assert hw[LEGACY[VPX]].physical.weight_grams is None
        assert hw[LEGACY[VPX]].physical.dimensions_mm is None



@pytest.mark.parametrize("chassis", ["elma_flexvnx_8slot", "elma_compacframe_7slot_ai"])
def test_chassis_dropped(products, hw, chassis):
    """The two Elma development chassis hold no compute, so they were dropped
    (2026-12-13) rather than converted: a `system` needs dies or contains."""
    assert chassis not in products and chassis not in hw
