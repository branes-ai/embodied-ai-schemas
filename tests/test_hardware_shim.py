"""``load_hardware()`` as a shim over the product catalog (RFC 0001 S3).

1. Every module / board / system ``ComputeProduct`` is served as a
   ``HardwareEntry`` under its product id; only unconverted entries (the two
   AMD NUCs) are still read from ``data/hardware/``.
2. The six ids renamed in S3 resolve, through ``resolve_hardware_id`` and the
   registry.
3. The adapter reports what the product states: peaks, memory, mass, size,
   TDP, power modes, software, suitability and price.
4. ``load_hardware()`` warns that it is deprecated; the registry does not.
5. Every hardware id the data cites resolves.
"""

import warnings

import pytest

from embodied_schemas import (
    LEGACY_HARDWARE_IDS,
    ProductKind,
    Registry,
    compute_product_to_hardware_entry,
    resolve_hardware_id,
)
from embodied_schemas.compute_product import LifecycleStatus as ProductLifecycle
from embodied_schemas.hardware import HardwareType, LifecycleStatus
from embodied_schemas.hardware_shim import LEGACY_HARDWARE_LINKS, PLATFORM_KINDS
from embodied_schemas.loaders import get_data_dir, load_compute_products, load_hardware

UNCONVERTED = {"amd_ryzen_7_8845hs_nuc", "amd_ryzen_9_8945hs_nuc"}


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def hw():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return load_hardware()


@pytest.fixture(scope="module")
def registry():
    return Registry.load()


class TestScope:
    def test_every_platform_product_is_served(self, products, hw):
        platforms = {pid for pid, p in products.items() if p.kind in PLATFORM_KINDS}
        assert platforms <= set(hw)
        assert set(hw) - platforms == UNCONVERTED

    def test_chips_are_not_platforms(self, products, hw):
        chips = {pid for pid, p in products.items() if p.kind is ProductKind.CHIP}
        assert not chips & set(hw)

    def test_only_the_unconverted_files_remain(self):
        files = {p.stem for p in (get_data_dir() / "hardware").rglob("*.yaml")}
        assert files == {"ryzen_7_8845hs_nuc", "ryzen_9_8945hs_nuc"}

    def test_chip_kind_is_refused(self, products):
        with pytest.raises(ValueError, match="not a hardware platform"):
            compute_product_to_hardware_entry(products["intel_core_i7_1185gre"], products)


class TestRenamedIds:
    @pytest.mark.parametrize("old,new", LEGACY_HARDWARE_IDS.items())
    def test_old_id_resolves(self, hw, registry, old, new):
        assert resolve_hardware_id(old) == new and new in hw
        assert old not in hw  # no duplicate entries
        assert old in registry.hardware
        assert registry.hardware[old].id == new
        assert registry.hardware.get(old) is registry.hardware[new]

    def test_current_ids_are_unchanged(self):
        assert resolve_hardware_id("nvidia_jetson_orin_nx_16gb") == "nvidia_jetson_orin_nx_16gb"


class TestAdapter:
    def test_types_follow_the_compute_blocks(self, hw):
        assert hw["nvidia_jetson_orin_nx_16gb"].hardware_type is HardwareType.GPU
        assert hw["hailo_8_m2_2242_m"].hardware_type is HardwareType.NPU
        assert hw["raspberry_pi_5_8gb"].hardware_type is HardwareType.CPU
        assert hw["trident_raptor_x5"].hardware_type is HardwareType.CPU
        # a system takes its type from the module it contains
        assert hw["elma_jetsys_5330_orin"].hardware_type is HardwareType.GPU
        assert hw["branes_kpu_t64_module_16nm_tsmc_ffp"].hardware_type is HardwareType.KPU

    @pytest.mark.parametrize("pid", ["nvidia_jetson_orin_nx_16gb", "elma_jetsys_5330_orin"])
    def test_peaks_and_tdp_are_the_products(self, products, hw, pid):
        p, h = products[pid], hw[pid]
        assert h.capabilities.peak_tflops_fp32 == p.performance.fp32_tflops
        assert h.capabilities.peak_tops_int8 == p.performance.int8_tops
        assert h.power.tdp_watts == p.power.tdp_watts
        assert [m.name for m in h.power.power_modes] == [t.name for t in p.power.thermal_profiles]

    def test_unpublished_peak_is_none_not_zero(self, hw):
        """The TX2 states no INT8 figure (0 in the product)."""
        assert hw["nvidia_jetson_tx2_8gb"].capabilities.peak_tops_int8 is None

    def test_tdp_without_a_stated_input_voltage(self, hw):
        power = hw["nvidia_jetson_agx_orin_64gb"].power
        assert power.tdp_watts is not None and power.input_voltage_v is None

    @pytest.mark.parametrize("pid", ["trident_raptor_x5", "elma_jetsys_5330_orin"])
    def test_mass_size_and_voltage_are_swapc2s(self, products, hw, pid):
        s, h = products[pid].swapc2, hw[pid]
        d = s.size.dimensions_mm
        assert h.physical.dimensions_mm == [d.length_mm, d.width_mm, d.height_mm]
        assert h.physical.weight_grams == s.weight.mass_g.value
        assert h.power.input_voltage_v == list(s.power.input_voltage_v)

    def test_unpublished_physicals_stay_unset(self, hw):
        h = hw["adlink_vpx3_tl_w11865mre_m32"]
        assert h.physical.weight_grams is None and h.physical.dimensions_mm is None
        assert h.power is None  # no envelope and no input voltage published

    def test_quantization_follows_the_precisions_run(self, hw):
        assert hw["hailo_8_m2_2242_m"].capabilities.quantization_support == ["int8", "int4"]
        assert hw["raspberry_pi_5_8gb"].capabilities.quantization_support == ["fp32", "int8"]

    def test_software_and_suitability_carried_over(self, products, hw):
        h = hw["nvidia_jetson_orin_nx_16gb"]
        assert h.software.sdk == "JetPack"
        assert "TensorRT" in h.capabilities.inference_runtimes
        assert (
            h.capabilities.frameworks == products["nvidia_jetson_orin_nx_16gb"].software.frameworks
        )
        assert "drone" in h.suitable_for

    def test_cost_is_the_stated_price(self, hw):
        assert hw["raspberry_pi_5_8gb"].cost_usd == 175.0  # 1-unit list price
        assert hw["nvidia_jetson_orin_nx_16gb"].cost_usd is not None  # 1k-unit price


@pytest.mark.filterwarnings("ignore:.*RFC 0001 Phase 4:DeprecationWarning")
class TestRetiredLinks:
    """The retired records' chip and GPU links survive the conversion (through the deprecated
    legacy registry views, #5)."""

    @pytest.mark.parametrize("pid", sorted(LEGACY_HARDWARE_LINKS))
    def test_links_are_carried_and_resolve(self, hw, registry, pid):
        chip_id, gpu_id = LEGACY_HARDWARE_LINKS[pid]
        assert (hw[pid].chip_id, hw[pid].gpu_id) == (chip_id, gpu_id)
        assert chip_id is None or chip_id in registry.chips
        assert gpu_id is None or gpu_id in registry.gpus

    def test_jetson_gpu_lookup(self, registry):
        for pid in ("nvidia_jetson_agx_thor_128gb", "nvidia_jetson_orin_nx_16gb"):
            gpu = registry.get_gpu_for_hardware(pid)
            assert gpu is not None and gpu.id == LEGACY_HARDWARE_LINKS[pid][1]

    def test_unlinked_products_keep_no_link(self, hw):
        assert hw["qualcomm_iq8275_evk"].chip_id is None
        assert hw["qualcomm_iq8275_evk"].gpu_id is None


class TestLifecycleAndMemory:
    def test_last_time_buy_is_legacy(self, products):
        cp = products["nvidia_jetson_orin_nx_16gb"].model_copy(
            update={"lifecycle": ProductLifecycle.LTB}
        )
        entry = compute_product_to_hardware_entry(cp, products)
        assert entry.lifecycle_status is LifecycleStatus.LEGACY

    def test_a_contained_summary_is_used_before_block_memory(self, products):
        """A system with no memory summary of its own reports its module's,
        even when the module has no dies to read block memory from."""
        outer = products["elma_jetsys_5330_orin"].model_copy(update={"memory": None})
        inner_id = outer.contains[0].id
        inner = products[inner_id].model_copy(update={"dies": []})
        catalog = {**products, outer.id: outer, inner_id: inner}
        entry = compute_product_to_hardware_entry(outer, catalog)
        assert entry.capabilities.memory_gb == inner.memory.memory_gb > 0

    def test_block_memory_is_found_at_any_depth(self, products):
        """System -> module -> chip, with no memory summary anywhere: the
        chip's block memory is reported. (A containment cycle is refused
        before this, by the catalog and the adapter.)"""
        chip_id = "kpu_t64_32x32_lp5x4_16nm_tsmc_ffp"
        outer = products["elma_jetsys_5330_orin"]
        ref = outer.contains[0]
        module = products[ref.id].model_copy(
            update={
                "memory": None,
                "dies": [],
                "contains": [ref.model_copy(update={"id": chip_id})],
            }
        )
        outer = outer.model_copy(update={"memory": None, "dies": []})
        catalog = {**products, outer.id: outer, module.id: module}
        entry = compute_product_to_hardware_entry(outer, catalog)
        assert entry.capabilities.memory_gb == 8.0  # the T64's 8 GB

    def test_the_products_own_summary_comes_first(self, products, hw):
        """The IQ-8275 EVK states 12 GB; the SoC it contains states 32 GB."""
        assert hw["qualcomm_iq8275_evk"].capabilities.memory_gb == 12.0


class TestDeprecation:
    def test_load_hardware_warns(self):
        with pytest.warns(DeprecationWarning, match="load_compute_products"):
            load_hardware()

    def test_registry_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Registry.load()


class TestReferences:
    def test_model_compatible_hardware_resolves(self, registry):
        for model in registry.models:
            for hid in model.compatible_hardware:
                assert hid in registry.hardware, (model.id, hid)

    def test_compatibility_queries_resolve_former_ids(self):
        """A former id finds models citing the current one, and a model
        citing a former id (custom data) is found by the current one."""
        registry = Registry.load()
        cited = [m.id for m in registry.models if "hailo_8_m2_2242_m" in m.compatible_hardware]
        assert cited
        assert {m.id for m in registry.get_compatible_models("hailo_8_m2")} >= set(cited)
        assert registry.is_compatible(cited[0], "hailo_8_m2")
        model = registry.models[cited[0]]
        legacy = model.model_copy(update={"compatible_hardware": ["hailo_8_m2"]})
        registry.models._entries[model.id] = legacy
        assert model.id in {m.id for m in registry.get_compatible_models("hailo_8_m2_2242_m")}
        assert registry.is_compatible(model.id, "hailo_8_m2_2242_m")

    def test_data_cites_current_ids(self, registry):
        """The catalog's own data uses current ids, not the aliases."""
        for model in registry.models:
            assert not set(model.compatible_hardware) & set(LEGACY_HARDWARE_IDS), model.id
