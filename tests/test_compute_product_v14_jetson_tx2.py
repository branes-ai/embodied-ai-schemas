"""NVIDIA Jetson TX2 8GB (RFC 0001 S3), from NVIDIA's product page only.

1. Structure: a ``module`` with the GPU block inline, as the generated Orin /
   Thor modules, and no CPU block.
2. Every stated figure equals its source-DB observation
   (``data/sources/observations/jetson_modules.yaml``, document
   ``nvidia_jetson_tx2_page``), and the FP32 headline is derived from them.
3. What the page does not give stays unset (the data sheet was not read).
4. The corrected legacy entry agrees and holds no unsourced figures.
"""

import pytest

from embodied_schemas import ProductKind, aggregate_peak, resolve_swapc2
from embodied_schemas.loaders import load_compute_products, load_cooling_solutions, load_hardware
from embodied_schemas.sources import load_source_db

TX2 = "nvidia_jetson_tx2_8gb"
SRC = "nvidia_jetson_tx2_page"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _v(db, quantity, variant=None):
    key = f"{TX2}.{quantity}{'.' + variant if variant else ''}@{SRC}"
    return db.value(key)


def test_module_with_inline_gpu_only(products):
    m = products[TX2]
    assert m.kind is ProductKind.MODULE and m.contains == []
    (die,) = m.dies
    assert [b.kind for b in die.blocks] == ["gpu"]


def test_gpu_and_memory_held_to_source_db(products, db):
    gpu = products[TX2].dies[0].blocks[0]
    assert gpu.num_sms * gpu.cuda_cores_per_sm == _v(db, "cuda_cores")
    assert gpu.memory.memory_size_gb == _v(db, "memory_capacity")
    assert gpu.memory.memory_bus_bits == _v(db, "memory_bus_width")
    assert gpu.memory.memory_bandwidth_gbps == _v(db, "memory_bandwidth")


def test_power_held_to_source_db(products, db):
    power = products[TX2].power
    assert power.min_power_watts == _v(db, "power", "min")
    assert power.max_power_watts == power.tdp_watts == _v(db, "power", "max")
    assert power.default_profile.clock_mhz == _v(db, "frequency", "gpu_max")


def test_fp32_headline_is_cores_x_fma_x_max_clock(products, db):
    expected = _v(db, "cuda_cores") * 2 * _v(db, "frequency", "gpu_max") * 1e6 / 1e12
    assert products[TX2].performance.fp32_tflops == pytest.approx(expected)
    agg = aggregate_peak(products[TX2], products)
    assert agg.sum["fp32"] == pytest.approx(expected * 1e12)
    # FP16 at twice FP32 is NVIDIA's "AI Performance 1.33 TFLOPS"
    assert 2 * expected == pytest.approx(1.33, abs=0.005)


def test_unpublished_stays_unset(products):
    m = products[TX2]
    die = m.dies[0]
    assert die.process_node_id is None and die.die_size_mm2 is None
    assert die.transistors_billion is None and die.clocks is None
    assert m.swapc2 is None  # no height, mass or price on the page
    assert m.environmental is None
    assert m.performance.int8_tops == 0.0  # not stated


def test_resolves_at_15w_without_mass(products):
    r = resolve_swapc2(products[TX2], cooling=load_cooling_solutions(), products=products)
    assert r.power_w.value == pytest.approx(15.0)
    assert r.mass_g is None


def test_legacy_corrected(products):
    legacy = load_hardware()[TX2]
    assert legacy.physical.weight_grams is None and legacy.physical.dimensions_mm is None
    assert legacy.cost_usd is None
    assert sorted(m.power_watts for m in legacy.power.power_modes) == [
        products[TX2].power.min_power_watts,
        products[TX2].power.max_power_watts,
    ]
    assert all(m.gpu_freq_mhz is None for m in legacy.power.power_modes)
    assert legacy.capabilities.peak_tflops_fp32 == pytest.approx(
        products[TX2].performance.fp32_tflops, abs=0.005
    )
