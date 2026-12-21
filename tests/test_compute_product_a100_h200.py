"""NVIDIA A100 SXM4 80GB and H200 SXM 141GB, migrated from the legacy GPU catalog (#4).

1. The stated figures equal their observations (``data/sources/observations/datacenter_gpus.yaml``):
   NVIDIA's A100 and H200 pages, and the Ampere In-Depth blog's Table 3 for the A100's structure.
2. The A100's per-unit rates x units x the stated 1410 MHz boost give its stated peaks; Table 3
   says 'Peak rates are based on the GPU boost clock.'
3. Dense Tensor peaks: stated for the A100, half the stated sparse figures for the H200.
"""

import pytest

from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

A100, H200 = "nvidia_a100_sxm4_80gb", "nvidia_h200_sxm_141gb"
GPUS = [A100, H200]
TF = 1e12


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


def _perf(products, gpu):
    return _gpu(products, gpu).theoretical_performance


@pytest.mark.parametrize("gpu", GPUS)
def test_one_gpu_block_and_a_datasheet_url(products, gpu):
    assert [b.kind for b in products[gpu].dies[0].blocks] == ["gpu"]
    assert products[gpu].datasheet_url


def test_a100_structure_matches_table_3(products, db):
    block = _gpu(products, A100)
    s = "nvidia_a100_sxm4"
    assert block.cuda_cores_per_sm == _obs(db, s, "cuda_cores_per_sm")
    assert block.tensor_cores_per_sm == _obs(db, s, "tensor_cores_per_sm")
    assert block.num_sms * block.cuda_cores_per_sm == _obs(db, s, "cuda_cores")
    assert block.num_sms * block.tensor_cores_per_sm == _obs(db, s, "tensor_cores")
    memory = block.memory
    assert memory.l2_total_kib == _obs(db, s, "cache_capacity", "l2")
    assert memory.l1_kib_per_sm == _obs(db, s, "cache_capacity", "l1_per_sm")
    assert memory.memory_controllers == _obs(db, s, "memory_controllers")
    assert memory.memory_bus_bits == memory.memory_controllers * 512


def test_a100_die_matches_the_ga100_record(products, db):
    die = products[A100].dies[0]
    assert die.die_size_mm2 == _obs(db, "nvidia_ga100_package", "area", "die")
    assert die.process_node_id == "tsmc_n7"
    assert die.clocks is None  # a boost clock only is stated


@pytest.mark.parametrize("gpu", GPUS)
def test_memory_and_power_match_the_page(products, db, gpu):
    memory = _gpu(products, gpu).memory
    assert memory.memory_size_gb == _obs(db, gpu, "memory_capacity")
    assert memory.memory_bandwidth_gbps == _obs(db, gpu, "memory_bandwidth")
    assert products[gpu].power.tdp_watts == _obs(db, gpu, "power", "max_tdp")


def test_a100_cts_maximum(products, db):
    assert products[A100].power.max_power_watts == _obs(db, A100, "power", "cts_max")


@pytest.mark.parametrize("gpu", GPUS)
def test_stated_fp32_and_fp64_peaks(products, db, gpu):
    peak = _perf(products, gpu).peak_ops_per_sec_by_precision
    assert peak["fp32"] == _obs(db, gpu, "fp32_throughput", "peak") * TF
    assert peak["fp64"] == _obs(db, gpu, "fp64_throughput", "tensor_core") * TF
    assert products[gpu].performance.fp32_tflops == peak["fp32"] / TF


def test_a100_dense_and_sparse_tensor_peaks_are_stated(products, db):
    perf = _perf(products, A100)
    for precision in ("tf32", "bf16", "fp16"):
        dense = _obs(db, A100, "tensor_throughput", precision) * TF
        sparse = _obs(db, A100, "tensor_throughput", f"{precision}_sparse") * TF
        assert perf.peak_ops_per_sec_by_precision[precision] == dense
        assert perf.sparse_peak_ops_per_sec_by_precision[precision] == sparse == 2 * dense
    assert (
        perf.peak_ops_per_sec_by_precision["int8"] == _obs(db, A100, "ai_throughput", "int8") * TF
    )
    assert perf.sparse_peak_ops_per_sec_by_precision["int8"] == (
        _obs(db, A100, "ai_throughput", "int8_sparse") * TF
    )


def test_h200_dense_tensor_peaks_are_half_the_sparse(products, db):
    perf = _perf(products, H200)
    for precision in ("tf32", "bf16", "fp16", "fp8"):
        sparse = _obs(db, H200, "tensor_throughput", f"{precision}_sparse") * TF
        assert perf.sparse_peak_ops_per_sec_by_precision[precision] == sparse
        assert perf.peak_ops_per_sec_by_precision[precision] == sparse / 2
    int8 = _obs(db, H200, "ai_throughput", "int8_sparse") * TF
    assert perf.peak_ops_per_sec_by_precision["int8"] == int8 / 2


@pytest.mark.parametrize(
    "kind, precision, quantity, variant",
    [
        ("tensor_core", "fp64", "fp64_throughput", "tensor_core"),
        ("tensor_core", "tf32", "tensor_throughput", "tf32"),
        ("tensor_core", "fp16", "tensor_throughput", "fp16"),
        ("tensor_core", "bf16", "tensor_throughput", "bf16"),
        ("tensor_core", "int8", "ai_throughput", "int8"),
        ("cuda_core", "fp32", "fp32_throughput", "peak"),
        ("cuda_core", "fp64", "fp64_throughput", "cuda_core"),
    ],
)
def test_a100_rates_at_the_boost_clock_give_the_stated_peaks(
    products, db, kind, precision, quantity, variant
):
    block = _gpu(products, A100)
    fabric = _fabric(products, A100, kind)
    hz = _obs(db, "nvidia_a100_sxm4", "frequency", "boost") * 1e6
    assert products[A100].power.default_profile.clock_mhz * 1e6 == hz
    derived = block.num_sms * fabric.units_per_sm * fabric.ops_per_unit_per_clock[precision] * hz
    assert derived == pytest.approx(_obs(db, A100, quantity, variant) * TF, rel=0.01)


@pytest.mark.parametrize("gpu", GPUS)
def test_headline_matches_the_block_peak(products, gpu):
    peak = _perf(products, gpu).peak_ops_per_sec_by_precision
    perf = products[gpu].performance
    assert perf.bf16_tflops == pytest.approx(peak["bf16"] / TF)
    assert perf.int8_tops == pytest.approx(peak["int8"] / TF)
    assert products[gpu].performance_by_aggregation.max == peak


def test_h200_states_no_clock_or_die(products):
    die = products[H200].dies[0]
    assert die.clocks is None
    assert die.process_node_id is None and die.die_size_mm2 is None
