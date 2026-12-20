"""NVIDIA H100 SXM5 80GB and H100 PCIe 80GB, migrated from the legacy GPU catalog (#4).

1. The stated figures equal their observations (``data/sources/observations/datacenter_gpus.yaml``):
   NVIDIA's H100 page and PCIe product brief, an NVIDIA developer blog for the PCIe peaks, and
   the Hopper In-Depth blog's Table 3 for the per-SM structure.
2. Dense Tensor peaks are half the stated 'With sparsity' figures.
3. The CUDA-core FP32 peak is the stated cores x 2 (FMA) x the clock, within NVIDIA's rounding.
"""

import pytest

from embodied_schemas import ProductKind
from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

SXM, PCIE = "nvidia_h100_sxm5_80gb", "nvidia_h100_pcie_80gb"
GPUS = [SXM, PCIE]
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


def _peak(products, gpu):
    return _gpu(products, gpu).theoretical_performance


def test_kinds(products):
    assert products[SXM].kind is ProductKind.MODULE
    assert products[PCIE].kind is ProductKind.BOARD
    for gpu in GPUS:
        assert [b.kind for b in products[gpu].dies[0].blocks] == ["gpu"]


@pytest.mark.parametrize("gpu", GPUS)
def test_sm_structure_matches_table_3(products, db, gpu):
    block = _gpu(products, gpu)
    assert block.cuda_cores_per_sm == _obs(db, "nvidia_gh100", "cuda_cores_per_sm")
    assert block.tensor_cores_per_sm == _obs(db, "nvidia_gh100", "tensor_cores_per_sm")
    assert block.num_sms * block.cuda_cores_per_sm == _obs(db, gpu, "cuda_cores")
    assert block.num_sms * block.tensor_cores_per_sm == _obs(db, gpu, "tensor_cores")


@pytest.mark.parametrize("gpu", GPUS)
def test_die_and_caches_match_table_3(products, db, gpu):
    die = products[gpu].dies[0]
    assert die.die_size_mm2 == _obs(db, "nvidia_gh100", "area", "die")
    memory = _gpu(products, gpu).memory
    assert memory.l2_total_kib == _obs(db, "nvidia_gh100", "cache_capacity", "l2")
    assert memory.l1_kib_per_sm == _obs(db, "nvidia_gh100", "cache_capacity", "l1_per_sm")
    assert memory.memory_controllers == _obs(db, gpu, "memory_controllers")
    assert memory.memory_bus_bits == memory.memory_controllers * 512


@pytest.mark.parametrize("gpu", GPUS)
def test_memory_matches_the_source(products, db, gpu):
    memory = _gpu(products, gpu).memory
    assert memory.memory_size_gb == _obs(db, gpu, "memory_capacity")
    assert memory.memory_bandwidth_gbps == _obs(db, gpu, "memory_bandwidth")


def test_pcie_bus_and_clocks_match_the_brief(products, db):
    assert _gpu(products, PCIE).memory.memory_bus_bits == _obs(db, PCIE, "memory_bus_width")
    clocks = products[PCIE].dies[0].clocks
    assert clocks.base_clock_mhz == _obs(db, PCIE, "frequency", "base")
    assert clocks.boost_clock_mhz == _obs(db, PCIE, "frequency", "boost")


def test_sxm_states_no_clock(products):
    """NVIDIA states no SXM5 clock: the die clocks stay unset."""
    assert products[SXM].dies[0].clocks is None


def test_power_matches_the_source(products, db):
    sxm, pcie = products[SXM].power, products[PCIE].power
    assert sxm.tdp_watts == sxm.max_power_watts == _obs(db, SXM, "power", "max_tdp")
    assert pcie.tdp_watts == pcie.max_power_watts == _obs(db, PCIE, "power", "default")
    assert pcie.min_power_watts == _obs(db, PCIE, "power", "min")


@pytest.mark.parametrize("gpu", GPUS)
def test_stated_fp32_and_fp64_peaks(products, db, gpu):
    peak = _peak(products, gpu).peak_ops_per_sec_by_precision
    assert peak["fp32"] == _obs(db, gpu, "fp32_throughput", "peak") * TF
    assert peak["fp64"] == _obs(db, gpu, "fp64_throughput", "tensor_core") * TF
    assert products[gpu].performance.fp32_tflops == peak["fp32"] / TF


def test_sxm_dense_tensor_peaks_are_half_the_sparse(products, db):
    perf = _peak(products, SXM)
    for precision in ("tf32", "bf16", "fp16", "fp8"):
        sparse = _obs(db, SXM, "tensor_throughput", f"{precision}_sparse") * TF
        assert perf.sparse_peak_ops_per_sec_by_precision[precision] == sparse
        assert perf.peak_ops_per_sec_by_precision[precision] == sparse / 2
    int8 = _obs(db, SXM, "ai_throughput", "int8_sparse") * TF
    assert perf.sparse_peak_ops_per_sec_by_precision["int8"] == int8
    assert perf.peak_ops_per_sec_by_precision["int8"] == int8 / 2


def test_pcie_bf16_is_the_stated_sparse_figure(products, db):
    perf = _peak(products, PCIE)
    sparse = _obs(db, PCIE, "tensor_throughput", "bf16_sparse") * TF
    assert perf.sparse_peak_ops_per_sec_by_precision["bf16"] == sparse
    assert perf.peak_ops_per_sec_by_precision["bf16"] == sparse / 2


@pytest.mark.parametrize("gpu", GPUS)
def test_headline_matches_the_block_peak(products, gpu):
    peak = _peak(products, gpu).peak_ops_per_sec_by_precision
    perf = products[gpu].performance
    assert perf.bf16_tflops == pytest.approx(peak["bf16"] / TF)
    assert perf.int8_tops == pytest.approx(peak["int8"] / TF)
    assert products[gpu].performance_by_aggregation.max == peak


@pytest.mark.parametrize("gpu", GPUS)
def test_cuda_core_peaks_match_the_profile_clock(products, db, gpu):
    """Stated cores x ops x the default profile's clock gives the stated CUDA-core peaks."""
    hz = products[gpu].power.default_profile.clock_mhz * 1e6
    cores = _obs(db, gpu, "cuda_cores")
    (cuda,) = [f for f in _gpu(products, gpu).compute_fabrics if f.fabric_kind.value == "cuda_core"]
    fp32 = cores * cuda.ops_per_unit_per_clock["fp32"] * hz
    fp64 = cores * cuda.ops_per_unit_per_clock["fp64"] * hz
    assert fp32 == pytest.approx(_obs(db, gpu, "fp32_throughput", "peak") * TF, rel=0.01)
    assert fp64 == pytest.approx(_obs(db, gpu, "fp64_throughput", "cuda_core") * TF, rel=0.02)


@pytest.mark.parametrize("gpu", GPUS)
def test_no_catalog_node_for_4n(products, gpu):
    assert products[gpu].dies[0].process_node_id is None


@pytest.mark.parametrize("gpu", GPUS)
def test_datasheet_url_is_set(products, gpu):
    """CLAUDE.md: include ``datasheet_url`` for traceability."""
    assert products[gpu].datasheet_url
