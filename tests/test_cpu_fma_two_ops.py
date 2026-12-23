"""#196: the CPU entries that counted an FMA (or a dot-product MAC) as 1 op now count it as 2.

1. Each SIMD fabric's FP32 rate is its FMA pipes x FP32 lanes x 2 ops (owner's decision,
   2026-12-19), and its other precisions keep their ratio to FP32.
2. The Xeons' AMX rates follow Intel's Optimization Reference Manual
   (``observations/server_cpus.yaml``): one tile multiply of up to 16 x 16 x MAX_TILE_K per 16
   cycles per core, a MAC counted as 2 ops. They had counted one multiply per cycle on each of
   2 'tiles', 2x the manual's rate.
3. Each chip's headlines are its fastest fabric's rate over all cores at the clock its roll-up
   names.
"""

import pytest

from embodied_schemas.loaders import load_compute_products
from embodied_schemas.sources import load_source_db

# chip -> {cluster_kind: (FMA pipes, pipe width in bits)}; the per-pipe widths are the entries'
# own (estimates or vendor architecture figures, as each YAML notes).
SIMD = {
    "amd_epyc_9654_sp5": {"homogeneous": (2, 256)},  # Zen 4
    "amd_epyc_9754_sp5": {"homogeneous": (2, 256)},  # Zen 4c
    "amd_epyc_9965_sp5": {"homogeneous": (2, 256)},  # Zen 5c, at Zen 4's rate (see its YAML)
    "ampere_ampereone_a128_30": {"homogeneous": (2, 128)},
    "ampere_ampereone_a192_32x": {"homogeneous": (2, 128)},
    "intel_xeon_platinum_8490h": {"homogeneous": (2, 512)},
    "intel_xeon_platinum_8592plus": {"homogeneous": (2, 512)},
    "intel_xeon_6980p": {"homogeneous": (2, 512)},
    "intel_core_i7_12700k": {"performance": (2, 256), "efficient": (1, 256)},
}
XEONS = ["intel_xeon_platinum_8490h", "intel_xeon_platinum_8592plus", "intel_xeon_6980p"]

# chip -> the all-core clock, in GHz, its roll-up names.
HEADLINES = {
    "amd_epyc_9654_sp5": 3.55,
    "amd_epyc_9754_sp5": 2.65,
    "amd_epyc_9965_sp5": 3.4,
    "ampere_ampereone_a128_30": 3.0,
    "ampere_ampereone_a192_32x": 3.2,
    "intel_xeon_platinum_8490h": 2.9,
    "intel_xeon_platinum_8592plus": 3.2,
    "intel_xeon_6980p": 3.2,
}


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


def _amx_obs(db, quantity: str, variant: str) -> float:
    (obs,) = [
        o
        for o in db.observations.values()
        if o.subject == "intel_amx" and o.quantity == quantity and o.variant == variant
    ]
    return obs.value


def _clusters(products, chip):
    (block,) = [b for d in products[chip].dies for b in d.blocks if b.kind == "cpu"]
    return block.core_clusters


def _fabric(cluster, amx: bool):
    (fabric,) = [
        f for f in cluster.compute_fabrics if f.isa_extension.value.startswith("amx") is amx
    ]
    return fabric


@pytest.mark.parametrize("chip", sorted(SIMD))
def test_simd_fp32_counts_an_fma_as_two_ops(products, chip):
    for cluster in _clusters(products, chip):
        pipes, bits = SIMD[chip][cluster.cluster_kind.value]
        rates = _fabric(cluster, amx=False).ops_per_core_per_clock
        assert rates["fp32"] == pipes * (bits // 32) * 2


@pytest.mark.parametrize("chip", sorted(SIMD))
def test_simd_precisions_keep_their_ratio_to_fp32(products, chip):
    for cluster in _clusters(products, chip):
        rates = _fabric(cluster, amx=False).ops_per_core_per_clock
        assert rates["fp64"] * 2 == rates["fp32"]
        assert rates["int8"] == rates["fp32"] * 4


@pytest.mark.parametrize("chip", XEONS)
@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_amx_rate_follows_intels_manual(products, db, chip, precision):
    rows = _amx_obs(db, "tile_dimension", "c_rows_max")
    cols = _amx_obs(db, "tile_dimension", "c_cols_max")
    k = _amx_obs(db, "tile_dimension", f"k_max_{precision}")
    cycles = _amx_obs(db, "instruction_throughput", "tdp")
    (cluster,) = _clusters(products, chip)
    rate = _fabric(cluster, amx=True).ops_per_core_per_clock[precision]
    assert rate == rows * cols * k * 2 / cycles


def _assert_rounds_to(headline: float, peak: float) -> None:
    """The headline is the peak rounded to the headline's own number of decimals."""
    decimals = len(repr(headline).split(".")[1])
    assert headline == round(peak, decimals), (headline, peak)


@pytest.mark.parametrize("chip", sorted(HEADLINES))
def test_headlines_are_the_fastest_fabric_over_all_cores(products, chip):
    cp = products[chip]
    (cluster,) = _clusters(products, chip)
    hz = HEADLINES[chip] * 1e9

    def peak(precision: str) -> float:
        best = max(f.ops_per_core_per_clock.get(precision, 0) for f in cluster.compute_fabrics)
        return cluster.num_cores * best * hz / 1e12

    _assert_rounds_to(cp.performance.fp32_tflops, peak("fp32"))
    _assert_rounds_to(cp.performance.bf16_tflops, peak("bf16"))
    _assert_rounds_to(cp.performance.int8_tops, peak("int8"))
    if cp.performance.int4_tops is not None:
        _assert_rounds_to(cp.performance.int4_tops, peak("int4"))


def test_i7_12700k_headlines_sum_its_clusters(products):
    """P-cores at 4.7 GHz and E-cores at 3.6 GHz, the roll-up's sustained clocks."""
    cp = products["intel_core_i7_12700k"]
    hz = {"performance": 4.7e9, "efficient": 3.6e9}

    def peak(precision: str) -> float:
        return (
            sum(
                c.num_cores
                * _fabric(c, amx=False).ops_per_core_per_clock[precision]
                * hz[c.cluster_kind.value]
                for c in _clusters(products, "intel_core_i7_12700k")
            )
            / 1e12
        )

    _assert_rounds_to(cp.performance.fp32_tflops, peak("fp32"))
    _assert_rounds_to(cp.performance.int8_tops, peak("int8"))
    _assert_rounds_to(cp.performance.bf16_tflops, peak("bf16"))
