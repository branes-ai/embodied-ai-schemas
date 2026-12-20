"""#134: a chip's die figures and power envelope may be unpublished (None).

None is a gap, never a guess. KPU products are generated, so they must still
state every figure; vendor chips may leave them unset.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_schemas import load_compute_products
from embodied_schemas.compute_product import (
    ComputeProduct,
    KPUBlock,
    aggregate_peak,
    block_peak_ops,
)

FIGURES = ("process_node_id", "die_size_mm2", "transistors_billion", "silicon_bin", "clocks")


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def kpu(products):
    return next(
        p
        for p in products.values()
        if any(isinstance(b, KPUBlock) for d in p.dies for b in d.blocks)
    )


def test_vendor_chip_loads_with_gaps_and_dumps_without_them(products):
    soc = products["qualcomm_iq8275"]
    dumped = soc.model_dump(mode="json")
    assert "power" not in dumped
    assert not set(FIGURES) & set(dumped["dies"][0])
    assert ComputeProduct.model_validate(dumped) == soc


@pytest.mark.parametrize("field", FIGURES)
def test_kpu_die_must_state_every_figure(kpu, field):
    data = kpu.model_dump(mode="json")
    del data["dies"][0][field]
    with pytest.raises(ValidationError, match=f"has a KPU block but no {field}"):
        ComputeProduct.model_validate(data)


def test_kpu_product_must_state_power(kpu):
    data = kpu.model_dump(mode="json")
    del data["power"]
    with pytest.raises(ValidationError, match="KPU block needs a power envelope"):
        ComputeProduct.model_validate(data)


def test_kpu_block_has_no_peak_without_a_clock(kpu):
    block = next(b for d in kpu.dies for b in d.blocks if isinstance(b, KPUBlock))
    assert block_peak_ops(block, None) is None
    assert block_peak_ops(block, kpu.power.default_profile.clock_mhz)


def test_peak_aggregation_works_without_power(products):
    # The board has no power and contains the SoC and the MCU, which have none either:
    # the SoC's 40 TOPS plus the STM32H5F5's estimated 1 GOPS.
    agg = aggregate_peak(products["arduino_ventuno_q"], products)
    assert agg.sum["int8"] == pytest.approx(40e12 + 1e9)
