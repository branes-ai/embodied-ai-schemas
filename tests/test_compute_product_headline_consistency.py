"""A product's headline performance must not contradict its blocks' rates.

``performance.bf16_tflops`` has no "unknown" state: 0.0 reads as "no BF16" (the capability record
drops a zero headline). A product whose rates declare BF16 must therefore carry a non-zero BF16
headline (#209: the Arc A770 recorded 0.0 for 'not stated').

The rates are found wherever a block keeps them: a GPU block's ``compute_fabrics`` and a CPU
block's ``core_clusters[*].compute_fabrics`` and a KPU's tiles (``ops_per_unit_per_clock``,
``ops_per_core_per_clock``, ``ops_per_tile_per_clock``), and the other block kinds' own tables.
"""

import inspect
import re
from collections.abc import Iterator

import pytest
from pydantic import BaseModel

from embodied_schemas.loaders import load_compute_products

PRODUCTS = load_compute_products()
# Every block kind names its rate table ops_per_<unit>_per_clock: a GPU / NPU / TPU / DSP / DPU /
# CGRA fabric's ops_per_unit_per_clock, a CPU fabric's ops_per_core_per_clock, a KPU tile's
# ops_per_tile_per_clock.
RATE_FIELD = re.compile(r"ops_per_[a-z]+_per_clock")


def _rate_tables(obj: object) -> Iterator[dict[str, float]]:
    """Every rate table under ``obj``, at any depth."""
    if isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            value = getattr(obj, name)
            if RATE_FIELD.fullmatch(name) and isinstance(value, dict):
                yield value
            else:
                yield from _rate_tables(value)
        # A derived rate table is a property, not a field (a systolic tile's).
        for name, attr in inspect.getmembers(type(obj), lambda a: isinstance(a, property)):
            if RATE_FIELD.fullmatch(name):
                yield getattr(obj, name)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _rate_tables(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _rate_tables(item)


def _declares(obj: object, precision: str) -> bool:
    return any(table.get(precision, 0) > 0 for table in _rate_tables(obj))


def _bf16_headline_contradicts_rates(product) -> bool:
    return _declares(product.dies, "bf16") and not product.performance.bf16_tflops > 0


BF16_PRODUCTS = sorted(p for p, cp in PRODUCTS.items() if _declares(cp.dies, "bf16"))


@pytest.mark.parametrize("product_id", BF16_PRODUCTS)
def test_a_declared_bf16_rate_has_a_bf16_headline(product_id):
    assert not _bf16_headline_contradicts_rates(PRODUCTS[product_id])


def test_gpu_cpu_and_kpu_rates_are_all_found():
    kinds = {
        block.kind
        for product in PRODUCTS.values()
        for die in product.dies
        for block in die.blocks
        if _declares(block, "bf16")
    }
    assert {"gpu", "cpu", "kpu"} <= kinds


@pytest.mark.parametrize("kind", ["gpu", "cpu", "kpu"])
def test_a_zero_bf16_headline_is_caught(kind):
    """The guard fails a BF16 product of each kind once its headline is zeroed; a CPU's rate
    sits under core_clusters and a KPU's under its tiles, not block.compute_fabrics."""
    product = next(
        PRODUCTS[p]
        for p in BF16_PRODUCTS
        if any(b.kind == kind and _declares(b, "bf16") for d in PRODUCTS[p].dies for b in d.blocks)
    )
    assert not _bf16_headline_contradicts_rates(product)
    zeroed = product.model_copy(
        update={"performance": product.performance.model_copy(update={"bf16_tflops": 0.0})}
    )
    assert _bf16_headline_contradicts_rates(zeroed)


def test_a_systolic_tile_rate_is_found():
    """A systolic tile's ops_per_tile_per_clock is a derived property, not a field. A KPU whose only
    BF16 rate is a systolic tile's is caught once its headline is zeroed."""
    product = PRODUCTS["kpu_t768_16x8_hbm3x16_7nm_tsmc_hpc"]
    (die,) = product.dies
    kpu = next(b for b in die.blocks if b.kind == "kpu")
    systolic = [t for t in kpu.tiles if type(t).__name__ == "SystolicTile"]
    assert systolic and "ops_per_tile_per_clock" not in type(systolic[0]).model_fields
    only_systolic = product.model_copy(
        update={
            "dies": [
                die.model_copy(update={"blocks": [kpu.model_copy(update={"tiles": systolic})]})
            ],
            "performance": product.performance.model_copy(update={"bf16_tflops": 0.0}),
        }
    )
    assert _declares(only_systolic.dies, "bf16")
    assert _bf16_headline_contradicts_rates(only_systolic)
