"""A product's headline performance must not contradict its blocks' rates.

``performance.bf16_tflops`` has no "unknown" state: 0.0 reads as "no BF16" (the capability record
drops a zero headline). A product whose rates declare BF16 must therefore carry a non-zero BF16
headline (#209: the Arc A770 recorded 0.0 for 'not stated').

The rates are found wherever a block keeps them: a GPU block's ``compute_fabrics`` and a CPU
block's ``core_clusters[*].compute_fabrics`` (``ops_per_unit_per_clock`` and
``ops_per_core_per_clock``), and the other block kinds' own rate tables.
"""

from collections.abc import Iterator

import pytest
from pydantic import BaseModel

from embodied_schemas.loaders import load_compute_products

PRODUCTS = load_compute_products()
RATE_FIELDS = ("ops_per_unit_per_clock", "ops_per_core_per_clock")


def _rate_tables(obj: object) -> Iterator[dict[str, int]]:
    """Every rate table under ``obj``, at any depth."""
    if isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            value = getattr(obj, name)
            if name in RATE_FIELDS and isinstance(value, dict):
                yield value
            else:
                yield from _rate_tables(value)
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


def test_gpu_and_cpu_rates_are_both_found():
    kinds = {
        block.kind
        for product in PRODUCTS.values()
        for die in product.dies
        for block in die.blocks
        if _declares(block, "bf16")
    }
    assert {"gpu", "cpu"} <= kinds


@pytest.mark.parametrize("kind", ["gpu", "cpu"])
def test_a_zero_bf16_headline_is_caught(kind):
    """The guard fails a BF16 product of either kind once its headline is zeroed; a CPU's rate
    sits under core_clusters, not block.compute_fabrics."""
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
