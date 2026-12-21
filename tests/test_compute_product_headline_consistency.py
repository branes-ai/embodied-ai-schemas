"""A product's headline performance must not contradict its blocks' rates.

``performance.bf16_tflops`` has no "unknown" state: 0.0 reads as "no BF16" (the capability record
drops a zero headline). A product whose fabrics declare a BF16 rate must therefore carry a
non-zero BF16 headline (#209: the Arc A770 recorded 0.0 for 'not stated').
"""

import pytest

from embodied_schemas.loaders import load_compute_products

PRODUCTS = load_compute_products()


def _declares_rate(product, precision: str) -> bool:
    return any(
        fabric.ops_per_unit_per_clock.get(precision, 0) > 0
        for die in product.dies
        for block in die.blocks
        for fabric in (getattr(block, "compute_fabrics", None) or [])
    )


@pytest.mark.parametrize(
    "product_id", sorted(p for p, cp in PRODUCTS.items() if _declares_rate(cp, "bf16"))
)
def test_a_declared_bf16_rate_has_a_bf16_headline(product_id):
    assert PRODUCTS[product_id].performance.bf16_tflops > 0, product_id


def test_some_products_declare_bf16():
    assert any(_declares_rate(cp, "bf16") for cp in PRODUCTS.values())
