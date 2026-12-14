"""KPU SKU memory follows what the silicon IP catalog can confirm (#160).

The rule, documented in docs/kpu-memory-interfaces.md, sets each unreleased KPU
SKU's LPDDR interface from the catalog, in this order:

1. the highest silicon-proven rate the catalog ties to the SKU's node;
2. otherwise, the highest silicon-proven rate on the node's family shrink
   (TSMC N16 -> 12FFC; GF 12FDX, which has no IP at all, takes the same
   12 nm-class figure);
3. otherwise, the product rate of a PHY listed on the node, capped at the
   protocol's JEDEC maximum (TSMC N7: Synopsys LPDDR5, 6400 MT/s).

The protocol is LPDDR5 throughout: no LPDDR5X PHY is mapped to a KPU node.
"""

from __future__ import annotations

import pytest

from embodied_schemas import (
    IPFindingKind,
    check_ip_availability,
    load_compute_products,
    load_silicon_ip,
)
from embodied_schemas.silicon_ip import IPStatus

#: The node whose silicon-proven rates stand in for a node with none of its own (rule step 2).
FAMILY_SHRINK = {"tsmc_n16": "tsmc_n12", "gf_12fdx": "tsmc_n12"}
#: Rule step 3: the product rate of the PHY listed on the node (Synopsys LPDDR5/4/4X,
#: "up to 6400 Mbps"), which is also LPDDR5's JEDEC maximum (JESD209-5).
LISTED_PRODUCT_RATE = {"tsmc_n7": 6400}

IP = load_silicon_ip()
PRODUCTS = load_compute_products()
LPDDR_FINDINGS = [
    f
    for f in check_ip_availability(PRODUCTS, IP)
    if f.product_id.startswith("kpu_") and f.protocol.startswith("lpddr")
]


def _proven_max(node: str, protocol: str) -> float | None:
    rates = [
        row.max_data_rate_mtps
        for entry in IP.values()
        for row in entry.availability
        if row.process_node_id == node
        and protocol in {p.value for p in row.protocols}
        and row.status is IPStatus.SILICON_PROVEN
        and row.max_data_rate_mtps
    ]
    return max(rates) if rates else None


def _rule_rate(node: str, protocol: str) -> float:
    own = _proven_max(node, protocol)
    if own is not None:
        return own
    if node in FAMILY_SHRINK:
        shrink = _proven_max(FAMILY_SHRINK[node], protocol)
        if shrink is not None:
            return shrink
    return LISTED_PRODUCT_RATE[node]


def test_every_unreleased_kpu_lpddr_interface_is_checked():
    assert len(LPDDR_FINDINGS) == 19
    assert {f.process_node_id for f in LPDDR_FINDINGS} == {"tsmc_n16", "tsmc_n7", "gf_12fdx"}


@pytest.mark.parametrize("finding", LPDDR_FINDINGS, ids=lambda f: f.product_id)
def test_kpu_memory_follows_the_catalog_rule(finding):
    assert finding.protocol == "lpddr5", "no LPDDR5X PHY is mapped to a KPU node"
    assert finding.rate_mtps == pytest.approx(_rule_rate(finding.process_node_id, "lpddr5"))


def test_rule_rates_today():
    """The rates the rule gives on today's catalog: 4266 on N16 and 12FDX, 6400 on N7."""
    assert _rule_rate("tsmc_n16", "lpddr5") == 4266
    assert _rule_rate("gf_12fdx", "lpddr5") == 4266
    assert _rule_rate("tsmc_n7", "lpddr5") == 6400


def test_n16_and_n7_interfaces_have_a_listed_phy():
    """Steps 2 and 3 leave the rate unconfirmed, but on N16 and N7 a PHY for the
    protocol is at least listed; 12FDX has none (the documented gap)."""
    for f in LPDDR_FINDINGS:
        if f.process_node_id == "gf_12fdx":
            assert f.kind is IPFindingKind.NO_IP
        else:
            assert f.kind is IPFindingKind.RATE_NOT_CONFIRMED and f.ip_ids


def test_modules_match_their_skus():
    for pid, product in PRODUCTS.items():
        if not pid.startswith("branes_kpu_"):
            continue
        sku = PRODUCTS[product.contains[0].id]
        mem = sku.dies[0].blocks[0].memory
        assert product.memory.memory_type.upper() == mem.memory_type.value.upper(), pid
        assert product.memory.memory_bandwidth_gbps == mem.memory_bandwidth_gbps, pid
