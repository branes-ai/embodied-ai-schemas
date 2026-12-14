"""KPU memory is driven by its DRAM part, bounded by the prevailing-node rule (#160).

See docs/kpu-memory-interfaces.md. Each unreleased KPU SKU's LPDDR interface
runs at the rated speed of a catalog DRAM part. The part's date says which
logic processes are assumed to have a PHY for it (``availability``):
generations in volume production no more than ``PREVAILING_WINDOW_YEARS``
before it. A node older than that is a design error. The assumption never
confirms IP: every interface the catalog does not prove stays a gap.
"""

from __future__ import annotations

import pytest

from embodied_schemas import (
    PREVAILING_WINDOW_YEARS,
    IPFindingKind,
    NodeVerdict,
    check_ip_availability,
    dram_component_for,
    load_board_components,
    load_compute_products,
    load_process_nodes,
    load_silicon_ip,
    node_verdict,
)

IP = load_silicon_ip()
PRODUCTS = load_compute_products()
NODES = load_process_nodes()
PARTS = load_board_components()
FINDINGS = check_ip_availability(PRODUCTS, IP, process_nodes=NODES, components=PARTS)
KPU_LPDDR = [
    f for f in FINDINGS if f.product_id.startswith("kpu_") and f.protocol.startswith("lpddr")
]


class TestRule:
    def test_window_bounds(self):
        """The two cases that bound the window."""
        assert node_verdict(2018, 2022)[0] is NodeVerdict.PREVAILING  # LPDDR5X on TSMC N7
        assert node_verdict(2011, 2017)[0] is NodeVerdict.TOO_OLD  # USB 3.2 on a 28 nm-gen node
        assert node_verdict(2015, 2020)[0] is NodeVerdict.PREVAILING  # LPDDR5 on TSMC N16
        assert PREVAILING_WINDOW_YEARS == 5

    def test_newer_generations_prevail(self):
        assert node_verdict(2024, 2020)[0] is NodeVerdict.PREVAILING

    def test_missing_dates(self):
        assert node_verdict(None, 2020)[0] is NodeVerdict.NO_PRODUCTION_DATE
        assert node_verdict(2018, None)[0] is NodeVerdict.NO_COMPONENT

    def test_lpddr5x_is_too_new_for_n16(self):
        part = dram_component_for("lpddr5x", 8533, PARTS)
        assert part[0] == "micron_mt62f1g64d4ek" and part[1].label() == "2022-11"
        gen = NODES["tsmc_n16"].generation_volume_production.year
        assert node_verdict(gen, part[1].year)[0] is NodeVerdict.TOO_OLD

    def test_the_earliest_part_dates_the_interface(self):
        part = dram_component_for("lpddr5", 4266, PARTS)
        assert part[1].year == 2020
        assert dram_component_for("lpddr5", 9600, PARTS) is None


class TestKpuSkus:
    def test_every_unreleased_kpu_lpddr_interface_is_checked(self):
        assert len(KPU_LPDDR) == 19

    @pytest.mark.parametrize("finding", KPU_LPDDR, ids=lambda f: f.product_id)
    def test_rate_is_a_catalog_parts_rated_speed(self, finding):
        part = PARTS[finding.component_id]
        assert finding.rate_mtps == pytest.approx(part.memory.max_data_rate_mtps)

    @pytest.mark.parametrize("finding", KPU_LPDDR, ids=lambda f: f.product_id)
    def test_no_node_is_too_old(self, finding):
        assert not finding.is_design_error, finding.node_detail

    def test_n7_t_series_use_lpddr5x(self):
        n7 = [f for f in KPU_LPDDR if f.process_node_id == "tsmc_n7"]
        assert {f.protocol for f in n7 if not f.product_id.startswith("kpu_h64")} == {"lpddr5x"}

    @pytest.mark.parametrize(
        ("node", "verdict"),
        [
            ("tsmc_n16", NodeVerdict.PREVAILING),
            ("tsmc_n7", NodeVerdict.PREVAILING),
            ("gf_12fdx", NodeVerdict.NO_PRODUCTION_DATE),
        ],
    )
    def test_node_verdicts(self, node, verdict):
        assert {f.node_verdict for f in KPU_LPDDR if f.process_node_id == node} == {verdict}


class TestStillFlagged:
    """The assumption never confirms IP: every KPU interface is still a gap."""

    def test_every_kpu_interface_is_a_gap(self):
        kpu = [f for f in FINDINGS if f.product_id.startswith("kpu_")]
        assert kpu and all(f.is_gap for f in kpu)

    def test_n7_lpddr5x_rests_on_the_assumed_openedges_row(self):
        f = {x.product_id: x for x in FINDINGS}["kpu_t64_32x32_lp5x4_7nm_tsmc_hpc"]
        assert (f.protocol, f.rate_mtps, f.kind) == ("lpddr5x", 8533, IPFindingKind.ASSUMED)
        assert "needs confirming" in f.detail
        assert f.ip_ids == ["openedges_lpddr5x_5_4x_4_phy"]


def test_modules_match_their_skus():
    for pid, product in PRODUCTS.items():
        if not pid.startswith("branes_kpu_"):
            continue
        sku = PRODUCTS[product.contains[0].id]
        mem = sku.dies[0].blocks[0].memory
        assert product.memory.memory_type.upper() == mem.memory_type.value.upper(), pid
        assert product.memory.memory_bandwidth_gbps == mem.memory_bandwidth_gbps, pid
        part = next(c for c in product.board.components if c.role == "main memory")
        assert PARTS[part.component_id].memory.dram_type == mem.memory_type, pid
