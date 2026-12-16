"""KPU memory is driven by its DRAM part, bounded by the prevailing-node rule (#160).

See docs/kpu-memory-interfaces.md. Each unreleased KPU SKU's LPDDR interface
runs a catalog DRAM part at its rated speed (on N16, held below it). The part's date says which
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
    check_interface,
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
H64_N16 = "kpu_h64_auto1_lp5x4_16nm_tsmc_ffp"
H64_N7 = "kpu_h64_auto1_lp5x4_7nm_tsmc_hpc"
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
        """Each interface runs its part at the part's rated speed, except on N16 and
        on the N7 H64 paired with it (below)."""
        part = PARTS[finding.component_id]
        if finding.process_node_id == "tsmc_n16" or finding.product_id == H64_N7:
            assert finding.rate_mtps < part.memory.max_data_rate_mtps
        else:
            assert finding.rate_mtps == pytest.approx(part.memory.max_data_rate_mtps)

    def test_n16_holds_at_the_12ffc_proven_rate(self):
        """The rule allows the part's 6400 on N16, but the same 16 nm generation's
        12FFC has LPDDR5 proven only to 4266 (Dolphin), so N16 holds there."""
        n16 = [f for f in KPU_LPDDR if f.process_node_id == "tsmc_n16"]
        assert len(n16) == 6 and {(f.protocol, f.rate_mtps) for f in n16} == {("lpddr5", 4266)}
        assert check_interface("p", "tsmc_n12", "lpddr5", 4266, IP).kind is IPFindingKind.PROVEN

    def test_the_h64_pair_states_the_same_memory(self):
        """The N7 H64 runs at the N16 H64's rate, and the two declare the same
        memory subsystem (type, size, bus, bandwidth, controllers, per-tile SRAM)."""
        f = {x.product_id: x for x in KPU_LPDDR}
        n16, n7 = f[H64_N16], f[H64_N7]
        assert (n7.protocol, n7.rate_mtps) == (n16.protocol, n16.rate_mtps) == ("lpddr5", 4266)

        def memory(pid):
            return PRODUCTS[pid].dies[0].blocks[0].memory.model_dump()

        assert memory(H64_N7) == memory(H64_N16)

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


@pytest.mark.parametrize(
    "pid", [p for p in PRODUCTS if "kpu_" in p and p.endswith("_12nm_gf_fdx")]
)
def test_12fdx_designs_are_marked_to_be_validated(pid):
    """GF 12FDX has neither a production date nor a known PHY: kept, but marked."""
    tbv = " ".join(PRODUCTS[pid].to_be_validated)
    assert "volume-production date" in tbv and "no LPDDR5 PHY" in tbv


def test_every_kpu_chip_off_12fdx_has_a_die_cost():
    """Every KPU chip gets a die cost (silicon_cost_v1) except on GF 12FDX, whose
    missing inputs its to_be_validated list records."""
    for pid, product in PRODUCTS.items():
        if not pid.startswith("kpu_"):
            continue
        cost = product.swapc2.cost.die_cost_usd if product.swapc2 and product.swapc2.cost else None
        if pid.endswith("_12nm_gf_fdx"):
            assert cost is None and "no cost estimate" in " ".join(product.to_be_validated)
        else:
            assert cost is not None and cost.value > 0, pid


def _die_node(pid: str) -> str:
    product = PRODUCTS[pid]
    if not product.dies:
        product = PRODUCTS[product.contains[0].id]
    return product.dies[0].process_node_id


def test_marked_designs_are_those_on_undated_nodes():
    """A design is marked exactly when the rule cannot place its node. On a node it
    places, an unconfirmed PHY is carried by the IP finding instead (the doc's step 4)."""
    marked = {p for p, x in PRODUCTS.items() if x.to_be_validated}
    undated = {
        p
        for p in PRODUCTS
        if p.startswith(("kpu_", "branes_kpu_"))
        and NODES[_die_node(p)].generation_volume_production is None
    }
    assert marked == undated and len(marked) == 9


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
