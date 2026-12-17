"""Silicon IP availability catalog and check (embodied-ai-schemas#160).

1. The catalog loads, and every availability row names a known process node
   and cites a known source document with a quote.
2. A stated rate is in the quoted text.
3. ``check_interface`` grades an interface no_ip / rate_not_confirmed /
   unproven / proven.
4. ``check_ip_availability`` skips products on the market, and on the
   catalog it reports the gaps #160 expected: the 16 nm SKUs' LPDDR5-4266
   is not confirmed on N16, and no LPDDR5 IP is known on GF 12FDX.
"""

from __future__ import annotations

import re

import pytest
from pydantic import ValidationError

from embodied_schemas import (
    IPFindingKind,
    SiliconIPEntry,
    check_interface,
    check_ip_availability,
    check_silicon_ip_references,
    load_compute_products,
    load_process_nodes,
    load_silicon_ip,
)
from embodied_schemas.sources import load_source_db


def rate_is_in(rate_mtps: float, text: str) -> bool:
    """Whether ``text`` states the rate: as MT/s or Mbps ("4266"), or, for a serial
    lane, as Gb/s ("10Gb/s", "2.5 Gbps")."""
    if f"{rate_mtps:g}" in text:
        return True
    return re.search(rf"(?<![0-9.]){re.escape(f'{rate_mtps / 1000:g}')} ?Gb", text) is not None


@pytest.fixture(scope="module")
def ip():
    return load_silicon_ip()


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


def _entry(rows, protocols=("lpddr5",), iid="x"):
    return SiliconIPEntry.model_validate(
        {
            "id": iid,
            "name": "X",
            "vendor": "v",
            "kind": "phy",
            "protocols": list(protocols),
            "availability": rows,
            "last_updated": "2026-12-13",
        }
    )


def _row(rate=None, status="silicon_proven", node="tsmc_n16", protocols=("lpddr5",)):
    return {
        "process_node_id": node,
        "node_as_written": "16nm",
        "protocols": list(protocols),
        "max_data_rate_mtps": rate,
        "status": status,
        "source_id": "doc",
        "quote": "q",
    }


class TestCatalog:
    def test_loads(self, ip):
        assert len(ip) >= 3

    def test_references_resolve(self, ip):
        nodes = set(load_process_nodes())
        docs = set(load_source_db().documents)
        assert check_silicon_ip_references(ip, nodes, docs) == []

    def test_a_stated_rate_is_quoted(self, ip):
        for entry in ip.values():
            for row in entry.availability:
                if row.max_data_rate_mtps is not None:
                    text = row.rate_quote or row.quote
                    assert rate_is_in(row.max_data_rate_mtps, text), (entry.id, row.process_node_id)

    def test_unknown_references_are_reported(self):
        entry = _entry([_row()])
        errors = check_silicon_ip_references({"x": entry}, {"tsmc_n7"}, set())
        assert errors == ["x: unknown process_node_id 'tsmc_n16'", "x: unknown source_id 'doc'"]

    def test_a_row_cannot_offer_a_protocol_the_entry_does_not(self):
        with pytest.raises(ValidationError, match="not offered"):
            _entry([_row(protocols=("lpddr5x",))])

    def test_a_row_needs_a_quote(self):
        with pytest.raises(ValidationError):
            _entry([{**_row(), "quote": ""}])


class TestCheckInterface:
    def test_no_ip(self):
        f = check_interface("p", "tsmc_n7", "lpddr5", 6400, {"x": _entry([_row()])})
        assert f.kind is IPFindingKind.NO_IP and f.is_gap and f.ip_ids == []

    def test_offered_but_no_rate(self):
        f = check_interface("p", "tsmc_n16", "lpddr5", 6400, {"x": _entry([_row()])})
        assert f.kind is IPFindingKind.RATE_NOT_CONFIRMED and "no rate" in f.detail

    def test_offered_too_slow(self):
        f = check_interface("p", "tsmc_n16", "lpddr5", 6400, {"x": _entry([_row(4800)])})
        assert f.kind is IPFindingKind.RATE_NOT_CONFIRMED and "up to 4800" in f.detail

    def test_a_rate_just_above_the_stated_maximum_is_not_proven(self):
        entries = {"x": _entry([_row(4266)])}
        assert (
            check_interface("p", "tsmc_n16", "lpddr5", 4266, entries).kind is IPFindingKind.PROVEN
        )
        above = check_interface("p", "tsmc_n16", "lpddr5", 4266.5, entries)
        assert above.kind is IPFindingKind.RATE_NOT_CONFIRMED

    def test_fast_enough_but_only_listed(self):
        f = check_interface("p", "tsmc_n16", "lpddr5", 6400, {"x": _entry([_row(6400, "listed")])})
        assert f.kind is IPFindingKind.UNPROVEN and f.is_gap

    def test_proven(self):
        entries = {
            "x": _entry([_row(6400, "listed")], iid="x"),
            "y": _entry([_row(6400)], iid="y"),
        }
        f = check_interface("p", "tsmc_n16", "lpddr5", 6400, entries)
        assert f.kind is IPFindingKind.PROVEN and not f.is_gap
        assert f.ip_ids == ["x", "y"] and "(y)" in f.detail

    def test_another_protocol_does_not_count(self):
        f = check_interface("p", "tsmc_n16", "lpddr5x", 6400, {"x": _entry([_row(8533)])})
        assert f.kind is IPFindingKind.NO_IP


class TestCatalogCheck:
    def test_products_on_the_market_are_skipped(self, products, ip):
        checked = {f.product_id for f in check_ip_availability(products, ip)}
        assert checked
        assert all(not products[p].market.is_available for p in checked)
        everything = {f.product_id for f in check_ip_availability(products, ip, True)}
        assert "nvidia_jetson_agx_orin_64gb" in everything - checked

    def test_16nm_lpddr5_is_listed_without_a_rate(self, products, ip):
        """PHYs are listed on N16 (OPENEDGES, Synopsys), neither with a rate for the node,
        so the 4266 MT/s the SKUs use is not confirmed there."""
        f = {x.product_id: x for x in check_ip_availability(products, ip)}
        t64 = f["kpu_t64_32x32_lp5x4_16nm_tsmc_ffp"]
        assert (t64.protocol, t64.rate_mtps) == ("lpddr5", 4266)
        assert t64.kind is IPFindingKind.RATE_NOT_CONFIRMED
        assert t64.ip_ids == ["openedges_lpddr5x_5_4x_4_phy", "synopsys_lpddr5_4_4x_phy_tsmc"]

    def test_n7_lpddr5_and_hbm3_are_listed_without_a_rate(self, products, ip):
        """Synopsys lists LPDDR5 and HBM3 PHYs on TSMC N7, with one rate per product."""
        f = {x.product_id: x for x in check_ip_availability(products, ip)}
        h64 = f["kpu_h64_auto1_lp5x4_7nm_tsmc_hpc"]
        assert (h64.protocol, h64.rate_mtps) == ("lpddr5", 4266)  # the N16 H64's rate
        assert h64.kind is IPFindingKind.RATE_NOT_CONFIRMED
        assert h64.ip_ids == ["synopsys_lpddr5_4_4x_phy_tsmc"]
        t768 = f["kpu_t768_16x8_hbm3x16_7nm_tsmc_hpc"]
        assert (t768.protocol, t768.kind) == ("hbm3", IPFindingKind.RATE_NOT_CONFIRMED)
        assert t768.ip_ids == ["synopsys_hbm3_phy_tsmc"]

    def test_no_memory_ip_is_known_on_12fdx(self, products, ip):
        f = {x.product_id: x for x in check_ip_availability(products, ip)}
        fdx = f["kpu_t64_32x32_lp5x4_12nm_gf_fdx"]
        assert (fdx.process_node_id, fdx.protocol) == ("gf_12fdx", "lpddr5")
        assert fdx.kind is IPFindingKind.NO_IP

    def test_an_assumed_row_never_proves(self):
        """A row resting on an assumption gives ``assumed``, a gap, never ``proven``."""
        row = _row(8533, status="silicon_proven")
        row["assumption"] = "foundry assumed"
        f = check_interface("p", "tsmc_n16", "lpddr5", 8533, {"x": _entry([row])})
        assert f.kind is IPFindingKind.ASSUMED and f.is_gap and "foundry assumed" in f.detail

    def test_sourced_proof_beats_an_assumption(self):
        sourced = _row(8533, status="silicon_proven")
        assumed = dict(_row(8533, status="silicon_proven"), assumption="a")
        entries = {"x": _entry([sourced, assumed])}
        found = check_interface("p", "tsmc_n16", "lpddr5", 8533, entries)
        assert found.kind is IPFindingKind.PROVEN

    @pytest.mark.parametrize(
        ("row_direction", "need", "kind"),
        [
            ("rx", "rx", IPFindingKind.PROVEN),
            ("rx_tx", "rx", IPFindingKind.PROVEN),
            (None, "rx", IPFindingKind.DIRECTION_NOT_CONFIRMED),
            ("tx", "rx", IPFindingKind.NO_IP),
            ("tx", None, IPFindingKind.PROVEN),
        ],
    )
    def test_direction(self, row_direction, need, kind):
        """A row stated the other way does not offer the interface; a row with no
        stated direction offers it but cannot prove it."""
        row = dict(_row(2500, protocols=("mipi_dphy",)), direction=row_direction)
        entries = {"x": _entry([row], protocols=("mipi_dphy",))}
        found = check_interface("p", "tsmc_n16", "mipi_dphy", 2500, entries, need)
        assert found.kind is kind and found.direction == need

    def test_a_stated_direction_beats_an_unstated_one(self):
        rows = [
            dict(_row(2500, protocols=("mipi_dphy",)), direction=None),
            dict(_row(2500, protocols=("mipi_dphy",)), direction="rx"),
        ]
        entries = {"x": _entry(rows, protocols=("mipi_dphy",))}
        found = check_interface("p", "tsmc_n16", "mipi_dphy", 2500, entries, "rx")
        assert found.kind is IPFindingKind.PROVEN

    def test_12ffc_lpddr5_is_proven_only_to_4266(self, ip):
        """On TSMC 12FFC, LPDDR5 is silicon proven to 4266 MT/s (Dolphin) and
        listed to 4800 (T2M); 6400 is not confirmed."""
        assert check_interface("p", "tsmc_n12", "lpddr5", 4266, ip).kind is IPFindingKind.PROVEN
        assert check_interface("p", "tsmc_n12", "lpddr5", 4800, ip).kind is IPFindingKind.UNPROVEN
        # No slack: a rate above the stated maximum is not confirmed.
        above = check_interface("p", "tsmc_n12", "lpddr5", 4800.5, ip)
        assert above.kind is IPFindingKind.RATE_NOT_CONFIRMED
        slow = check_interface("p", "tsmc_n12", "lpddr5", 6400, ip)
        assert slow.kind is IPFindingKind.RATE_NOT_CONFIRMED and "up to 4800" in slow.detail
