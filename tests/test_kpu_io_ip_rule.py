"""KPU module I/O interfaces against the IP catalog and the prevailing-node rule (#160).

See docs/kpu-memory-interfaces.md. A module's USB 3 and CSI camera ports are checked
on the process node of the KPU die it holds, at the rate the port's name implies
(``IO_PORTS``), and dated by the earliest specification at that rate
(``data/interface-specs/``). Ethernet is not checked: its PHY is a separate chip.
"""

from __future__ import annotations

import pytest

from embodied_schemas import (
    IO_PORTS,
    IPFindingKind,
    NodeVerdict,
    check_interface,
    check_ip_availability,
    load_compute_products,
    load_interface_specs,
    load_silicon_ip,
    node_verdict,
    spec_for,
)
from tests.test_silicon_ip import rate_is_in

SPECS = load_interface_specs()
PRODUCTS = load_compute_products()
IP = load_silicon_ip()
FINDINGS = check_ip_availability(PRODUCTS, IP, specs=SPECS)
IO = [f for f in FINDINGS if f.protocol in {p for p, _ in IO_PORTS.values()}]


class TestSpecs:
    def test_loads(self):
        assert {"usb_3_0", "usb_3_2", "mipi_dphy_v1_2", "jedec_hbm3"} <= set(SPECS)

    @pytest.mark.parametrize("sid", sorted(SPECS))
    def test_rate_is_quoted(self, sid):
        spec = SPECS[sid]
        assert rate_is_in(spec.max_lane_rate_mtps, (spec.rate_quote or "") + spec.published.quote)

    def test_earliest_spec_at_the_rate_dates_it(self):
        assert spec_for("usb3", 5000, SPECS)[0] == "usb_3_0"
        assert spec_for("usb3", 10000, SPECS)[0] == "usb_3_2"
        assert spec_for("usb3", 20000, SPECS) is None

    def test_usb_3_2_is_too_new_for_a_28nm_generation_node(self):
        """The user's bound: USB 3.2 (2017) is not assumed on a 22 nm node, whose
        28 nm-generation base reached volume in 2011."""
        year = spec_for("usb3", 10000, SPECS)[1].year
        assert year == 2017 and node_verdict(2011, year)[0] is NodeVerdict.TOO_OLD


class TestModules:
    def test_every_module_port_is_checked(self):
        modules = [p for p in PRODUCTS if p.startswith("branes_kpu_")]
        assert len(modules) == 9 and len(IO) == 18
        assert {f.product_id for f in IO} == set(modules)

    @pytest.mark.parametrize(
        ("node", "protocol", "kind", "verdict"),
        [
            ("tsmc_n16", "usb3", IPFindingKind.PROVEN, NodeVerdict.PREVAILING),
            ("tsmc_n16", "mipi_dphy", IPFindingKind.PROVEN, NodeVerdict.PREVAILING),
            ("tsmc_n7", "usb3", IPFindingKind.PROVEN, NodeVerdict.PREVAILING),
            ("tsmc_n7", "mipi_dphy", IPFindingKind.PROVEN, NodeVerdict.PREVAILING),
            ("gf_12fdx", "usb3", IPFindingKind.NO_IP, NodeVerdict.NO_PRODUCTION_DATE),
            ("gf_12fdx", "mipi_dphy", IPFindingKind.NO_IP, NodeVerdict.NO_PRODUCTION_DATE),
        ],
    )
    def test_per_node(self, node, protocol, kind, verdict):
        found = [f for f in IO if f.process_node_id == node and f.protocol == protocol]
        assert len(found) == 3
        assert {(f.kind, f.node_verdict) for f in found} == {(kind, verdict)}

    @pytest.mark.parametrize(
        ("node", "protocol", "proof"),
        [
            ("tsmc_n16", "usb3", "guc_usb31_phy_16ffp"),
            ("tsmc_n16", "mipi_dphy", "t2m_mipi_cdphy_rx_16ffc"),
            ("tsmc_n7", "usb3", "t2m_usb32_gen2_phy_7ff"),
            ("tsmc_n7", "mipi_dphy", "t2m_mipi_dphy_rx_7ff"),
        ],
    )
    def test_proof(self, node, protocol, proof):
        f = next(x for x in IO if x.process_node_id == node and x.protocol == protocol)
        assert f.detail.endswith(f"silicon proven ({proof})")

    def test_camera_ports_need_a_receiver(self):
        cams = [f for f in IO if f.protocol == "mipi_dphy"]
        usb = [f for f in IO if f.protocol == "usb3"]
        assert {f.direction for f in cams} == {"rx"} and {f.direction for f in usb} == {None}

    def test_a_proof_with_no_stated_direction_is_not_enough(self):
        """Synopsys' 16FF+ D-PHY is silicon proven at 2.5 Gb/s, but its release does not
        say it receives: alone, it leaves a camera port unconfirmed."""
        alone = {k: v for k, v in IP.items() if k == "synopsys_mipi_dphy_16ffp"}
        f = check_interface("p", "tsmc_n16", "mipi_dphy", 2500, alone, "rx")
        assert f.kind is IPFindingKind.DIRECTION_NOT_CONFIRMED and f.is_gap

    def test_dated_by_the_spec(self):
        assert {f.component_id for f in IO} == {"usb_3_0", "mipi_dphy_v1_2"}


def test_hbm3_is_dated_by_its_specification():
    """No HBM3 part is in the catalog, so JEDEC's JESD238 (2022-01) dates the T768."""
    f = next(x for x in FINDINGS if x.protocol == "hbm3")
    assert (f.component_id, f.component_available) == ("jedec_hbm3", "2022-01")
    assert f.node_verdict is NodeVerdict.PREVAILING
