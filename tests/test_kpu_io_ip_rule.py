"""KPU module I/O interfaces against the IP catalog and the prevailing-node rule (#160).

See docs/kpu-memory-interfaces.md. A module's USB 3 and CSI camera ports are checked
on the process node of the processor that serves them (``port_host``), at the rate the
port's name implies (``IO_PORTS``), and dated by the earliest specification at that rate
(``data/interface-specs/``). Ethernet is not checked: its PHY is a separate chip.

A KPU die is an accelerator: a KPU module's ports are served by a host SoC on the module
(Jetson, Snapdragon / Dragonwing or Apple M class: one that can make a stand-alone SBC).
No host is chosen yet, so every KPU module port is a ``no_host`` gap.
"""

from __future__ import annotations

import pytest

from embodied_schemas import (
    IO_PORTS,
    ComputeProduct,
    IPFindingKind,
    NodeVerdict,
    check_interface,
    check_ip_availability,
    load_compute_products,
    load_interface_specs,
    load_silicon_ip,
    node_verdict,
    port_host,
    spec_for,
)
from tests.test_silicon_ip import rate_is_in

SPECS = load_interface_specs()
PRODUCTS = load_compute_products()
IP = load_silicon_ip()
FINDINGS = check_ip_availability(PRODUCTS, IP, specs=SPECS)
IO = [f for f in FINDINGS if f.protocol in {p for p, _ in IO_PORTS.values()}]
IO_RATE = dict(IO_PORTS.values())
KPU_MODULES = sorted(p for p in PRODUCTS if p.startswith("branes_kpu_"))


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
        assert len(KPU_MODULES) == 9 and len(IO) == 18
        assert {f.product_id for f in IO} == set(KPU_MODULES)

    @pytest.mark.parametrize("pid", KPU_MODULES)
    def test_the_kpu_die_serves_no_ports(self, pid):
        """The ports are the host SoC's: none is checked on a KPU die's node."""
        assert port_host(PRODUCTS[pid], PRODUCTS) is None
        assert "host SoC" in PRODUCTS[pid].notes

    def test_no_host_is_a_gap_with_no_node(self):
        assert {(f.kind, f.process_node_id, f.node_verdict) for f in IO} == {
            (IPFindingKind.NO_HOST, None, None)
        }
        assert all(f.is_gap and not f.is_design_error for f in IO)

    def test_camera_ports_need_a_receiver(self):
        cams = [f for f in IO if f.protocol == "mipi_dphy"]
        usb = [f for f in IO if f.protocol == "usb3"]
        assert {f.direction for f in cams} == {"rx"} and {f.direction for f in usb} == {None}


class TestPortHost:
    """Which silicon serves a product's ports."""

    @staticmethod
    def _module(contains: list[dict]) -> ComputeProduct:
        """The 7 nm T64 module with another ``contains``."""
        data = PRODUCTS["branes_kpu_t64_module_7nm_tsmc_hpc"].model_dump()
        return ComputeProduct.model_validate({**data, "id": "m", "contains": contains})

    def test_a_named_host_serves_the_ports(self):
        host = "qualcomm_qcs6490"
        m = self._module(
            [
                {"id": "kpu_t64_32x32_lp5x4_7nm_tsmc_hpc", "role": "compute"},
                {"id": host, "role": "host"},
            ]
        )
        products = {**PRODUCTS, "m": m}
        assert port_host(m, products) == host
        found = [
            f
            for f in check_ip_availability(products, IP, specs=SPECS)
            if f.product_id == "m" and f.protocol in IO_RATE
        ]
        assert len(found) == 2
        assert {(f.kind, f.process_node_id) for f in found} == {(IPFindingKind.PROVEN, "tsmc_n6")}
        assert all(f.detail == f"served by {host}, which is on the market" for f in found)

    def test_a_shipping_soc_hosts_without_the_role(self):
        """A Jetson inside a system serves its ports, found in depth."""
        p = PRODUCTS["elma_jetsys_5330_orin"]
        assert port_host(p, PRODUCTS) == "nvidia_jetson_agx_orin_64gb"

    def test_an_accelerator_card_has_no_host(self):
        assert port_host(PRODUCTS["hailo_8_m2_2242_m"], PRODUCTS) is None


class TestCatalogProofs:
    """The TSMC port PHYs the IP catalog proves: what a host SoC, or a KPU die
    that took its own I/O, would be built from on these nodes."""

    @pytest.mark.parametrize(
        ("node", "protocol", "direction", "proof"),
        [
            ("tsmc_n16", "usb3", None, "guc_usb31_phy_16ffp"),
            ("tsmc_n16", "mipi_dphy", "rx", "t2m_mipi_cdphy_rx_16ffc"),
            ("tsmc_n7", "usb3", None, "t2m_usb32_gen2_phy_7ff"),
            ("tsmc_n7", "mipi_dphy", "rx", "t2m_mipi_dphy_rx_7ff"),
        ],
    )
    def test_proof(self, node, protocol, direction, proof):
        f = check_interface("p", node, protocol, IO_RATE[protocol], IP, direction)
        assert f.kind is IPFindingKind.PROVEN
        assert f.detail.endswith(f"silicon proven ({proof})")

    @pytest.mark.parametrize("protocol", ["usb3", "mipi_dphy"])
    def test_none_on_12fdx(self, protocol):
        f = check_interface("p", "gf_12fdx", protocol, IO_RATE[protocol], IP)
        assert f.kind is IPFindingKind.NO_IP

    def test_a_proof_with_no_stated_direction_is_not_enough(self):
        """Synopsys' 16FF+ D-PHY is silicon proven at 2.5 Gb/s, but its release does not
        say it receives: alone, it leaves a camera port unconfirmed."""
        alone = {k: v for k, v in IP.items() if k == "synopsys_mipi_dphy_16ffp"}
        f = check_interface("p", "tsmc_n16", "mipi_dphy", 2500, alone, "rx")
        assert f.kind is IPFindingKind.DIRECTION_NOT_CONFIRMED and f.is_gap


def test_hbm3_is_dated_by_its_specification():
    """No HBM3 part is in the catalog, so JEDEC's JESD238 (2022-01) dates the T768."""
    f = next(x for x in FINDINGS if x.protocol == "hbm3")
    assert (f.component_id, f.component_available) == ("jedec_hbm3", "2022-01")
    assert f.node_verdict is NodeVerdict.PREVAILING
