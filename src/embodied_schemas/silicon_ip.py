"""Silicon IP availability: which interface IP is licensable on which process
node, at what rate (embodied-ai-schemas#160).

A SKU's interfaces are only buildable if someone sells a PHY and controller
for them on that SKU's process node, at the rate the SKU states. The data
lives in ``data/silicon-ip/<vendor>/<id>.yaml``, one ``SiliconIPEntry`` per
IP offering. Each node it is offered on is a ``NodeAvailability`` row that
cites a document of the source DB (``data/sources/documents.yaml``) and
quotes the text that states it.

``check_ip_availability`` holds each product that is not on the market
(a concept or engineering SKU) to that data. A product on the market is its
own evidence that its IP exists, so it is not checked. Missing data is a
reported gap, never a filled-in assumption:

- ``no_ip``: no entry offers the protocol on the product's node;
- ``rate_not_confirmed``: entries offer it, but none states a rate at or
  above the product's;
- ``unproven``: the rate is met only by entries that are listed or
  announced, not silicon proven;
- ``assumed``: the rate is met only by a row whose node mapping is an
  assumption (``NodeAvailability.assumption``), not a source's words;
- ``direction_not_confirmed``: the interface needs one direction (a camera
  port receives) and the proof comes only from rows whose source does not say
  which direction the PHY works in;
- ``proven``: a silicon-proven entry states a rate at or above it (and, when
  the interface needs a direction, that it works in it).

Each finding also carries the prevailing-node rule (``availability``): the
DRAM part the interface is dated by, and whether the product's node prevails
at that part's date. ``too_old`` is a design error; the other verdicts leave
the catalog finding, and its gap, as they are.

Two kinds of interface are checked:

- memory: a memory block's type and the per-pin rate its bandwidth implies
  over its bus width, dated by the earliest catalog DRAM part of that type at
  that rate, else by its specification;
- I/O: the ports a module or board states (``interfaces``), on the process
  node of the processor that serves them (``port_host``: a contained product
  with role ``host``, else the first die with a CPU block; an accelerator such
  as a KPU die does not serve ports), at the rate the port's name implies
  (``IO_PORTS``), dated by the earliest specification at that rate
  (``data/interface-specs/``). Ethernet is not checked: a GbE port is a MAC on
  the die and an RGMII link to a PHY chip, not an on-die SerDes PHY.

Rates are per pin or per lane, in mega-transfers per second: a 5 GT/s USB
lane is 5000 MT/s.

Rates are compared without slack: a stated maximum confirms a rate only at or
above it. A rate derived from a rounded bandwidth can land just above a
stated maximum (68.3 GB/s on 128 bits is 4268.75 MT/s, not 4267); that is
reported as ``rate_not_confirmed``, not absorbed.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from embodied_schemas.availability import DatedEvent, NodeVerdict, node_verdict


class IPProtocol(str, Enum):
    """Interface protocols an IP offering implements. Memory values match
    the memory-type values of the compute blocks."""

    LPDDR4 = "lpddr4"
    LPDDR4X = "lpddr4x"
    LPDDR5 = "lpddr5"
    LPDDR5X = "lpddr5x"
    DDR4 = "ddr4"
    DDR5 = "ddr5"
    HBM3 = "hbm3"
    USB3 = "usb3"  # USB 3.x SuperSpeed; the rate is per lane (Gen 1: 5000, Gen 2: 10000)
    MIPI_DPHY = "mipi_dphy"  # MIPI D-PHY, the physical layer under CSI-2; rate per lane


#: The direction a port named in ``InterfaceSpec`` needs its PHY to work in, when it
#: needs one: a CSI camera port receives. A port not listed needs none (a USB PHY is a
#: transceiver).
IO_PORT_DIRECTION: dict[str, str] = {"camera_csi": "rx"}


#: The protocol and per-lane rate a port named in ``InterfaceSpec`` implies, when the
#: port states no rate of its own. A USB 3 port is at least Gen 1 (5 GT/s); a CSI camera
#: port is CSI-2 over D-PHY at the v1.2 lane rate, 2.5 Gb/s, that current image sensors
#: use. Ethernet is left out: see the module docstring.
IO_PORTS: dict[str, tuple[str, float]] = {
    "usb3": ("usb3", 5000.0),
    "camera_csi": ("mipi_dphy", 2500.0),
}


class IPDirection(str, Enum):
    """Which way a PHY carries data, in the source's words. For protocols with a
    transmitter and a receiver side (MIPI D-PHY)."""

    RX = "rx"  # receiver only
    TX = "tx"  # transmitter only
    RX_TX = "rx_tx"  # both: a universal or bidirectional PHY, or a source naming both


class IPKind(str, Enum):
    """What the offering is."""

    PHY = "phy"
    CONTROLLER = "controller"
    PHY_AND_CONTROLLER = "phy_and_controller"


class IPStatus(str, Enum):
    """How far the offering is from silicon, in the source's own words."""

    SILICON_PROVEN = "silicon_proven"  # the source says it is proven in silicon
    LISTED = "listed"  # offered or listed, with no silicon claim
    ANNOUNCED = "announced"  # announced, planned or in development


class NodeAvailability(BaseModel):
    """One process node an offering is available on, for some protocols."""

    process_node_id: str = Field(..., description="A ProcessNodeEntry id, e.g. tsmc_n12")
    node_as_written: str = Field(
        ..., min_length=1, description="The node exactly as the source writes it, e.g. '12FFC'"
    )
    protocols: list[IPProtocol] = Field(..., min_length=1)
    max_data_rate_mtps: float | None = Field(
        default=None,
        gt=0,
        description="The highest rate the source states for these protocols on this node; "
        "None when it states none",
    )
    status: IPStatus
    direction: IPDirection | None = Field(
        default=None,
        description="Which way the PHY works, as the source states it; None when the source does "
        "not say, or the protocol has no sides. A direction is confirmed only when stated",
    )
    source_id: str = Field(..., description="A SourceDocument id in data/sources/documents.yaml")
    quote: str = Field(..., min_length=1, description="The exact text stating this availability")
    rate_quote: str | None = Field(
        default=None, description="The exact text stating the rate, when it is not in quote"
    )
    assumption: str | None = Field(
        default=None,
        description="Set when the row rests on an assumption rather than the source's words "
        "(e.g. a foundry the source does not name): who assumed what, and when. The check "
        "never counts such a row as confirmation",
    )
    notes: str = ""

    model_config = {"extra": "forbid"}


class SiliconIPEntry(BaseModel):
    """One licensable IP offering (a PHY, a controller, or both)."""

    id: str = Field(..., pattern=r"^[a-z0-9_]+$")
    name: str = Field(..., description="The vendor's product name")
    vendor: str
    kind: IPKind
    protocols: list[IPProtocol] = Field(..., min_length=1)
    availability: list[NodeAvailability] = Field(..., min_length=1)
    notes: str = ""
    last_updated: str

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _availability_within_protocols(self) -> SiliconIPEntry:
        for row in self.availability:
            extra = set(row.protocols) - set(self.protocols)
            if extra:
                names = sorted(p.value for p in extra)
                raise ValueError(f"{self.id}: {row.process_node_id} lists {names}, not offered")
        return self


class IPFindingKind(str, Enum):
    """The outcome of checking one interface against the IP catalog."""

    NO_IP = "no_ip"
    RATE_NOT_CONFIRMED = "rate_not_confirmed"
    UNPROVEN = "unproven"
    ASSUMED = "assumed"
    DIRECTION_NOT_CONFIRMED = "direction_not_confirmed"
    NO_HOST = "no_host"  # the ports' processor is not in the catalog: no node to check
    PROVEN = "proven"


class IPFinding(BaseModel):
    """One interface of one product, checked against the IP catalog."""

    product_id: str
    process_node_id: str | None = Field(
        ..., description="The node checked; None for ``no_host``, which has none"
    )
    protocol: str
    rate_mtps: float
    direction: str | None = Field(
        default=None, description="The direction the interface needs, if any"
    )
    kind: IPFindingKind
    ip_ids: list[str] = Field(
        default_factory=list, description="The entries offering the protocol on the node"
    )
    detail: str
    component_id: str | None = Field(
        default=None,
        description="What the interface is dated by (prevailing-node rule): a DRAM part's "
        "id, else an interface specification's (data/interface-specs/)",
    )
    component_available: str | None = Field(default=None, description="Its date, YYYY[-MM]")
    node_verdict: NodeVerdict | None = Field(
        default=None, description="The prevailing-node rule's verdict; None when not evaluated"
    )
    node_detail: str = ""

    @property
    def is_gap(self) -> bool:
        """Whether the catalog fails to show the interface is buildable."""
        return self.kind is not IPFindingKind.PROVEN

    @property
    def is_design_error(self) -> bool:
        """Whether the node is too old for the interface (the integrity rule)."""
        return self.node_verdict is NodeVerdict.TOO_OLD


class InterfaceSpecEntry(BaseModel):
    """A published interface specification: dates an interface that has no catalog
    part (the prevailing-node rule, ``availability``)."""

    id: str = Field(..., pattern=r"^[a-z0-9_]+$")
    name: str = Field(..., description="The specification as its body names it, e.g. 'USB 3.0'")
    organization: str = Field(..., description="The standards body, e.g. 'USB-IF', 'MIPI Alliance'")
    protocol: IPProtocol
    max_lane_rate_mtps: float = Field(
        ..., gt=0, description="The highest per-pin or per-lane rate the specification defines"
    )
    published: DatedEvent = Field(..., description="When the specification was published")
    rate_quote: str | None = Field(
        default=None,
        description="The exact text stating the rate, when it is not in published.quote",
    )
    notes: str = ""
    last_updated: str

    model_config = {"extra": "forbid"}


def spec_for(protocol: str, rate_mtps: float, specs: Mapping[str, InterfaceSpecEntry]):
    """The earliest specification of ``protocol`` defining ``rate_mtps`` or more,
    as (id, DatedEvent); None if none."""
    best = None
    for sid in sorted(specs):
        spec = specs[sid]
        if spec.protocol.value != protocol or spec.max_lane_rate_mtps < rate_mtps:
            continue
        key = (spec.published.year, spec.published.month or 12)
        if best is None or key < best[0]:
            best = (key, sid, spec.published)
    return None if best is None else (best[1], best[2])


def _die_node(product, products: Mapping[str, object]) -> str | None:
    """The process node of a product's first die, or of the first product it
    contains that has one."""
    for die in getattr(product, "dies", None) or []:
        if getattr(die, "process_node_id", None):
            return die.process_node_id
    for ref in getattr(product, "contains", None) or []:
        inner = products.get(ref.id)
        node = _die_node(inner, products) if inner is not None else None
        if node:
            return node
    return None


#: Block kinds of an accelerator: a die holding only these has no processor to run a
#: port's stack, so it serves no ports and needs a host (a KPU, an NPU card).
ACCELERATOR_BLOCKS: frozenset[str] = frozenset({"kpu", "npu", "tpu", "cgra", "dpu"})


def _is_host(product) -> bool:
    """Whether a product's own dies can serve ports: some block is not an
    accelerator fabric."""
    kinds = {
        getattr(block.kind, "value", block.kind)
        for die in getattr(product, "dies", None) or []
        for block in getattr(die, "blocks", None) or []
    }
    return bool(kinds - ACCELERATOR_BLOCKS)


def port_host(product, products: Mapping[str, object]) -> str | None:
    """The id of the product whose silicon serves a product's ports: a contained
    product with role ``host``; else the product itself, if its dies can
    (``ACCELERATOR_BLOCKS``); else the first contained product that can, searched
    in depth. None when no such silicon is in the catalog: a module holding only
    an accelerator, such as a KPU die, whose host is not named."""
    refs = getattr(product, "contains", None) or []
    for ref in refs:
        if ref.role == "host" and ref.id in products:
            return ref.id
    if _is_host(product):
        return product.id
    for ref in refs:
        inner = products.get(ref.id)
        found = port_host(inner, products) if inner is not None else None
        if found is not None:
            return found
    return None


def _io_interfaces(
    product, products: Mapping[str, object]
) -> list[tuple[str | None, str, float, str | None, object]]:
    """(process node id, protocol, per-lane MT/s, direction, host) for each port
    in ``IO_PORTS`` the product states, on the node of the processor serving them
    (``port_host``); node and host are None when it is not in the catalog."""
    ports = getattr(product, "interfaces", None)
    if ports is None:
        return []
    hid = port_host(product, products)
    host = products.get(hid) if hid is not None else None
    node = _die_node(host, products) if host is not None else None
    return [
        (node, protocol, rate, IO_PORT_DIRECTION.get(port), host)
        for port, (protocol, rate) in IO_PORTS.items()
        if getattr(ports, port, 0)
    ]


def _memory_interfaces(product) -> list[tuple[str, str, float]]:
    """(process node id, memory type, per-pin MT/s) for each memory block of
    each die with a process node, bus width and bandwidth, once each."""
    out = []
    for die in product.dies or []:
        node = getattr(die, "process_node_id", None)
        if not node:
            continue
        for block in die.blocks:
            mem = getattr(block, "memory", None)
            bus = getattr(mem, "memory_bus_bits", None)
            bw = getattr(mem, "memory_bandwidth_gbps", None)
            kind = getattr(getattr(mem, "memory_type", None), "value", None)
            if bus and bw and kind:
                key = (node, kind, round(bw * 8000 / bus, 1))
                if key not in out:
                    out.append(key)
    return out


def check_interface(
    product_id: str,
    node: str,
    protocol: str,
    rate_mtps: float,
    ip_entries: Mapping[str, SiliconIPEntry],
    direction: str | None = None,
) -> IPFinding:
    """Check one interface (protocol at a rate, on a node, and in a direction when it
    needs one) against the catalog. A row stated to work only the other way does not
    offer it; a row whose source states no direction offers it but cannot prove it."""

    def covers(row: NodeAvailability) -> bool:
        return row.direction is None or row.direction.value in (direction, "rx_tx")

    offered = [
        (ip.id, row)
        for ip in ip_entries.values()
        for row in ip.availability
        if row.process_node_id == node
        and protocol in {p.value for p in row.protocols}
        and (direction is None or covers(row))
    ]
    ids = sorted({i for i, _ in offered})
    rows = [(i, r) for i, r in offered if r.assumption is None]
    assumed = [
        (i, r)
        for i, r in offered
        if r.assumption is not None and r.max_data_rate_mtps and r.max_data_rate_mtps >= rate_mtps
    ]
    need = f"{protocol} at {rate_mtps:g} MT/s on {node}" + (f" ({direction})" if direction else "")
    fast = [(i, r) for i, r in rows if r.max_data_rate_mtps and r.max_data_rate_mtps >= rate_mtps]
    proven = [i for i, r in fast if r.status is IPStatus.SILICON_PROVEN]
    if not rows:
        kind, detail = IPFindingKind.NO_IP, f"no IP in the catalog offers {protocol} on {node}"
    elif not fast:
        stated = sorted({r.max_data_rate_mtps for _, r in rows if r.max_data_rate_mtps})
        rates = f"up to {max(stated):g} MT/s" if stated else "no rate"
        kind = IPFindingKind.RATE_NOT_CONFIRMED
        detail = f"{need}: IP is offered ({', '.join(ids)}), but the sources state {rates}"
    elif not proven:
        kind = IPFindingKind.UNPROVEN
        unproven = ", ".join(sorted({i for i, _ in fast}))
        detail = f"{need}: met only by IP not proven in silicon ({unproven})"
    else:
        kind = IPFindingKind.PROVEN
        stated = [
            i for i, r in fast if r.status is IPStatus.SILICON_PROVEN and r.direction is not None
        ]
        names = sorted(set(stated if direction is not None else proven))
        detail = f"{need}: silicon proven ({', '.join(names)})"
        if direction is not None and not stated:
            kind = IPFindingKind.DIRECTION_NOT_CONFIRMED
            detail = (
                f"{need}: silicon proven ({', '.join(sorted(set(proven)))}), but no source "
                f"says the PHY works as {direction}"
            )
    if kind is not IPFindingKind.PROVEN and assumed:
        names = ", ".join(sorted({i for i, _ in assumed}))
        kind = IPFindingKind.ASSUMED
        detail = (
            f"{need}: met only under an assumption ({names}: {assumed[0][1].assumption}); "
            "IP availability still needs confirming"
        )
    return IPFinding(
        product_id=product_id,
        process_node_id=node,
        protocol=protocol,
        rate_mtps=rate_mtps,
        direction=direction,
        kind=kind,
        ip_ids=ids,
        detail=detail,
    )


def dram_component_for(protocol: str, rate_mtps: float, components: Mapping[str, object]):
    """The earliest-dated catalog DRAM part of ``protocol`` rated at or above
    ``rate_mtps``: the component that dates the interface. None if none."""
    best = None
    for cid in sorted(components):
        mem = getattr(components[cid], "memory", None)
        since = getattr(mem, "available_since", None)
        kind = getattr(getattr(mem, "dram_type", None), "value", None)
        if since is None or kind != protocol:
            continue
        if not mem.max_data_rate_mtps or mem.max_data_rate_mtps < rate_mtps:
            continue
        key = (since.year, since.month or 12)
        if best is None or key < best[0]:
            best = (key, cid, since)
    return None if best is None else (best[1], best[2])


def check_ip_availability(
    products: Mapping[str, object],
    ip_entries: Mapping[str, SiliconIPEntry],
    include_available: bool = False,
    process_nodes: Mapping[str, object] | None = None,
    components: Mapping[str, object] | None = None,
    specs: Mapping[str, InterfaceSpecEntry] | None = None,
) -> list[IPFinding]:
    """Check each product's memory and I/O interfaces against the IP catalog
    and the prevailing-node rule.

    Products on the market (``market.is_available``) are skipped unless
    ``include_available``: a shipping product is its own evidence that its
    IP exists. Returns one finding per product, node, protocol and rate, in
    product id order; ``finding.is_gap`` marks the ones the catalog does not
    show are buildable, and ``finding.is_design_error`` the ones whose node is
    too old for the interface. ``process_nodes``, ``components`` and ``specs``
    default to the packaged catalog.
    """
    if process_nodes is None or components is None or specs is None:
        from embodied_schemas.loaders import (
            load_board_components,
            load_interface_specs,
            load_process_nodes,
        )

        process_nodes = load_process_nodes() if process_nodes is None else process_nodes
        components = load_board_components() if components is None else components
        specs = load_interface_specs() if specs is None else specs
    findings = []
    for pid in sorted(products):
        product = products[pid]
        market = getattr(product, "market", None)
        if not include_available and market is not None and market.is_available:
            continue
        interfaces = [((*i, None, None), True) for i in _memory_interfaces(product)]
        interfaces += [(i, False) for i in _io_interfaces(product, products)]
        for (node, protocol, rate, direction, host), memory in interfaces:
            if not memory and host is None:
                findings.append(_no_host(pid, protocol, rate, direction))
                continue
            if not memory and host is not product and _ships(host):
                findings.append(_host_ships(pid, node, protocol, rate, direction, host.id))
                continue
            finding = check_interface(pid, node, protocol, rate, ip_entries, direction)
            part = dram_component_for(protocol, rate, components) if memory else None
            part = part or spec_for(protocol, rate, specs)
            gen = getattr(process_nodes.get(node), "generation_volume_production", None)
            verdict, why = node_verdict(gen.year if gen else None, part[1].year if part else None)
            finding.component_id = part[0] if part else None
            finding.component_available = part[1].label() if part else None
            finding.node_verdict = verdict
            finding.node_detail = why
            findings.append(finding)
    return findings


def _ships(product) -> bool:
    market = getattr(product, "market", None)
    return market is not None and bool(market.is_available)


def _no_host(pid: str, protocol: str, rate: float, direction: str | None) -> IPFinding:
    return IPFinding(
        product_id=pid,
        process_node_id=None,
        protocol=protocol,
        rate_mtps=rate,
        direction=direction,
        kind=IPFindingKind.NO_HOST,
        detail=f"no host processor in the catalog serves the {protocol} ports: "
        "name it in contains (role host)",
    )


def _host_ships(
    pid: str, node: str | None, protocol: str, rate: float, direction: str | None, hid: str
) -> IPFinding:
    return IPFinding(
        product_id=pid,
        process_node_id=node,
        protocol=protocol,
        rate_mtps=rate,
        direction=direction,
        kind=IPFindingKind.PROVEN,
        detail=f"served by {hid}, which is on the market",
    )


def check_silicon_ip_references(
    ip_entries: Mapping[str, SiliconIPEntry],
    process_node_ids: set[str],
    document_ids: set[str],
) -> list[str]:
    """Catalog-level checks: every availability row names a known process
    node and cites a known source document. Returns error messages."""
    errors = []
    for iid, ip in sorted(ip_entries.items()):
        for row in ip.availability:
            if row.process_node_id not in process_node_ids:
                errors.append(f"{iid}: unknown process_node_id {row.process_node_id!r}")
            if row.source_id not in document_ids:
                errors.append(f"{iid}: unknown source_id {row.source_id!r}")
    return errors
