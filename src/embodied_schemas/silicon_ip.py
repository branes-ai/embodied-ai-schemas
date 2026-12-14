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
- ``proven``: a silicon-proven entry states a rate at or above it.

Each finding also carries the prevailing-node rule (``availability``): the
DRAM part the interface is dated by, and whether the product's node prevails
at that part's date. ``too_old`` is a design error; the other verdicts leave
the catalog finding, and its gap, as they are.

Only memory interfaces are checked so far: a memory block's type and the
per-pin rate its bandwidth implies over its bus width.

Rates are compared without slack: a stated maximum confirms a rate only at or
above it. A rate derived from a rounded bandwidth can land just above a
stated maximum (68.3 GB/s on 128 bits is 4268.75 MT/s, not 4267); that is
reported as ``rate_not_confirmed``, not absorbed.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from embodied_schemas.availability import NodeVerdict, node_verdict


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
        None,
        gt=0,
        description="The highest rate the source states for these protocols on this node; "
        "None when it states none",
    )
    status: IPStatus
    source_id: str = Field(..., description="A SourceDocument id in data/sources/documents.yaml")
    quote: str = Field(..., min_length=1, description="The exact text stating this availability")
    rate_quote: str | None = Field(
        None, description="The exact text stating the rate, when it is not in quote"
    )
    assumption: str | None = Field(
        None,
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
    PROVEN = "proven"


class IPFinding(BaseModel):
    """One interface of one product, checked against the IP catalog."""

    product_id: str
    process_node_id: str
    protocol: str
    rate_mtps: float
    kind: IPFindingKind
    ip_ids: list[str] = Field(
        default_factory=list, description="The entries offering the protocol on the node"
    )
    detail: str
    component_id: str | None = Field(
        None, description="The dated DRAM part the interface is dated by (prevailing-node rule)"
    )
    component_available: str | None = Field(None, description="That part's date, YYYY[-MM]")
    node_verdict: NodeVerdict | None = Field(
        None, description="The prevailing-node rule's verdict; None when not evaluated"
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
) -> IPFinding:
    """Check one interface (protocol at a rate, on a node) against the catalog."""
    offered = [
        (ip.id, row)
        for ip in ip_entries.values()
        for row in ip.availability
        if row.process_node_id == node and protocol in {p.value for p in row.protocols}
    ]
    ids = sorted({i for i, _ in offered})
    rows = [(i, r) for i, r in offered if r.assumption is None]
    assumed = [
        (i, r)
        for i, r in offered
        if r.assumption is not None and r.max_data_rate_mtps and r.max_data_rate_mtps >= rate_mtps
    ]
    need = f"{protocol} at {rate_mtps:g} MT/s on {node}"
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
        detail = f"{need}: silicon proven ({', '.join(sorted(set(proven)))})"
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
) -> list[IPFinding]:
    """Check each product's memory interfaces against the IP catalog and the
    prevailing-node rule.

    Products on the market (``market.is_available``) are skipped unless
    ``include_available``: a shipping product is its own evidence that its
    IP exists. Returns one finding per product, node, protocol and rate, in
    product id order; ``finding.is_gap`` marks the ones the catalog does not
    show are buildable, and ``finding.is_design_error`` the ones whose node is
    too old for the interface. ``process_nodes`` and ``components`` default to
    the packaged catalog.
    """
    if process_nodes is None or components is None:
        from embodied_schemas.loaders import load_board_components, load_process_nodes

        process_nodes = load_process_nodes() if process_nodes is None else process_nodes
        components = load_board_components() if components is None else components
    findings = []
    for pid in sorted(products):
        product = products[pid]
        market = getattr(product, "market", None)
        if not include_available and market is not None and market.is_available:
            continue
        for node, protocol, rate in _memory_interfaces(product):
            finding = check_interface(pid, node, protocol, rate, ip_entries)
            part = dram_component_for(protocol, rate, components)
            gen = getattr(process_nodes.get(node), "generation_volume_production", None)
            verdict, why = node_verdict(gen.year if gen else None, part[1].year if part else None)
            finding.component_id = part[0] if part else None
            finding.component_available = part[1].label() if part else None
            finding.node_verdict = verdict
            finding.node_detail = why
            findings.append(finding)
    return findings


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
