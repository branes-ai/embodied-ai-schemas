"""SWaP-C² estimators (RFC 0001 R1.2, phase S2).

Estimates fill SWaP-C² values that no vendor publishes. Per the RFC, the
estimator code lives here and writes ``basis: estimated`` values into the
catalog YAMLs, so every estimate is reproducible from a named, versioned
model and its sourced parameters.

Estimators:

- ``cooling_sizing_v1``: per-W mass, volume and cost of a cooling solution.
  Heatsink volume follows the volumetric-thermal-resistance method:
  required sink-to-ambient resistance ``R = dT / P`` and volume
  ``V = R_vol / R``, so ``V / P = R_vol / dT``. Mass is volume times the
  heatsink's effective density (solid fraction x material density). A
  fan or pump adds a fixed mass, cost and electrical load.
- ``atp_cost_v1``: variable cost of one packaged, tested chip: the die cost
  plus assembly, test and packaging, at CSET's industry-wide ATP fraction of
  the foundry price per chip. No margin or NRE, so still not a price.
- ``package_size_v3``: a square package body for a product's package family
  (``packaging.package_type``): the full ball array for a pin budget (memory channels, the
  owner's I/O per tier, a control set; power balls for the chip's current, memory bus and a
  fixed set; ground in proportion, at TI's rates per rail), at least the
  die plus a clearance, and for a 2.5D package at least the HBM interposer.
- ``package_mass_v1``: body area times the areal mass of a sourced package.
- ``silicon_cost_v1``: variable cost of one good die. Gross dies per wafer,
  times Murphy's yield model, divided into the processed-wafer price.
  Variable cost only (RFC D9): no mask, design or other NRE term.

Every parameter is derived from the source database (``data/sources/``,
``embodied_schemas.sources``): quoted figures with their documents. The
``cooling`` and ``nodes`` commands write the derived values into the
catalog, and ``--check`` fails if the catalog and the source DB disagree.

Run:
    python scripts/swapc2_estimators.py cooling --check   # fail if YAMLs differ
    python scripts/swapc2_estimators.py cooling --write   # rewrite the fields
    python scripts/swapc2_estimators.py nodes --check     # process-node inputs vs source DB
    python scripts/swapc2_estimators.py products --check  # die cost on eligible products
    python scripts/swapc2_estimators.py packages --check  # package size and mass
    python scripts/swapc2_estimators.py silicon <die_mm2> <process_node_id>
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from embodied_schemas.compute_product import ComputeProduct
from embodied_schemas.cooling_solution import CoolingSolutionEntry
from embodied_schemas.loaders import (
    load_and_validate,
    load_compute_products,
    load_cooling_solutions,
    load_process_nodes,
)
from embodied_schemas.process_node import DataConfidence, ProcessNodeEntry
from embodied_schemas.sources import Observation, SourceDB, load_source_db
from embodied_schemas.swapc2 import SourcedDimensions, SourcedValue, ValueBasis

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "src" / "embodied_schemas" / "data"
COOLING_DIR = DATA_DIR / "cooling-solutions"
PROCESS_NODE_DIR = DATA_DIR / "process-nodes"
PRODUCTS_DIR = DATA_DIR / "compute_products"

COOLING_SIZING = "cooling_sizing_v1"
SILICON_COST = "silicon_cost_v1"
ATP_COST = "atp_cost_v1"
#: The source-DB key of the assembly, test and packaging (ATP) cost fraction.
ATP_FRACTION_KEY = "osat_atp.atp_cost_fraction@cset_2020_ai_chips"


# ---------------------------------------------------------------------------
# silicon_cost_v1
# ---------------------------------------------------------------------------


def gross_dies_per_wafer(die_mm2: float, wafer_mm: float = 300.0) -> int:
    """Whole dies per wafer: wafer area over die area, less the partial dies
    lost at the edge (``pi * d / sqrt(2 * A)``). No edge exclusion or scribe."""
    if die_mm2 <= 0 or wafer_mm <= 0:
        raise ValueError("die area and wafer diameter must be positive")
    radius = wafer_mm / 2.0
    dpw = math.pi * radius**2 / die_mm2 - math.pi * wafer_mm / math.sqrt(2.0 * die_mm2)
    return max(int(dpw), 0)


def murphy_yield(die_mm2: float, d0_per_cm2: float) -> float:
    """Murphy's yield model, ``((1 - exp(-A * D0)) / (A * D0))^2`` with ``A``
    in cm^2 (B. T. Murphy, "Cost-size optima of monolithic integrated
    circuits", Proc. IEEE 52(12), 1964). 1.0 for a defect-free process."""
    if die_mm2 <= 0 or d0_per_cm2 < 0:
        raise ValueError("die area must be positive and D0 non-negative")
    ad = die_mm2 / 100.0 * d0_per_cm2
    if ad == 0:
        return 1.0
    return ((1.0 - math.exp(-ad)) / ad) ** 2


@dataclass(frozen=True)
class DieCost:
    """One good die's variable cost and the figures behind it."""

    gross_dies: int
    yield_fraction: float
    good_dies: float
    cost_usd: SourcedValue


def die_cost(die_mm2: float, node: ProcessNodeEntry) -> DieCost:
    """Variable cost of one good die of ``die_mm2`` on ``node`` (RFC D9).

    Raises:
        ValueError: the node states no ``wafer_cost_usd`` or
            ``defect_density_per_cm2``, or no good die fits on the wafer.
    """
    if node.wafer_cost_usd is None or node.defect_density_per_cm2 is None:
        raise ValueError(f"{node.id}: wafer_cost_usd and defect_density_per_cm2 are required")
    wafer_mm = node.wafer_diameter_mm or 300.0
    gross = gross_dies_per_wafer(die_mm2, wafer_mm)
    y = murphy_yield(die_mm2, node.defect_density_per_cm2)
    good = gross * y
    if good <= 0:
        raise ValueError(f"no good die of {die_mm2} mm^2 fits a {wafer_mm} mm wafer")
    cost = SourcedValue(
        value=node.wafer_cost_usd / good,
        basis=ValueBasis.ESTIMATED,
        confidence=_weaker(node.confidence, DataConfidence.THEORETICAL),
        source=(
            f"{SILICON_COST}: wafer_cost_usd / (gross dies x Murphy yield), "
            f"{node.id} ({node.wafer_cost_source or node.source})"
        ),
        notes=f"{gross} gross dies, yield {y:.3f}; die only, no package or test",
        observations=[k for k in NODE_INPUTS.get(node.id, ()) if k],
    )
    return DieCost(gross_dies=gross, yield_fraction=y, good_dies=good, cost_usd=cost)


_ORDER = [
    DataConfidence.CALIBRATED,
    DataConfidence.INTERPOLATED,
    DataConfidence.THEORETICAL,
    DataConfidence.UNKNOWN,
]


def _weaker(a: DataConfidence, b: DataConfidence) -> DataConfidence:
    return max(a, b, key=_ORDER.index)


# ---------------------------------------------------------------------------
# cooling_sizing_v1
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Param:
    """A model parameter and where it comes from."""

    value: float
    source: str
    keys: tuple[str, ...] = ()  # the source-DB observations it is computed from


@dataclass(frozen=True)
class CoolingSizing:
    """Sizing inputs for one cooling-solution entry.

    ``r_vol``: volumetric thermal resistance of the heatsink for its airflow
    regime, cm^3 * C / W. ``delta_t``: design sink-to-ambient temperature
    rise, C. ``solid_fraction`` and ``density`` give the heatsink's effective
    density, g / cm^3. ``base_*``: fixed parts (fan, pump, mounting) that do
    not scale with W. ``cost_per_cm3``: heatsink cost per cm^3, if sourced.
    """

    r_vol: Param
    delta_t: Param
    solid_fraction: Param
    density: Param
    base_mass_g: Param | None = None
    base_volume_cm3: Param | None = None
    base_cost_usd: Param | None = None
    parasitic_power_w: Param | None = None
    cost_per_cm3: Param | None = None


def size_cooling(sizing: CoolingSizing) -> dict[str, float]:
    """The SWaP-C² fields ``cooling_sizing_v1`` writes for one entry.

    Raises:
        ValueError: a non-positive R_vol, dT, solid fraction or density, or a
            solid fraction above 1.
    """
    for name in ("r_vol", "delta_t", "solid_fraction", "density"):
        if getattr(sizing, name).value <= 0:
            raise ValueError(f"{name} must be positive, got {getattr(sizing, name).value}")
    if sizing.solid_fraction.value > 1:
        raise ValueError(f"solid_fraction must be <= 1, got {sizing.solid_fraction.value}")
    volume_per_w = sizing.r_vol.value / sizing.delta_t.value
    fields = {
        "volume_cm3_per_w": volume_per_w,
        "mass_g_per_w": volume_per_w * sizing.solid_fraction.value * sizing.density.value,
    }
    if sizing.cost_per_cm3 is not None:
        fields["cost_usd_per_w"] = volume_per_w * sizing.cost_per_cm3.value
    for name in ("base_mass_g", "base_volume_cm3", "base_cost_usd", "parasitic_power_w"):
        param = getattr(sizing, name)
        if param is not None:
            fields[_BASE_FIELD[name]] = param.value
    return {k: round(v, 4) for k, v in fields.items()}


_BASE_FIELD = {
    "base_mass_g": "weight_g",
    "base_volume_cm3": "volume_cm3",
    "base_cost_usd": "cost_usd",
    "parasitic_power_w": "parasitic_power_w",
}


def sizing_source(sizing: CoolingSizing) -> str:
    """The ``sizing_source`` citation for an entry sized by ``sizing``."""
    parts = [f"{COOLING_SIZING} (scripts/swapc2_estimators.py)"]
    for name in CoolingSizing.__dataclass_fields__:
        param = getattr(sizing, name)
        if param is not None:
            parts.append(f"{name}={param.value:g} [{param.source}]")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Parameters derived from the source database (data/sources/)
# ---------------------------------------------------------------------------
#
# Every parameter is computed from quoted observations, and its source string
# names their keys, so a parameter changes only when the recorded figures do.

_DB: SourceDB | None = None


def source_db() -> SourceDB:
    """The source database (loaded once)."""
    global _DB
    if _DB is None:
        _DB = load_source_db()
    return _DB


def r_vol(db: SourceDB, regime: str, pick: str) -> Param:
    """Lee's volumetric thermal resistance for ``regime``: the range's
    ``min`` (small sinks) or its ``mid``point."""
    (obs,) = db.find("volumetric_thermal_resistance", regime)
    value = obs.value_min if pick == "min" else obs.value
    return Param(value, f"{obs.key} ({pick} of {obs.value_min:g}-{obs.value_max:g})")


def heatsink_subjects(db: SourceDB) -> list[str]:
    """Catalog heatsinks with a mass and a complete L x W x H envelope."""
    return [
        s
        for s in db.subjects("mass", category="heatsink")
        if all(db.find(q, s) for q in ("length", "width", "height"))
    ]


def envelope_cm3(db: SourceDB, subject: str) -> float:
    """L x W x H of a subject, in cm^3."""
    dims = [db.find(q, subject)[0].value for q in ("length", "width", "height")]
    return dims[0] * dims[1] * dims[2] / 1000.0


def effective_density(db: SourceDB) -> tuple[float, list[str]]:
    """Median mass / envelope volume of the catalog heatsinks, g / cm^3."""
    subjects = heatsink_subjects(db)
    dens = [db.find("mass", s)[0].value / envelope_cm3(db, s) for s in subjects]
    return statistics.median(dens), subjects


def solid_fraction(db: SourceDB) -> Param:
    density, subjects = effective_density(db)
    al = db.get("aluminum_6063_t5.material_density@quickparts_al_6063_t5")
    return Param(
        round(density / al.value, 4),
        f"median mass/envelope {density:.3f} g/cm3 of {len(subjects)} heatsinks "
        f"({', '.join(subjects)}) / {al.key}",
    )


def sink_price_fit(db: SourceDB) -> tuple[Param, Param]:
    """Least-squares ``price = a + b * V`` over the heatsinks with a qty-1
    price: returns (a in USD, b in USD / cm^3)."""
    sized = {
        s
        for s in db.subjects("unit_price", category="heatsink")
        if all(db.find(q, s) for q in ("length", "width", "height"))
    }
    points = [
        (envelope_cm3(db, o.subject), o.value, o.key)
        for o in db.find("unit_price", variant="qty_1", category="heatsink")
        if o.subject in sized
    ]
    n = len(points)
    mx = sum(v for v, _, _ in points) / n
    my = sum(p for _, p, _ in points) / n
    b = sum((v - mx) * (p - my) for v, p, _ in points) / sum((v - mx) ** 2 for v, _, _ in points)
    a = my - b * mx
    keys = ", ".join(k for _, _, k in points)
    return (
        Param(round(a, 4), f"intercept of least-squares price = a + b x envelope over {keys}"),
        Param(round(b, 6), f"slope of least-squares price = a + b x envelope over {keys}"),
    )


def _fan(db: SourceDB, subject: str, quantity: str, variant: str | None = None) -> Param:
    (obs,) = db.find(quantity, subject, variant=variant)
    return Param(obs.value, obs.key)


def delta_t(entry: CoolingSolutionEntry) -> Param:
    if entry.ambient_c_max is None:
        raise ValueError(f"{entry.id}: no ambient_c_max, so no sink-to-ambient dT to size against")
    return Param(
        entry.junction_c_max - entry.ambient_c_max,
        f"entry junction_c_max {entry.junction_c_max:g} - ambient_c_max "
        f"{entry.ambient_c_max:g}; ignores the junction-to-sink drop, so the sink is a lower bound",
    )


# What each sized entry is: (airflow regime, R_vol pick, fan subject or None).
# R_vol 'min' for the small sink: Lee's low end is for ~100-200 cm3 sinks, and
# small catalog sinks measure lower still (R x envelope), so it is conservative.
SIZED_ENTRIES: dict[str, tuple[str, str, str | None]] = {
    "passive_heatsink_small": ("natural_convection", "min", None),
    "passive_heatsink_large": ("natural_convection", "mid", None),
    "active_fan": ("forced_air_2_5_m_s", "mid", "delta_afb0612eh_a"),
}

# Fan price used: the lowest-quantity Avnet break on the access date.
FAN_PRICE_VARIANT = {"delta_afb0612eh_a": "qty_1620_avnet"}


def cooling_sizing(entry_id: str, db: SourceDB | None = None) -> CoolingSizing:
    """The ``cooling_sizing_v1`` inputs for a sized entry, from the source DB."""
    db = db or source_db()
    entry = load_cooling_solutions()[entry_id]
    regime, pick, fan = SIZED_ENTRIES[entry_id]
    sink_base, sink_slope = sink_price_fit(db)
    al = db.get("aluminum_6063_t5.material_density@quickparts_al_6063_t5")
    sizing = dict(
        r_vol=r_vol(db, regime, pick),
        delta_t=delta_t(entry),
        solid_fraction=solid_fraction(db),
        density=Param(al.value, al.key),
        base_cost_usd=sink_base,
        cost_per_cm3=sink_slope,
    )
    if fan is not None:
        price = _fan(db, fan, "unit_price", FAN_PRICE_VARIANT[fan])
        dims = [_fan(db, fan, q) for q in ("length", "width", "height")]
        sizing.update(
            base_mass_g=_fan(db, fan, "mass"),
            base_volume_cm3=Param(
                round(dims[0].value * dims[1].value * dims[2].value / 1000.0, 4),
                f"{fan} envelope ({', '.join(d.source for d in dims)})",
            ),
            base_cost_usd=Param(
                round(sink_base.value + price.value, 4),
                f"{price.source} + sink price-fit intercept",
            ),
            parasitic_power_w=_fan(db, fan, "power", "typ"),
        )
    return CoolingSizing(**sizing)


# ---------------------------------------------------------------------------
# YAML writer (comment-preserving, owned top-level fields only)
# ---------------------------------------------------------------------------


def _yaml_scalar(value: object) -> str:
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(float(value)) if isinstance(value, float) else str(value)


_SCALAR_RE = re.compile(
    r"""^[a-z_0-9]+:\s*(?:"(?:[^"\\]|\\.)*"|'[^']*'|[^#\n]*?)(\s+#[^\n]*)?\s*$"""
)


def _inline_comment(line: str) -> str:
    """The ``  # ...`` comment trailing a one-line ``key: value``, or ''."""
    m = _SCALAR_RE.match(line.rstrip("\n"))
    return m.group(1) if m and m.group(1) else ""


def _emit(key: str, value: object, line: str = "") -> str:
    """One owned field as YAML: a scalar keeps the old line's inline comment,
    a mapping becomes a block."""
    if isinstance(value, dict):
        return yaml.safe_dump({key: value}, sort_keys=False, width=100, allow_unicode=True)
    return f"{key}: {_yaml_scalar(value)}{_inline_comment(line)}\n"


def render(
    text: str, fields: dict[str, object], owned: tuple[str, ...], anchor: str = "source"
) -> str:
    """``text`` with the ``owned`` top-level fields set to ``fields``: lines
    replaced in place (block-scalar continuations included), missing fields
    inserted before the ``anchor:`` line (or appended when there is none),
    and owned fields absent from ``fields`` removed. Comments and every other
    field are kept."""
    out, seen, skipping = [], set(), False
    for line in text.splitlines(keepends=True):
        if skipping and line[:1] in (" ", "\t") and line.strip():
            continue
        skipping = False
        m = re.match(r"^([a-z_0-9]+):", line)
        key = m.group(1) if m else None
        if key in owned:
            skipping = True
            if key in fields and key not in seen:
                out.append(_emit(key, fields[key], line))
                seen.add(key)
            continue
        if key == anchor:
            out.extend(_emit(k, v) for k, v in fields.items() if k not in seen)
            seen.update(fields)
        out.append(line)
    if any(k not in seen for k in fields):  # no anchor line: append at the end
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
        out.extend(_emit(k, v) for k, v in fields.items() if k not in seen)
    return "".join(out)


def _check_or_write(path: Path, new: str, label: str, write: bool) -> int:
    text = path.read_text(encoding="utf-8")
    if new == text:
        return 0
    rel = path.relative_to(REPO_ROOT)
    if write:
        path.write_text(new, encoding="utf-8")
        print(f"wrote {rel}")
        return 0
    print(f"FAIL: {rel} differs from {label}")
    return 1


# ---------------------------------------------------------------------------
# cooling: sized cooling-solution entries
# ---------------------------------------------------------------------------

# Fields cooling_sizing_v1 owns in a cooling YAML (written or removed).
COOLING_OWNED = (
    "weight_g",
    "volume_cm3",
    "cost_usd",
    "parasitic_power_w",
    "mass_g_per_w",
    "volume_cm3_per_w",
    "cost_usd_per_w",
    "basis",
    "sizing_source",
)


def expected_cooling_fields(entry_id: str) -> dict[str, object]:
    """The owned fields a sized entry's YAML should hold."""
    sizing = cooling_sizing(entry_id)
    fields: dict[str, object] = dict(size_cooling(sizing))
    fields["basis"] = ValueBasis.ESTIMATED.value
    fields["sizing_source"] = sizing_source(sizing)
    return fields


def _paths_by_id(directory: Path) -> dict[str, Path]:
    paths = {}
    for path in sorted(directory.glob("**/*.yaml")):
        m = re.search(r"^id:\s*(\S+)", path.read_text(encoding="utf-8"), re.M)
        if m:
            paths[m.group(1)] = path
    return paths


def run_cooling(write: bool) -> int:
    """Check (or rewrite) every sized cooling YAML. Returns a process status."""
    paths = _paths_by_id(COOLING_DIR)
    status = 0
    for entry_id in SIZED_ENTRIES:
        path = paths[entry_id]
        new = render(
            path.read_text(encoding="utf-8"), expected_cooling_fields(entry_id), COOLING_OWNED
        )
        status |= _check_or_write(path, new, COOLING_SIZING, write)
    if write:  # each rewritten entry must still validate; raise if not
        for entry_id in SIZED_ENTRIES:
            load_and_validate(paths[entry_id], CoolingSolutionEntry)
    return status


# ---------------------------------------------------------------------------
# nodes: silicon_cost_v1 inputs on the process-node catalog
# ---------------------------------------------------------------------------

# Process node -> (wafer-price observation key, D0 observation key). A node
# with neither is left without silicon-cost inputs.
NODE_INPUTS: dict[str, tuple[str | None, str | None]] = {
    "tsmc_n5": (
        "tsmc_n5.wafer_price@cset_2020_ai_chips",
        "tsmc_n5.defect_density@anandtech_2020_08_25_tsmc_d0",
    ),
    "tsmc_n6": (None, "tsmc_n6.defect_density@tomshw_2020_08_24_tsmc_symposium"),
    "tsmc_n7": (
        "tsmc_n7.wafer_price@cset_2020_ai_chips",
        "tsmc_n7.defect_density@anandtech_2020_08_25_tsmc_d0",
    ),
    "tsmc_n12": ("tsmc_n12.wafer_price@cset_2020_ai_chips", None),
    "tsmc_n16": (
        "tsmc_n16.wafer_price@cset_2020_ai_chips",
        "tsmc_n16.defect_density@cadence_2016_tsmc_manufacturing_status",
    ),
    "tsmc_n28hpm": ("tsmc_n28hpm.wafer_price@cset_2020_ai_chips", None),
    "tsmc_n40": ("tsmc_n40.wafer_price@cset_2020_ai_chips", None),
    "tsmc_n65": ("tsmc_n65.wafer_price@cset_2020_ai_chips", None),
}

NODE_OWNED = (
    "wafer_cost_usd",
    "wafer_diameter_mm",
    "defect_density_per_cm2",
    "wafer_cost_source",
)


def expected_node_fields(node_id: str, db: SourceDB | None = None) -> dict[str, object]:
    """The silicon-cost input fields a node's YAML should hold."""
    db = db or source_db()
    price_key, d0_key = NODE_INPUTS[node_id]
    fields: dict[str, object] = {}
    cites = []
    if price_key:
        price = db.get(price_key)
        fields["wafer_cost_usd"] = price.value
        fields["wafer_diameter_mm"] = float(price.conditions.get("wafer_mm", 300.0))
        cites.append(f"wafer_cost_usd = {price_key} ({price.basis.value}, {price.as_of} USD)")
    else:
        cites.append("no sourced wafer price")
    if d0_key:
        d0 = db.get(d0_key)
        fields["defect_density_per_cm2"] = d0.value
        via = f", derived from {', '.join(d0.derived_from)}" if d0.derived_from else ""
        cites.append(f"defect_density_per_cm2 = {d0_key} ({d0.conditions.get('maturity')}{via})")
    else:
        cites.append("no sourced D0")
    fields["wafer_cost_source"] = "source DB (data/sources/): " + "; ".join(cites)
    return fields


def run_nodes(write: bool) -> int:
    """Check (or rewrite) the silicon-cost inputs of the mapped nodes."""
    paths = _paths_by_id(PROCESS_NODE_DIR)
    status = 0
    for node_id in NODE_INPUTS:
        path = paths[node_id]
        new = render(path.read_text(encoding="utf-8"), expected_node_fields(node_id), NODE_OWNED)
        status |= _check_or_write(path, new, "the source DB", write)
    if write:  # each rewritten node must still validate; raise if not
        for node_id in NODE_INPUTS:
            load_and_validate(paths[node_id], ProcessNodeEntry)
    return status


# ---------------------------------------------------------------------------
# products: silicon_cost_v1 applied to the compute-product catalog
# ---------------------------------------------------------------------------


def die_cost_eligible(product: ComputeProduct, nodes: dict[str, ProcessNodeEntry]) -> bool:
    """A product gets a die cost when every die is modeled one-to-one (no
    aggregated chiplets: ``num_dies == len(dies)``), states its size and node
    (#134: either can be unpublished), and sits on a node with both a sourced
    wafer price and a sourced D0."""
    return (
        bool(product.dies)
        and product.packaging.num_dies == len(product.dies)
        and all(
            d.die_size_mm2 is not None
            and d.process_node_id is not None
            and nodes[d.process_node_id].wafer_cost_usd is not None
            and nodes[d.process_node_id].defect_density_per_cm2 is not None
            for d in product.dies
        )
    )


def product_die_cost(product: ComputeProduct, nodes: dict[str, ProcessNodeEntry]) -> SourcedValue:
    """Sum of ``silicon_cost_v1`` over the product's dies."""
    parts = [die_cost(d.die_size_mm2, nodes[d.process_node_id]) for d in product.dies]
    if len(parts) == 1:
        cost = parts[0].cost_usd
    else:
        cost = SourcedValue(
            value=sum(p.cost_usd.value for p in parts),
            basis=ValueBasis.ESTIMATED,
            confidence=max((p.cost_usd.confidence for p in parts), key=_ORDER.index),
            source=" + ".join(p.cost_usd.source for p in parts),
            observations=list(dict.fromkeys(k for p in parts for k in p.cost_usd.observations)),
        )
    return cost.model_copy(update={"value": round(cost.value, 2)})


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _block_end(lines: list[str], start: int, indent: int) -> int:
    """End (exclusive) of the block whose key is ``lines[start]`` at ``indent``:
    up to the last line before the next non-blank line indented ``<= indent``.
    Blank lines inside the block stay in it; trailing ones stay outside."""
    end = start + 1
    for i in range(start + 1, len(lines)):
        if not lines[i].strip():
            continue
        if _indent(lines[i]) <= indent:
            break
        end = i + 1
    return end


def _find_key(lines: list[str], lo: int, hi: int, key: str, indent: int) -> int | None:
    pattern = re.compile(rf"^ {{{indent}}}{re.escape(key)}:(\s|$)")
    for i in range(lo, hi):
        if pattern.match(lines[i]):
            return i
    return None


def _dump_block(mapping: dict, indent: int) -> list[str]:
    text = yaml.safe_dump(mapping, sort_keys=False, width=100, allow_unicode=True)
    return [" " * indent + line for line in text.splitlines(keepends=True)]


_KEY_LINE = re.compile(r"^( *)([A-Za-z_0-9]+):(.*)$")


def _inline_value(line: str) -> str:
    """What follows ``key:`` on a key line, comments stripped ('' for a block)."""
    m = _KEY_LINE.match(line.rstrip("\n"))
    rest = m.group(3) if m else ""
    return re.sub(r"\s+#.*$", "", rest).strip()


def set_nested(text: str, path: list[str], value: object, anchor: str | None = None) -> str:
    """``text`` with the mapping entry at ``path`` set to ``value``; every
    other line (siblings, comments, blank lines) is kept.

    Only the leaf's own block is replaced. A missing level is created at the
    end of its parent block, or for a missing top-level key, before the
    ``anchor:`` line (appended when there is none).

    Block-style parents only: a parent written as a flow mapping
    (``cost: {...}``, or ``{`` on its own line) raises ValueError rather than
    risk block YAML inside a flow mapping. The result is re-parsed and must
    hold ``value`` at ``path`` with the rest of the document unchanged, or
    ValueError is raised, so a write can never emit malformed YAML.
    """
    new = _set_nested_lines(text, path, value, anchor)
    before = yaml.safe_load(text) or {}
    try:
        after = yaml.safe_load(new)
    except yaml.YAMLError as exc:
        raise ValueError(f"editing {'.'.join(path)} produced invalid YAML: {exc}") from exc
    expected = before
    node = expected
    for key in path[:-1]:
        if node.get(key) is None:  # absent, or an empty `key:` (parsed as None)
            node[key] = {}
        node = node[key]
    node[path[-1]] = value
    if after != expected:
        raise ValueError(f"editing {'.'.join(path)} changed more than the target entry")
    return new


def _not_block(path: list[str], depth: int) -> ValueError:
    return ValueError(
        f"{'.'.join(path[: depth + 1])} is not a block mapping; convert it to block style"
    )


def _set_nested_lines(text: str, path: list[str], value: object, anchor: str | None) -> str:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    lo, hi, indent = 0, len(lines), 0
    for depth, key in enumerate(path):
        i = _find_key(lines, lo, hi, key, indent)
        if i is None:
            sub: object = value
            for k in reversed(path[depth + 1 :]):
                sub = {k: sub}
            pos = hi
            if depth == 0 and anchor is not None:
                at = _find_key(lines, 0, len(lines), anchor, 0)
                pos = at if at is not None else len(lines)
            lines[pos:pos] = _dump_block({key: sub}, indent)
            return "".join(lines)
        end = _block_end(lines, i, indent)
        if depth == len(path) - 1:
            lines[i:end] = _dump_block({key: value}, indent)
            return "".join(lines)
        if _inline_value(lines[i]):
            raise _not_block(path, depth)
        body = [ln for ln in lines[i + 1 : end] if ln.strip() and not ln.lstrip().startswith("#")]
        if body and not _KEY_LINE.match(body[0].rstrip("\n")):
            raise _not_block(path, depth)
        lo, hi = i + 1, end
        indent = _indent(body[0]) if body else indent + 2
    return "".join(lines)


DIE_COST_PATH = ["swapc2", "cost", "die_cost_usd"]


def expected_die_cost(product: ComputeProduct, nodes) -> dict:
    """The ``swapc2.cost.die_cost_usd`` mapping the writer sets."""
    return product_die_cost(product, nodes).model_dump(mode="json", exclude_defaults=True)


CHIP_COST_PATH = ["swapc2", "cost", "chip_cost_usd"]


def chip_cost(die: SourcedValue, db: SourceDB | None = None) -> SourcedValue:
    """``atp_cost_v1``: a packaged, tested chip's variable cost from its die cost."""
    db = db or source_db()
    frac = db.get(ATP_FRACTION_KEY)
    return SourcedValue(
        value=round(die.value * (1 + frac.value), 2),
        basis=ValueBasis.ESTIMATED,
        confidence=_weaker(die.confidence, DataConfidence.THEORETICAL),
        source=(
            f"{ATP_COST}: die_cost_usd x (1 + ATP fraction); ATP fraction = {ATP_FRACTION_KEY} "
            f"({frac.value:g}, {frac.basis.value}, {frac.as_of}); die_cost_usd from {SILICON_COST}"
        ),
        notes="no margin or NRE; the ATP fraction is industry-wide, not per package",
        observations=[*die.observations, ATP_FRACTION_KEY],
    )


def expected_chip_cost(product: ComputeProduct, nodes) -> dict:
    """The ``swapc2.cost.chip_cost_usd`` mapping the writer sets."""
    return chip_cost(product_die_cost(product, nodes)).model_dump(
        mode="json", exclude_defaults=True
    )


def run_products(write: bool) -> int:
    """Check (or rewrite) ``swapc2.cost.die_cost_usd`` and ``chip_cost_usd`` on
    every eligible product.

    Uses the public process-node catalog only: a private PDK overlay
    (``PROCESS_NODE_DATA_DIR``) must never feed figures written into public data.
    """
    nodes = load_process_nodes(include_overlay=False)
    products = load_compute_products()
    paths = _paths_by_id(PRODUCTS_DIR)
    status = 0
    eligible = sorted(p for p, cp in products.items() if die_cost_eligible(cp, nodes))
    for product_id in eligible:
        path = paths[product_id]
        new = set_nested(
            path.read_text(encoding="utf-8"),
            DIE_COST_PATH,
            expected_die_cost(products[product_id], nodes),
            anchor="confidence",
        )
        new = set_nested(
            new,
            CHIP_COST_PATH,
            expected_chip_cost(products[product_id], nodes),
            anchor="confidence",
        )
        status |= _check_or_write(path, new, f"{SILICON_COST} / {ATP_COST}", write)
    if write:
        for product_id in eligible:
            load_and_validate(paths[product_id], ComputeProduct)
    return status


# ---------------------------------------------------------------------------
# package_size_v1 / package_mass_v1
# ---------------------------------------------------------------------------

PACKAGE_SIZE = "package_size_v3"
PACKAGE_MASS = "package_mass_v1"


@dataclass(frozen=True)
class PackageFamily:
    """The source-DB keys a package family is sized and weighed from."""

    pitch: str  # ball pitch, mm
    height: str  # total height including balls, mm
    die_edge_max: str  # the OSAT's largest die edge for the family, mm
    body_max: str  # the OSAT's largest body, mm
    interposer: bool = False


#: ``packaging.package_type`` -> family. A product is sized when its type is here.
PACKAGE_FAMILIES = {
    "fccsp": PackageFamily(
        pitch="mediatek_genio_1200.ball_pitch@mediatek_genio_1200_page",
        height="jcet_fclcsp.height.max@jcet_fccsp_brochure",
        die_edge_max="amkor_fccsp.die_edge.max@amkor_fccsp_ds577",
        body_max="amkor_fccsp.body_size.max@amkor_fccsp_ds577",
    ),
    "fcbga_lidded": PackageFamily(
        pitch="ti_am69a.ball_pitch@ti_am69a_datasheet",
        height="hailo_8.height@hailo_8_datasheet",
        die_edge_max="amkor_fcbga.die_edge.max@amkor_fcbga_ds831",
        body_max="amkor_fcbga.body_size.max@amkor_fcbga_ds831",
    ),
    "cowos_s": PackageFamily(
        pitch="ti_am69a.ball_pitch@ti_am69a_datasheet",
        height="hailo_8.height@hailo_8_datasheet",
        die_edge_max="amkor_fcbga.die_edge.max@amkor_fcbga_ds831",
        body_max="amkor_fcbga.body_size.max@amkor_fcbga_ds831",
        interposer=True,
    ),
}

#: The two TI 16 nm FCBGA SoCs whose every ball is accounted for (``observations/ic_pins.yaml``):
#: their power balls by rail, their ground balls and the current TI's reference power designs
#: rate their CPU and CORE rails for.
BALL_ANCHORS = ("ti_tda4vm", "ti_am69a")
HBM_STACK_BITS = "jedec_hbm3_stack.memory_bus_width@synopsys_2022_hbm3_bulletin"
A100 = "nvidia_ga100_package"
#: Lidded flip-chip packages with a stated mass and body, smallest first.
MASS_ANCHORS = ("amd_sfvd784", "amd_flvx1924")

#: The project owner's KPU I/O per tier (2026-12-17): every tier carries the T64 module's
#: edge set (4 camera CSI-2 4-lane ports, 1 USB 3, 1 GbE); the T128 and up add PCIe Gen4
#: lanes. A concept assumption, not a product decision.
EDGE_IO = {"csi2_dphy_rx_x4": 4, "usb3": 1, "gbe": 1}
PCIE_LANES = {"h64": 0, "t64": 0, "t128": 4, "t256": 8, "t512": 8, "t768": 16}
#: The control set every die needs: boot flash, debug, clock, reset and power, console, PMIC bus.
CONTROL_IO = ("ospi_x8", "jtag", "oscillator", "reset_and_power_control", "uart", "i2c")
#: Assumptions with no source, flagged in every value they shape.
GPIO_BALLS = 16  # general-purpose I/O to the carrier (camera triggers, interrupts, enables)
DIE_CLEARANCE_MM = 1.0  # substrate past the die edge, per side: the owner's choice (2026-12-17)


@dataclass(frozen=True)
class PinBudget:
    """A chip's balls: signals per interface group, power per rail group, and ground."""

    signals: dict[str, int]
    supply: dict[str, int]
    ground: int
    amps: float
    balls: int
    keys: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class BallRatios:
    """The TI anchors' power and ground balls as rates, each the mean of the two anchors."""

    core_per_amp: float  # CPU + CORE rail balls per amp of rated rail current
    ddr_per_bit: float  # DDR I/O supply balls per memory bit
    other: float  # every other power ball and the CAP balls, a fixed set
    ground_ratio: float  # ground balls per signal or power ball
    per_anchor: dict[str, tuple[float, float, float, float]]
    keys: tuple[str, ...]


def _signals(db: SourceDB, subject: str) -> Observation:
    (obs,) = db.find("signal_count", subject)
    return obs


def kpu_tier(product: ComputeProduct) -> str:
    """``t64`` from ``kpu_t64_...``: the tier the owner's I/O table is keyed by."""
    m = re.match(r"^kpu_([a-z]\d+)_", product.id)
    if m is None or m.group(1) not in PCIE_LANES:
        raise ValueError(f"{product.id}: not a KPU tier in PCIE_LANES")
    return m.group(1)


def ball_ratios(db: SourceDB) -> BallRatios:
    """Each TI anchor's power balls per amp (CPU + CORE rails), DDR supply balls per memory
    bit, other power balls, and ground balls per non-ground, non-reserved ball; averaged."""
    per: dict[str, tuple[float, float, float, float]] = {}
    keys: list[str] = []
    for s in BALL_ANCHORS:

        def one(quantity: str, variant: str | None) -> float:
            (obs,) = [o for o in db.find(quantity, s) if o.variant == variant]
            keys.append(obs.key)
            return obs.value

        total = one("ball_count", None)
        reserved = one("ball_count", "reserved")
        ground = one("ball_count", "ground")
        amps = one("current", "cpu_rail") + one("current", "core_rail")
        bits = one("memory_bus_width", None)
        per[s] = (
            one("ball_count", "power_core") / amps,
            one("ball_count", "power_ddr_io") / bits,
            one("ball_count", "power_other"),
            ground / (total - ground - reserved),
        )
    mean = [sum(v[i] for v in per.values()) / len(per) for i in range(4)]
    return BallRatios(*mean, per_anchor=per, keys=tuple(dict.fromkeys(keys)))


def kpu_amps(product: ComputeProduct) -> tuple[float, str]:
    """The chip's peak current: its max power at the core voltage of its top thermal profile."""
    power = product.power
    top = max(power.thermal_profiles, key=lambda p: p.tdp_watts)
    if top.vdd_v is None:
        raise ValueError(f"{product.id}: the top thermal profile {top.name} has no vdd_v")
    amps = power.max_power_watts / top.vdd_v
    return amps, (
        f"{amps:.1f} A = max_power_watts {power.max_power_watts:g} W / vdd_v {top.vdd_v:g} V "
        f"({top.name})"
    )


def pin_budget(product: ComputeProduct, db: SourceDB | None = None) -> PinBudget:
    """The balls a KPU chip needs: memory, the owner's I/O for its tier, a control set and
    GPIO as signal balls; power balls for its current, its memory bus and a fixed set; and
    ground balls in proportion to the rest, at the TI anchors' mean rates."""
    db = db or source_db()
    mem = _kpu_memory(product)
    hbm = str(getattr(mem.memory_type, "value", mem.memory_type)).startswith("hbm")
    bits = 0 if hbm else mem.memory_bus_bits
    used: list[Observation] = []

    def n(subject: str) -> int:
        obs = _signals(db, subject)
        used.append(obs)
        return int(obs.value)

    signals: dict[str, int] = {}
    if bits:
        if bits % 16:
            raise ValueError(f"{product.id}: a {bits}-bit LPDDR bus is not whole x16 channels")
        signals["memory"] = bits // 16 * n("lpddr5_x16_channel") + math.ceil(bits / 64) * n(
            "lpddr5_device"
        )
    usb3 = n("usb2_port") + n("usb3_superspeed")
    gbe = n("rgmii") + n("mdio")
    per = {"csi2_dphy_rx_x4": n("csi2_dphy_rx_x4"), "usb3": usb3, "gbe": gbe}
    signals["edge_io"] = sum(count * per[k] for k, count in EDGE_IO.items())
    lanes = PCIE_LANES[kpu_tier(product)]
    if lanes:
        signals["pcie"] = lanes * n("serdes_lane") + n("serdes_link")
    signals["control"] = sum(n(s) for s in CONTROL_IO)
    signals["gpio"] = GPIO_BALLS
    total_signals = sum(signals.values())

    r = ball_ratios(db)
    amps, amps_text = kpu_amps(product)
    supply = {"core": math.ceil(r.core_per_amp * amps), "other": math.ceil(r.other)}
    if bits:
        supply["ddr_io"] = math.ceil(r.ddr_per_bit * bits)
    total_supply = sum(supply.values())
    ground = math.ceil(r.ground_ratio * (total_signals + total_supply))
    balls = total_signals + total_supply + ground

    memory_text = (
        f"memory {bits} bits = {bits // 16} x16 channels x lpddr5_x16_channel + "
        f"{math.ceil(bits / 64)} devices x lpddr5_device"
        if bits
        else "memory: HBM on the interposer, no balls"
    )
    anchors = "; ".join(
        f"{s} {c:.3f}/A, {d:.4f}/bit, {o:g}, {g:.4f}" for s, (c, d, o, g) in r.per_anchor.items()
    )
    text = (
        f"balls = {total_signals} signal + {total_supply} power + {ground} ground = {balls}. "
        f"Signals: {memory_text}; edge I/O {EDGE_IO}; PCIe Gen4 x{lanes}; control "
        f"{', '.join(CONTROL_IO)}; {GPIO_BALLS} GPIO (assumed). Power: core "
        f"{r.core_per_amp:.3f}/A x {amps_text} = {supply['core']}"
        + (f", DDR I/O {r.ddr_per_bit:.4f}/bit x {bits} = {supply['ddr_io']}" if bits else "")
        + f", other {supply['other']}. Ground {r.ground_ratio:.4f} x (signal + power). "
        f"Rates are the mean of {anchors} (core per amp of TI's rated CPU + CORE rail "
        f"current, DDR per bit, other, ground ratio)"
    )
    keys = tuple(dict.fromkeys([o.key for o in used] + list(r.keys)))
    return PinBudget(signals, supply, ground, amps, balls, keys, text)


def _kpu_memory(product: ComputeProduct):
    """The memory of the product's single die's first block that declares one."""
    for block in product.dies[0].blocks:
        mem = getattr(block, "memory", None)
        if mem is not None and getattr(mem, "memory_bus_bits", None):
            return mem
    raise ValueError(f"{product.id}: no block states a memory bus width")


def _a100_ratios(db: SourceDB) -> tuple[Param, Param]:
    """Interposer area per HBM stack site and substrate edge / interposer edge, from A100."""
    die = db.get(f"{A100}.area.die@nvidia_2020_ampere_in_depth")
    stacks = db.get(f"{A100}.hbm_stacks@nvidia_2020_ampere_in_depth")
    interposer = db.get(f"{A100}.area.interposer@techsearch_imaps_2025_hpc_packaging")
    body = db.get(f"{A100}.body_size@techsearch_imaps_2025_hpc_packaging")
    per_stack = (interposer.value - die.value) / stacks.value
    edge_ratio = body.value / math.sqrt(interposer.value)
    return (
        Param(
            round(per_stack, 2),
            f"({interposer.key} - {die.key}) / {stacks.key}",
            (interposer.key, die.key, stacks.key),
        ),
        Param(
            round(edge_ratio, 4), f"{body.key} / sqrt({interposer.key})", (body.key, interposer.key)
        ),
    )


@dataclass(frozen=True)
class PackageSize:
    dims: SourcedDimensions
    balls: int
    interposer_mm2: float | None


def package_size(product: ComputeProduct, db: SourceDB | None = None) -> PackageSize:
    """``package_size_v3``: a square body for the product's ``packaging.package_type``.

    Balls: the pin budget (``pin_budget``). Body edge: the full array that holds them,
    ``(n + 1) x pitch`` with ``n = ceil(sqrt(balls))``, rounded to the mm (Amkor's
    full-array table; it reproduces both TI bodies), and at least the die plus
    ``DIE_CLEARANCE_MM`` a side. A 2.5D package is at least the interposer (die + A100's
    area per HBM site) scaled by A100's substrate / interposer edge ratio. Raises when the
    die or the body is past the family's OSAT limit.
    """
    db = db or source_db()
    family = PACKAGE_FAMILIES[product.packaging.package_type]
    (die,) = product.dies
    die_edge_max = db.get(family.die_edge_max)
    keys = [family.die_edge_max, family.body_max, family.pitch, family.height]
    if math.sqrt(die.die_size_mm2) > die_edge_max.value:
        raise ValueError(
            f"{product.id}: a {die.die_size_mm2} mm2 die is past {die_edge_max.key} "
            f"({die_edge_max.value:g} mm)"
        )
    mem = _kpu_memory(product)
    hbm = str(getattr(mem.memory_type, "value", mem.memory_type)).startswith("hbm")
    budget = pin_budget(product, db)
    balls = budget.balls
    keys.extend(budget.keys)
    n = math.ceil(math.sqrt(balls))
    pitch = db.get(family.pitch)
    edge = math.floor((n + 1) * pitch.value + 0.5)
    parts = [
        f"{budget.text}; full array n = {n}, edge = (n + 1) x {pitch.value:g} mm ({pitch.key})"
    ]
    die_min = math.ceil(math.sqrt(die.die_size_mm2) + 2 * DIE_CLEARANCE_MM)
    if not family.interposer and die_min > edge:
        edge = die_min
        parts.append(f"die-limited: edge = ceil(die edge + 2 x {DIE_CLEARANCE_MM:g} mm) = {edge}")
    interposer = None
    if family.interposer:
        if not hbm:
            raise ValueError(f"{product.id}: a 2.5D package is modeled only for HBM memory")
        stack_bits = db.get(HBM_STACK_BITS)
        stacks = math.ceil(mem.memory_bus_bits / stack_bits.value)
        per_stack, ratio = _a100_ratios(db)
        keys.extend([HBM_STACK_BITS, *per_stack.keys, *ratio.keys])
        interposer = die.die_size_mm2 + stacks * per_stack.value
        edge = max(edge, math.ceil(math.sqrt(interposer) * ratio.value))
        parts.append(
            f"interposer = die + {stacks} HBM stacks ({mem.memory_bus_bits} bits / "
            f"{stack_bits.key}) x {per_stack.value:g} mm2 ({per_stack.source}) = "
            f"{interposer:.1f} mm2; edge >= sqrt(interposer) x {ratio.value:g} ({ratio.source})"
        )
    body_max = db.get(family.body_max)
    if edge > body_max.value:
        raise ValueError(f"{product.id}: a {edge} mm body is past {body_max.key}")
    height = db.get(family.height)
    parts.append(f"height = {height.key}")
    dims = SourcedDimensions(
        length_mm=float(edge),
        width_mm=float(edge),
        height_mm=height.value,
        basis=ValueBasis.ESTIMATED,
        confidence=DataConfidence.THEORETICAL,
        source=f"{PACKAGE_SIZE} ({product.packaging.package_type}): " + "; ".join(parts),
        notes=(
            "square full-array body; the package family (2026-12-16), the I/O per tier and "
            f"the {DIE_CLEARANCE_MM:g} mm die clearance (2026-12-17) are the project owner's "
            f"choices; a pin budget, not a pinout: the {GPIO_BALLS} GPIO are an unsourced "
            "assumption"
        ),
        observations=list(dict.fromkeys(keys)),
    )
    return PackageSize(dims=dims, balls=balls, interposer_mm2=interposer)


def mass_anchors(db: SourceDB) -> list[tuple[float, float, str]]:
    """(body edge mm, areal mass g / mm2, keys) for each lidded mass anchor."""
    out = []
    for s in MASS_ANCHORS:
        (mass,) = [o for o in db.find("mass", s) if o.variant is None]
        (body,) = db.find("body_size", s)
        out.append((body.value, mass.value / body.value**2, f"{mass.key} / {body.key}^2"))
    return out


def mass_anchor_keys(db: SourceDB) -> list[str]:
    """The mass and body observations of the lidded mass anchors."""
    out = []
    for s in MASS_ANCHORS:
        out += [o.key for o in db.find("mass", s) if o.variant is None]
        out += [o.key for o in db.find("body_size", s)]
    return out


def package_mass(product: ComputeProduct, size: SourcedDimensions, db=None) -> SourcedValue:
    """``package_mass_v1``: body area x areal mass of an AMD package with a stated mass.

    Lidded FCBGA and 2.5D: the areal mass interpolated in body edge between the two
    lidded anchors (23 and 45 mm), held at the end values outside them. fcCSP: the
    23 mm anchor without its heat sink, as no fcCSP mass is sourced.
    """
    db = db or source_db()
    ptype = product.packaging.package_type
    area = size.length_mm * size.width_mm
    (e0, d0, k0), (e1, d1, k1) = mass_anchors(db)
    if ptype == "fccsp":
        (total,) = [o for o in db.find("mass", MASS_ANCHORS[0]) if o.variant is None]
        sink = db.get(f"{MASS_ANCHORS[0]}.mass.heat_sink@amd_pk1228_mdds_sfvd784")
        density = (total.value - sink.value) / e0**2
        how = f"({total.key} - {sink.key}) / ({e0:g} mm)^2, a bare 23 mm FCBGA as the fcCSP proxy"
        (body,) = db.find("body_size", MASS_ANCHORS[0])
        keys = [total.key, sink.key, body.key]
    else:
        t = min(max((size.length_mm - e0) / (e1 - e0), 0.0), 1.0)
        density = d0 + t * (d1 - d0)
        how = f"interpolated at {size.length_mm:g} mm between {k0} ({e0:g} mm) and {k1} ({e1:g} mm)"
        keys = mass_anchor_keys(db)
    return SourcedValue(
        value=round(area * density, 2),
        basis=ValueBasis.ESTIMATED,
        confidence=DataConfidence.THEORETICAL,
        source=(
            f"{PACKAGE_MASS}: body {area:g} mm2 x {density:.5f} g/mm2, {how}; "
            f"body from {PACKAGE_SIZE}"
        ),
        notes="package without the cooling solution; AMD's lids are copper",
        observations=keys,
    )


SIZE_PATH = ["swapc2", "size", "dimensions_mm"]
MASS_PATH = ["swapc2", "weight", "mass_g"]


def _has_memory_bus(product: ComputeProduct) -> bool:
    """Some block of the product's first die states a DRAM bus (``_kpu_memory`` finds one)."""
    return any(
        getattr(getattr(block, "memory", None), "memory_bus_bits", None)
        for block in product.dies[0].blocks
    )


def package_eligible(product: ComputeProduct) -> bool:
    """A sized package family, one die of a stated size, and a DRAM bus: the pin budget
    and the package size are sized from it, so a KPU with no DRAM (``memory_controllers:
    0``) is not estimated."""
    return (
        product.packaging is not None
        and product.packaging.package_type in PACKAGE_FAMILIES
        and len(product.dies) == 1
        and product.dies[0].die_size_mm2 is not None
        and _has_memory_bus(product)
    )


def run_packages(write: bool) -> int:
    """Check (or rewrite) ``swapc2.size.dimensions_mm`` and ``swapc2.weight.mass_g`` on
    every product whose ``packaging.package_type`` is a sized family."""
    products = load_compute_products()
    paths = _paths_by_id(PRODUCTS_DIR)
    status = 0
    eligible = sorted(p for p, cp in products.items() if package_eligible(cp))
    for product_id in eligible:
        product = products[product_id]
        size = package_size(product).dims
        values = (
            (SIZE_PATH, size.model_dump(mode="json", exclude_defaults=True)),
            (MASS_PATH, package_mass(product, size).model_dump(mode="json", exclude_defaults=True)),
        )
        new = paths[product_id].read_text(encoding="utf-8")
        # Twice: a pass that creates a parent block (``size:``) dumps the leaf at the
        # parent's indent, and so wraps it differently from a pass that replaces it.
        for _ in range(2):
            for path, value in values:
                new = set_nested(new, path, value, anchor="confidence")
        status |= _check_or_write(paths[product_id], new, f"{PACKAGE_SIZE} / {PACKAGE_MASS}", write)
    if write:
        for product_id in eligible:
            load_and_validate(paths[product_id], ComputeProduct)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, help_text in (
        ("cooling", "per-W sizing of the cooling catalog"),
        ("nodes", "silicon-cost inputs on the process-node catalog"),
        ("products", "die cost on the compute-product catalog"),
        ("packages", "package size and mass on the compute-product catalog"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        mode = cmd.add_mutually_exclusive_group(required=True)
        mode.add_argument("--check", action="store_true")
        mode.add_argument("--write", action="store_true")
    sil = sub.add_parser("silicon", help="variable cost of one good die")
    sil.add_argument("die_mm2", type=float)
    sil.add_argument("process_node_id")
    args = parser.parse_args(argv)

    if args.cmd == "cooling":
        return run_cooling(write=args.write)
    if args.cmd == "nodes":
        return run_nodes(write=args.write)
    if args.cmd == "products":
        return run_products(write=args.write)
    if args.cmd == "packages":
        return run_packages(write=args.write)
    node = load_process_nodes()[args.process_node_id]
    cost = die_cost(args.die_mm2, node)
    print(
        f"{args.die_mm2} mm^2 on {node.id}: {cost.gross_dies} gross dies, "
        f"yield {cost.yield_fraction:.3f}, ${cost.cost_usd.value:,.2f} per good die"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
