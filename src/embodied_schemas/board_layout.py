"""Board layout: PCB spec, parts list and part placement of a module or board.

A ``ComputeProduct`` of kind ``module``, ``board`` or ``system`` can carry a
``BoardLayout`` (branes-ai/embodied-ai-schemas#121, for the compute module SWaP
estimator tracked in branes-ai/graphs#360). It has three parts, each
optional:

- ``pcb``: the bare board. Outline, thickness, layer count, copper, material,
  mounting holes and keep-outs. Board mass is derived from these when it is
  not stated.
- ``components``: the parts list. Board components (``BoardComponentEntry``
  ids) with counts. Silicon and sub-modules stay in the product's
  ``contains``.
- ``placements``: where parts sit. A placement puts one instance of a listed
  board component, of a contained product, or of the product's own die (as
  its package; Jetson modules carry their SoC as ``dies``, not ``contains``)
  on a side of the board, or puts a group of identical parts
  (``quantity`` > 1, e.g. 120 decoupling capacitors) in a rectangular region.

The parts list and the placements are separate on purpose. A module can state
what it is made of before anyone knows where each part sits (a concept
module, or an incumbent whose layout is not public), and a placement can be
``illustrative`` (approximate, from photos or drawings) or ``exact`` (from
the layout files).

Coordinates are in mm, viewed from the top side, with the origin at the
outline's lower-left corner: x along the length, y along the width. A part on
the bottom side uses the same top-view coordinates (not mirrored). A
placement's (x, y) is the center of the part's body; ``rotation_deg`` turns it
counter-clockwise about that center.

Checks that need only the product (ids unique, placed parts listed, centers
inside the outline) run on validation. Checks that need part dimensions from
the catalog (body inside the outline, overlap on a side, keep-out heights) run
in ``check_board_layout``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, model_validator

from embodied_schemas.swapc2 import SourcedDimensions, SourcedValue

if TYPE_CHECKING:
    from embodied_schemas.board_component import BoardComponentEntry
    from embodied_schemas.compute_product import ComputeProduct


class BoardSide(str, Enum):
    """Side of the board a part is mounted on."""

    TOP = "top"
    BOTTOM = "bottom"


class PlacementFidelity(str, Enum):
    """How well a placement reflects the real board.

    EXACT:        from the layout files or a dimensioned drawing.
    ILLUSTRATIVE: approximate, from photos, renders or a generated layout.
                  Overlap and keep-out findings are warnings, not errors.
    """

    EXACT = "exact"
    ILLUSTRATIVE = "illustrative"


class BoardMaterial(str, Enum):
    """Board laminate."""

    FR4 = "fr4"
    FR4_HIGH_TG = "fr4_high_tg"
    POLYIMIDE = "polyimide"  # flex
    RIGID_FLEX = "rigid_flex"
    OTHER = "other"


class MountingHole(BaseModel):
    """A mounting hole, by center and drill diameter."""

    x_mm: float
    y_mm: float
    diameter_mm: float = Field(..., gt=0)

    model_config = {"extra": "forbid"}


class KeepOut(BaseModel):
    """A rectangular region on one side (or both) where parts are limited.

    ``max_height_mm`` None means no parts at all; a value allows parts up to
    that height (e.g. under a heat spreader or a mating board)."""

    side: BoardSide | None = Field(default=None, description="None = both sides")
    x_mm: float = Field(..., description="Lower-left corner")
    y_mm: float = Field(..., description="Lower-left corner")
    length_mm: float = Field(..., gt=0)
    width_mm: float = Field(..., gt=0)
    max_height_mm: float | None = Field(default=None, ge=0)
    reason: str = ""

    model_config = {"extra": "forbid"}


def _check_sv(sv: SourcedValue | None, name: str, *, integer: bool = False) -> None:
    if sv is None:
        return
    if not sv.value > 0:
        raise ValueError(f"{name} must be > 0, got {sv.value}")
    if integer and sv.value != int(sv.value):
        raise ValueError(f"{name} must be a whole number, got {sv.value}")


class PCBSpec(BaseModel):
    """The bare board. ``outline_mm`` is length x width x finished thickness.
    Mounting holes and keep-outs are geometry from the same drawing as the
    outline and share its provenance."""

    outline_mm: SourcedDimensions = Field(
        ..., description="Rectangular outline L x W, and finished thickness as height"
    )
    layers: SourcedValue | None = Field(default=None, description="Copper layer count")
    copper_oz_outer: SourcedValue | None = Field(
        default=None, description="Finished copper weight of the outer layers, oz/ft^2"
    )
    copper_oz_inner: SourcedValue | None = Field(
        default=None, description="Copper weight of the inner layers, oz/ft^2"
    )
    material: BoardMaterial | None = None
    hdi: bool | None = Field(default=None, description="HDI build-up (microvias)")
    mass_g: SourcedValue | None = Field(
        default=None, description="Bare-board mass, when stated or measured"
    )
    mounting_holes: list[MountingHole] = Field(default_factory=list)
    keep_outs: list[KeepOut] = Field(default_factory=list)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _figures(self) -> PCBSpec:
        _check_sv(self.layers, "layers", integer=True)
        _check_sv(self.copper_oz_outer, "copper_oz_outer")
        _check_sv(self.copper_oz_inner, "copper_oz_inner")
        _check_sv(self.mass_g, "mass_g")
        return self

    @model_validator(mode="after")
    def _geometry_inside(self) -> PCBSpec:
        length, width = self.outline_mm.length_mm, self.outline_mm.width_mm
        for h in self.mounting_holes:
            r, tol = h.diameter_mm / 2, 1e-6  # tolerance: a tangent hole is inside
            if not (r - tol <= h.x_mm <= length - r + tol and r - tol <= h.y_mm <= width - r + tol):
                raise ValueError(
                    f"mounting hole at ({h.x_mm}, {h.y_mm}), diameter {h.diameter_mm}, "
                    f"extends outside the outline"
                )
        for k in self.keep_outs:
            if (
                k.x_mm < 0
                or k.y_mm < 0
                or k.x_mm + k.length_mm > length
                or k.y_mm + k.width_mm > width
            ):
                raise ValueError(f"keep-out at ({k.x_mm}, {k.y_mm}) extends outside the outline")
        return self


class BoardComponentRef(BaseModel):
    """A board component on the parts list, with how many the board carries."""

    component_id: str = Field(..., description="BoardComponentEntry id")
    count: int = Field(1, gt=0)
    role: str | None = Field(default=None, description="e.g. 'main memory', 'carrier connector'")
    notes: str = ""

    model_config = {"extra": "forbid"}


class Placement(BaseModel):
    """One placed part, or a group of identical parts in a region.

    Exactly one target is set: ``component_id`` (a board component on the
    parts list), ``product_id`` (a product in ``contains``, such as the SoC of
    a SECO module), or ``die_id`` (one of the product's own ``dies``, placed
    as its package). ``quantity`` > 1 places that many parts in ``region_mm``
    (L x W, centered at x, y). A single component takes its body from the
    catalog. A die takes it from ``body_mm``, since the package size is not
    otherwise in the schema; a product takes it from ``body_mm`` when given
    (e.g. measured from the board's CAD), else from its own SWaP-C² size."""

    instance_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$", description="e.g. 'U1', 'J3'")
    component_id: str | None = None
    product_id: str | None = None
    die_id: str | None = Field(
        default=None, description="One of the product's own dies, as its package"
    )
    body_mm: SourcedDimensions | None = Field(
        default=None, description="Package body L x W x H of a placed die or product"
    )
    side: BoardSide = BoardSide.TOP
    x_mm: float
    y_mm: float
    rotation_deg: float = Field(0.0, ge=0, lt=360)
    quantity: int = Field(1, gt=0)
    region_mm: tuple[float, float] | None = Field(
        default=None, description="Region L x W for a group (quantity > 1)"
    )
    fidelity: PlacementFidelity = PlacementFidelity.ILLUSTRATIVE
    overhangs_edge: bool = Field(
        False,
        description="Body intentionally extends past the outline (edge-mount USB / power "
        "connectors); the outline check skips it. The center must still be on the board.",
    )
    notes: str = ""

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _shape(self) -> Placement:
        targets = [t for t in (self.component_id, self.product_id, self.die_id) if t is not None]
        if len(targets) != 1:
            raise ValueError(
                f"{self.instance_id}: set exactly one of component_id, product_id and die_id"
            )
        if self.body_mm is not None and self.component_id is not None:
            raise ValueError(
                f"{self.instance_id}: body_mm is for a placed die or product; a component "
                f"takes its body from the catalog"
            )
        if self.quantity > 1 and self.region_mm is None:
            raise ValueError(f"{self.instance_id}: a group (quantity > 1) needs region_mm")
        if self.quantity == 1 and self.region_mm is not None:
            raise ValueError(
                f"{self.instance_id}: region_mm is for groups; a single part takes its "
                f"footprint from the catalog"
            )
        if self.region_mm is not None and not (self.region_mm[0] > 0 and self.region_mm[1] > 0):
            raise ValueError(f"{self.instance_id}: region_mm must be positive")
        return self

    @property
    def ref_id(self) -> str:
        """The placed component, product or die id."""
        return self.component_id or self.product_id or self.die_id  # type: ignore[return-value]


class BoardLayout(BaseModel):
    """PCB, parts list and placements of a module / board (see module doc)."""

    pcb: PCBSpec | None = None
    components: list[BoardComponentRef] = Field(default_factory=list)
    placements: list[Placement] = Field(default_factory=list)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _consistent(self) -> BoardLayout:
        listed: Counter[str] = Counter()
        for ref in self.components:
            if ref.component_id in listed:
                raise ValueError(f"component {ref.component_id!r} is listed twice")
            listed[ref.component_id] = ref.count

        ids = [p.instance_id for p in self.placements]
        dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
        if dupes:
            raise ValueError(f"placement instance_id used more than once: {dupes}")

        placed: Counter[str] = Counter()
        for p in self.placements:
            if p.component_id is None:
                continue
            if p.component_id not in listed:
                raise ValueError(
                    f"{p.instance_id}: component {p.component_id!r} is not on the parts list"
                )
            placed[p.component_id] += p.quantity
        for cid, n in placed.items():
            if n > listed[cid]:
                raise ValueError(f"{n} of {cid!r} placed, but the parts list has {listed[cid]}")

        if self.placements and self.pcb is None:
            raise ValueError("placements need a pcb outline")
        if self.pcb is not None:
            length, width = self.pcb.outline_mm.length_mm, self.pcb.outline_mm.width_mm
            for p in self.placements:
                if not (0 <= p.x_mm <= length and 0 <= p.y_mm <= width):
                    raise ValueError(
                        f"{p.instance_id}: center ({p.x_mm}, {p.y_mm}) is outside the outline"
                    )
        return self


# ---------------------------------------------------------------------------
# Catalog-level checks (need part dimensions)
# ---------------------------------------------------------------------------

_Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


def _body_rect(p: Placement, length: float, width: float) -> _Rect:
    """Axis-aligned bounding box of a body L x W centered at the placement and
    rotated by ``rotation_deg``."""
    a = math.radians(p.rotation_deg)
    c, s = abs(math.cos(a)), abs(math.sin(a))
    half_x = (length * c + width * s) / 2
    half_y = (length * s + width * c) / 2
    return (p.x_mm - half_x, p.y_mm - half_y, p.x_mm + half_x, p.y_mm + half_y)


def _overlap(a: _Rect, b: _Rect, tol: float = 1e-6) -> bool:
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol


_Corners = list[tuple[float, float]]


def _body_corners(p: Placement, length: float, width: float) -> _Corners:
    """Corners of a body L x W centered at the placement, rotated by
    ``rotation_deg`` counter-clockwise."""
    a = math.radians(p.rotation_deg)
    c, s = math.cos(a), math.sin(a)
    out = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        hx, hy = dx * length / 2, dy * width / 2
        out.append((p.x_mm + hx * c - hy * s, p.y_mm + hx * s + hy * c))
    return out


def _rect_corners(r: _Rect) -> _Corners:
    return [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]


def _polygons_overlap(a: _Corners, b: _Corners, tol: float = 1e-6) -> bool:
    """Separating-axis test for two convex quadrilaterals. Touching edges do
    not count as overlap."""
    for poly in (a, b):
        for i in range(len(poly)):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % len(poly)]
            nx, ny = y0 - y1, x1 - x0
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            scale = math.hypot(nx, ny) or 1.0
            if max(pa) <= min(pb) + tol * scale or max(pb) <= min(pa) + tol * scale:
                return False
    return True


def _placement_extent(
    p: Placement,
    components: Mapping[str, BoardComponentEntry],
    products: Mapping[str, ComputeProduct],
) -> tuple[float, float, float | None] | None:
    """Footprint L x W and height of a placement, or None when the footprint is
    unknown or the part takes no board area (package-on-package memory). A
    group's footprint is its region; its height is the part's."""
    dims = None
    if p.die_id is not None:
        dims = p.body_mm
    elif p.component_id is not None:
        comp = components.get(p.component_id)
        if comp is not None and comp.memory is not None and comp.memory.package_on_package:
            return None
        if comp is not None:
            dims = comp.dimensions_mm
    elif p.body_mm is not None:
        dims = p.body_mm
    else:
        product = products.get(p.product_id)  # type: ignore[arg-type]
        if product is not None and product.swapc2 is not None and product.swapc2.size is not None:
            dims = product.swapc2.size.dimensions_mm
    height = dims.height_mm if dims is not None else None
    if p.region_mm is not None:
        return (p.region_mm[0], p.region_mm[1], height)
    if dims is None:
        return None
    return (dims.length_mm, dims.width_mm, height)


def check_board_layout(
    products: Mapping[str, ComputeProduct],
    components: Mapping[str, BoardComponentEntry],
) -> tuple[list[str], list[str]]:
    """Catalog-level board checks. Returns ``(errors, warnings)``.

    Errors: a parts-list id that is not a board component; a placed product
    not in ``contains`` (or placed more times than its count); and, for
    ``exact`` placements, a body outside the outline, an overlap with another
    part on the same side, or a part taller than a keep-out allows. The same
    geometry findings are warnings when either placement involved is
    ``illustrative``. Parts with unknown dimensions are skipped (a gap, not
    an error)."""
    errors: list[str] = []
    warnings: list[str] = []

    for pid, product in products.items():
        board = getattr(product, "board", None)
        if board is None:
            continue

        for ref in board.components:
            if ref.component_id not in components:
                errors.append(f"{pid}: component {ref.component_id!r} is not a board component")

        contained: Counter[str] = Counter()
        for r in product.contains:
            contained[r.id] += r.count
        placed_products: Counter[str] = Counter()
        for p in board.placements:
            if p.product_id is None:
                continue
            if p.product_id not in contained:
                errors.append(f"{pid}: {p.instance_id} places {p.product_id!r}, not in contains")
            placed_products[p.product_id] += p.quantity
        for ref_id, n in placed_products.items():
            if ref_id in contained and n > contained[ref_id]:
                errors.append(
                    f"{pid}: {n} of {ref_id!r} placed, but contains has {contained[ref_id]}"
                )

        if board.pcb is None:
            continue
        length, width = board.pcb.outline_mm.length_mm, board.pcb.outline_mm.width_mm
        rects: list[tuple[Placement, _Rect, _Corners]] = []
        for p in board.placements:
            extent = _placement_extent(p, components, products)
            if extent is None:
                continue
            rect = _body_rect(p, extent[0], extent[1])
            corners = _body_corners(p, extent[0], extent[1])
            rects.append((p, rect, corners))
            sink = warnings if p.fidelity is PlacementFidelity.ILLUSTRATIVE else errors
            tol = 1e-6
            outside = rect[0] < -tol or rect[1] < -tol or rect[2] > length + tol
            outside = outside or rect[3] > width + tol
            if outside and not p.overhangs_edge:
                sink.append(f"{pid}: {p.instance_id} extends outside the outline")
            for k in board.pcb.keep_outs:
                if k.side is not None and k.side != p.side:
                    continue
                k_rect = (k.x_mm, k.y_mm, k.x_mm + k.length_mm, k.y_mm + k.width_mm)
                if not _overlap(rect, k_rect) or not _polygons_overlap(
                    corners, _rect_corners(k_rect)
                ):
                    continue
                if k.max_height_mm is None:
                    sink.append(f"{pid}: {p.instance_id} is inside a no-parts keep-out")
                elif extent[2] is not None and extent[2] > k.max_height_mm:
                    sink.append(
                        f"{pid}: {p.instance_id} is {extent[2]} mm tall in a keep-out "
                        f"limited to {k.max_height_mm} mm"
                    )

        for i, (a, ra, ca) in enumerate(rects):
            for b, rb, cb in rects[i + 1 :]:
                # Bounding boxes reject quickly; the rotated bodies decide.
                if a.side != b.side or not _overlap(ra, rb) or not _polygons_overlap(ca, cb):
                    continue
                exact = (
                    a.fidelity is PlacementFidelity.EXACT and b.fidelity is PlacementFidelity.EXACT
                )
                (errors if exact else warnings).append(
                    f"{pid}: {a.instance_id} and {b.instance_id} overlap on the {a.side.value} side"
                )
    return errors, warnings
