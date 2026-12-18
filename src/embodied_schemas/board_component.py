"""Board-component schemas: the parts on a compute module's PCB.

A compute module is more than its SoC: DRAM and flash packages, power
conversion (PMICs, regulators, inductors), passives, oscillators, PHYs,
connectors, shields and thermal-interface parts all add mass, board area,
power and cost. ``BoardComponentEntry`` describes one such part so that a
module's size, weight, power and BOM cost can be rolled up from its parts
(branes-ai/embodied-ai-schemas#120, for the compute module SWaP estimator
tracked in branes-ai/graphs#360).

An entry is either a **specific part** (``part_number`` set, figures from its
datasheet or distributor listing) or a **generic part** (``part_number``
unset), such as a JEDEC package outline or a 0402 capacitor, whose figures
come from a standard or a representative datasheet. Quantities on a module
come from the module (its ``contains`` / placement), never from the entry:
an entry is one part.

Quantities that can be measured or estimated (dimensions, mass, cost,
power, mated height, converter efficiency) are ``SourcedValue`` (or
``SourcedDimensions``), so an estimate never reads as a datasheet fact.
Attributes fixed by the part number itself (pin count, positions, pitch,
memory capacity and bus width, input voltage range) are plain values; the
entry's ``source`` covers them. A figure no source states stays unset;
consumers report roll-ups over unset figures as lower bounds.

Category-specific detail lives in optional sub-specs, each allowed only on
the categories it describes:

- ``memory``: DRAM and flash devices (technology, capacity, bus width).
- ``connector``: connectors (kind, pitch, mated height, mating parts).
- ``converter``: PMICs and regulators (input range, rails, efficiency).
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from embodied_schemas.availability import DatedEvent
from embodied_schemas.dram_power import DramPowerSpec
from embodied_schemas.gpu import MemoryType
from embodied_schemas.swapc2 import CostSpec, SourcedDimensions, SourcedValue


class BoardComponentCategory(str, Enum):
    """What role a part plays on the board.

    DRAM:              main-memory device (LPDDR4X / LPDDR5 / LPDDR5X ...).
    FLASH:             non-volatile storage (eMMC, UFS, NOR, NAND).
    PMIC:              multi-rail power-management IC.
    REGULATOR:         single-rail converter or LDO.
    INDUCTOR:          power inductor of a switching converter.
    PASSIVE:           one capacitor / resistor / ferrite size; the module
                       states how many.
    OSCILLATOR:        crystal or oscillator.
    PHY:               interface PHY / transceiver (Ethernet, CAN, USB hub).
    CONNECTOR:         board-to-board, edge-card, wire-to-board, FPC, coax.
    SHIELD:            EMI shield can or frame.
    THERMAL_INTERFACE: pad, paste, gap filler, thermal transfer plate.
    MOUNTING:          standoff, screw, stiffener, bracket.
    OTHER:             anything else (EEPROM, level shifter, LED, ...).
    """

    DRAM = "dram"
    FLASH = "flash"
    PMIC = "pmic"
    REGULATOR = "regulator"
    INDUCTOR = "inductor"
    PASSIVE = "passive"
    OSCILLATOR = "oscillator"
    PHY = "phy"
    CONNECTOR = "connector"
    SHIELD = "shield"
    THERMAL_INTERFACE = "thermal_interface"
    MOUNTING = "mounting"
    OTHER = "other"


class MountKind(str, Enum):
    """How the part attaches to the board."""

    SMT = "smt"
    THROUGH_HOLE = "through_hole"
    PRESS_FIT = "press_fit"
    MECHANICAL = "mechanical"  # screwed, clipped or bonded (shields, standoffs, plates)


class FlashType(str, Enum):
    """Non-volatile storage technologies."""

    EMMC = "emmc"
    UFS = "ufs"
    NOR = "nor"
    NAND = "nand"


class ConnectorKind(str, Enum):
    """Connector families, by what they join."""

    BOARD_TO_BOARD = "board_to_board"  # mezzanine / stacking pair
    EDGE_CARD = "edge_card"  # socket for a module's gold fingers (SO-DIMM, M.2, MXM)
    WIRE_TO_BOARD = "wire_to_board"
    FPC = "fpc"  # flex-cable connector (camera, display)
    COAXIAL = "coaxial"  # RF (U.FL, MHF4, SMA)
    IO = "io"  # external I/O (USB, RJ45, HDMI)


def _check_positive(sv: SourcedValue | None, name: str) -> None:
    if sv is not None and not sv.value > 0:
        raise ValueError(f"{name} must be > 0, got {sv.value}")


class MemoryDeviceSpec(BaseModel):
    """A DRAM or flash device. Exactly one of ``dram_type`` and
    ``flash_type`` is set, matching the entry's category."""

    dram_type: MemoryType | None = None
    flash_type: FlashType | None = None
    capacity_gbit: float | None = Field(default=None, gt=0, description="Device capacity in Gbit")
    bus_width_bits: int | None = Field(
        default=None, gt=0, description="Data bus width of the package (e.g. 32 or 64 for LPDDR)"
    )
    channels: int | None = Field(
        default=None, gt=0, description="Independent channels in the package"
    )
    max_data_rate_mtps: float | None = Field(
        default=None, gt=0, description="Maximum data rate per pin, MT/s"
    )
    package_on_package: bool = Field(
        False, description="Stacked on the SoC (PoP): adds height and mass, no board area"
    )
    available_since: DatedEvent | None = Field(
        default=None,
        description="When parts of this type and speed grade were first shipping; the "
        "prevailing-node rule (availability.py) dates the interface by it",
    )
    dies: int | None = Field(default=None, gt=0, description="DRAM dies in the package")
    ranks: int | None = Field(default=None, gt=0, description="Ranks per channel")
    power: DramPowerSpec | None = Field(
        default=None, description="Rail voltages and per-die IDD currents (DRAM only; graphs#373)"
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _one_technology(self) -> MemoryDeviceSpec:
        if (self.dram_type is None) == (self.flash_type is None):
            raise ValueError("memory: set exactly one of dram_type and flash_type")
        if self.dram_type is None and (self.power or self.dies or self.ranks):
            raise ValueError("memory: dies, ranks and power are DRAM fields")
        return self


class ConnectorSpec(BaseModel):
    """Connector-specific facts. ``mates_with`` names the catalog ids of the
    mating parts, so a module and its carrier can be checked for a pair."""

    kind: ConnectorKind
    positions: int | None = Field(default=None, gt=0, description="Contact positions (pins)")
    pitch_mm: float | None = Field(default=None, gt=0)
    rows: int | None = Field(default=None, gt=0)
    mated_height_mm: SourcedValue | None = Field(
        default=None,
        description="Board-to-board spacing when mated (stacking connectors), "
        "or seated height above the board",
    )
    mates_with: list[str] = Field(
        default_factory=list, description="Catalog ids of mating board components"
    )

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _positive(self) -> ConnectorSpec:
        _check_positive(self.mated_height_mm, "mated_height_mm")
        return self


class ConverterSpec(BaseModel):
    """Power-conversion facts of a PMIC or regulator. ``efficiency`` is at the
    conditions its source states (put them in its ``notes``)."""

    input_voltage_v: tuple[float, float] | None = Field(
        default=None, description="Accepted input range [min, max] in volts"
    )
    output_rails: int | None = Field(default=None, gt=0)
    max_output_current_a: float | None = Field(
        default=None, gt=0, description="Sum over rails, or the single rail's limit"
    )
    efficiency: SourcedValue | None = Field(default=None, description="(0, 1] at stated conditions")

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _ranges(self) -> ConverterSpec:
        if self.input_voltage_v is not None:
            lo, hi = self.input_voltage_v
            if not 0 < lo <= hi:
                raise ValueError(f"input_voltage_v must satisfy 0 < min <= max, got {lo}, {hi}")
        if self.efficiency is not None and not 0 < self.efficiency.value <= 1:
            raise ValueError(f"efficiency must be in (0, 1], got {self.efficiency.value}")
        return self


class ComponentPowerSpec(BaseModel):
    """Power the part itself draws (not what a converter delivers)."""

    idle_w: SourcedValue | None = None
    active_w: SourcedValue | None = Field(default=None, description="Typical active power")
    max_w: SourcedValue | None = None

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _non_negative(self) -> ComponentPowerSpec:
        for name in ("idle_w", "active_w", "max_w"):
            sv = getattr(self, name)
            if sv is not None and not sv.value >= 0:  # also rejects NaN
                raise ValueError(f"{name} must be >= 0, got {sv.value}")
        return self


# Which sub-spec each category may carry.
_MEMORY_CATEGORIES = {BoardComponentCategory.DRAM, BoardComponentCategory.FLASH}
_CONVERTER_CATEGORIES = {BoardComponentCategory.PMIC, BoardComponentCategory.REGULATOR}


class BoardComponentEntry(BaseModel):
    """One part that can be placed on a compute module's board.

    ``dimensions_mm`` is the body envelope (L x W x max seated height). Land
    pattern, courtyard and routing keep-out are not part of the entry: board
    area models apply them per board class.
    """

    id: str = Field(
        ...,
        pattern=r"^[a-z0-9_]+$",
        description="Unique id: '<vendor>_<part>' for a specific part, "
        "'generic_<description>' for a generic one",
    )
    name: str = Field(..., description="Human-readable name")
    category: BoardComponentCategory
    vendor: str | None = Field(default=None, description="Manufacturer; None for a generic part")
    part_number: str | None = Field(
        default=None, description="Manufacturer part number; None marks a generic part"
    )
    package: str | None = Field(
        default=None,
        description="Package name as the source gives it, e.g. 'FBGA-315', 'QFN-48', '0402'",
    )
    mount: MountKind = MountKind.SMT
    pin_count: int | None = Field(default=None, gt=0, description="Balls / pins / pads")

    dimensions_mm: SourcedDimensions | None = Field(
        default=None, description="Body envelope L x W x H"
    )
    mass_g: SourcedValue | None = None
    cost: CostSpec | None = Field(
        default=None, description="Approximate unit price at quantity 1 and 1K (BOM cost proxy)"
    )
    power: ComponentPowerSpec | None = None

    memory: MemoryDeviceSpec | None = None
    connector: ConnectorSpec | None = None
    converter: ConverterSpec | None = None

    datasheet_url: str | None = None
    source: str = Field(..., min_length=1, description="Citation for the part's identity")
    last_updated: str = Field(..., description="Last update date (YYYY-MM-DD)")
    notes: str = ""

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _figures(self) -> BoardComponentEntry:
        _check_positive(self.mass_g, "mass_g")
        if self.cost is not None and self.cost.die_cost_usd is not None:
            raise ValueError(f"{self.id}: die_cost_usd does not apply to a board component")
        return self

    @model_validator(mode="after")
    def _sub_specs_match_category(self) -> BoardComponentEntry:
        cat = self.category
        if self.memory is not None:
            if cat not in _MEMORY_CATEGORIES:
                raise ValueError(f"{self.id}: memory spec only on dram / flash, not {cat.value}")
            if cat == BoardComponentCategory.DRAM and self.memory.dram_type is None:
                raise ValueError(f"{self.id}: a dram part needs memory.dram_type")
            if cat == BoardComponentCategory.FLASH and self.memory.flash_type is None:
                raise ValueError(f"{self.id}: a flash part needs memory.flash_type")
        if self.connector is not None and cat != BoardComponentCategory.CONNECTOR:
            raise ValueError(f"{self.id}: connector spec only on connector, not {cat.value}")
        if self.converter is not None and cat not in _CONVERTER_CATEGORIES:
            raise ValueError(f"{self.id}: converter spec only on pmic / regulator, not {cat.value}")
        if cat == BoardComponentCategory.CONNECTOR and self.connector is None:
            raise ValueError(f"{self.id}: a connector needs a connector spec (at least its kind)")
        return self

    @model_validator(mode="after")
    def _generic_has_no_vendor_part(self) -> BoardComponentEntry:
        if self.part_number is not None and self.vendor is None:
            raise ValueError(f"{self.id}: a part_number needs its vendor")
        return self

    @property
    def is_generic(self) -> bool:
        """A generic part (JEDEC outline, passive size) has no part number."""
        return self.part_number is None

    @property
    def footprint_mm2(self) -> float | None:
        """Body footprint L x W; None when dimensions are unknown or the part
        sits on the SoC (package-on-package memory takes no board area)."""
        if self.dimensions_mm is None:
            return None
        if self.memory is not None and self.memory.package_on_package:
            return None
        return self.dimensions_mm.footprint_mm2


def find_duplicate_ids(directory: Path) -> list[str]:
    """Ids used by more than one YAML file under ``directory``. The loader
    keeps one entry per id, so a duplicate would silently replace another
    entry and hide its errors from the reference check."""
    seen: dict[str, Path] = {}
    errors: list[str] = []
    if not directory.exists():
        return errors
    for path in sorted(directory.glob("**/*.yaml")):
        if path.name.startswith("_"):
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue  # unparsable files are reported by the per-file scan
        cid = data.get("id") if isinstance(data, dict) else None
        if not isinstance(cid, str):
            continue
        if cid in seen:
            errors.append(f"{path}: duplicate id {cid!r} (also in {seen[cid]})")
        else:
            seen[cid] = path
    return errors


def check_board_component_references(
    components: Mapping[str, BoardComponentEntry],
) -> list[str]:
    """Catalog-level checks: every ``connector.mates_with`` id resolves to a
    connector, and mating is declared on both sides. Returns error messages;
    empty means clean."""
    errors: list[str] = []
    for cid, comp in components.items():
        if comp.connector is None:
            continue
        for mate_id in comp.connector.mates_with:
            mate = components.get(mate_id)
            if mate is None:
                errors.append(f"{cid}: mates_with {mate_id!r} is not a board component")
                continue
            if mate.connector is None:
                errors.append(f"{cid}: mates_with {mate_id!r} is not a connector")
                continue
            if cid not in mate.connector.mates_with:
                errors.append(f"{cid}: mates_with {mate_id!r}, but {mate_id} does not list {cid}")
    return errors
