"""Process-node schemas: per-foundry, per-library silicon fabrication data.

Transistor density, energy per op, leakage, and electromigration limits all
vary per process node AND per circuit type / standard-cell library. A modern
PDK ships separate Mtx/mm^2 figures for HP-logic, balanced-logic, LP-logic,
SRAM-HD, SRAM-HC, dual-port SRAM, analog, and IO. A chip's effective density
is a weighted average over how much die area is each library type.

This module models that fact. ProcessNodeEntry is the catalog entry; a SKU
references it by id and decomposes its silicon into blocks tagged with
CircuitClass values.

The schema is shape-stable across confidence levels. Public-estimate entries
(THEORETICAL) and PDK-derived entries (CALIBRATED) populate the same fields
and differ only by the ``confidence`` and ``source`` metadata. When a PDK
arrives, the import tool emits a CALIBRATED ProcessNodeEntry YAML and every
consumer (generator, validator, resource models) sharpens automatically with
no code changes.

Design note: ``Confidence`` (HIGH/MEDIUM/LOW) in benchmarks.py is for
*measurement-result* confidence. ``DataConfidence`` (CALIBRATED / INTERPOLATED
/ THEORETICAL / UNKNOWN) lives here and is for *spec-data provenance*. They
are intentionally different vocabularies.
"""

from enum import Enum

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from embodied_schemas.availability import DatedEvent
from embodied_schemas.gpu import Foundry
from embodied_schemas.serialization import omit_if_default


class DataConfidence(str, Enum):
    """Provenance confidence for spec data (distinct from benchmark Confidence).

    CALIBRATED: derived from a PDK or first-party measurement.
    INTERPOLATED: derived from neighbor-node data with a documented model.
    THEORETICAL: hand-authored from public estimates (Wikichip, ISSCC, etc.).
    UNKNOWN: best guess; should not gate any production decision.
    """

    CALIBRATED = "calibrated"
    INTERPOLATED = "interpolated"
    THEORETICAL = "theoretical"
    UNKNOWN = "unknown"


class TransistorTopology(str, Enum):
    """Underlying transistor structure of a process node.

    BULK_PLANAR: legacy bulk planar CMOS (>=28nm typical).
    FINFET: 3D fin transistors; mainstream from 22/16nm down to 5/4nm.
    FD_SOI: fully-depleted silicon-on-insulator; body-bias capable; lower
        peak density but wider DVFS range and ultra-low leakage modes.
    GAA: gate-all-around / nanosheet; emerging at 3nm and below.
    """

    BULK_PLANAR = "bulk_planar"
    FINFET = "finfet"
    FD_SOI = "fd_soi"
    GAA = "gaa"


class CircuitClass(str, Enum):
    """Library / circuit-type classification for silicon area decomposition.

    Each PDK ships separate density / energy / leakage figures per class.
    A SKU's silicon_bin tags every block with one of these so the validator
    and generator can do per-library math instead of one-size-fits-all
    estimates.

    Logic libraries (denser to sparser):
      LP_LOGIC:        low-power logic; small, slow, low leakage.
      ULL_LOGIC:       ultra-low-leakage logic; for retention / always-on.
      BALANCED_LOGIC:  mainstream library; default for compute datapaths.
      HP_LOGIC:        high-performance; larger cells, faster, higher leakage.

    SRAM libraries:
      SRAM_HD:  high-density single-port SRAM (caches, scratchpads).
      SRAM_HC:  high-current single-port (faster access, larger).
      SRAM_HP:  high-performance dual-port (register files, NoC buffers).

    Other:
      ANALOG:  analog blocks (memory PHYs, PLLs, SerDes).
      IO:      pad ring, level shifters.
      MIXED:   weighted average for blocks not decomposed further.
    """

    HP_LOGIC = "hp_logic"
    BALANCED_LOGIC = "balanced_logic"
    LP_LOGIC = "lp_logic"
    ULL_LOGIC = "ull_logic"
    SRAM_HD = "sram_hd"
    SRAM_HC = "sram_hc"
    SRAM_HP = "sram_hp"
    REGISTER_FILE = "register_file"
    ANALOG = "analog"
    IO = "io"
    MIXED = "mixed"


#: The logic libraries: a track height and a gate density apply to these alone
LOGIC_CLASSES = frozenset(
    {
        CircuitClass.HP_LOGIC,
        CircuitClass.BALANCED_LOGIC,
        CircuitClass.LP_LOGIC,
        CircuitClass.ULL_LOGIC,
    }
)
#: The bitcell arrays: a bitcell area applies to these alone
BITCELL_CLASSES = frozenset(
    {
        CircuitClass.SRAM_HD,
        CircuitClass.SRAM_HC,
        CircuitClass.SRAM_HP,
        CircuitClass.REGISTER_FILE,
    }
)


class BacksidePower(str, Enum):
    """How a node delivers power: from the front, or through the wafer's back."""

    NONE = "none"  # front-side power delivery
    BSPDN = "bspdn"  # a backside power delivery network, generically
    POWERVIA = "powervia"  # Intel's backside power delivery (20A, 18A)


class MetalStack(BaseModel):
    """A node's interconnect: its metal layers and how power reaches the cells."""

    layers: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Metal layers: a count a source gives, which may be a typical stack, one "
            "product's or the most offered; ``notes`` say which"
        ),
    )
    stack: str | None = Field(
        default=None,
        description="The tiers, e.g. '1x M1-M3 (40 nm pitch), 2x M4-M7, 4x M8-M9, 2 thick'",
    )
    backside_power: BacksidePower = Field(BacksidePower.NONE, description="Backside power delivery")
    confidence: DataConfidence = Field(..., description="Provenance confidence")
    source: str = Field(..., description="Citation")
    notes: str | None = Field(default=None, description="Caveats, e.g. what the layer count counts")

    model_config = {"extra": "forbid"}


class PadArrangement(str, Enum):
    """How a pad ring's pads are laid out."""

    INLINE = "inline"
    STAGGERED = "staggered"


class IOPad(BaseModel):
    """A node's I/O pad and flip-chip bump."""

    pitch_um: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Pad pitch (um)"
    )
    width_um: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Pad width (um)"
    )
    height_um: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Pad height (um)"
    )
    arrangement: PadArrangement | None = Field(default=None, description="Inline or staggered")
    bump_pitch_um: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Flip-chip bump pitch (um)"
    )
    confidence: DataConfidence = Field(..., description="Provenance confidence")
    source: str = Field(..., description="Citation")
    notes: str | None = Field(default=None, description="Caveats")

    model_config = {"extra": "forbid"}


class Corner(str, Enum):
    """A process corner: slow, typical or fast transistors."""

    SS = "ss"
    TT = "tt"
    FF = "ff"


class CornerDelay(BaseModel):
    """A gate delay at one corner, with the supply and temperature it holds at."""

    ps: float = Field(..., gt=0, allow_inf_nan=False, description="Delay (ps)")
    vdd_v: float = Field(..., gt=0, allow_inf_nan=False, description="Supply (V)")
    temp_c: float = Field(..., allow_inf_nan=False, description="Junction temperature (C)")

    model_config = {"extra": "forbid"}


class GateDelays(BaseModel):
    """A node's gate delays: the FO4 inverter, and a NAND2 FO4 per corner."""

    fo4_inverter_ps: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Nominal FO4 inverter delay (ps)"
    )
    nand2_fo4: dict[Corner, CornerDelay] = Field(
        default_factory=dict, description="NAND2 FO4 delay per corner"
    )
    confidence: DataConfidence = Field(..., description="Provenance confidence")
    source: str = Field(..., description="Citation")
    notes: str | None = Field(
        default=None, description="Caveats, e.g. a ring oscillator's stage delay, not an FO4"
    )

    model_config = {"extra": "forbid"}


class LibraryDensity(BaseModel):
    """Per-library transistor density at one process node.

    Values are PDK-provided or public-estimate. Each entry carries its own
    confidence and source so a partially-CALIBRATED node (some libraries
    measured, some estimated) reports honestly.
    """

    circuit_class: CircuitClass = Field(..., description="Library classification")
    mtx_per_mm2: float = Field(..., gt=0, description="Transistor density in millions per mm^2")
    library_name: str | None = Field(
        default=None,
        description="Foundry's library name, e.g., '9T-HD', 'HPC+', 'ULL-LVT'",
    )
    confidence: DataConfidence = Field(
        ..., description="Provenance confidence for this density figure"
    )
    source: str = Field(
        ...,
        description="Citation: 'TSMC ISSCC 2018', 'PDK rev 2024Q1', 'Wikichip'",
    )
    notes: str | None = Field(default=None, description="Additional caveats or context")
    bitcell_um2: float | None = Field(
        default=None,
        gt=0,
        description=(
            "SRAM only: the bitcell's area in um^2. An SRAM density is the "
            "bitcell array's own density, bitcell_transistors / bitcell_um2, "
            "with no macro periphery (decoders, sense amps, I/O); consumers "
            "apply an array efficiency for that (graphs#371)."
        ),
    )
    bitcell_transistors: int | None = Field(
        default=None,
        gt=0,
        description=(
            "SRAM only: transistors per bitcell (6 for 6T, 8 for an 8T dual-port "
            "cell). Unset means 6T; ``transistors_per_bitcell`` resolves it."
        ),
    )
    track_height: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Logic only: the cells' height in routing tracks (9, 7.5, 6, ...)",
    )
    mgates_per_mm2: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Logic only: gate density in millions of NAND2-equivalent gates per mm^2",
    )

    model_config = {"extra": "forbid"}

    # Additive fields are left out of dumps while unset (``serialization``).
    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler: SerializerFunctionWrapHandler):
        return omit_if_default(self, handler, ("track_height", "mgates_per_mm2"))

    @property
    def transistors_per_bitcell(self) -> int:
        """``bitcell_transistors``, or 6 (a 6T cell) when unset."""
        return 6 if self.bitcell_transistors is None else self.bitcell_transistors

    @model_validator(mode="after")
    def _sram_density_within_its_bitcell(self) -> "LibraryDensity":
        """An array of bitcells alone reaches bitcell_transistors / bitcell_um2:
        no SRAM density can exceed its own bitcell's (graphs#371)."""
        logic_only = {
            name for name in ("track_height", "mgates_per_mm2") if getattr(self, name) is not None
        }
        if logic_only and self.circuit_class not in LOGIC_CLASSES:
            raise ValueError(
                f"{self.circuit_class.value}: {', '.join(sorted(logic_only))} "
                "is for logic libraries only"
            )
        is_sram = self.circuit_class in BITCELL_CLASSES
        if not is_sram:
            given = {
                name
                for name in ("bitcell_um2", "bitcell_transistors")
                if getattr(self, name) is not None
            }
            if given:
                raise ValueError(
                    f"{self.circuit_class.value}: {', '.join(sorted(given))} "
                    "is for SRAM and register-file libraries only"
                )
            return self
        if self.bitcell_um2 is None:
            return self
        limit = self.transistors_per_bitcell / self.bitcell_um2
        if self.mtx_per_mm2 > limit * (1 + 1e-6):
            raise ValueError(
                f"{self.circuit_class.value}: {self.mtx_per_mm2} Mtx/mm^2 exceeds its "
                f"{self.bitcell_um2} um^2 bitcell's {limit:.1f} Mtx/mm^2"
            )
        return self


class ProcessNodeEntry(BaseModel):
    """One process-node catalog entry.

    Holds everything a SKU author needs to do area / energy / leakage / EM
    math at a chosen process node, decomposed by standard-cell library.
    Shape stable across confidence levels: PDK-derived entries populate the
    same fields as public-estimate entries.

    Lookup:
      - density_for(class) -> LibraryDensity
      - supports(class) -> bool
      - composite_density(area_by_class) -> float (area-weighted)
    """

    # Identity
    id: str = Field(
        ...,
        description="Unique id: '{foundry}_{node}'. Examples: 'tsmc_n16', 'gf_12fdx'.",
    )
    foundry: Foundry = Field(..., description="Foundry that fabricates this node")
    node_name: str = Field(
        ..., description="Foundry's marketing name, e.g., 'N16', '12FDX', '8LPP'"
    )
    node_nm: int = Field(..., gt=0, description="Marketing-rounded process node in nanometers")

    # Topology
    transistor_topology: TransistorTopology = Field(
        ..., description="Underlying transistor structure (FinFET, FD-SOI, GAA, etc.)"
    )
    body_bias_supported: bool = Field(
        False,
        description=(
            "Whether the node supports back-gate body bias (FD-SOI feature). "
            "Body bias adds Vt range -- enables wider DVFS swings and ULL modes."
        ),
    )
    back_bias_range_mv: tuple[int, int] | None = Field(
        default=None,
        description="Back-bias voltage range (forward, reverse) in mV (FD-SOI only)",
    )
    vt_options: list[str] = Field(
        default_factory=list,
        description="Threshold-voltage options offered, e.g., ['LVT','SVT','HVT','RVT']",
    )
    nominal_vdd_v: float = Field(..., gt=0, description="Nominal core supply voltage in volts")

    # Per-library data
    densities: dict[CircuitClass, LibraryDensity] = Field(
        ...,
        description=(
            "Map of CircuitClass to its LibraryDensity. Only populate the "
            "classes the foundry actually offers at this node."
        ),
    )
    leakage_w_per_mm2: dict[CircuitClass, float] = Field(
        default_factory=dict,
        description="Per-library leakage power density (W/mm^2) at nominal Vdd / Tj",
    )
    leakage_vdd_exponent: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Leakage power scales as (Vdd / nominal_vdd_v) ** leakage_vdd_exponent "
            "when the operating Vdd departs from nominal. leakage_w_per_mm2 is the "
            "value AT nominal Vdd; consumers (e.g. the KPU power model) apply this "
            "exponent to derive leakage at lower-power DVFS profiles. Sub-threshold "
            "and gate leakage both fall steeply with Vdd; the effective power "
            "exponent for FinFET is typically ~3-5 (HVT-heavy designs ~6-8). "
            "Default None = leakage held flat across Vdd (legacy behavior)."
        ),
    )
    leakage_ref_temp_c: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "Junction temperature (C) at which leakage_w_per_mm2 is stated. "
            "Needed to scale leakage with temperature (#122)."
        ),
    )
    leakage_doubling_temp_c: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Junction-temperature rise (C) over which leakage doubles: leakage(T) = "
            "leakage(ref) * 2 ** ((T - leakage_ref_temp_c) / leakage_doubling_temp_c). "
            "None = no temperature model (a gap, not 'flat')."
        ),
    )
    leakage_temp_source: str | None = Field(
        default=None, description="Citation for leakage_ref_temp_c / leakage_doubling_temp_c"
    )
    energy_per_op_pj: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Energy per operation in pJ, keyed by '<circuit_class>:<precision>'. "
            "Examples: 'balanced_logic:int8', 'hp_logic:bf16'."
        ),
    )
    energy_per_op_sources: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Per-entry source for energy_per_op_pj figures that carry their own "
            "provenance, keyed the same way. A derived entry states the figure "
            "it is derived from and the reference for the ratio: the fp16 and "
            "bf16 entries are derived from fp32 by embodied_schemas.fp_energy. "
            "Entries without a key here fall under the node-level source."
        ),
    )
    sram_access_pj_per_byte: dict[CircuitClass, float] = Field(
        default_factory=dict,
        description=(
            "Per-byte SRAM access energy by library (sram_hd, sram_hc, sram_hp). "
            "Representative figure for ~32-256 KiB caches at this node. "
            "Used by the KPU power model to derive L2/L3 access power from "
            "sustained byte-rate. L1 access energy is rolled into "
            "energy_per_op_pj for the PE library."
        ),
    )
    dram_io_pj_per_byte: float | None = Field(
        default=None,
        ge=0,
        description=(
            "PHY-side DRAM I/O energy in pJ per byte transferred at the chip "
            "package boundary. Excludes the DRAM die's internal energy. "
            "Typical ranges: LPDDR5 ~5-10 pJ/byte, HBM3 ~3-5, DDR5 ~6-10."
        ),
    )
    noc_pj_per_flit_per_hop: dict[CircuitClass, float] = Field(
        default_factory=dict,
        description=(
            "Per-flit-per-hop NoC traversal energy by router library. Typical "
            "16-byte mesh router at N16: ~1.0 pJ/flit/hop on balanced_logic, "
            "~1.5 on hp_logic. Used by the KPU power model to derive on-chip "
            "communication power from estimated cross-tile traffic."
        ),
    )

    # Reliability
    em_j_max_by_temp_c: dict[int, float] = Field(
        default_factory=dict,
        description=(
            "Electromigration current-density ceiling (A/cm^2) keyed by junction "
            "temperature in C. Used by the EM validator."
        ),
    )
    routing_metal_width_um: dict[CircuitClass, float] = Field(
        default_factory=dict,
        description="Typical local-routing metal width (um) per library, for EM math",
    )

    # Geometry hints (advisory; consumed by the future floorplanner)
    m0_pitch_nm: int | None = Field(default=None, description="M0 metal pitch in nm")
    m1_pitch_nm: int | None = Field(default=None, description="M1 metal pitch in nm")

    # The manufacturing description (embodied-ai-schemas#142), each with its source
    metal_stack: MetalStack | None = Field(
        default=None, description="Metal layers, their stack, and backside power"
    )
    io_pad: IOPad | None = Field(default=None, description="The I/O pad and the flip-chip bump")
    delay: GateDelays | None = Field(
        default=None, description="FO4 inverter delay, and NAND2 FO4 delay per corner"
    )

    # Cooling compatibility (advisory)
    # SWaP-C² silicon-cost estimator inputs (RFC 0001 R1, S1). Optional.
    # Variable cost only (D9): no mask-set or design amortization.
    wafer_cost_usd: float | None = Field(
        default=None, gt=0, description="Processed-wafer price in USD (variable cost per wafer)"
    )
    wafer_diameter_mm: float | None = Field(
        default=None, gt=0, description="Wafer diameter in mm; None = 300 mm"
    )
    defect_density_per_cm2: float | None = Field(
        default=None, ge=0, description="D0 for the yield model, defects per cm^2"
    )
    wafer_cost_source: str | None = Field(
        default=None, description="Citation for wafer_cost_usd and defect_density_per_cm2"
    )
    cooling_compatible: list[str] = Field(
        default_factory=list,
        description="CoolingSolution ids commonly paired with this node (advisory)",
    )

    # Provenance
    generation: str | None = Field(
        default=None,
        description="The technology generation the node belongs to, e.g. 'TSMC 16nm FinFET' "
        "for both 16FF+ and its 12FFC shrink",
    )
    generation_volume_production: DatedEvent | None = Field(
        default=None,
        description="When the generation reached volume production; the prevailing-node rule "
        "(availability.py) dates the node by it",
    )
    source: str = Field(..., description="Top-level citation for the entry as a whole")
    confidence: DataConfidence = Field(
        ..., description="Roll-up confidence; weakest of any library entry"
    )
    last_updated: str = Field(..., description="Last update date (YYYY-MM-DD)")
    notes: str = Field("", description="Additional notes")

    model_config = {"extra": "forbid"}

    # v14 additive fields are left out of dumps while unset (``serialization``).
    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler: SerializerFunctionWrapHandler):
        return omit_if_default(
            self,
            handler,
            (
                "wafer_cost_usd",
                "wafer_diameter_mm",
                "defect_density_per_cm2",
                "wafer_cost_source",
                "leakage_ref_temp_c",
                "leakage_doubling_temp_c",
                "leakage_temp_source",
                "metal_stack",
                "io_pad",
                "delay",
                "generation",
                "generation_volume_production",
            ),
        )

    @model_validator(mode="after")
    def _sources_name_entries(self) -> "ProcessNodeEntry":
        stray = sorted(set(self.energy_per_op_sources) - set(self.energy_per_op_pj))
        if stray:
            raise ValueError(
                f"energy_per_op_sources names entries not in energy_per_op_pj: {stray}"
            )
        return self

    @model_validator(mode="after")
    def _leakage_temp_model(self) -> "ProcessNodeEntry":
        if self.leakage_doubling_temp_c is not None:
            if self.leakage_ref_temp_c is None:
                raise ValueError("leakage_doubling_temp_c needs leakage_ref_temp_c")
            if not self.leakage_temp_source:
                raise ValueError("leakage_doubling_temp_c needs leakage_temp_source")
        return self

    # ---------------------------- Lookups ----------------------------

    def leakage_temp_factor(self, temp_c: float) -> float | None:
        """Leakage at junction temperature ``temp_c`` relative to the stated
        leakage_w_per_mm2. None when the node has no temperature model."""
        if self.leakage_doubling_temp_c is None or self.leakage_ref_temp_c is None:
            return None
        return 2.0 ** ((temp_c - self.leakage_ref_temp_c) / self.leakage_doubling_temp_c)

    def density_for(self, circuit_class: CircuitClass) -> LibraryDensity:
        """Return the LibraryDensity for ``circuit_class``.

        Raises KeyError if the node doesn't offer that library -- callers
        should check ``supports()`` first or catch the error and surface it
        as a Finding from the block_library_validity validator.
        """
        return self.densities[circuit_class]

    def supports(self, circuit_class: CircuitClass) -> bool:
        """True if this node has a library entry for ``circuit_class``."""
        return circuit_class in self.densities

    def composite_density(self, area_mm2_by_class: dict[CircuitClass, float]) -> float:
        """Area-weighted composite density across the supplied block areas.

        Used by the composite_density_envelope validator: a real chip's
        density should fall inside the envelope spanned by its constituent
        libraries' densities.
        """
        total_area = sum(area_mm2_by_class.values())
        if total_area <= 0:
            return 0.0
        total_mtx = sum(
            area * self.densities[c].mtx_per_mm2
            for c, area in area_mm2_by_class.items()
            if c in self.densities
        )
        return total_mtx / total_area

    def density_envelope(self) -> tuple[float, float]:
        """(min, max) density across all libraries this node supports.

        Useful for the composite_density_envelope validator and for
        inspection CLIs that report the node's range.
        """
        if not self.densities:
            return (0.0, 0.0)
        values = [d.mtx_per_mm2 for d in self.densities.values()]
        return (min(values), max(values))
