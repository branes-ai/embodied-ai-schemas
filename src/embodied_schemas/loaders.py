"""YAML data loaders with Pydantic validation.

Provides utilities for loading and validating YAML data files
from the data catalog.
"""

import os
import warnings
from pathlib import Path
from typing import TypeVar, Type
import yaml
from pydantic import BaseModel

from embodied_schemas.hardware import HardwareEntry, ChipEntry
from embodied_schemas.models import ModelEntry
from embodied_schemas.sensors import SensorEntry
from embodied_schemas.usecases import UseCaseEntry
from embodied_schemas.benchmarks import BenchmarkResult
from embodied_schemas.gpu import GPUEntry, GPUArchitectureSummary
from embodied_schemas.cpu import CPUEntry, CPUArchitectureSummary
from embodied_schemas.npu import NPUEntry
from embodied_schemas.operators import OperatorEntry
from embodied_schemas.architectures import SoftwareArchitecture
from embodied_schemas.mission import CapabilityTierEntry, MissionProfileEntry, BatteryEntry
from embodied_schemas.pipelines import PipelineEntry
from embodied_schemas.process_node import ProcessNodeEntry
from embodied_schemas.board_layout import check_board_layout
from embodied_schemas.board_component import (
    BoardComponentEntry,
    check_board_component_references,
    find_duplicate_ids,
)
from embodied_schemas.cooling_solution import CoolingSolutionEntry
from embodied_schemas.silicon_ip import InterfaceSpecEntry, SiliconIPEntry
from embodied_schemas.kpu import (
    KPUDieSpec,
    KPUEntry,
    KPUMarket,
    KPUPowerSpec,
)
from embodied_schemas.compute_product import (
    ComputeProduct,
    check_contains_references,
    KPUBlock,
    LifecycleStatus,
    PackagingKind,
)
from embodied_schemas.kpu_tile_class import KPUTileClassEntry

T = TypeVar("T", bound=BaseModel)


def get_data_dir() -> Path:
    """Get the path to the data directory."""
    return Path(__file__).parent / "data"


def load_yaml(path: Path) -> dict:
    """Load a YAML file and return its contents as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_and_validate(path: Path, model_class: Type[T]) -> T:
    """Load a YAML file and validate against a Pydantic model.

    Args:
        path: Path to the YAML file
        model_class: Pydantic model class to validate against

    Returns:
        Validated Pydantic model instance

    Raises:
        FileNotFoundError: If the file doesn't exist
        yaml.YAMLError: If the YAML is malformed
        pydantic.ValidationError: If validation fails
    """
    data = load_yaml(path)
    return model_class.model_validate(data)


def load_all_from_directory(
    directory: Path,
    model_class: Type[T],
    recursive: bool = True,
) -> dict[str, T]:
    """Load all YAML files from a directory.

    Args:
        directory: Directory to scan
        model_class: Pydantic model class to validate against
        recursive: Whether to scan subdirectories

    Returns:
        Dictionary mapping IDs to validated model instances
    """
    results: dict[str, T] = {}

    if not directory.exists():
        return results

    pattern = "**/*.yaml" if recursive else "*.yaml"
    for yaml_path in directory.glob(pattern):
        # Skip schema files
        if yaml_path.name.startswith("_"):
            continue

        try:
            entry = load_and_validate(yaml_path, model_class)
            results[entry.id] = entry
        except Exception as e:
            # Log warning but continue loading other files
            print(f"Warning: Failed to load {yaml_path}: {e}")

    return results


def _load_hardware_entries(data_dir: Path) -> dict[str, HardwareEntry]:
    """``load_hardware()`` without the deprecation warning, for the registry."""
    from embodied_schemas.hardware_shim import (
        PLATFORM_KINDS,
        compute_product_to_hardware_entry,
        resolve_hardware_id,
    )

    cps = load_compute_products(data_dir=data_dir)
    out = {
        pid: compute_product_to_hardware_entry(cp, cps)
        for pid, cp in cps.items()
        if cp.kind in PLATFORM_KINDS
    }
    legacy_dir = data_dir / "hardware"
    if legacy_dir.is_dir():
        for hid, entry in load_all_from_directory(legacy_dir, HardwareEntry).items():
            if resolve_hardware_id(hid) in out:
                warnings.warn(
                    f"load_hardware: data/hardware/ entry {hid!r} is also a ComputeProduct; "
                    f"the ComputeProduct wins",
                    stacklevel=3,
                )
                continue
            out[hid] = entry
    return out


#: The release that removes the legacy GPU / CPU / NPU / chip schemas (RFC 0001 Phase 5, #6).
LEGACY_REMOVAL_VERSION = "1.0.0"


def warn_legacy(what: str, stacklevel: int = 2) -> None:
    """Warn that a legacy GPU / CPU / NPU / chip API is deprecated (RFC 0001 Phase 4, #5).

    ``stacklevel`` counts from the caller of ``warn_legacy``, as for ``warnings.warn``.
    """
    warnings.warn(
        f"{what} is deprecated (RFC 0001 Phase 4, #5) and will be removed in "
        f"{LEGACY_REMOVAL_VERSION} (#6); use load_compute_products() and ComputeProduct",
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def load_hardware(data_dir: Path | None = None) -> dict[str, HardwareEntry]:
    """Deprecated shim: every hardware platform as a ``HardwareEntry``.

    RFC 0001 S3 absorbed ``data/hardware/`` into ``data/compute_products/``.
    Every module / board / system ``ComputeProduct`` is reverse-adapted
    (``hardware_shim.compute_product_to_hardware_entry``), keyed by its
    product id. Entries not yet converted are still read from
    ``data/hardware/``. Six platforms were renamed when converted:
    ``hardware_shim.resolve_hardware_id`` maps an old id to the current one.

    Prefer ``load_compute_products()``: it returns the canonical schema.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping hardware IDs to HardwareEntry instances
    """
    warnings.warn(
        "load_hardware() is deprecated (RFC 0001 S3); use load_compute_products()",
        DeprecationWarning,
        stacklevel=2,
    )
    return _load_hardware_entries(data_dir or get_data_dir())


def load_chips(data_dir: Path | None = None) -> dict[str, ChipEntry]:
    """Deprecated (#5; removed in 1.0.0, #6): load all chip/SoC entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping chip IDs to ChipEntry instances
    """
    warn_legacy("load_chips()")
    return _load_chips(data_dir)


def _load_chips(data_dir: Path | None = None) -> dict[str, ChipEntry]:
    """``load_chips()`` without the deprecation warning, for the registry's legacy view."""
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "chips", ChipEntry)


def load_models(data_dir: Path | None = None) -> dict[str, ModelEntry]:
    """Load all model entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping model IDs to ModelEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "models", ModelEntry)


def load_sensors(data_dir: Path | None = None) -> dict[str, SensorEntry]:
    """Load all sensor entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping sensor IDs to SensorEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "sensors", SensorEntry)


def load_usecases(data_dir: Path | None = None) -> dict[str, UseCaseEntry]:
    """Load all use case entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping use case IDs to UseCaseEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "usecases", UseCaseEntry)


def load_benchmarks(data_dir: Path | None = None) -> dict[str, BenchmarkResult]:
    """Load all benchmark results from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping benchmark IDs to BenchmarkResult instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "benchmarks", BenchmarkResult)


def load_gpus(data_dir: Path | None = None) -> dict[str, GPUEntry]:
    """Deprecated (#5; removed in 1.0.0, #6): load all GPU entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping GPU IDs to GPUEntry instances
    """
    warn_legacy("load_gpus()")
    return _load_gpus(data_dir)


def _load_gpus(data_dir: Path | None = None) -> dict[str, GPUEntry]:
    """``load_gpus()`` without the deprecation warning, for the registry's legacy view."""
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "gpus", GPUEntry)


def load_gpu_architectures(data_dir: Path | None = None) -> dict[str, GPUArchitectureSummary]:
    """Load all GPU architecture summaries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping architecture IDs to GPUArchitectureSummary instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "gpu_architectures", GPUArchitectureSummary)


def load_cpus(data_dir: Path | None = None) -> dict[str, CPUEntry]:
    """Deprecated (#5; removed in 1.0.0, #6): load all CPU entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping CPU IDs to CPUEntry instances
    """
    warn_legacy("load_cpus()")
    return _load_cpus(data_dir)


def _load_cpus(data_dir: Path | None = None) -> dict[str, CPUEntry]:
    """``load_cpus()`` without the deprecation warning, for the registry's legacy view."""
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "cpus", CPUEntry)


def load_cpu_architectures(data_dir: Path | None = None) -> dict[str, CPUArchitectureSummary]:
    """Load all CPU architecture summaries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping architecture IDs to CPUArchitectureSummary instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "cpu_architectures", CPUArchitectureSummary)


def load_npus(data_dir: Path | None = None) -> dict[str, NPUEntry]:
    """Deprecated (#5; removed in 1.0.0, #6): load all NPU/AI accelerator entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping NPU IDs to NPUEntry instances
    """
    warn_legacy("load_npus()")
    return _load_npus(data_dir)


def _load_npus(data_dir: Path | None = None) -> dict[str, NPUEntry]:
    """``load_npus()`` without the deprecation warning, for the registry's legacy view."""
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "npus", NPUEntry)


_DATA_CONFIDENCE_RANK = {
    "calibrated": 3,
    "interpolated": 2,
    "theoretical": 1,
    "unknown": 0,
}


def load_process_nodes(
    data_dir: Path | None = None, include_overlay: bool = True
) -> dict[str, ProcessNodeEntry]:
    """Load all process-node entries from the catalog.

    Process nodes describe silicon fabrication: foundry, node name, transistor
    topology, per-library densities and energies. Used by the SKU generator
    and validator framework to do per-circuit-class area / power math.

    Resolution order (Phase 7 of the KPU SKU plan):

    1. **Public catalog** -- ``data_dir or get_data_dir()`` provides the
       baseline THEORETICAL entries shipped in this package
       (``data/process-nodes/<foundry>/<id>.yaml``).
    2. **Optional private overlay** -- if the environment variable
       ``PROCESS_NODE_DATA_DIR`` is set, additional ProcessNode YAMLs at
       that path are merged into the result. PDK-derived data is often
       confidential; the overlay lets CALIBRATED entries live outside
       this public package without forking the loader.
    3. **Confidence-based collision resolution** -- when the same id
       appears in both the public catalog and the overlay, the entry
       with HIGHER ``confidence`` wins (CALIBRATED > INTERPOLATED >
       THEORETICAL > UNKNOWN). A CALIBRATED PDK overlay always
       supersedes the public THEORETICAL estimate; a stale overlay
       does not silently downgrade calibrated public data.

    Args:
        data_dir: Optional path to data directory. Defaults to package data
            via ``get_data_dir()``. The ``PROCESS_NODE_DATA_DIR`` env var
            still applies on top.
    """
    base_dir = data_dir or get_data_dir()
    result = load_all_from_directory(base_dir / "process-nodes", ProcessNodeEntry)
    if not include_overlay:
        # Public catalog only: anything written into public data (e.g. the
        # SWaP-C² die-cost writer) must never draw on confidential PDK entries.
        return result
    return _merge_confidence_overlay(result, "PROCESS_NODE_DATA_DIR", ProcessNodeEntry)


def _merge_confidence_overlay(
    result: dict[str, T], env_var: str, model_class: Type[T]
) -> dict[str, T]:
    """Merge the private overlay directory named by ``env_var`` into
    ``result`` (entries with a ``confidence`` field).

    An id only in the overlay is added. An id in both keeps the entry with
    the HIGHER confidence (CALIBRATED > INTERPOLATED > THEORETICAL >
    UNKNOWN); on a tie the public entry stays.
    """
    overlay_path = os.environ.get(env_var)
    if not overlay_path:
        return result
    overlay_dir = Path(overlay_path)
    if not overlay_dir.is_dir():
        print(f"Warning: {env_var}={overlay_path!r} is not a directory; skipping overlay.")
        return result
    overlay = load_all_from_directory(overlay_dir, model_class)
    for entry_id, overlay_entry in overlay.items():
        existing = result.get(entry_id)
        if existing is None:
            result[entry_id] = overlay_entry
            continue
        ov_rank = _DATA_CONFIDENCE_RANK.get(overlay_entry.confidence.value, 0)
        ex_rank = _DATA_CONFIDENCE_RANK.get(existing.confidence.value, 0)
        if ov_rank > ex_rank:
            result[entry_id] = overlay_entry
    return result


def load_kpu_tile_classes(data_dir: Path | None = None) -> dict[str, KPUTileClassEntry]:
    """Load the KPU tile-class library (graphs#268 B6).

    Resolution follows ``load_process_nodes``:

    1. **Public library:** ``data/kpu-tile-classes/<id>.yaml`` under
       ``data_dir or get_data_dir()`` (THEORETICAL entries with citations).
    2. **Optional private overlay:** YAMLs in the directory named by the
       ``KPU_TILE_DATA_DIR`` environment variable, e.g. Stillwater
       RTL-characterized datapaths that are CALIBRATED and possibly
       confidential.
    3. **Collisions:** an id in both keeps the higher-confidence entry.

    SKUs store resolved tiles (``KPUTileClassEntry.instantiate``), so nothing
    downstream needs this library to evaluate a SKU.
    """
    base_dir = data_dir or get_data_dir()
    result = load_all_from_directory(base_dir / "kpu-tile-classes", KPUTileClassEntry)
    return _merge_confidence_overlay(result, "KPU_TILE_DATA_DIR", KPUTileClassEntry)


def load_cooling_solutions(
    data_dir: Path | None = None,
) -> dict[str, CoolingSolutionEntry]:
    """Load all cooling-solution entries from the catalog.

    Cooling solutions describe thermal removal: type, max power density
    (W/mm^2), max total W, junction temperature ceiling. Peer of
    ProcessNode -- the thermal-hotspot validator and EM validator both
    consume cooling-solution data alongside process-node data.
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "cooling-solutions", CoolingSolutionEntry)


def load_silicon_ip(data_dir: Path | None = None) -> dict[str, SiliconIPEntry]:
    """Load all silicon IP entries from the catalog (embodied-ai-schemas#160).

    Each entry is a licensable PHY or controller with the process nodes it is
    offered on and the rate stated for each, quoted from a source document.
    Data lives in ``data/silicon-ip/<vendor>/``. ``check_ip_availability``
    holds unreleased products' interfaces to it.
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "silicon-ip", SiliconIPEntry)


def load_interface_specs(data_dir: Path | None = None) -> dict[str, InterfaceSpecEntry]:
    """Load the published interface specifications (embodied-ai-schemas#160).

    Each is a standard (USB 3.0, MIPI D-PHY v1.2, JEDEC HBM3 ...) with its highest
    per-lane rate and its publication date, quoted from a source. They date an
    interface that has no catalog part for the prevailing-node rule. Data lives
    in ``data/interface-specs/<organization>/``.
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "interface-specs", InterfaceSpecEntry)


def load_board_components(
    data_dir: Path | None = None,
) -> dict[str, BoardComponentEntry]:
    """Load all board-component entries from the catalog.

    Board components are the parts on a compute module's PCB: DRAM and flash
    packages, PMICs, connectors, passives and so on, each with its footprint,
    mass, power and approximate cost. Data lives in
    ``data/board-components/<category>/``.
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "board-components", BoardComponentEntry)


def _compute_product_to_kpu_entry(
    cp: ComputeProduct,
    process_node: ProcessNodeEntry,
) -> KPUEntry:
    """Reverse-adapt a v1 monolithic-KPU ComputeProduct to a KPUEntry.

    Used by the ``load_kpus()`` backward-compat shim. The legacy
    ``KPUDieSpec`` has redundant copies of foundry / process_name /
    process_nm that the unified schema offloaded to ProcessNode; the
    caller passes the resolved node so we can fill those in.

    A die's non-KPU blocks (the on-die host: a CPU and an NPU beside the
    KPU tiles) have no place in KPUEntry and are left out of it; the die's
    area, transistors and silicon_bin still include them.
    ``load_compute_products`` returns them.

    Raises ValueError for shapes that KPUEntry can't represent
    (multi-die, not exactly one KPUBlock, mismatched process node).
    """
    if len(cp.dies) != 1:
        raise ValueError(
            f"_compute_product_to_kpu_entry: KPUEntry can only represent "
            f"one die, got {len(cp.dies)} for {cp.id!r}"
        )
    die = cp.dies[0]
    kpu_blocks = [b for b in die.blocks if isinstance(b, KPUBlock)]
    if len(kpu_blocks) != 1:
        raise ValueError(
            f"_compute_product_to_kpu_entry: KPUEntry can only represent "
            f"one KPUBlock per die, got {len(kpu_blocks)} for {cp.id!r}"
        )
    block = kpu_blocks[0]
    if process_node.id != die.process_node_id:
        raise ValueError(
            f"_compute_product_to_kpu_entry: process_node.id "
            f"{process_node.id!r} does not match die.process_node_id "
            f"{die.process_node_id!r} for {cp.id!r}"
        )

    return KPUEntry(
        id=cp.id,
        name=cp.name,
        vendor=cp.vendor,
        process_node_id=die.process_node_id,
        die=KPUDieSpec(
            architecture="KPU Tile",
            foundry=process_node.foundry,
            process_nm=process_node.node_nm,
            process_name=process_node.node_name,
            transistors_billion=die.transistors_billion,
            die_size_mm2=die.die_size_mm2,
            is_chiplet=cp.packaging.kind != PackagingKind.MONOLITHIC,
            num_dies=cp.packaging.num_dies,
        ),
        kpu_architecture=block.to_architecture(),
        silicon_bin=die.silicon_bin,
        clocks=die.clocks,
        performance=cp.performance,
        power=KPUPowerSpec(
            tdp_watts=cp.power.tdp_watts,
            max_power_watts=cp.power.max_power_watts,
            min_power_watts=cp.power.min_power_watts,
            idle_power_watts=cp.power.idle_power_watts,
            default_thermal_profile=cp.power.default_thermal_profile,
            thermal_profiles=cp.power.thermal_profiles,
        ),
        market=KPUMarket(
            launch_date=cp.market.launch_date,
            launch_msrp_usd=cp.market.launch_msrp_usd,
            target_market=cp.market.target_market,
            product_family=cp.market.product_family,
            model_tier=cp.market.model_tier,
            is_available=cp.market.is_available,
            is_discontinued=(cp.lifecycle == LifecycleStatus.EOL),
        ),
        notes=cp.notes,
        datasheet_url=cp.datasheet_url,
        last_updated=cp.last_updated,
    )


def load_kpus(data_dir: Path | None = None) -> dict[str, KPUEntry]:
    """Backward-compat shim: return every KPU SKU as a ``KPUEntry``.

    The legacy ``data/kpus/<vendor>/<id>.yaml`` catalog was retired in
    favor of the unified ``data/compute_products/<vendor>/<id>.yaml``
    catalog. This function now reads from the new catalog and
    reverse-adapts each ComputeProduct to a KPUEntry on the fly,
    preserving the old API for any straggler still consuming KPUEntry.

    Prefer ``load_compute_products()`` for new code -- it returns the
    canonical schema and avoids the per-call reverse-adapt cost.

    Fallback path: if ``data/compute_products/`` is empty or missing
    (e.g., a caller pinned to a pre-PR-#15 checkout that still ships
    the legacy ``data/kpus/`` catalog), the shim reads directly from
    ``data/kpus/<vendor>/<id>.yaml``. Same-shape KPUEntry instances
    either way.

    Returns an empty dict if neither catalog directory exists.
    """
    data_dir = data_dir or get_data_dir()
    cps = load_compute_products(data_dir=data_dir)
    if not cps:
        # Legacy fallback: caller may still have data/kpus/ populated.
        legacy_dir = data_dir / "kpus"
        if legacy_dir.is_dir():
            return load_all_from_directory(legacy_dir, KPUEntry)
        return {}
    process_nodes = load_process_nodes(data_dir=data_dir)
    out: dict[str, KPUEntry] = {}
    for sku_id, cp in cps.items():
        if not any(isinstance(b, KPUBlock) for d in cp.dies for b in d.blocks):
            continue  # not a KPU product (GPU, CPU, ...): nothing to adapt
        node = process_nodes.get(cp.dies[0].process_node_id)
        if node is None:
            # Skip rather than raise: an unresolvable process_node_id is a
            # catalog inconsistency the validators surface, but say so.
            warnings.warn(
                f"load_kpus: skipping {sku_id!r}: process node "
                f"{cp.dies[0].process_node_id!r} is not in the catalog",
                stacklevel=2,
            )
            continue
        try:
            out[sku_id] = _compute_product_to_kpu_entry(cp, node)
        except ValueError as exc:
            # A KPU product KPUEntry cannot express (several dies, or a KPU
            # block beside other blocks): report it rather than dropping it
            # silently (graphs#268 Phase B acceptance). load_compute_products
            # returns it in full.
            warnings.warn(
                f"load_kpus: {sku_id!r} has a KPU block but cannot be expressed "
                f"as a legacy KPUEntry ({exc}); use load_compute_products()",
                stacklevel=2,
            )
    return out


def load_compute_products(
    data_dir: Path | None = None,
) -> dict[str, ComputeProduct]:
    """Load all ComputeProduct entries from the catalog.

    Reads YAMLs under ``data/compute_products/<vendor>/<id>.yaml`` and
    returns a dict keyed by id. The unified ComputeProduct schema (v1)
    covers KPU monolithic products today; future block kinds (GPU, CPU,
    NPU, DSP, memory dies) extend the discriminated ``blocks`` union as
    they're added.

    Sibling to ``load_kpus()`` during the parallel-migration phase: a
    SKU may exist in either ``data/kpus/`` (legacy KPUEntry) or
    ``data/compute_products/`` (new ComputeProduct). Once all SKUs are
    migrated, ``load_kpus()`` becomes a thin shim over this loader plus
    an adapter; the legacy directory is removed.

    Returns an empty dict if the ``data/compute_products/`` directory
    does not exist (graceful migration -- the catalog still loads even
    on a checkout that predates the directory).
    """
    data_dir = data_dir or get_data_dir()
    cp_dir = data_dir / "compute_products"
    if not cp_dir.is_dir():
        return {}
    return load_all_from_directory(cp_dir, ComputeProduct)


def load_operators(data_dir: Path | None = None) -> dict[str, OperatorEntry]:
    """Load all operator entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping operator IDs to OperatorEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "operators", OperatorEntry)


def load_architectures(data_dir: Path | None = None) -> dict[str, SoftwareArchitecture]:
    """Load all software architecture entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping architecture IDs to SoftwareArchitecture instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "architectures", SoftwareArchitecture)


def load_capability_tiers(data_dir: Path | None = None) -> dict[str, CapabilityTierEntry]:
    """Load all capability tier entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping tier IDs to CapabilityTierEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "capability-tiers", CapabilityTierEntry)


def load_mission_profiles(data_dir: Path | None = None) -> dict[str, MissionProfileEntry]:
    """Load all mission profile entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping profile IDs to MissionProfileEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "mission-profiles", MissionProfileEntry)


def load_batteries(data_dir: Path | None = None) -> dict[str, BatteryEntry]:
    """Load all battery configuration entries from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping battery IDs to BatteryEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "batteries", BatteryEntry)


def load_pipelines(data_dir: Path | None = None) -> dict[str, PipelineEntry]:
    """Load all pipeline definitions from the catalog.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        Dictionary mapping pipeline IDs to PipelineEntry instances
    """
    data_dir = data_dir or get_data_dir()
    return load_all_from_directory(data_dir / "pipelines", PipelineEntry)


def _safe(loader, data_dir: Path) -> dict:
    """``loader(data_dir)``, or {} when a file fails (per-file errors are reported apart)."""
    try:
        return loader(data_dir)
    except Exception:
        return {}


def validate_data_integrity(data_dir: Path | None = None) -> list[str]:
    """Validate all data files and return a list of errors.

    Args:
        data_dir: Optional path to data directory. Defaults to package data.

    Returns:
        List of error messages. Empty list means all data is valid.
    """
    data_dir = data_dir or get_data_dir()
    errors: list[str] = []

    # Define what to validate
    validations = [
        ("hardware", HardwareEntry),
        ("chips", ChipEntry),
        ("models", ModelEntry),
        ("sensors", SensorEntry),
        ("usecases", UseCaseEntry),
        ("gpus", GPUEntry),
        ("gpu_architectures", GPUArchitectureSummary),
        ("cpus", CPUEntry),
        ("operators", OperatorEntry),
        ("architectures", SoftwareArchitecture),
        ("capability-tiers", CapabilityTierEntry),
        ("mission-profiles", MissionProfileEntry),
        ("batteries", BatteryEntry),
        ("pipelines", PipelineEntry),
        ("process-nodes", ProcessNodeEntry),
        ("cooling-solutions", CoolingSolutionEntry),
        ("board-components", BoardComponentEntry),
        ("kpus", KPUEntry),
        ("compute_products", ComputeProduct),
        ("kpu-tile-classes", KPUTileClassEntry),
    ]

    for subdir, model_class in validations:
        directory = data_dir / subdir
        if not directory.exists():
            continue

        for yaml_path in directory.glob("**/*.yaml"):
            if yaml_path.name.startswith("_"):
                continue

            try:
                load_and_validate(yaml_path, model_class)
            except Exception as e:
                errors.append(f"{yaml_path}: {e}")

    # Cross-file: ``contains`` references resolve and have no cycles (D6).
    try:
        products = load_compute_products(data_dir)
    except Exception:
        products = {}  # per-file errors are reported above
    errors.extend(check_contains_references(products))

    # Cross-file: board-component ids are unique (the loader keeps one entry
    # per id, which would hide a duplicate's errors), and connector mating
    # references resolve and are symmetric.
    errors.extend(find_duplicate_ids(data_dir / "board-components"))
    try:
        components = load_board_components(data_dir)
    except Exception:
        components = {}  # per-file errors are reported above
    errors.extend(check_board_component_references(components))

    # Cross-file: board layouts against the board-component catalog. Only
    # errors fail integrity; warnings (illustrative layouts) do not.
    errors.extend(check_board_layout(products, components)[0])

    # The source database behind estimated values (data/sources/), and the
    # observation keys sourced values cite resolving in it.
    if (data_dir / "sources").is_dir():
        from embodied_schemas.sources import check_observation_links, load_source_db

        try:
            db = load_source_db(data_dir)
        except Exception as e:
            errors.append(f"{data_dir / 'sources'}: {e}")
        else:
            for entries in (products, components, _safe(load_cooling_solutions, data_dir)):
                errors.extend(check_observation_links(entries, db))

    return errors
