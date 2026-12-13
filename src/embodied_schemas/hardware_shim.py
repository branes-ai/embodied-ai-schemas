"""Reverse adapter from ``ComputeProduct`` to the legacy ``HardwareEntry``.

RFC 0001 S3: ``data/hardware/`` was absorbed into ``data/compute_products/``.
``load_hardware()`` now serves every module / board / system of the product
catalog as a ``HardwareEntry`` through ``compute_product_to_hardware_entry``,
as ``load_kpus()`` does for KPU SKUs. Only entries not yet converted are still
read from ``data/hardware/``.

The adapter reports what the product states and derives the rest:

- ``hardware_type`` / ``compute_paradigm``: from the compute blocks of the
  product and the products it contains, the accelerator ahead of the CPU.
- ``capabilities``: peaks from ``performance`` (zero, meaning unsupported or
  unpublished, becomes ``None``); FP16 from the D4 block aggregation;
  ``quantization_support`` from the precisions the blocks run.
- ``physical``: mass and size from ``swapc2``, mechanics from ``packaging``.
- ``power``: TDP, and one power mode per thermal profile; the input voltage
  from ``swapc2`` where the product states one.
- ``cost_usd``: the 1-unit, else the 1k-unit price, else the launch MSRP.

Six products were renamed when they were converted. ``LEGACY_HARDWARE_IDS``
maps each old id to the new one, and ``resolve_hardware_id`` applies it.
"""

from __future__ import annotations

from collections.abc import Mapping

from embodied_schemas.compute_product import (
    ComputeProduct,
    ProductKind,
    aggregate_peak,
)
from embodied_schemas.compute_product import LifecycleStatus as ProductLifecycle
from embodied_schemas.hardware import (
    Availability,
    ComputeParadigm,
    FormFactor,
    HardwareCapability,
    HardwareEntry,
    HardwareType,
    LifecycleStatus,
    OperationType,
    PhysicalSpec,
    PowerMode,
    PowerSpec,
)

# Old HardwareEntry id -> ComputeProduct id, for the products renamed in S3.
LEGACY_HARDWARE_IDS: dict[str, str] = {
    "hailo_8_m2": "hailo_8_m2_2242_m",
    "hailo_8l_m2": "hailo_8l_m2_2280_bm",
    "hailo_10h_m2": "hailo_10h_m2_2280_8gb",
    "elma_vpx3_tl_xeon_w": "adlink_vpx3_tl_w11865mre_m32",
    "elma_raptor_x5_vnxplus": "trident_raptor_x5",
    "elma_raptor_r7x_vnxplus": "trident_raptor_r7x",
}

#: Product kinds served as hardware platforms.
PLATFORM_KINDS = (ProductKind.MODULE, ProductKind.BOARD, ProductKind.SYSTEM)

# Block kind -> (hardware type, paradigm), in priority order: the first kind
# present names the platform, so an accelerator wins over its host CPU.
_BLOCK_TYPES: dict[str, tuple[HardwareType, ComputeParadigm]] = {
    "kpu": (HardwareType.KPU, ComputeParadigm.DATAFLOW),
    "npu": (HardwareType.NPU, ComputeParadigm.DATAFLOW),
    "tpu": (HardwareType.TPU, ComputeParadigm.SYSTOLIC_ARRAY),
    "gpu": (HardwareType.GPU, ComputeParadigm.SIMD),
    "dpu": (HardwareType.DPU, ComputeParadigm.DATAFLOW),
    "cgra": (HardwareType.FPGA, ComputeParadigm.RECONFIGURABLE),
    "dsp": (HardwareType.DSP, ComputeParadigm.SIMD),
    "cpu": (HardwareType.CPU, ComputeParadigm.VON_NEUMANN),
}

_QUANT_ORDER = ("fp32", "fp16", "bf16", "fp8", "int8", "int4")
_OPTIMIZED = {
    "fp32": OperationType.FP32,
    "fp16": OperationType.FP16,
    "bf16": OperationType.BF16,
    "int8": OperationType.INT8,
    "int4": OperationType.INT4,
}

_LIFECYCLE = {
    ProductLifecycle.ENGINEERING_SAMPLE: LifecycleStatus.ANNOUNCED,
    ProductLifecycle.PILOT: LifecycleStatus.ANNOUNCED,
    ProductLifecycle.PRODUCTION: LifecycleStatus.NEW,
    ProductLifecycle.MATURE: LifecycleStatus.MATURE,
    ProductLifecycle.NRND: LifecycleStatus.LEGACY,
    ProductLifecycle.LTB: LifecycleStatus.LEGACY,
    ProductLifecycle.EOL: LifecycleStatus.EOL,
}

# Product id -> (chip_id, gpu_id): the links the retired ``data/hardware/``
# records carried to the chip and GPU catalogs (``Registry.get_gpu_for_hardware``
# and friends). Copied from those records; a product they did not cover keeps
# no link.
LEGACY_HARDWARE_LINKS: dict[str, tuple[str | None, str | None]] = {
    "elma_jetsys_5330_orin": ("nvidia_orin_soc", None),
    "hailo_10h_m2_2280_8gb": ("hailo_10h_chip", None),
    "hailo_8_m2_2242_m": ("hailo_8_chip", None),
    "hailo_8l_m2_2280_bm": ("hailo_8l_chip", None),
    "nvidia_jetson_agx_orin_32gb": ("nvidia_orin_soc", "nvidia_orin_gpu_32gb_lpddr5"),
    "nvidia_jetson_agx_orin_64gb": ("nvidia_orin_soc", "nvidia_orin_gpu_64gb_lpddr5"),
    "nvidia_jetson_agx_thor_128gb": ("nvidia_thor_soc", "nvidia_thor_gpu_128gb_lpddr5x"),
    "nvidia_jetson_orin_nano_8gb": ("nvidia_orin_nano_soc", "nvidia_orin_nano_gpu_8gb_lpddr5"),
    "nvidia_jetson_orin_nx_16gb": ("nvidia_orin_nx_soc", "nvidia_orin_nx_gpu_16gb_lpddr5"),
    "nvidia_jetson_orin_nx_8gb": ("nvidia_orin_nx_soc", "nvidia_orin_nx_gpu_8gb_lpddr5"),
    "nvidia_jetson_tx2_8gb": ("nvidia_tegra_x2_soc", "nvidia_tx2_gpu_8gb_lpddr4"),
    "raspberry_pi_4_8gb": ("broadcom_bcm2711", None),
    "raspberry_pi_5_8gb": ("broadcom_bcm2712", None),
}


def resolve_hardware_id(hardware_id: str) -> str:
    """The current id of a hardware platform, given an old or current id."""
    return LEGACY_HARDWARE_IDS.get(hardware_id, hardware_id)


def _block_kinds(
    cp: ComputeProduct, products: Mapping[str, ComputeProduct], seen: frozenset = frozenset()
) -> set[str]:
    """Block kinds of the product and, recursively, of what it contains."""
    kinds = {str(getattr(b.kind, "value", b.kind)) for d in cp.dies for b in d.blocks}
    for ref in cp.contains:
        inner = products.get(ref.id)
        if inner is not None and ref.id not in seen:
            kinds |= _block_kinds(inner, products, seen | {cp.id})
    return kinds


def _memory(cp: ComputeProduct, products: Mapping[str, ComputeProduct]):
    """(GB, type, GB/s): the product's memory summary, else a contained
    product's summary, else the first block memory. Contained products are
    searched at any depth, nearest first, each once (a part reached by two
    paths is read once)."""
    candidates, seen, frontier = [], set(), [cp]
    while frontier:  # breadth first: the product, its children, theirs
        level = []
        for p in frontier:
            if p.id in seen:
                continue
            seen.add(p.id)
            candidates.append(p)
            level += [products[r.id] for r in p.contains if r.id in products]
        frontier = level
    for p in candidates:  # the product's own summary first
        if p.memory is not None:
            m = p.memory
            return m.memory_gb, m.memory_type, m.memory_bandwidth_gbps
    for p in candidates:
        for d in p.dies:
            for b in d.blocks:
                mem = getattr(b, "memory", None)
                if mem is not None and getattr(mem, "memory_size_gb", None):
                    kind = getattr(mem.memory_type, "value", mem.memory_type)
                    return mem.memory_size_gb, str(kind).upper(), mem.memory_bandwidth_gbps
    return 0.0, None, None


def _cost(cp: ComputeProduct) -> float | None:
    cost = cp.swapc2.cost if cp.swapc2 is not None else None
    if cost is not None:
        for name in ("unit_price_1_usd", "unit_price_1k_usd"):
            price = getattr(cost, name, None)
            if price is not None:
                return price.value
    return cp.market.launch_msrp_usd


def _nonzero(x: float) -> float | None:
    return x if x else None


def compute_product_to_hardware_entry(
    cp: ComputeProduct, products: Mapping[str, ComputeProduct]
) -> HardwareEntry:
    """Express a module / board / system ``ComputeProduct`` as a ``HardwareEntry``.

    ``products`` is the product catalog, for the blocks of contained products.
    """
    if cp.kind not in PLATFORM_KINDS:
        raise ValueError(f"{cp.id}: a {cp.kind.value} product is not a hardware platform")

    kinds = _block_kinds(cp, products)
    hw_type, paradigm = next(
        (_BLOCK_TYPES[k] for k in _BLOCK_TYPES if k in kinds),
        (HardwareType.CPU, ComputeParadigm.VON_NEUMANN),
    )

    agg = aggregate_peak(cp, products)
    perf = cp.performance
    precisions = {p for p, v in agg.sum.items() if v > 0}
    for p, v in (("fp32", perf.fp32_tflops), ("bf16", perf.bf16_tflops), ("int8", perf.int8_tops)):
        if v:
            precisions.add(p)
    quant = [p for p in _QUANT_ORDER if p in precisions]
    optimized = [_OPTIMIZED[p] for p in quant if p in _OPTIMIZED]
    if hw_type is HardwareType.CPU:
        optimized.insert(0, OperationType.GENERAL_PURPOSE)

    memory_gb, memory_type, bandwidth = _memory(cp, products)
    software = cp.software
    capabilities = HardwareCapability(
        peak_tops_int8=_nonzero(perf.int8_tops),
        peak_tflops_fp16=_nonzero(agg.sum.get("fp16", 0.0) / 1e12),
        peak_tflops_fp32=_nonzero(perf.fp32_tflops),
        peak_tflops_bf16=_nonzero(perf.bf16_tflops),
        memory_gb=memory_gb,
        memory_type=memory_type,
        memory_bandwidth_gbps=bandwidth,
        int4_support="int4" in precisions,
        frameworks=list(software.frameworks) if software else [],
        quantization_support=quant,
        inference_runtimes=list(software.inference_runtimes) if software else [],
    )

    pk = cp.packaging
    swapc2 = cp.swapc2
    dims = swapc2.size.dimensions_mm if swapc2 and swapc2.size else None
    mass = swapc2.weight.mass_g if swapc2 and swapc2.weight else None
    default_ff = FormFactor.SOM if cp.kind is ProductKind.MODULE else FormFactor.STANDALONE
    physical = PhysicalSpec(
        weight_grams=mass.value if mass is not None else None,
        dimensions_mm=[dims.length_mm, dims.width_mm, dims.height_mm] if dims else None,
        form_factor=pk.form_factor or default_ff,
        mounting=pk.mounting,
        vita_standard=pk.vita_standard,
        sosa_profile=pk.sosa_profile,
        conduction_cooled=bool(pk.conduction_cooled),
        conformal_coated=bool(pk.conformal_coated),
    )

    voltage = swapc2.power.input_voltage_v if swapc2 and swapc2.power else None
    power = None
    if voltage or cp.power is not None:
        freq_key = "gpu_freq_mhz" if hw_type is HardwareType.GPU else "cpu_freq_mhz"
        modes = [
            PowerMode(name=t.name, power_watts=t.tdp_watts, **{freq_key: round(t.clock_mhz)})
            for t in (cp.power.thermal_profiles if cp.power else [])
        ]
        power = PowerSpec(
            input_voltage_v=list(voltage) if voltage else None,
            power_modes=modes,
            tdp_watts=cp.power.tdp_watts if cp.power else None,
        )

    market = cp.market
    chip_id, gpu_id = LEGACY_HARDWARE_LINKS.get(cp.id, (None, None))
    return HardwareEntry(
        id=cp.id,
        name=cp.name,
        vendor=cp.vendor,
        model=cp.sku.name if cp.sku is not None and cp.sku.name else cp.name,
        hardware_type=hw_type,
        compute_paradigm=paradigm,
        optimized_for=optimized,
        capabilities=capabilities,
        physical=physical,
        environmental=cp.environmental,
        power=power,
        interfaces=cp.interfaces,
        software=software,
        suitable_for=list(market.suitable_for or []),
        target_applications=list(market.target_applications or []),
        cost_usd=_cost(cp),
        availability=(
            Availability.WIDELY_AVAILABLE if market.is_available else Availability.LIMITED
        ),
        lifecycle_status=_LIFECYCLE.get(cp.lifecycle, LifecycleStatus.NEW),
        notes=cp.notes,
        datasheet_url=cp.datasheet_url,
        product_url=cp.product_url,
        last_updated=cp.last_updated,
        chip_id=chip_id,
        gpu_id=gpu_id,
    )
