# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Documentation

- **Session log** `docs/sessions/2026-12-19-instruction-energy-board-glue.md`, for 2026-12-19. It covers the issue triage, #188, #191 (instruction energy, part of #29) and #192 (board glue, #189), the decisions behind them, and what is still open.
- **Session log** `docs/sessions/2026-12-18-kpu-package-swapc2.md`, for 2026-12-16 to 12-18. It covers the KPU package work (#177, #181 to #184), the observation links (#178, #179), the rename docs (#185) and graphs#417, along with the sourcing decisions and what is still open.

## [0.76.0] - 2026-12-25

### Added

- **`KPUHostPort` and `host_port`: how the host reaches a KPU** (branes-ai/embodied-ai-soc-generator#206). A pin-limited die, such as a shuttle slot with its pad ring, cannot route a 32-bit AXI4-Lite bus of about a hundred signals. Its host reaches the same register map through a serial bridge instead. `host_port` is `axi4_lite` (the default), `uart`, `spi` or `jtag`. It sits on `KPUArchitectureBase`, so `KPUArchitecture` and `KPUBlock` both carry it, and the block converters keep it. A KPU written before the field reads as `axi4_lite`, so no catalog entry changes. `KPUHostPort` is exported from `embodied_schemas`.

### Tests

- The key-order tests (`test_kpu_architecture_block_dedup.py`, `test_kpu_checkerboard_domains_b4.py`) expect `host_port` after `power_domains`: a new field appends after the legacy keys, so every legacy key keeps its position.
- New `tests/test_kpu_host_port.py` (7 tests). The default is `axi4_lite`, also when the field is absent. Each port validates and round-trips through its dump and its JSON. An unknown port is refused. `KPUBlock.from_architecture()` and `to_architecture()` keep the port.

## [0.75.0] - 2026-12-24

### Deprecated

- **The legacy GPU / CPU / NPU / chip API** (RFC 0001 Phase 4, #5). It will be removed in **1.0.0** (Phase 5, #6). Each name below now raises a `DeprecationWarning` that names the removal release and points to `load_compute_products()` and `ComputeProduct`.
  - **Loaders:** `load_gpus()`, `load_cpus()`, `load_npus()` and `load_chips()`.
  - **Registry views:** `Registry.gpus`, `.cpus`, `.npus` and `.chips`, and the 15 registry queries on them (`get_gpus_by_*`, `get_cpus_by_*`, `get_npus_by_*`, `get_gpu_for_hardware`, `get_hardware_with_gpu`, `get_cpu_architecture_for_cpu`, `get_cpus_for_architecture`).
  - **Classes:** `GPUEntry`, `CPUEntry` and `NPUEntry` imported from `embodied_schemas`. Importing them from `embodied_schemas.gpu`, `.cpu` or `.npu` does not warn.
- **Constructor and assignment:** `Registry(chips=..., gpus=..., cpus=..., npus=...)` and assignments such as `registry.gpus = ...` still work, and warn. The registry's explicit `__init__` keeps the dataclass's original parameter names and order. It also takes the views' private field names (`_gpus` and so on) as silent keywords, so `dataclasses.replace()` still copies every catalog, including through a legacy keyword (`replace(registry, gpus=view)`).
- **What stays silent:** loading or default-constructing the registry (`Registry.load()`, `Registry()`, `reload()`, `summary()`) and importing the package raise no warning. A consumer that no longer uses the names sees none. Neither graphs nor Embodied-AI-Architect uses any of them today.
- **No translation shims:** #5 proposed adapters that would rebuild `GPUEntry` and the others from `ComputeProduct`. With no consumer left on those classes, they are not built: the deprecated API reads the legacy catalogs as before until 1.0.0.

### Tests

- New `tests/test_legacy_deprecation.py` (53 tests). Each loader, view, query and class import warns with the removal release, and each warning points at the caller's line. Loading the registry, `summary()` and the submodule imports stay silent. An unknown attribute still raises. The legacy constructor keywords, positional order and view assignments work, and warn. `dataclasses.replace()` keeps every catalog without a warning, and replaces a legacy view through its public keyword. That replacement's warning points at the line that called `replace()`, not at `dataclasses.py`. The test fails if a new legacy query is added without being deprecated. `LEGACY_REMOVAL_VERSION` (`loaders.py`) is `1.0.0`, and the package version must be below it.
- The GPU / CPU integration tests and the shim test's retired-link checks still exercise the legacy API, now ignoring its deprecation warning.

## [0.74.3] - 2026-12-23

### Changed

- **Chips without die figures now say why** (#4 exit criterion: chips with no public data are "documented as `null` with rationale in `notes`"). Each chip's `notes` gets one sentence:
  - **28 chips** (Apple, Broadcom, Hailo, Intel, NVIDIA, NXP, Qualcomm, Samsung, ST, TI and Ampere parts) have neither figure. Their sentence says no document from their vendor was found stating either.
  - **Graviton3 and Graviton4** have a transistor count but no area. Their sentence says AWS states no die area.
  - Both sentences name the rule: #4's backfill of unset die figures takes only vendor-stated ones (owner's decision, 2026-12-23). The rule does not cover the die figures already in the catalog, which include estimates.
- **Coverage:** 52 of the 82 chip dies (63%) have a die size, and 54 (66%) have a transistor count. That is short of #4's ">80%" exit criterion, and the vendor-only rule leaves no source for the rest.
- **Test:** new `tests/test_die_figure_rationale.py`. It reads the unset claim in each chip's notes and checks it against the chip's dies, in both directions. A chip without figures must make the claim for its case and name the rule. A chip with a die size must make no unset claim, with or without the rule sentence. Fixtures cover each case, including a stale claim and the rule sentence alone.

## [0.74.2] - 2026-12-23

### Changed

- **The backfill of unset die sizes and transistor counts takes only vendor-stated figures** (#4; owner's decision, 2026-12-23). The rule covers the 30 chip dies that had neither figure. The die figures already in the catalog, several of them labelled estimates (for example the TPU v3 and EPYC 9754), are unchanged. Of those 30 dies, two have a figure stated by their vendor, both from AWS: **AWS Graviton4, 73 billion transistors**, from Amazon's own news site ('Glad you asked: 73 billion transistors'), and **AWS Graviton3, ~55 billion**, from AWS's re:Invent 2021 deck CMP332 (p. 19: '~55 billion transistors', for a package the same slide gives as 'Seven silicon die'). Both figures cover the whole chip, and each chip is modeled as one die that carries it. AWS states no die area for either. The other 28 stay unset (`None` = not published). For them only trade press or die-shot measurements exist, which the catalog does not take.
- **Source DB:** the Amazon article, the AWS deck, and a new quantity, `transistors` (billion). `tests/test_compute_product_arm_server_cpus.py` holds Graviton3 and Graviton4 to their figures, and holds the Altra Max and Grace to having no die figures. Graviton3's packaging comment no longer says that AWS publishes no die count.
## [0.74.1] - 2026-12-23

### Documentation

- **The legacy catalogs are marked deprecated** (#4): a README in each of `data/cpus/`, `data/gpus/`, `data/npus/` and `data/chips/`. Each one points new data to `data/compute_products/` and says why the files stay: `load_cpus()`, `load_gpus()`, `load_npus()` and `load_chips()` still return them unchanged. Each README lists every legacy file in its directory: the `ComputeProduct` it became, or why it was not migrated.
  - **Not migrated:** the AMD entries (amd.com refuses automated fetches), the Google Tensor G4 and the NVIDIA B100 (owner's decisions), and the Hexagon NPU (Gen 3), whose brief states no peak.
  - **NVIDIA Orin, Thor and TX2:** listed under the Jetson modules that model that silicon inline.
- **Tests:** `tests/test_legacy_catalog_readmes.py` checks that every legacy file is listed once, that each named product exists, and that every file not migrated says why. A file added to a legacy directory without a README row fails it.

## [0.74.0] - 2026-12-23

### Changed

- **Every CPU entry now counts an FMA, or a dot-product MAC, as 2 ops** (#196; owner's decision, 2026-12-19). Nine entries still counted it as 1 op, so their peaks were half the vendor-convention figures. graphs multiplies `ops_per_core_per_clock` straight into its peaks, so its peaks for these SKUs change too. Calibration or validation against them should be rechecked.
  - **Doubled:** every precision of each SIMD fabric on the EPYC 9654, 9754 and 9965, the AmpereOne A128-30 and A192-32X, the Xeon Platinum 8490H and 8592+, the Xeon 6980P (AVX-512) and the Core i7-12700K (P and E cores). Their FP32 headlines double, for example from 5.57 to 11.14 TFLOPS on the 8490H and from 0.72 to 1.43 TFLOPS on the i7-12700K. The energies are unchanged, since `energy_per_flop_fp32_pj` is per FMA.
  - **AMX halved, from Intel's manual:** the Xeons' AMX fabrics had counted one tile multiply per cycle on each of 2 "tiles". Intel's Optimization Reference Manual (248966-051) states one `TDP*` tile multiply per 16 cycles per core ('TDP/* 16 52', Table 20-2), on tiles of up to 16 × 16 × MAX_TILE_K ('MAX_TILE_K=64 for (u)int8 data, and MAX_TILE_K=32 for bfloat16 data'). That gives 1024 BF16 or 2048 INT8 ops per cycle per core at MAC = 2 ops, half the earlier rates. The BF16 / INT8 headlines halve: 8490H 178.2 / 356.4, 8592+ 209.7 / 419.4, 6980P 419.4 / 838.9. The 6980P's AMX rate and its AMX FP16 rate are estimates (Granite Rapids taken at the manual's rate), and the AMX INT4 rates (2× INT8) are estimates, since AMX has no INT4.
  - **EPYC 9965 (Zen 5c):** its YAML said Zen 5 has two full-width 512-bit FMA pipes, which would make FP32 64 rather than 32. No AMD document confirming that could be read, so it keeps Zen 4's rate, doubled to 32, and the claim is flagged in the YAML.
  - **AmpereOne A192-32X:** the claim that its rate "matches Ampere's published '8 FLOPS/cycle FP32' figure" was dropped. No such source is in the catalog.
  - The KPU host RISC-V fabrics already counted an FMA as 2 ops and are unchanged.
- **`ops_per_core_per_clock` docstring:** no longer points to #196 for entries still at 1 op, since none remain.

### Added

- **Source DB:** Intel's Optimization Reference Manual, Volume 1, as a document, and its AMX figures in `observations/server_cpus.yaml` (the `TDP*` throughput and the maximum tile dimensions). Two new quantities hold them: `instruction_throughput` (cycles) and `tile_dimension` (count). `tests/test_cpu_fma_two_ops.py` derives the Xeons' AMX rates from these figures. It also holds each entry's SIMD FP32 rate to its FMA pipes × lanes × 2, and each headline to its fastest fabric over all cores.

## [0.73.3] - 2026-12-23

### Changed

- **NPU blocks for the Core Ultra 9 285K, the Core Ultra 7 268V and the Snapdragon X Elite X1E-84-100** (#4). Each was CPU-only (D1). An integrated NPU whose vendor states its TOPS is now modeled in its host chip, beside the CPU, as on the Core Ultra 7 155H (owner's decision). Each chip's CPU block stays first and unchanged. The integrated GPUs are still not modeled.
  - **Stated:** ARK's 'NPU Peak TOPS (Int8) 13' (285K) and 'NPU Peak TOPS (Int8) 48' (268V), and the X Elite brief's 'NPU TOPS 45'. The brief states no precision for the 45 TOPS, so it is modeled as INT8.
  - **Headlines:** the chip's INT8 headline is the faster block's peak. It is now the NPU's on the 268V (4.45 → 48 TOPS) and the X Elite (5.84 → 45 TOPS). It stays the CPU's 15.05 TOPS on the 285K, where the CPU peak is above the NPU's 13. The FP32 headlines are unchanged.
  - **Estimated:** each NPU's structure: its engine count (2 on the 285K, as on the 155H; 6 on the 268V; 4 tensor units on the X Elite), its per-unit rates, its SRAM and its FP16 rate (half the INT8). Each NPU shares the chip's DRAM.
- **Tests:** `tests/test_compute_product_integrated_npus.py` holds the three NPU blocks to the stated TOPS and the shared memory. The block-kind tests in `test_compute_product_intel_ultra_xeon6.py` and `test_compute_product_snapdragon_cpus.py` now expect the NPU block, and their peak tests read the CPU block's own peak.
- **Source DB:** 3 observations, in `observations/desktop_cpus.yaml` and `observations/mobile_socs.yaml`.

### Not migrated

- **Qualcomm Hexagon NPU (Gen 3)** (`npus/qualcomm/hexagon_gen3.yaml`). Qualcomm's Snapdragon 8 Gen 3 brief states no NPU peak, only 'Up to 98% faster Qualcomm® Hexagon™ NPU performance'. The legacy entry's 45 TOPS is the Snapdragon X Elite's figure, and its 73 TOPS INT4 is unsourced. The Snapdragon 8 Gen 3 stays CPU-only (D1), as the Google Tensor G4 was skipped. The legacy entry stays in `npus/`.
- **The NVIDIA Orin, Orin NX, Orin Nano, Thor and TX2 legacy GPU and chip entries** get no `kind: chip` records of their own. NVIDIA sells this silicon only as Jetson modules, so it stays as inline dies in the Jetson module files (owner's decision).

## [0.73.2] - 2026-12-22

### Added

- **Intel Core Ultra 7 155H (Meteor Lake) as a `ComputeProduct` chip, with a CPU block and an NPU block** (#4, the ninth batch of the legacy migration): `intel_core_ultra_7_155h`, from Intel ARK and Intel's Core Ultra (Series 1) product brief. It is migrated from the legacy `npus/intel/npu_meteor_lake.yaml` entry: the NPU is not a product of its own, so it is modeled in a Core Ultra (Series 1) chip, beside the CPU (owner's decision). The legacy entry stays in `npus/`, as the other migrated legacy entries stay in theirs, and `load_npus()` still returns it with its legacy figures. It is the first Intel chip with an NPU block; the Core Ultra 9 285K and 7 268V stay CPU-only for now. The Arc graphics are not modeled (D1).
  - **Stated, from ARK:** 6 performance, 8 efficient and 2 low-power efficient cores, 22 threads, max turbo 4.8 GHz (P 4.8, E 3.8, LP E 2.5 GHz), P base 1.4 GHz, 24 MB of cache, 28 W base, 115 W maximum turbo and 20 W minimum assured power, 2 channels of LPDDR5/X-7467 or DDR5-5600 up to 96 GB, 28 PCIe lanes, FCBGA2049, and 'NPU Peak TOPS (Int8) 11'.
  - **Stated, from the product brief:** 'Max Memory Capacity 64 GB (LP5) | 96 GB (DDR5)', so the modeled LPDDR5X memory is 64 GB (ARK's 96 GB is the DDR5 maximum), and 'Neural Compute Engines 2x Gen3', the NPU's two units.
  - **Peak:** the CPU block sums each core type at its max turbo, FMA = 2 ops: 1.49 TFLOPS FP32 and 5.95 TOPS INT8. The NPU block carries ARK's 11 INT8 TOPS, which is the chip's INT8 headline (the faster block). ARK's 33 TOPS overall includes the GPU's 18.
  - **Estimated:** the NPU's per-engine rates (2048 INT8 MACs each), SRAM and FP16 rate (half the INT8); the CPU's L1, per-core L2 and per-core rates; the bandwidth (derived from the bus); the fabrics and the energies. The tiles are modeled as one die.
  - **Corrected from the legacy entry:** its 10 TOPS (ARK states 11). Its 5 TFLOPS FP16, 4096 MACs and 6 W are unsourced and not carried. Its two compute tiles agree with the brief's two engines.
- **Source DB:** the 155H's ARK page and the Series 1 product brief, with 21 observations in `observations/desktop_cpus.yaml`. `tests/test_compute_product_intel_core_ultra_7_155h.py` holds the chip to them.

## [0.73.1] - 2026-12-22

### Added

- **Samsung Exynos 2400 as a `ComputeProduct` chip** (#4, the eighth batch of the legacy CPU migration): `samsung_exynos_2400`, from Samsung Semiconductor's product page. It carries a CPU block only (D1): Samsung states no Xclipse 940 GPU or NPU peak.
  - **Stated:** 'Cortex®-X4 3.2 GHz, Cortex®-A720x5 2.9 GHz, Cortex®-A520x4 1.95 GHz', deca-core, 4nm FinFET, LPDDR5X, and a Fan-out Wafer Level Package (`package_type: fowlp`).
  - **Peak:** each cluster at its stated clock, FMA = 2 ops: 0.40 TFLOPS FP32 and 1.59 TOPS INT8. The page text splits the A720s into high and low frequency clusters, but the table states 2.9 GHz for all five, so the peak is an upper bound.
  - **Estimated:** Samsung states no cache, memory capacity, data rate, bus width or power. The caches, the 12 GB LPDDR5X-8533 64-bit memory, the per-core rates (4, 2 and 1 128-bit NEON FMA pipes), the fabric and the energies are estimates.
  - **Not carried from the legacy entry:** its 2 + 3 A720 split at 2.9 / 2.6 GHz, 24 GB, 12 MB L3 and TDP, which Samsung does not state.
- **Source DB:** the Exynos 2400 page, with 7 observations in `observations/mobile_socs.yaml`. `tests/test_compute_product_samsung_exynos_2400.py` holds the chip to them.

### Not migrated

- **Google Tensor G4** (owner's decision, as for the B100): Google's Pixel 9 announcement and spec pages state only the chip's name and the phones' RAM. The core layout and clocks appear only in trade press, so the legacy entry stays as it is.

## [0.73.0] - 2026-12-22

### Changed

- **A KPU may have no DRAM: `memory_controllers: 0`** (for branes-ai/embodied-ai-soc-generator#206, a test chip with no pins, PHY or memory-controller IP for DRAM, whose host fills its L3). `KPUMemorySubsystem`:
  - `memory_controllers` is `ge=0` (was `gt=0`), and still required;
  - `memory_type` is optional (`None`), and `memory_size_gb`, `memory_bus_bits` and `memory_bandwidth_gbps` default to 0 (`ge=0`);
  - a new validator ties them together: with 0 controllers, `memory_type` is absent and the three figures are 0; with one or more, `memory_type` is required and the three are positive, as before.
  - Every KPU in the catalog has DRAM, so none changes. A reader that assumed `memory_type` is always set, or the figures always positive, should handle a KPU without DRAM. The CPU, GPU and I/O blocks keep `memory_controllers > 0`.
  - **The package estimator** (`scripts/swapc2_estimators.py`) leaves out a product with no DRAM bus (`package_eligible`): its pin budget and package size are sized from the bus, so such a product would fail the run (CodeRabbit on #215).
  - Tests: `tests/test_kpu_no_dram.py`; `test_a_kpu_with_no_dram_is_not_package_estimated`.

## [0.72.1] - 2026-12-22

### Added

- **Apple M4 Pro and M4 Max as `ComputeProduct` chips** (#4, the seventh batch of the legacy CPU migration): `apple_m4_pro` and `apple_m4_max`, the top bins, from Apple's announcement of 2024-10-30. Each carries a CPU block only (D1): Apple states no GPU or Neural Engine peak for them.
  - **Stated:** the M4 Pro's 10 performance and 4 efficiency cores, up to 64 GB of unified memory and 273 GB/s; the M4 Max's 12 performance and 4 efficiency cores, up to 128 GB and 546 GB/s; second-generation 3-nanometer technology.
  - **Estimated, as for Graviton4:** Apple states no clock, cache, memory type, bus width, foundry or power. The clocks (4.5 GHz performance, 2.8 GHz efficiency, the legacy entries' maxima), the caches, the LPDDR5X-8533 bus (256 and 512 bits, which give the stated bandwidths), the per-core rates (4 and 2 128-bit NEON FMA pipes), the fabric and the energies are estimates.
  - **Peak:** each cluster at its estimated clock, FMA = 2 ops: 1.62 TFLOPS FP32 and 6.48 TOPS INT8 (M4 Pro), 1.91 and 7.63 (M4 Max). It is an estimate, as the clocks are.
  - **Not carried from the legacy entries:** the 600 MHz base clock, the 6400 MT/s memory rate and the TDPs, which no Apple source states.
- **Source DB:** Apple's announcement, with 8 observations in `observations/mobile_socs.yaml`. `tests/test_compute_product_apple_m4.py` holds the chips to them.

## [0.72.0] - 2026-12-22

### Changed

- **The ISR pipeline's detection and mapping stages are measured** (`isr_quadrotor`, for branes-ai/embodied-ai-workloads#98), so all six stages are now measured:
  - **Detection:** `workload: encoder` at `{model: smolvlm-256m-mmproj}`, SmolVLM-256M's image encoder (12 blocks of d_model 768 over 1024 patches, f32).
    - It is measured at a 30 Hz target (`rate_hz: 30`), and keeps its `rate_range_hz` of 10-30 Hz. So the stage now has a deadline (33.3 ms) and a budget (30%, 10 ms).
    - Its note says what the stage stands for. SmolVLM's vision tower is SigLIP-based, a vision-language encoder rather than a detector, so the stage measures the cost of a detection-class backbone, with no detection head.
    - embodied-ai-workloads shows the synthetic ViT-S/16-size encoder beside it as a baseline, and ViT-B/16 size as a scaling experiment.
  - **Mapping and loop closure:** `workload: posegraph` at `{poses: 5000}`, one Gauss-Newton step, at 1 Hz.
- **`PipelineResult.cpu_fallback`**, for a device placement. It lists the stages kept on the CPU because their workload has no device run on the machine. The pose graph is one: it runs on the CPU only. Without the list, a device placement still puts every stage on a device. The list must name stages of the result that are on the CPU, and it is refused for any other placement.
  - **Tests:** `tests/test_pipelines.py` checks the six measured stages, the detection rate within its range, and the new budgets. A definition with a planned stage still refuses a result for it, and the `cpu_fallback` rules are covered.

## [0.71.1] - 2026-12-21

### Added

- **Intel Xeon w9-3595X as a `ComputeProduct` chip** (#4, the sixth batch of the legacy CPU migration): `intel_xeon_w9_3595x`, 60 Sapphire Rapids P-cores on Intel 7, from Intel ARK. It carries a CPU block only, with two fabrics: AVX-512 and AMX.
  - **Stated, from ARK:** 60 P-cores and 120 threads, base 2 GHz, max turbo 4.8 GHz, 112.5 MB of cache, 385 W base and 462 W maximum turbo power, 8 DDR5-4800 channels up to 4 TB, 112 PCIe 5.0 lanes, FCLGA4677, AVX-512 with 2 FMA units, and AMX.
  - **Rates:** FMA = 2 ops, so AVX-512 FP32 is 2 units x 16 lanes x 2 = 64 ops per core per clock. AMX carries BF16 (1024) and INT8 (2048) only.
  - **Stated, from Intel's AMX solution brief:** the Sapphire Rapids core's 2,048 INT8 and 1,024 BF16 AMX operations per cycle, and its AVX-512 rates, 256 INT8 (VNNI) and 64 FP32. The brief's 64 FP32 is the 2 x 16 x 2 above, so it counts an FMA as 2 as well, and its AMX figures are not doubled again. The 8490H record, a 4th Gen part, carries AMX at twice these rates, and the 8592+ and 6980P records use the same figures. The brief covers only the 4th Gen, so those three are left to #196.
  - **Peak:** 60 cores x the faster fabric's rate x 4.8 GHz: 18.4 TFLOPS FP32, 295 TFLOPS BF16 and 590 TOPS INT8. ARK states no all-core turbo, so this is an upper bound.
  - **Estimated:** the AVX-512 BF16 and FP16 rates, the L1 and L2 sizes, the memory bandwidth (derived from the bus; ARK states none), the fabric, the energies and the 30 W minimum. The die is modeled as one: ARK states no tile count.
  - **Corrected from the legacy entry:** its 56 cores, 112 threads, 105 MB, 350 W, 420 W and 4.7 GHz contradict ARK, and its ARK link is a different SKU page (232780, "105M Cache").
- **Source DB:** the w9-3595X's ARK page and the AMX solution brief, with 17 observations in `observations/desktop_cpus.yaml`. Two new quantities: `cpu_threads` and `ops_per_clock` (per core, an FMA counted as 2). `tests/test_compute_product_intel_xeon_w9_3595x.py` holds the chip to them.

## [0.71.0] - 2026-12-21

### Added

- **A GPU's busy time from its own timestamps, split by kernel** (for branes-ai/embodied-ai-workloads#7, the transformer stage on the GPUs):
  - `UtilizationSource.GPU_TIMESTAMPS` (`gpu_timestamps`): the GPU's timestamps before and after each of the workload's own dispatches, summed, as MTL5's Vulkan profile records them. `busy_s` is the time the GPU spent in those dispatches.
  - `UtilizationMetrics.busy_by_kernel`, optional: the busy time split by the kernel that ran (a shader, or a library routine such as `sgemm`), in unit-seconds over the window. The parts must be named, non-negative and finite. They sum to at most `busy_s` (to a relative 1e-6). For `gpu_timestamps`, which times only these kernels, they sum to `busy_s` itself.
  - `tests/test_benchmark_workloads.py` covers the round trip, the sum rules for both kinds of source, and the rejected parts.

## [0.70.12] - 2026-12-21

### Added

- **Qualcomm Cloud AI 100 as a `ComputeProduct` chip, and the AI 100 Pro card that contains it** (#4, the seventh batch of the legacy GPU migration): `qualcomm_cloud_ai_100`, one NPU block, and `qualcomm_cloud_ai_100_pro`, a PCIe board. This follows the Hailo precedent: the legacy entry is a datacenter NPU, not a GPU.
  - **Stated, from the Cloud AI SDK architecture page:**
    - The AI 100 Pro column of its SKU table: 16 AI cores, 32 GB at 137 GB/s, 144 MB of on-chip SRAM, FP16 125 TFLOPS, INT8 375 TOPS, PCIe Gen4 x8, 75 W TDP, and PCIe HHHL.
    - The SoC section: 400+ INT8 and 200+ FP16 TOPS, 4 x 64-bit LPDDR4X at 136 GB/s, and three NoCs at 186 GB/s.
    - The AI Core section: per core per clock, the tensor unit's 8192 INT8 and 4096 FP16 MACs and the vector unit's 512 and 256; 8 MB of VTCM and 1 MB of L2 per core.
  - **Stated, from the product brief:** 9 MB of SRAM per AI core, 7 nm, and INT8, INT16, FP16 and FP32.
  - **Rates:** the NPU fabric is the tensor unit (FMA = 2 ops). The SoC's stated peaks both multiply out at 1526 MHz. The Pro's 375 TOPS INT8 multiplies out at 1430 MHz, its profile's clock.
  - **FP16 disagreement:** at the modeled tensor rate, the Pro's 125 TFLOPS FP16 does not reconcile at 1430 MHz (that gives 187.5). It would need 954 MHz, an inferred clock, not one Qualcomm states. The disagreement is with the model, not between stated figures. Both stated peaks are carried, and a test records the relation.
  - **Estimated:** all three clocks (1526, 1430 and the inferred 954 MHz; Qualcomm states none), the dataflow kind, the energies, the NoC's shape, flit size and per-hop figures, its bisection bandwidth (Qualcomm's 186 GB/s is the NoCs' data bandwidth, carried as an estimate of it), the 20 W minimum and the cooling. The process node is unset: the brief states "7nm" and no foundry. FP32 has no published rate, so its headline is 0.0.
  - **Corrected from the legacy entry:** its x16 PCIe, 512-bit bus, 273 GB/s, 400 / 200 peaks, 1000 / 1400 MHz clocks, die size and transistors had no source or contradict Qualcomm's.
  - **Not migrated:** the AI 100 Standard (14 cores, 16 GB) and the Ultra (four SoCs); the legacy entry is the 32 GB card.
- **Source DB:** the SDK architecture page and the product brief, and 21 observations in a new `observations/datacenter_accelerators.yaml`. Two new quantities: `pcie_lanes` and `fabric_bandwidth` (NoC data bandwidth). `tests/test_compute_product_cloud_ai_100.py` holds both products to them.

## [0.70.11] - 2026-12-21

### Added

- **Intel Arc A770 (16GB) as a `ComputeProduct` board** (#4, the sixth batch of the legacy GPU migration): `intel_arc_a770_16gb`, one GPU block carrying a `theoretical_performance`, on TSMC N6.
  - **Stated, from Intel's ARK page:** 32 Xe-cores, 512 vector engines and 512 XMX engines, a 2100 MHz graphics clock, INT8 262 TOPS, 225 W TBP, 16 GB GDDR6 on 256 bits at 560 GB/s, TSMC N6, and PCIe 4.0 x16.
  - **Stated, from the Xe-HPG architecture white paper**, for its 32-Xe-core configuration at up to 2.1 GHz:
    - Peaks: FP32 17.2 TFLOPS; FP16 137.6 and INT8 275.2 TOPS on the XMX engines.
    - Table 1's per-XVE rates (the per-unit rates here).
    - 192 KB L1 per Xe-core and 16 MB L2.
  - **Derived:** the BF16 peak and headline (137.6 TFLOPS). Table 1 states XMX BF16 at the FP16 rate. A new catalog-wide test, `tests/test_compute_product_headline_consistency.py`, fails any product whose rates (GPU fabrics, CPU cluster fabrics, KPU tiles: every `ops_per_*_per_clock` table, fields and derived properties) declare BF16 under a zero BF16 headline, since 0.0 reads as "no BF16".
  - **INT8 disagreement:** ARK's 262 TOPS does not reconcile with the white paper's 275.2 TOPS at 2.1 GHz; it is that figure scaled to 2000 MHz. The white paper's peaks are carried, and a test records the relation.
  - **Field mapping:** the GPU block's fields are vendor-neutral. An "SM" is an Xe-core, `cuda_cores_per_sm` counts its 128 FP32 lanes, and `tensor_cores_per_sm` its 16 XMX engines.
  - **Estimated:** the memory controllers, threads, fabric, energies, and the 100 W minimum. Die clocks and die size are unset; Intel states neither.
  - **Corrected from the legacy entry:** its die size, transistors, 2400 MHz boost, 250 W maximum and 175 W minimum had no source.
- **Source DB:** Intel's ARK page and the Xe-HPG white paper, and 15 observations, added to `observations/datacenter_gpus.yaml`. Two new count quantities, `compute_units` (SM-equivalents) and `vector_engines`. `tests/test_compute_product_arc_a770.py` holds the board to them.

## [0.70.10] - 2026-12-21

### Added

- **NVIDIA B200 as a `ComputeProduct` module** (#4, the fifth batch of the legacy GPU migration): `nvidia_b200_sxm_180gb`, one GPU block carrying a `theoretical_performance`.
  - **Stated, from NVIDIA's Blackwell datasheet** (HGX B200 column):
    - Tensor peaks with sparsity: FP4 18, FP8 / FP6 9, FP16 / BF16 4.5 and TF32 2.2 PFLOPS, and INT8 9 POPS. Dense peaks are half these, per the datasheet's footnote.
    - FP32 75 and FP64 37 TFLOPS.
    - 180 GB HBM3E at 7.7 TB/s, up to 1,000 W, and PCIe Gen5.
  - **Stated elsewhere:** the HGX page's totals for eight GPUs, and the Blackwell architecture page's 208 billion transistors on TSMC 4NP, as two reticle-limited dies joined at 10 TB/s.
  - **Estimated** (the owner's decision: NVIDIA publishes no SM count, clock, die size or cache size):
    - 148 SMs of 128 CUDA cores and 4 Tensor Cores, at 1980 MHz, chosen so the per-unit rates multiply back to the stated peaks. FP64 comes out at 37.5 against the stated 37 TFLOPS. TF32 matches the HGX page's 18 PFLOPS ÷ 8; the datasheet rounds that to 2.2.
    - The memory bus and controllers, L1 and L2, energies, and the 200 W minimum.
  - **Corrected from the legacy entry:** its 192 GB, GB202 die (a GeForce die), 162 SMs, clocks and 72 MB L2 had no source. NVIDIA states 180 GB.
  - **Packaging:** the two dies are one virtual die (`num_dies: 2`), as for the two-tile Xeon 8592+.
- **Not migrated: the B100.** NVIDIA's current documents publish no B100 specification; only the Fabric Manager guide confirms HGX B100 systems exist. The legacy entry stays until a source turns up.
- **Source DB:** NVIDIA's Blackwell datasheet and HGX page and 13 observations, added to `observations/datacenter_gpus.yaml`. `tests/test_compute_product_b200.py` holds the module to them.

## [0.70.9] - 2026-12-20

### Added

- **NVIDIA GeForce RTX 4090 and RTX 4080 as `ComputeProduct` boards** (#4, the fourth batch of the legacy GPU migration): `nvidia_rtx_4090` and `nvidia_rtx_4080`, each one GPU block carrying a `theoretical_performance`.
  - **Stated, from the Ada whitepaper** (Appendix A, Table 2 for the 4090; Appendix B, Table 3 for the 4080):
    - SM structure and the boost clock its peaks are based on: 4090 128 SMs at 2520 MHz, 4080 76 SMs at 2505 MHz.
    - Non-Tensor FP32 and FP16 peaks.
    - Tensor TF32, FP16, BF16, FP8 and INT8 peaks, dense and with sparsity.
    - GDDR6X memory, L1 and L2, TGP, die size and transistors.
    - AD103's eight 32-bit memory controllers.
  - **Stated, from NVIDIA's product pages:** base clocks (2.23 and 2.21 GHz), the 4090's 24 GB, and idle power (19 W and 13 W, in `idle_power_watts`).
  - **Tensor rates:** the ones carried are those with FP32 accumulate. The whitepaper states FP16 and FP8 at twice those with FP16 accumulate; those rates are not carried.
  - **Derived:** every per-unit rate, as the stated peak divided by units × the boost clock. A test multiplies the rates back out and gets the stated peaks.
  - **Estimated:**
    - The 150 W minimum power; NVIDIA states none.
    - The 4090's 12 memory controllers (the full AD102's).
    - Threads, fabric and energies.
  - **Corrected from the legacy entry:** its 600 W maximum and 300 W minimum for the 4090 had no source. The maximum is now NVIDIA's stated 450 W TGP.
  - **Node:** TSMC 4N is not a catalog node, so the node is unset.
- **Source DB:** NVIDIA's RTX 4090 and RTX 4080 Family product pages and 53 observations, added to `observations/datacenter_gpus.yaml`. `tests/test_compute_product_rtx_4090_4080.py` holds the two boards to them.

## [0.70.8] - 2026-12-20

### Added

- **NVIDIA V100 SXM2 32GB, T4 and L40 as `ComputeProduct`s** (#4, the third batch of the legacy GPU migration): the `nvidia_v100_sxm2_32gb` module and the `nvidia_t4` and `nvidia_l40` PCIe boards, each one GPU block carrying a `theoretical_performance`.
  - **V100, stated:**
    - From NVIDIA's V100 datasheet (SXM2 column): FP64 7.8, FP32 15.7 and Tensor 125 TFLOPS; 32 GB HBM2 at 900 GB/s; 300 W.
    - From the Volta whitepaper's Table 1: 80 SMs of 64 FP32 cores and 8 Tensor Cores, the 1530 MHz boost its peaks are based on, 6 MB L2, 128 KB L1 / shared per SM, eight 512-bit memory controllers, 815 mm2 and 12 nm FFN.
  - **T4, stated** (the Turing whitepaper's Table 5, NVIDIA's T4 datasheet and product brief): 40 SMs of 64 CUDA cores and 8 Tensor Cores, base 585 and boost 1590 MHz, FP32 8.1, FP16 16.2 and FP16 Tensor 65 TFLOPS, INT8 130 TOPS, 16 GB GDDR6 on 256 bits at 320 GB/s, 70 W, PCIe Gen3, 545 mm2 and 12 nm FFN.
  - **L40, stated** (the Ada whitepaper's Table 4 and NVIDIA's L40 product brief): 142 SMs of 128 CUDA cores and 4 Tensor Cores, base 735 and boost 2490 MHz, FP32 90.5 TFLOPS, Tensor TF32 / FP16 / BF16 / FP8 / INT8 dense and with sparsity, 96 MB L2, 48 GB GDDR6 on 384 bits at 864 GB/s, 300 W default and maximum and 100 W minimum, PCIe Gen4; AD102 is 608.5 mm2 on TSMC 4N.
  - **Derived:** every per-unit rate, as the stated peak divided by units × the boost clock (each whitepaper bases its peaks on it). A test multiplies the rates back out and gets the stated peaks.
  - **Nodes:** the V100 and T4 are on the catalog's TSMC N12, which covers 12FFN. N12 has no sourced defect density, so neither gets a SWaP-C² die cost. TSMC 4N is not a catalog node, so the L40's node is unset.
  - **Clocks:** the V100's die clocks are unset, since no base clock is stated; its profile runs at the stated boost.
- **Source DB:** seven NVIDIA documents (datasheets, product briefs and the three architecture whitepapers) and 57 observations, added to `observations/datacenter_gpus.yaml`. `tests/test_compute_product_v100_t4_l40.py` holds the three products to them.

## [0.70.7] - 2026-12-20

### Added

- **NVIDIA A100 SXM4 80GB and H200 SXM 141GB as `ComputeProduct` modules** (#4, the second batch of the legacy GPU migration): `nvidia_a100_sxm4_80gb` and `nvidia_h200_sxm_141gb`, each one GPU block carrying a `theoretical_performance`.
  - **A100, stated:**
    - From NVIDIA's A100 page: FP64 9.7 and FP64 Tensor 19.5 TFLOPS; FP32 19.5 TFLOPS; TF32 156, BF16 / FP16 312 TFLOPS and INT8 624 TOPS dense, twice that with sparsity; 80 GB HBM2e at 2,039 GB/s; 400 W standard, up to 500 W in the HGX CTS SKU.
    - From the Ampere In-Depth blog's Table 3: 108 SMs of 64 FP32 cores and 4 Tensor Cores, 1410 MHz boost (the clock its peaks are based on), 40 MB L2, 192 KB L1 / shared per SM, 10 512-bit memory controllers, TSMC N7. The GA100 die (826 mm2, 54.2 billion transistors) was already in the source DB.
  - **A100, derived:** every per-unit rate, as the stated peak divided by units × 1410 MHz. A test multiplies the rates back out and gets the stated peaks.
  - **H200, stated** (NVIDIA's H200 page, marked preliminary): the H100 SXM's peaks, with the Tensor rates with sparsity; 141 GB HBM3e at 4.8 TB/s; up to 700 W.
  - **H200, estimated:** the page states no SM count, clock, die or bus width, so the GH100 structure is the H100 SXM5's. Dense Tensor peaks are half the sparse figures.
  - **Clocks:** both die clocks are unset, since no base clock is stated. The A100 profile runs at the stated boost; the H200's 1980 MHz is derived from its FP32 peak.
  - **SWaP-C² die cost:** the A100 is on a catalog node (TSMC N7) and states its die size, so `scripts/swapc2_estimators.py products` gave it an estimated `swapc2.cost`. That is a $302.82 die and a $404.20 chip, from the N7 wafer-price and defect-density records.
- **Source DB:** two NVIDIA product pages and 34 observations, added to `observations/datacenter_gpus.yaml`. `tests/test_compute_product_a100_h200.py` holds the two modules to them.

## [0.70.6] - 2026-12-20

### Added

- **NVIDIA H100 SXM5 80GB and H100 PCIe 80GB as `ComputeProduct`s** (#4, the first batch of the legacy GPU migration): `nvidia_h100_sxm5_80gb` (a module) and `nvidia_h100_pcie_80gb` (a PCIe board), each one GH100 GPU block.
  - **Stated, SXM5** (NVIDIA's H100 page): FP64 34 and FP64 Tensor 67 TFLOPS, FP32 67 TFLOPS, the Tensor rates with sparsity, 80 GB HBM3 at 3.35 TB/s, up to 700 W.
  - **Stated, PCIe** (product brief PB-11133 and an NVIDIA developer blog): base 1,125 and boost 1,755 MHz, 80 GB HBM2e on 5,120 bits at 2,000 GB/s, 350 W default and maximum and 200 W minimum board power, FP32 51, FP64 26, FP64 matrix 51 and BF16 1,513 TFLOPS.
  - **Stated, both** (Hopper In-Depth Table 3): 128 FP32 cores and 4 Tensor Cores per SM, 132 / 114 SMs as total cores, 50 MB L2, 256 KB L1 / shared per SM, 10 512-bit memory controllers, 814 mm2, 80 billion transistors. The blog's preliminary peaks and clocks are not used.
  - **Peaks:** each block carries a `theoretical_performance`. Its dense Tensor rates are half the stated sparse figures. The PCIe blog's BF16 1,513 TFLOPS is read as sparse, since its ratio to FP32 matches the SXM page's sparse ratio. The PCIe TF32, FP8 and INT8 peaks are derived from the SXM page's ratios.
  - **Clocks:** NVIDIA states no SXM5 clock, so its die clocks are unset. Its 700 W profile's 1980 MHz is derived from the FP32 peak.
  - **Estimated:** the per-unit rates, threads, fabric, energies, and the SXM5's 200 W minimum power.
  - **Not carried:** the process node, since 4N is not a catalog node.
- **Source DB:** four NVIDIA documents, in the new `observations/datacenter_gpus.yaml`, plus two quantities: `fp64_throughput` and `tensor_throughput` (TFLOPS). `tests/test_compute_product_h100.py` holds the two products to them.

## [0.70.5] - 2026-12-20

### Added

- **Qualcomm Snapdragon 8 Gen 3 and Snapdragon X Elite X1E-84-100 as `ComputeProduct` chips** (#4, the fifth batch of the legacy CPU migration), from Qualcomm's product briefs. Each carries a CPU block only (D1): the Adreno GPU and Hexagon NPU are not modeled.
  - **`qualcomm_snapdragon_8_gen3`:**
    - 1 prime, 5 performance and 2 efficiency cores.
    - Stated: 3.4 / 3.2 / 2.3 GHz, LPDDR5x up to 4800 MHz, up to 24 GB, 4 nm.
  - **`qualcomm_snapdragon_x_elite_x1e_84_100`:**
    - 12 Oryon cores.
    - Stated: 3.8 GHz max multithread and 4.2 GHz dual-core boost, 42 MB total cache, LPDDR5x-8448 on 8 channels of 16 bits, up to 64 GB and 135 GB/s, 4 nm.
  - **Estimated:**
    - the per-core rates (FMA = 2 ops) and the core designs, which Qualcomm does not name;
    - the cluster layout and the cache split (the X Elite's three 4-core clusters with 12 MB L2 each and a 6 MB L3, summing to the stated 42 MB);
    - the 8 Gen 3's caches and 64-bit memory bus.
  - **Peaks:** the 8 Gen 3 sums each core type at its stated maximum; the X Elite uses its max multithread clock.
  - **Not carried:** the legacy entries' TDPs, which no Qualcomm source states; the process node, since the briefs name no foundry; and the die clocks, since the briefs state maxima but no base clock (the maxima are in the source DB).
- **Source DB:** two Qualcomm product briefs, in the new `observations/mobile_socs.yaml`. `tests/test_compute_product_snapdragon_cpus.py` holds the chips to them.

## [0.70.4] - 2026-12-20

### Added

- **STMicroelectronics STM32H5F5 as a `ComputeProduct` chip** (`stmicro_stm32h5f5`), the Arduino Ventuno Q's microcontroller, from ST's datasheet DS14972 Rev 1. embodied-ai-workloads runs its workloads on it (embodied-ai-workloads #79).
  - **Stated:** one Cortex-M33 with a single-precision FPU at up to 250 MHz, the ART Accelerator's 16 KB instruction and 8 KB data caches (the entry's L1 is the data cache, as for the other CPUs), and 1536 KB of contiguous SRAM plus 4 KB of backup SRAM.
  - **No FP64 ALU:** the FPU is single precision, so f64 is software and the entry has no fp64 rate.
  - **Estimated:** one f32 FMA per clock (0.5 GFLOP/s at 250 MHz), the int8 rate and the on-die fabric.
  - **The Ventuno Q contains it,** as `role: microcontroller` after the IQ-8275. The board's aggregate int8 peak gains the MCU's estimated 1 GOPS.

## [0.70.3] - 2026-12-20

### Added

- **Intel Core Ultra 9 285K, Core Ultra 7 268V and Xeon 6766E as `ComputeProduct` chips** (#4, the fourth batch of the legacy CPU migration), from Intel ARK. Each carries a CPU block only (D1): the integrated graphics and NPUs are not modeled.
  - **`intel_core_ultra_9_285k`:**
    - 8 P-cores and 16 E-cores, no Hyper-Threading.
    - Stated: P / E max turbo 5.5 / 4.6 GHz, 36 MB cache and 40 MB L2, 125 / 250 W, DDR5-6400 on 2 channels up to 256 GB.
  - **`intel_core_ultra_7_268v`:**
    - 4 P-cores and 4 low-power E-cores.
    - Stated: P / LPE max turbo 5.0 / 3.7 GHz, 12 MB cache, 17 / 37 W and an 8 W minimum assured power, LPDDR5X-8533 on 2 channels up to 32 GB.
  - **`intel_xeon_6766e`:**
    - 144 E-cores.
    - Stated: 1.9 GHz base and 2.7 GHz all-core turbo, 108 MB cache, 250 W TDP, 8 DDR5-6400 channels up to 4 TB, Intel 3.
  - **Estimated:**
    - the per-core rates (FMA = 2 ops);
    - the L1 sizes, and the per-core and per-module L2 (4 MB per 4-core E module, one cluster entry each);
    - the memory bandwidth, which ARK does not state for these parts.
  - **Peaks:** the Core Ultra parts sum each core type at its stated max turbo; the Xeon uses its all-core turbo.
  - **Process node:** the 285K and 268V are on TSMC N3B per ARK, a node the catalog does not have yet, so it is unset.
- **Source DB:** three ARK documents, added to `observations/desktop_cpus.yaml`. `tests/test_compute_product_intel_ultra_xeon6.py` holds the chips to them.

## [0.70.2] - 2026-12-19

### Added

- **Intel Raptor Lake desktop CPUs as `ComputeProduct` chips** (#4, the third batch of the legacy CPU migration), from Intel ARK: `intel_core_i3_14100`, `intel_core_i5_14600k`, `intel_core_i7_14700k` and `intel_core_i9_14900k`. Each carries a CPU block only (D1); the UHD Graphics 770 is not modeled. The legacy entries stay for now.
  - **Stated:** the P- and E-core counts, threads, base and max-turbo clocks per core type, the Smart Cache (L3) and total L2, base and maximum turbo power, DDR5 rate, 2 channels, bandwidth and 192 GB, Intel 7 and FCLGA1700.
  - **Estimated:** the per-core rates (FMA = 2 ops: a P-core 32 FP32 ops per clock, an E-core 16), the L1 sizes, and the split of the total L2 between P-cores and the 4 MB E-core clusters.
  - **Peak:** each core type at its stated max turbo, summed, so it is a ceiling (ARK states no all-core clock).
  - **Legacy entries:** the i3, i5 and i7 legacy entries linked to other SKUs' ARK pages (236778 is the i5-14600KF, 236775 the i3-14100T, 236774 the i3-14100).
- **Source DB:** four ARK documents and `observations/desktop_cpus.yaml`; `tests/test_compute_product_raptor_lake.py` holds the chips to them.

## [0.70.1] - 2026-12-19

### Added

- **Arm server CPUs as `ComputeProduct` chips** (#4, the second batch of the legacy CPU migration), from vendor documents rather than the legacy figures. The legacy entries stay for now.
  - **`ampere_altra_max_m128_30`**, from Ampere's Altra Family product brief. Stated: 128 Neoverse N1 cores at a sustained 3.0 GHz with a 183 W usage power; 64 KB L1D and 1 MB L2 per core; eight DDR4-3200 channels up to 4 TB; TSMC 7 nm; a 16 MB system-level cache. The brief gives no TDP; the legacy entry gave 250 W.
  - **`aws_graviton3`**, from AWS's Graviton technical guide. Stated: 64 Neoverse V1 cores, 2x 256-bit SVE, 1 MB L2 per core, eight DDR5 channels, and the 2.6 GHz sustained clock (from the guide's describe-instance-types example). Estimated: the L3, the DDR5 data rate and the memory capacity.
  - **`aws_graviton4`**, from the same guide and the EC2 M8g page. Stated: 96 Neoverse V2 cores per socket, 2 MB L2 per core, twelve DDR5-5600 channels. Estimated: the clock (2.8 GHz), the L3 (36 MB; the legacy entry gave 64 MB) and the capacity, so the peak is an estimate too.
  - **`nvidia_grace_cpu`**, from NVIDIA's Grace Performance Tuning Guide: one Grace (as in Grace C1). Stated: 72 Neoverse V2 cores with 4x 128-bit SVE2, 1 MB L2 per core, 114 MB L3 (the legacy entry gave 117 MB), LPDDR5X at up to 512 GB/s for the 240 GB option modeled. Estimated: the clock (3.1 GHz), so the peak is an estimate too.
- **Source DB:** five documents and `observations/server_cpus.yaml`; `tests/test_compute_product_arm_server_cpus.py` holds the chips to them.

### Changed

- **`ops_per_core_per_clock` counts an FMA as 2 ops** (owner's decision, 2026-12-19). The docstring had counted it as 1 op, as the EPYC, AmpereOne, Xeon and i7-12700K entries still do; #196 tracks doubling them. graphs uses the value directly as the peak, so those entries' peaks are half the vendor-quoted figures until then.

## [0.70.0] - 2026-12-19

### Changed

- **A CPU's external memory is optional** (#4). Microcontrollers run from on-chip SRAM, so `CPUMemorySubsystem` failed to describe them.
  - **External memory:** `memory_type`, `memory_size_gb`, `memory_bus_bits`, `memory_bandwidth_gbps` and `memory_controllers` are now `None` by default. They are set together or not at all.
  - **On-chip SRAM:** a new `on_chip_sram_kib` field. A CPU with no external memory must state it.
  - **Helper and dumps:** `has_external_memory` says which kind of chip it is. Unset fields are left out of dumps, so the catalog's existing CPUs dump as before.
  - **Downstream:** code that reads these fields from any CPU block must allow `None`. graphs' `cpu_yaml_loader` loads CPUs by id and multiplies `memory_bandwidth_gbps` and `memory_size_gb`, so it would fail on `stmicro_stm32h743` until it handles `None`.
- **`L2Layout.NONE`**, for a core with no L2 (the Cortex-M7 has L1 and TCM only). `shared_global` had been the only layout that allowed zero L2, and it claims the L2 lives elsewhere.

### Added

- **`stmicro_stm32h743`**, the catalog's first microcontroller (#4), from ST's datasheet DS12110 Rev 11.
  - **Stated:** one Cortex-M7 with a double-precision FPU at 480 MHz, and 16 KB L1D.
  - **On-chip SRAM:** 1060 KB, the sum of 192 KB TCM, 864 KB user SRAM and 4 KB backup SRAM.
  - **Not modeled:** no external memory and no L2.
  - **Estimated:** the per-clock throughput and the on-die fabric.
  - **Legacy entry:** it was named "STM32H7 Dual-Core", but the H743 is single-core.
- **NXP i.MX 93 and i.MX 8M Plus as `ComputeProduct` chips** (#4, the first batch of the legacy CPU migration). Both carry a CPU block only (D1), whose own `theoretical_performance` keeps the NPU's INT8 headline off the CPU block. The legacy entries in `data/cpus/nxp/` stay for now.
  - **`nxp_imx93`**, from NXP's datasheet IMX93CEC Rev. 8. Stated:
    - two Cortex-A55 at 1.7 GHz;
    - 32 KB L1D and 64 KB L2 per core, plus a 256 KB L3;
    - 16-bit LPDDR4X/LPDDR4 at up to 3733 MT/s, up to 2 GB;
    - an NPU of 256 MACs at 1.0 GHz, from which the 0.512 TOPS headline is derived.
  - **`nxp_imx8m_plus`**, from NXP's fact sheet (IMX8MPLUSFS Rev 5) and product page. Stated:
    - four Cortex-A53 at 1.8 GHz, with 512 KB L2;
    - 32-bit LPDDR4/DDR4 at up to 4.0 GT/s;
    - the NPU's 2.3 TOPS.

    The memory size is an estimate. The datasheet needs an NXP login and was not used.
  - **Corrections against the legacy figures:**
    - the i.MX 93's L2 was 256 KB, which is its L3;
    - the i.MX 8M Plus's L2 was 1 MB, where the fact sheet states 512 KB.
  - **Source data:** the stated figures (cores, clocks, caches, memory bus width, data rate and controllers, NPU figures) are observations in `observations/embedded_cpus.yaml`. `tests/test_compute_product_nxp_imx.py` holds the chips to them, including each memory bandwidth as bus width times data rate; `tests/test_compute_product_stm32h743.py` does the same for the STM32H743. The catalog's CPU count pins move to 17.
- **Source database:** quantities `cache_capacity` (KiB), `sram_capacity` (KiB), `memory_data_rate` (MT/s) and `memory_controllers` (count).

## [0.69.0] - 2026-12-19

### Added

- **`CPUComputeFabric.instruction_energy`** (#29, v5-C): the measured energy one instruction of a fabric costs on its core, with register operands. It covers fetch, decode, register file, pipeline and datapath together.
  - **Shape:** `InstructionEnergy` holds `energy_nj` (a `SourcedValue` citing its observations), `fp32_lanes`, and a `scope`. The scope is `dynamic` (idle power subtracted), `package` (RAPL-style whole-package energy), or `unresolved` (counters whose domain the source does not name). `energy_nj` must be finite and positive. `fp32_lane_energy_nj` spreads the instruction over its lanes.
  - **Why on the core, not the process node:** SIMD amortizes the per-instruction overhead, which dwarfs the datapath energy the process nodes carry. A vector instruction costs 1.5x to 2.2x a scalar one while working on 4 to 16 lanes. So the `simd_packed` circuit class or per-extension process-node keys that #29 first proposed would model the wrong thing.
  - **Only the core's own measurement:** a figure measured on another chip is not carried over, and the validator refuses an `energy_nj` whose basis is not `measured`. No catalog CPU is measured yet, so the field is unset everywhere and left out of dumps. A test holds the catalog to this rule.
- **Source database:** quantity `instruction_energy` (nJ). `observations/cpu_instruction_energy.yaml` records:
  - Shao and Brooks, ISLPED 2013, Table 2: Xeon Phi (Knights Corner), 22 nm, dynamic energy. Scalar 0.45 nJ and 512-bit vector 1.00 nJ.
  - Fagan et al., Argonne ANL/MCS-P6040-0816 (2016), Table II: Core i7-4770 (Haswell), RAPL with the domain unnamed, so the scope is `unresolved`. Scalar FP32 add 4.9 nJ, 128-bit 7.5 nJ, 256-bit 9 nJ, NOP 1.4 nJ, and the integer and FP64 adds.

## [0.68.1] - 2026-12-19

### Added

- **Board glue for two incumbent boards** (#189, for graphs#417 G2): the power tree and passives of two open-hardware boards, listed from BeagleBoard.org's published BOMs. graphs needs these to calibrate its glue model (PM-3). The VOXL 2 and the Jetson Orin modules have no public BOM, so on 2026-12-19 the owner chose these two boards instead; the VOXL 2 and Orin stay gaps.
  - **`beagleboard_beaglebone_ai_64`** (contains `ti_tda4vm`; Rev B1 BOM, 2022-06-02): 944 of its 1061 fitted parts.
    - 2 PMICs: TPS65941111-Q1 and TPS65941213-Q1, each with 5 bucks and 4 LDOs.
    - 4 regulators: a TPS62813-Q1 buck, an LM5141 buck controller, and 2 TPS74801 LDOs.
    - The LM5141 controller's 2 N-MOSFETs, 6 power switches, a supervisor and 12 power inductors.
    - PCB 102.5 x 80 x 2.0 mm. Stated weight 192 g, with the heatsink.
  - **`beagleboard_beagley_ai`** (contains `ti_am67a`; Rev A BOM, 2024-04-26): 720 of its 806 parts.
    - 1 PMIC: TPS6521910, with 3 DC-DC converters and 4 LDOs.
    - 4 regulators: a TPS62872-Q1 12 A buck, a TPS62A06 6 A buck, and 2 TPS74801 LDOs.
    - 2 power switches and 5 power inductors.
    - PCB 85 x 56 x 1.6 mm, 14 layers. No stated weight.
  - **Common to both boards:** passives counted by size, plus the ferrite beads, feed-through capacitors, common-mode chokes and filters, and tantalum bulk capacitors. Logic, ESD parts, crystals, memory and connectors are not catalogued yet.
  - **New board components:** 30 parts, plus generic 1210 capacitors, 1206 resistors and 0406 jumpers. Package bodies come from the BOMs' footprint names or descriptions.
  - **Gaps:** no source found states part masses, and per-rail currents are not catalogued, so neither board's mass can be checked bottom-up yet. TI's material-content pages, which give part masses, need a login.
- **`ti_am67a`**, the BeagleY-AI's SoC: CPU block only (D1).
  - **Stated on TI's product page:** four Cortex-A53 cores at 1.4 GHz, 32 KB L1D per core, 512 KB L2, 32-bit LPDDR4 at up to 4000 MT/s, 16 nm FinFET (mapped to `tsmc_n16`), and 4 TOPS.
  - **Estimated:** the per-core NEON throughput, and from it the CPU block's own peak (`theoretical_performance`), so the 4 TOPS headline is not assigned to the CPU block.
- **Source database:** quantity `part_count`. `observations/board_glue.yaml` holds one observation per fitted BOM line behind a listed component, quoting the row, plus each PCB's outline and the BeagleBone AI-64's stated mass. `tests/test_board_glue.py` holds each board's component counts to the sums of those lines.

## [0.68.0] - 2026-12-18

### Added

- **A pipeline divides the machine among its stages** (`PipelineStage.share`, `PipelineEntry.reserved_share`). A stage's `share` is the fraction of its period its compute may take on a machine that runs the whole pipeline, and `budget_ms` (computed) is share × `deadline_ms`. A stage at share s keeps the machine busy s of the time at any rate, so the shares and `reserved_share` (what the pipeline does not list: capture, ISP, feature detection, the OS) add up to at most 1. A pipeline either gives every stage a share or none. embodied-ai-workloads' summary figures read the shares to rank machines by the largest problem each holds within its stage's budget, not the whole period, since an operator does not run alone (branes-ai/embodied-ai-workloads#72).
- **The ISR pipeline's shares** (`isr_quadrotor`), initial estimates, not measurements: detection 30%, VIO 15%, control 10%, IMU, tracking and mapping 5% each, and 20% reserved for the front end and the OS, which leaves 10% unallocated.

## [0.67.1] - 2026-12-18

### Changed

- **`Field(None, ...)` becomes `Field(default=None, ...)` everywhere in `src/`** (#23). This is the Pydantic v2 keyword form. All 741 occurrences in 39 files were rewritten, including those split across lines.
  - **No behavior change:** every model's JSON schema, and every field's default and required flag, is identical before and after, across 248 models.
  - **Formatting:** black re-wrapped the lines the rewrite made longer, in the changed files only.

## [0.67.0] - 2026-12-18

### Changed

- **The ISR pipeline's control stage is measured** (`isr_quadrotor`): workload `mpc` with `{horizon: 20}`, at 100 Hz. embodied-ai-workloads' MPC step (branes-ai/embodied-ai-workloads#67) is one step of a linear time-varying MPC for a quadrotor (12 states, 4 inputs), by the condensed QP or the Riccati recursion. Session 2026-12-18-mpc measured it on all five machines (branes-ai/embodied-ai-workloads#68). A pipeline record can now compose the control stage from `mpc` runs; `check_against` rejected it in `stages` while it was planned, so it could only be listed in `not_measured`. Detection and mapping stay planned.

## [0.66.1] - 2026-12-17

### Changed

- **The T768's 100W profile is cooled by `active_fan`, not `liquid_cooled`** (the project owner's choice, 2026-12-17). Its 68.1 W TDP is within `active_fan`'s 100 W and 2.5 W/mm² (the die needs 0.26). The `liquid_cooled` entry has no size and unsourced mass and cost, so the profile resolved to 2027 g with no envelope. It now resolves like the 30W and 60W profiles: 230.98 g and a 231.13 cm³ envelope. Only the unit price stays unresolved, by design. No KPU profile uses `liquid_cooled` now. graphs' `kpu_t768.py` docstrings still say the 100 W profile is liquid-cooled.

## [0.66.0] - 2026-12-17

The KPU pin budget sizes power and ground by rail (`package_size_v3`), in place of 0.65.0's share of all balls by memory width, which was held flat past 128 bits. This was the project owner's choice (2026-12-17). Power balls now follow the chip's current and its memory bus, and ground follows the other balls. Ball counts fall by 15 to 24 % on the LPDDR tiers, except the H64 and T64 x4 (up 9 to 12 %). The T768's count nearly doubles, but its interposer still sets the body.

### Changed

- **`pin_budget`:** balls = signal + power + ground.
  - **Power:** ceil(1.781 x amps) CPU + CORE balls, ceil(0.387 x memory bits) DDR I/O balls, and 100 other power and CAP balls.
  - **Ground:** ceil(0.420 x (signal + power)).
  - **Rates:** each is the mean of the TDA4VM and AM69A (`ball_ratios`). `non_signal_share` is removed. `PinBudget` replaces `non_signal_share` with `supply`, `ground` and `amps`.
- **A chip's current** (`kpu_amps`) is its `max_power_watts` at the `vdd_v` of its top thermal profile.
- **Package edges:**

  | Chip | 0.65.0 (mm) | 0.66.0 (mm) |
  |---|---|---|
  | T64 x8 | 13 | 12 at 7 and 16 nm; 13 at 12 nm, where the die sets it |
  | T64 x16 | 17 | 15 |
  | T128 | 27 | 25 |
  | T256 | 35 | 31 |
  | T512 | 46 | 41 |

  Masses fall with them; the T512 goes from 42.99 g to 31.38 g. The H64, T64 x4 and T768 bodies are unchanged.
- **`test_mass_interpolation_is_held_at_the_anchors`** uses a 50 mm body, as no catalog chip is past the 45 mm anchor any more.

### Added

- **The TI power and ground balls by rail** (`observations/ic_pins.yaml`), counted from each datasheet's power supply table and adding up to 0.65.0's power and ground totals:

  | Rail | TDA4VM | AM69A |
  |---|---|---|
  | CPU + CORE | 44 | 159 |
  | DDR I/O | 15 | 39 |
  | Other power and CAP | 94 | 105 |
  | Ground | 191 | 477 |

- **The rated CPU and CORE rail current** of each TI chip, from three new TI documents:
  - **TDA4VM:** 10.5 A and 20 A, from the J721E PDN-1A PMIC user guide (SLVUCF3).
  - **AM69A:** 45 A and 30 A, derived from the J784S4 PDN-3A guide (SLVUCI2A, 3 and 2 converters) and the TPS62873-Q1's 15 A (SLVSFJ3E).

### Weak points

- **Rated, not measured, current:** the TI figures are supply ratings, and the KPU figure is estimated maximum power.
- **The two TI chips disagree:** the AM69A has 47 % more core balls per amp and 72 % more ground balls per ball than the TDA4VM, and the means split the difference.
- **The T768 at 81 A** is past the AM69A's 75 A.

## [0.65.1] - 2026-12-17

### Changed

- **The 1 mm die clearance is the project owner's choice** (2026-12-17), no longer an unsourced assumption. It is the substrate a non-interposer KPU package keeps past each die edge, and it sets the T64 x4 body at 16 nm (11 mm) and 12 nm (12 mm). No published rule was found. The package-size notes on the 20 KPU chips say so; no value changes. The 16 GPIO balls stay an unsourced assumption.

## [0.65.0] - 2026-12-17

The KPU package ball count becomes a pin budget (`package_size_v2`), in place of 0.62.0's line through two TI SoCs, which counted none of the KPU's own I/O. Packages shrink by 1 to 4 mm, except the T768, which its interposer sizes.

### Added

- **The owner's KPU I/O per tier** (2026-12-17), as `EDGE_IO` and `PCIE_LANES` in `scripts/swapc2_estimators.py`. Every tier carries the T64 module's edge set: 4 CSI-2 4-lane ports, 1 USB 3 and 1 GbE. The T128 adds PCIe Gen4 x4, the T256 and T512 x8, and the T768 x16. This is a concept assumption.
- **`observations/ic_pins.yaml`**, the signal balls per interface instance, with a new `signal_count` quantity:
  - **LPDDR5 / 5X:** 37 per x16 channel, plus one RESET_n per device, from AMD UG863's LPDDR5/5x signal table (a new document).
  - **The rest, from the TI TDA4VM signal tables:** CSI-2 x4 receive 11, USB 2 6 plus a 4-ball SuperSpeed lane, RGMII 12, MDIO 2, PCIe 4 per lane plus 3 per link, OSPI 14, JTAG 6, oscillator 2, reset and power control 6, UART 2, I2C 2.
- **The TI packages' power, ground and reserved balls:** TDA4VM 344 + 17 of 827, AM69A 780 + 38 of 1414. With the signal balls, they account for every ball of both packages.
- **`pin_budget` and `non_signal_share`:** balls = signal balls / (1 - the power + ground + reserved share). The share is interpolated in memory width between the two TI packages and held at the end values outside them.

### Changed

- **Package bodies:**

  | Chip | Before (mm) | Now (mm) |
  |---|---|---|
  | H64 | 13 | 10 |
  | T64 x4 | 13 | 10, 11 or 12 by node |
  | T64 x8 | 16 | 13 |
  | T64 x16 | 19 | 17 |
  | T128 | 31 | 27 |
  | T256 | 38 | 35 |
  | T512 | 50 | 46 |
  | T768 | 39 | 39 |

  Package masses follow, e.g. the T512 goes from 50.79 to 42.99 g.
- **A body is at least the die edge plus 1 mm a side.** The 16 and 12 nm T64 x4 dies now set their body, so a package can depend on the node. This replaces 0.62.0's refusal of a body that does not hold its die.

### Not done

- **Unsourced assumptions:** the 16 GPIO balls and the 1 mm die clearance. No published die-to-package-edge rule was found.
- **Power and ground share past 128 bits:** it comes from two SoCs of one family and is held flat above 128 bits, so the T64 x16, T256 and T512 sit outside the anchors.
- **LPDDR5 count:** the 37 balls per channel include CS1 (dual rank).
- **PCIe Gen4 lane signals** are counted from TI's Gen3 SERDES: the same two differential pairs.

## [0.64.1] - 2026-12-17

### Fixed

- **`resolve_swapc2` dropped the observation links** that 0.63.0 added (#178). `combine` now gives a computed value the union of its inputs' `observations`, in order and each once. The derived `SWaPC2Spec.volume_cm3` and the resolved `envelope` keep the links of the product's dimensions. A KPU chip's resolved mass, envelope and envelope volume now cite the package observations they rest on, and its die and chip costs pass through with theirs. Cooling values carry none: the cooling catalog's provenance is its `sizing_source` string.

## [0.64.0] - 2026-12-17

A pipeline record names the run conditions its stages share, so two records of one machine at different clock settings can be told apart. A Jetson runs either with its governors scaling the clocks or with `jetson_clocks` pinning them at the power mode's maximum, and mission-capability scores both as separate boards.

### Added

- **`power_mode` and `clocks` on `PipelineResult`** (optional, default None): the power mode and the clock setting of the stages' runs, as their `BenchmarkConditions` record them. `clocks` is `fixed` when the CPU and accelerator clocks were pinned and `dvfs` when the governors scaled them. None means not recorded.

## [0.63.0] - 2026-12-16

Typed provenance: a sourced value names the source-DB observations it rests on, and integrity validation resolves them. Until now the link from a catalog value to its quoted figures was only the free-text `source` string, and a renamed or deleted observation broke a test, not validation.

### Added

- **`observations: list[str]` on `SourcedValue` and `SourcedDimensions`** (optional, default empty): the keys (`<subject>.<quantity>[.<variant>]@<source_id>`) of the observations a value rests on directly. The format is checked and a duplicate key is refused.
- **`sources.check_observation_links(entries, db)`**, run by `validate_data_integrity` over compute products, board components and cooling solutions: every listed key must be an observation in `data/sources/`, or the error names the value's path and the key.
- **The estimators fill it** on all 102 values they write: `silicon_cost_v1` (the node's wafer price and D0), `atp_cost_v1` (those plus the ATP fraction), `package_size_v1` (the family limits, pitch and height, the TI ball-line anchors, and for the T768 the HBM3 stack width and the A100 package figures) and `package_mass_v1` (the AMD mass and body anchors). `products --check` and `packages --check` hold them.
- `tests/test_observation_links.py`.

### Not done

- **Hand-entered values are not linked.** Datasheet values typed into product YAMLs keep their free-text `source`; they gain links only as their figures are recorded in `data/sources/`.
- **Direct inputs only.** A value lists the observations its estimator reads, not those behind them: a D0 `derived_from` other observations is listed alone, and a package mass does not repeat the observations behind the size it is computed from.
- **Cooling solutions** carry their sizing provenance in `sizing_source` (a string), not in sourced values, so they gain no links here.

## [0.62.0] - 2026-12-16

A package size and mass for each of the 20 KPU chips (RFC 0001 S2, "Package size: from die area and package type"). The package family is the project owner's choice per tier: fcCSP on the H64 and T64, a lidded FCBGA on the T128 to T512, and a CoWoS-class interposer on the HBM3 T768.

### Added
- **`package_size_v1`** in `scripts/swapc2_estimators.py` (`packages --check | --write`): a square body for the product's `packaging.package_type`.
  - **Balls** grow with the off-package memory width, along the line through TI's TDA4VM (827 balls, 32-bit) and AM69A (1414, 128-bit).
  - **Body:** the full ball array, `(ceil(sqrt(balls)) + 1) x pitch` to the mm, which reproduces both TI bodies. The pitch is 0.4 mm for fcCSP (Genio 1200) and 0.8 mm for FCBGA.
  - **A 2.5D package** is also at least its interposer (the die plus A100's 129 mm2 per HBM site), scaled by A100's substrate-to-interposer edge ratio of 1.375.
  - **Height** is JCET's fcLCSP maximum (1.40 mm) or Hailo-8's heat-spreader FCBGA nominal (2.476 mm).
  - **Limits:** a die or body past Amkor's limit for the family is refused.
- **`package_mass_v1`:** body area times the areal mass of an AMD lidded package with a declared mass (5.9454 g at 23 mm, 41.1413 g at 45 mm), interpolated in body edge. fcCSP uses the 23 mm package less its copper heat sink.
- **`swapc2.size.dimensions_mm` and `swapc2.weight.mass_g` on the 20 KPU chips,** all `estimated`. Examples: the T64 x4 is 13 x 13 x 1.40 mm and 0.83 g; the T256 is 38 x 38 x 2.476 mm and 25.17 g; the T768 is 39 x 39 mm and 27.14 g, set by its interposer (the minimum rounded up). A body that does not hold its die is refused.
- **Sources:** 13 documents (Amkor, JCET, TI, MediaTek, Hailo, TechSearch, NVIDIA, Synopsys and AMD) and their figures in `observations/ic_packages.yaml`. New source-DB quantities: `body_size`, `die_edge`, `ball_count`, `ball_pitch`, `area` and `hbm_stacks`.
- **`docs/kpu-memory-interfaces.md`:** a "The package" section.

### Changed
- **The KPU chips' `packaging.package_type`** goes from `monolithic` to `fccsp`, `fcbga_lidded` or `cowos_s`. `packaging.kind` stays `monolithic`. graphs' KPU SKU generator still writes `monolithic`, and its round-trip tests compare only the derived figures, so they still pass.

### Not covered
- **The ball count is a two-SoC line, not a pinout.** The KPU's own I/O, power and ground balls are not counted.
- **No fcCSP mass is sourced,** and no 256-bit-memory package body was found for comparison.
- **The CoWoS height** reuses the FCBGA height.
- **The AMD masses and bodies come from different variants of one ball count**, for example the SFVD784 mass with the SFVA784 body.

### Tests
- **`test_swapc2_estimators.py` (`TestPackages`):**
  - the ball line and the full-array rule reproduce the TI anchors;
  - the A100 ratios;
  - each KPU chip has its tier's package and matches the estimators;
  - the body holds the die and grows with memory width;
  - the T768 is sized by its interposer;
  - a die past the family limit is refused;
  - mass is held past the last anchor;
  - `packages --check` is clean.
- **`test_kpu_memory_ip_rule.py`:** the die-cost test tolerates a 12FDX chip that has a `swapc2` block without `cost`.

## [0.61.0] - 2026-12-16

Every KPU die carries its own host (project owner's design): an Andes AX46MPV RISC-V multicore with 1024-bit vectors runs the OS, and an AnDLA I370 deep-learning accelerator sits beside the KPU tiles. They cooperate with the tiles through shared memory, messages and resource credits, as an Orin's or IQ8275's CPU does with its accelerators. This replaces 0.59.0's separate, unchosen host SoC on the module: the host is on the die, so `port_host` resolves a KPU module's ports to its KPU die again.

### Breaking
- **The 20 KPU dies grow by their host.** Die area, transistors, leakage and, by up to 0.3 W, some TDPs change (T64 x4 on N16: 65.9 -> 73.5 mm2). graphs' KPU round-trip tests compare against these figures, and they match its KPU SKU generator exactly.

### Added
- **A CPU block and an NPU block on every KPU die,** after the KPU block. The configuration scales with the SKU: 4 cores and 512 MACs on the H64 and T64, 8 and 1024 on the T128, 16 and 2048 on the T256, T512 and T768. Both share the KPU's DRAM.
- **Four host `silicon_bin` blocks** (`host_cpu`, `host_cpu_sram`, `andla_i370`, `andla_sram`) on the uncore power domain. Andes publishes no area, so they are estimates, marked in the YAMLs: 25 Mtx per core plus 5 Mtx of cluster logic; 64 KiB L1 and 256 KiB L2 per core; 0.012 Mtx per MAC plus 4 Mtx of control; MACs / 4 KiB of local memory.
- **`CPUISAExtension.SCALAR_RISCV` and `RVV`.**
- **Two Andes sources** in `data/sources/documents.yaml`: the AX46MPV announcement (up to 16 cores per cluster, 8-stage dual-issue, BF16, private L2) and the I370 v2.0 release (32 to 2048 MACs).
- **Their limits as observations** (`observations/licensable_ip.yaml`, new quantity `mac_units`): 1 to 16 AX46MPV cores per cluster and 32 to 2048 I370 MACs. `test_kpu_host.py` holds every KPU die inside them.

### Changed
- **`port_host` takes a die whose blocks are not all accelerator fabric as a host,** so a KPU die with its CPU block serves its module's ports. The 18 KPU module ports go from `no_host` back to their die's node: the TSMC ones proven, the 12FDX ones `no_ip`.
- **The nine T64 modules** mirror the new SKU power, and their notes describe the on-die host instead of an unchosen module SoC. The 12FDX modules regain their "no USB 3 or MIPI D-PHY IP" `to_be_validated` line.
- **Every die's transistor total is regenerated, not only the host's share.** Main's totals were from before graphs' generator counted tile-carried logic (#172), so they were 13 to 254 Mtx below its roll-up; the new totals are the silicon_bin plus the tiles' own logic, exactly as the generator sums them. On the H64 the die area and idle power move with them (N16: 48.4 -> 49.5 mm2 before the host).
- **Die and chip costs follow the area,** for example the T64 x4 chip cost is $5.74 -> $6.47 on N16 and $5.35 -> $5.86 on N7; the T256 on N16 is $28.60 -> $33.17.
- **`load_kpus()` serves a die with one KPU block beside other blocks,** leaving those blocks out of the legacy `KPUEntry`. graphs takes its KPU SKU list from it.

### Not covered
- **The host's dynamic power is not in any TDP:** graphs' power model covers the KPU tiles, so the host adds only its leakage.

### Tests
- **`test_kpu_host.py` (new):** each KPU die has one CPU and one NPU block after the KPU block, configured by SKU, sharing the KPU's memory, with the estimated host silicon in the die.
- **`test_kpu_io_ip_rule.py`:** module ports are hosted by the KPU die and found per node (TSMC proven, 12FDX `no_ip`); a KPU-only die serves no ports (`no_host`); a named host, a Jetson in a system and a Hailo card resolve as expected.

## [0.60.0] - 2026-12-15

A pipeline record: a robot's autonomy pipeline, stage by stage at its loop rates, and its results per machine and placement (branes-ai/embodied-ai-workloads#47). embodied-ai-workloads publishes each stage's latency and energy under the definition's keys, rates and sizes, and mission-capability's energy and endurance model reads them.

### Added
- **`PipelineEntry`** (`pipelines.py`, catalog data in `data/pipelines/`, `load_pipelines()`): a pipeline's stages in order. Each `PipelineStage` has a key, a rate (`rate_hz`, or `rate_range_hz` for a stage given as a range), a `coverage` (`measured`, `planned`, `not_covered`), and, when measured, the workload's `model_id` and its size as `parameters`.
- **`isr_quadrotor`:** the ISR pipeline of embodied-ai-workloads' pipeline view. IMU (ESKF, 200 Hz, 32 landmarks), VIO (MSCKF, 20 Hz, 100 features, a window of 10) and tracking (`mtt`, 20 Hz, 32 targets) are measured; detection (10-30 Hz), mapping (1 Hz) and control (100 Hz) are planned.
- **`PipelineResult`:** one machine's pipeline in one placement (`cpu`, `device`, `best_per_stage`, `mixed`), either `composed` from each stage's stand-alone runs (with `picked_by` latency or energy, and the `result_ids` of every stage's run) or measured `concurrent`ly (with the whole pipeline's `measured_power`). Stages without a result are listed in `not_measured`, so they add nothing to the totals.
- **Derived numbers are computed fields,** so they cannot disagree with the inputs:
  - per stage: `deadline_ms` (1000 / rate), `meets_deadline` (p99 within it), `compute_ms_per_s` (mean latency x rate) and `power_w` (energy per update above idle x rate);
  - per result: `compute_ms_per_s` per executor, `power_w` summed (None if a stage has none) and `keeps_rates` (False when a stage misses its deadline or an executor is busy more than 1000 ms a second).
- **Stage results reject impossible measurements:** a negative or non-finite latency, an infinite rate, or a non-finite energy. A negative mean would cancel another stage's busy time, and a NaN compares False with the budget, so either would pass an impossible placement. A negative finite energy stays valid; `power_w` clamps it to 0.
- **`PipelineResult.check_against(entry)`:** the result's disagreements with its definition: a stage at another rate or workload, or at parameters that lack or change one of the definition's (more are allowed: a run's `eliminate` or `batch`), a stage that is not measured there, and a stage the result does not account for.

### Tests
- **`test_pipelines.py`:** the ISR stages pin embodied-ai-workloads' keys, rates and sizes; the definition and result rules; the derived numbers; `check_against`; a JSON round trip.

## [0.59.0] - 2026-12-15

A KPU module's ports are served by its host SoC, not the KPU die: they are no longer checked on the KPU die's node. The module carries an SoC that can make a stand-alone SBC (Jetson, Snapdragon / Dragonwing or Apple M class), not yet chosen.

### Breaking
- **`IPFinding.process_node_id` is `str | None`:** None for a `no_host` finding, which has no node. No downstream repo reads it.

### Added
- **`port_host()`:** the product whose silicon serves a product's ports. It is a `contains` entry with `role: host`; else the product's own die, or the first contained product found in depth, whose blocks are not all accelerator fabric (`ACCELERATOR_BLOCKS`: KPU, NPU, TPU, CGRA, DPU).
- **`IPFindingKind.NO_HOST`:** the ports' processor is not in the catalog. It is a gap with no node and no rule verdict.
- **A named host on the market proves its ports** ("served by ..., which is on the market"); one not on the market is checked on its own node as before.

### Changed
- **All 18 KPU module ports are `no_host`,** where #169 had the TSMC ones proven on the KPU die's node. The catalog's USB 3 and D-PHY proofs on N16 and N7 stay; they are what a host SoC on those nodes would be built from.
- **The nine KPU module notes** name the host SoC, say it is left out of the module's power, mass and cost, and say the KPU-to-host link is unspecified. The 12FDX modules drop their "no USB 3 or MIPI D-PHY IP" `to_be_validated` line: those ports are not on the 12FDX die.

### Tests
- **`test_kpu_io_ip_rule.py`:** every KPU module port is `no_host`; a named host serves the ports (a QCS6490 host proves them on N6); a Jetson in a system is found in depth; a Hailo M.2 card has no host. The catalog proofs are checked directly.

## [0.58.0] - 2026-12-15

A packaged-chip cost for every product that has a die cost, the 14 TSMC KPU chips among them (RFC 0001 R1.2: "plus per-unit package and test adders").

### Added
- **`CostSpec.chip_cost_usd`:** the variable cost of one packaged, tested chip, the die cost plus assembly, test and packaging (ATP).
  - Like `die_cost_usd`, it has no margin and no NRE, so `resolve_swapc2` passes it through (`ResolvedSWaPC2.chip_cost_usd`) but never uses it as a unit cost.
- **`atp_cost_v1`** in `scripts/swapc2_estimators.py`: chip cost = die cost x (1 + ATP fraction). `products --write` now writes it alongside the die cost.
- **The ATP fraction, 0.3348,** from the CSET 2020 report's appendix: "dividing the ATP market of $81.5 billion by the fab market of $243.5 billion equals 33.48% percent". It is recorded as source-DB quantity `atp_cost_fraction`.
  - The fraction is industry-wide. CSET: "We lack access to data on assembly, test, and packaging costs by node."
  - ATP has a fixed per-package part, so the fraction likely understates it for small dies. The observation notes this.

### Changed
- **35 products gain `chip_cost_usd`,** among them the KPU chips: for example, the T64 x4 is $4.30 -> $5.74 on N16 and $4.01 -> $5.35 on N7.

### Tests
- **`test_swapc2_estimators.py`:** a chip cost exists exactly when a die cost does and equals die x 1.3348; resolution passes it through and keeps it out of the unit cost.
## [0.59.0] - 2026-12-15 (#173; #174 reused this number)

The N7 H64 auto1 runs its LPDDR5 at the N16 H64's 4266 MT/s, so the H64 pair again differs only in its process node (graphs#410).

### Changed
- **`kpu_h64_auto1_lp5x4_7nm_tsmc_hpc`: LPDDR5 at 4266 MT/s, 34.128 GB/s**, down from 6400 MT/s and 51.2 GB/s.
  - **Why:** the H64 exists at N16 and N7 so that graphs' E2 ladder compares two dies that differ only in their node, with deliberately identical memory. 0.54.0 held the N16 H64 at 4266, the rate the 16 nm generation has proven, and split the pair. N7 could run the part at 6400, but its H64 now matches N16 (project owner's decision, 2026-12-15).
  - It is the one N7 SKU below its part's rated speed. `docs/kpu-memory-interfaces.md` records the exception.

### Tests
- **`test_kpu_memory_ip_rule.py`:** the rated-speed rule names the N7 H64 as its exception. A new test holds the H64 pair to the same protocol and rate, and to the same declared memory subsystem.
- **`test_silicon_ip.py`:** the N7 H64's finding is at 4266.

## [0.58.0] - 2026-12-15 (#172; #171 reused this number)

A systolic tile can declare the sizes of its own logic: its L1 buffers, ports, control, CSRs and queues (graphs#362).

### Added
- **`SystolicTile.logic`**: an optional list of `SystolicTileLogic` parts. Each part is a `SystolicTileLogicPart`, with `storage_bits` (held in flip-flops), `control_transistors`, `source` and `notes`.
  - **Part names** are kpu-gen's blocks: `a_buffers`, `b_buffers`, `w_buffers`, `result_path`, `streamer_control`, `combiner`, `block_mover_load`, `block_mover_store`, `l3_port`, `noc_port`, `csrs` and `queues`.
  - **What a part does:** branes-silicon's area model (graphs#409, `systolic_tile_logic`) derives every part except `queues` from the tile spec. A declared part replaces the derived one, so kpu-gen can state its RTL's exact sizes. `queues` can only be declared, since their widths are the command layouts', which the spec does not give.
  - **None** (the default) leaves every part derived. No catalog tile declares any.
  - **Rules:** a part may appear once, sizes are non-negative, and only a systolic tile has the field.

### Tests
- **`test_kpu_tile_kinds_b3.py`:** the field is optional, a declaration round-trips through validation and serialization (the tile-kind union included), and the rules hold.

## [0.57.0] - 2026-12-15

Die cost for every TSMC 16 nm product, the six N16 KPU chips among them, from a sourced N16 defect density (RFC 0001 R1.2, `silicon_cost_v1`).

### Added
- **A TSMC N16 defect density: 0.10 per cm² at the start of volume production.** Source: Cadence's Breakfast Bytes report of TSMC's 2016 Technology Symposium, "D0 is now a record low <0.06. Was 0.1 when production started."
  - The project owner chose the start-of-production figure over the later <0.06, as the conservative one.
  - The quote has caveats, recorded with the observation: it states no unit (per cm² is assumed), and it names the node only in the preceding sentence. Cadence's page refuses the fetch, so it was read through a verbatim copy in an AnandTech forum post.
- **Die costs** on the six N16 KPU chips: $3.07 for the H64, $4.30 / $4.80 / $5.84 for the T64 x4 / x8 / x16, $9.17 for the T128 and $21.43 for the T256. The other N16 products get one too: Hailo-8, Hailo-10H, TI TDA4AL / VH / VL / VM, Google TPU v3, and the Cadence, CEVA, Synopsys and Vitis AI IP cores.

### Changed
- **The six GF 12FDX KPU chips' `to_be_validated` list gains a line:** no wafer price or defect density is sourced for the node, so the die has no cost estimate.

### Tests
- **`test_swapc2_estimators.py`:** N16 KPU chips are eligible for a die cost; 12FDX chips are not.
- **`test_kpu_memory_ip_rule.py`:** every KPU chip has a die cost except on 12FDX, whose list records why.

## [0.56.0] - 2026-12-14

PHY direction is recorded and checked. Every TSMC KPU module port is now silicon proven, and no catalog row is counted for a direction its source does not state (#160).

### Added
- **`IPDirection`** (`rx`, `tx`, `rx_tx`) and **`NodeAvailability.direction`:** the direction a PHY works in, as its source states it. None means the source does not say.
- **`IO_PORT_DIRECTION`:** a `camera_csi` port needs a receiver.
- **The finding kind `direction_not_confirmed`:** the interface is proven only by rows that state no direction. `IPFinding.direction` records the direction needed.
- **`check_interface(..., direction=None)`:**
  - a row stated to work the other way doesn't offer the interface;
  - a row with no stated direction offers it but can't prove it.
- **Silicon IP:**
  - T2M MIPI D-PHY Rx on TSMC 16FFC, 12FFC and 7nm: silicon proven, 6 Gb/s per lane;
  - T2M USB 3.2 Gen2 PHY on TSMC 7FF: silicon proven, 10 Gb/s. Its page contradicts itself about the node, which is noted;
  - Silvaco (Mixel) C-PHY/D-PHY combo parts, listed with direction and per-lane rate: CSI-2 RX on 16FFC, N7 and N6, and Universal on 16FFC.

### Changed
- **KPU module ports:**
  - N7 USB 3: `rate_not_confirmed` -> `proven`;
  - N7 CSI: `no_ip` -> `proven`;
  - N16 CSI: still `proven`, now by the T2M receiver. The Synopsys 16FF+ D-PHY alone gives `direction_not_confirmed`.

### Tests
- **`test_silicon_ip.py`:** the direction rules.
- **`test_kpu_io_ip_rule.py`:** the proofs for each port; camera ports need `rx`; a proof with no stated direction isn't enough.

## [0.55.0] - 2026-12-14

KPU module I/O ports are checked against the IP catalog and dated by the prevailing-node rule (#160). See the new "Module I/O interfaces" section of `docs/kpu-memory-interfaces.md`.

### Added
- **`data/interface-specs/` and `InterfaceSpecEntry`:** published specifications with their highest per-lane rate and a quoted publication date. `load_interface_specs()` loads them; `spec_for()` returns the earliest at a rate. The four entries:
  - USB 3.0 (2008-11);
  - USB 3.2 (2017-09);
  - MIPI D-PHY v1.2 (2014-09);
  - JEDEC JESD238 HBM3 (2022-01).
- **`IPProtocol.USB3` and `IPProtocol.MIPI_DPHY`**, with rates per lane in MT/s.
- **`IO_PORTS`:** the protocol and rate a port implies: `usb3` is USB 3 at 5 GT/s, and `camera_csi` is D-PHY at 2.5 Gb/s per lane. Ethernet is not checked, because its PHY is a separate chip.
- **Silicon IP:**
  - GUC USB 3.1 PHY on TSMC 16FF+, silicon proven to 10 Gb/s;
  - Synopsys MIPI D-PHY on 16FF+, silicon proven at 2.5 Gb/s per lane;
  - M31 USB 3.2 Gen2/Gen1 PHY, listed on 16FFC, 12FFC, N7 and N6, and silicon proven on 7nm, with no rate stated for any node.

### Changed
- **`check_ip_availability()`** also checks a module or board's ports, on the node of the silicon it contains. It takes a `specs` argument, which defaults to the packaged catalog.
- **How an interface is dated:** by its DRAM part, else by its specification. The T768's HBM3, formerly `no_component`, is now dated by JESD238 and prevailing on N7.
- **KPU module ports:**
  - N16: USB 3 and CSI are `proven`.
  - N7: USB 3 is `rate_not_confirmed`, and CSI is `no_ip`.
  - 12FDX: both are `no_ip`. The 12FDX modules' `to_be_validated` gains a line for them.

### Tests
- **New `test_kpu_io_ip_rule.py`:** the specs; the rule's USB 3.2 bound; the per-node findings of every module port; HBM3 dated by its spec.
- **`test_silicon_ip.py`:** a stated rate may be quoted in Gb/s.

## [0.54.0] - 2026-12-14

KPU memory is driven by its DRAM part, bounded by a prevailing-node integrity rule, with IP availability still flagged until confirmed (#160). See `docs/kpu-memory-interfaces.md`.

### Added
- **`availability.py`:** `DatedEvent`, `NodeVerdict`, `node_verdict()` and `PREVAILING_WINDOW_YEARS` (5).
  - **The assumption:** if a part (or a spec) is available at a date, the processes prevailing then have PHYs for it.
  - **The rule:** a process prevails if its generation reached volume production within 5 years before that date. Newer generations count; older ones are design errors.
  - **The bounds:** LPDDR5X on N7 (4 years) must prevail; USB 3.2 on a 28 nm-generation 22 nm node (6 years) must not.
- **`ProcessNodeEntry.generation` and `.generation_volume_production`.** Set for TSMC N16 and N12 (16 nm, 2015) and N7 and N6 (7 nm, 2018), quoted from TSMC's 2015 and 2018 annual reports. GF 12FDX has a generation but no date: no source says it reached volume.
- **`MemoryDeviceSpec.available_since`** on the three Micron DRAM parts: LPDDR5 6400 (2020, media kit) and LPDDR5X 8533 (2022-11, mass production release).
- **`ComputeProduct.to_be_validated`:** what a design rests on that no source confirms, one line each. Omitted from dumps when empty. Set on the nine GF 12FDX SKUs and modules.
- **`NodeAvailability.assumption`.** A row resting on an assumption never counts as proof.
- **New finding kind `assumed`:** an interface supported only by assumed rows.
- **`check_ip_availability()` now applies the rule** to each finding: `component_id`, `component_available`, `node_verdict` and `node_detail`, plus `is_design_error`. It also exports `dram_component_for()`. `process_nodes` and `components` default to the packaged catalog.
- **The OPENEDGES LPDDR5X PHY on `tsmc_n7`** at 8533 MT/s, silicon proven, from its Nov 2023 release. The release names no foundry: the TSMC N7 mapping is the project owner's assumption, recorded in the row, so the finding is `assumed`.

### Changed
- **TSMC N7 T-series SKUs and modules:** LPDDR5X 8533 (68.264 / 136.528 / 273.056 / 546.112 GB/s), with the LPDDR5X module part. The H64 stays on LPDDR5 6400.
- **TSMC N16 SKUs and modules:** LPDDR5 4266 (34.128 / 68.256 / 136.512 GB/s), the 6400 part held at the rate LPDDR5 is silicon proven to on 12FFC, the same generation; the T128 was 6000.
- **GF 12FDX SKUs and modules:** LPDDR5X 8500 -> LPDDR5 6400, marked `to_be_validated`. Both the node's date and its IP are flagged.
- Every KPU interface is still a gap (`is_gap`); none is confirmed.

### Tests
- New `test_kpu_memory_ip_rule.py`:
  - the rule's bounds and its edge cases;
  - each KPU SKU at a catalog part's rated speed, N16 held at the 12FFC-proven 4266;
  - designs marked to be validated exactly when the rule cannot date their node (the 12FDX ones);
  - no KPU node too old;
  - the per-node verdicts;
  - every KPU interface still a gap;
  - modules matching their SKUs and parts.
- `test_silicon_ip.py`: assumed rows never prove; sourced proof beats an assumption; the KPU findings at the new rates.

## [0.53.0] - 2026-12-13

More memory IP in the silicon IP catalog (#160): Synopsys LPDDR5 and HBM3 PHYs on TSMC nodes.

### Added
- **`synopsys_lpddr5_4_4x_phy_tsmc`**: LPDDR5/4X/4 PHY listed on TSMC 16nm, 12nm, N7, N6 and N5.
- **`synopsys_hbm3_phy_tsmc`**: HBM3 PHY listed on TSMC N7, N6 and N5.
- Both come from Design And Reuse catalog listings whose titles name TSMC and the nodes. Each listing gives one rate for the whole product (6400 / 7200 Mbps), not per node. So, as with OPENEDGES' N16 row, no row states a rate, and every row is `listed`: neither listing makes a silicon claim.

### Changed (catalog findings)
- **`kpu_h64_auto1_lp5x4_7nm_tsmc_hpc`** (LPDDR5 on N7) and **`kpu_t768_16x8_hbm3x16_7nm_tsmc_hpc`** (HBM3 on N7) move from `no_ip` to `rate_not_confirmed`.
- **16 nm SKUs:** LPDDR5 at 6000-6400 MT/s stays `rate_not_confirmed`, now with two listed PHYs.
- **Still `no_ip`:** LPDDR5X on N7 and on GF 12FDX. OPENEDGES' silicon-proven 7nm LPDDR5X PHY (8533 Mbps, November 2023 release) names no foundry, so it isn't mapped to N7.

### Tests
- `test_silicon_ip.py`: the N7 LPDDR5 and HBM3 findings, N7 LPDDR5X still `no_ip`, and the second PHY on N16.

## [0.52.0] - 2026-12-13

The `systolic_int8_ws` accumulator can be sized on every KPU process node (#96).

### Fixed
- **`sram_hp` (dual-port, 8T) on `tsmc_n16` and `gf_12fdx`**, the two KPU nodes that lacked it. The tile-class library's systolic accumulator declares `sram_hp`, so a SKU on those nodes couldn't size that memory, and graphs skipped it as an unsupported library (graphs#268 Phase C1). All values are THEORETICAL and derived from the node's own `sram_hd`, by the ratios the other nodes use:
  - **Density:** `sram_hd` x 180/280, giving 52.1 / 32.1 Mtx/mm².
  - **Leakage:** `sram_hd` x 2.4, `tsmc_n7`'s ratio, giving 0.0072 / 0.0036 W/mm².
  - **Access energy:** `sram_hd` x 0.40/0.15, `tsmc_n7`'s ratio, giving 0.80 / 0.67 pJ/byte.
- **`intel_core_i7_1185gre` memory bandwidth** 68.3 -> 68.256 GB/s. The 0.48.0 estimate implied 4269 MT/s, above LPDDR4X's JEDEC maximum of 4266 (Intel's "LPDDR4x-4267"), and `test_memory_rate_limits.py` (#159) caught it.

### Tests
- `test_kpu_tile_class_library_b6.py`: each tile class's local memories must have a density, a leakage and (for SRAM) an access energy on every node a KPU SKU targets. The test fails on the previous node data. A second test pins the systolic accumulator to `sram_hp`.

## [0.51.0] - 2026-12-13

A silicon IP availability catalog (#160): which interface IP is licensable on which process node, at what rate. A SKU's memory interface is only buildable if someone sells a PHY for it on the SKU's node at the SKU's rate, and the catalog did not record that.

### Added
- **`silicon_ip`:** `SiliconIPEntry`, one licensable PHY or controller, with a `NodeAvailability` row per process node:
  - each row has the protocols and the node exactly as the source writes it;
  - the maximum rate it states, or `null` when it states none for that node;
  - a status from the source's own words: `silicon_proven`, `listed` or `announced`;
  - a cited source document and an exact quote.
- **`load_silicon_ip()`** reads `data/silicon-ip/<vendor>/`.
- **`check_ip_availability()`** checks each product's memory interfaces: a block's memory type, and the rate its bandwidth implies over its bus width, on its die's node.
  - It skips products on the market (`market.is_available`), which are their own evidence that their IP exists.
  - Each finding is `no_ip`, `rate_not_confirmed`, `unproven` or `proven`; every outcome but `proven` is a gap.
  - `check_interface()` checks one interface; `check_silicon_ip_references()` checks that rows name known nodes and documents.
- **First data**, three PHYs, each quote checked against the live page on 2026-12-13:
  - **Dolphin Technology,** combo DDR4 / LPDDR5 PHY on TSMC 12FFC: silicon proven to 4266 Mbps. That is the combo's one stated rate, not LPDDR5's own.
  - **T2M,** DDR5 / DDR4 / LPDDR5 combo PHY on TSMC 12FFC: LPDDR5 to 4800 MT/s, DDR5 to 5400 and DDR4 to 3200. It is listed only: the page text makes no silicon claim.
  - **OPENEDGES,** LPDDR5X/5/4X/4 PHY: listed at "16nm", mapped to TSMC N16 with a note, with no rate for the node. Its "12nm" and "7/6nm" are not mapped, since more than one foundry sells nodes by those names.

### What the check reports on today's catalog
- **The 16 nm KPU SKUs (T64, T128, T256, H64):** LPDDR5 at 6000-6400 MT/s is `rate_not_confirmed`. A PHY is listed on N16, but no source states a rate for it there.
- **The GF 12FDX SKUs:** no LPDDR5X IP is known (`no_ip`).
- **The 7 nm SKUs:** no LPDDR5, LPDDR5X or HBM3 IP is in the catalog yet (`no_ip`).
- **On TSMC 12FFC:** LPDDR5 is silicon proven to 4266 MT/s, listed to 4800, and not confirmed at 6400.

### Fixed
- **`test_memory_rate_limits.py`:** LPDDR4 / 4X's maximum is 4267 (JESD209-4's 4266.67), and a rate within 0.1% of the maximum passes. The Core i7-1185GRE's LPDDR4X-4267 at a rounded 68.3 GB/s works back to 4269 MT/s and failed on main.

### Tests
- New `test_silicon_ip.py` (17 tests): the catalog and its references, quoted rates, each finding outcome (rates compared without slack), skipping products on the market, and the catalog's current findings.
- `test_sources.py`: a document may be cited by a silicon IP row instead of an observation.

## [0.50.0] - 2026-12-13

`load_hardware()` is now a shim over the product catalog (RFC 0001 S3, item 6), as `load_kpus()` already is.

### Breaking
- **`PowerSpec.input_voltage_v`** is `list[float] | None` (was `list[float]`): `None` when unpublished. A product that states a TDP but no input voltage, such as the Jetson modules, keeps its TDP and power modes. Code reading the field must handle `None`. Under the 0.x rule (`CLAUDE.md`), this bumps the minor version.

### Changed
- **`load_hardware()`** serves every module / board / system `ComputeProduct` as a `HardwareEntry`, keyed by product id, and emits a `DeprecationWarning`; use `load_compute_products()`.
  - It returns 34 entries (was 18): the 16 converted platforms, 16 more (the KPU module concepts, VOXL 2, IQ-8275 EVK, SECO SMARC, Arduino Ventuno Q, four more Jetson SKUs), and the two AMD NUCs, which are still read from `data/hardware/`.
  - `Registry` loads the same entries without the warning.
- **Six renamed platforms** answer to their old ids in `Registry.hardware` (`get`, `[]`, `in`), `Registry.get_compatible_models()` and `Registry.is_compatible()`; a model citing an old id is found by the current one too. The old ids are `hailo_8_m2`, `hailo_8l_m2`, `hailo_10h_m2`, `elma_vpx3_tl_xeon_w`, `elma_raptor_x5_vnxplus` and `elma_raptor_r7x_vnxplus`; `resolve_hardware_id()` maps them. The dict `load_hardware()` returns has current ids only.
- **Model and use-case data** cite the Hailo M.2 modules by their current ids.
- **Software versions:**
  - The Hailo-8 and Hailo-8L M.2 modules' Dataflow Compiler version is 3.28; the retired records gave 4.18, the paired HailoRT version (Hailo Model Zoo v2.12 getting-started guide).
  - The Jetson T4000 needs JetPack 7.1, the first release to support it, not the Thor template's 7.0. The generator takes a per-SKU `sdk_version`.

### Added
- **`hardware_shim`:** `compute_product_to_hardware_entry()`, `resolve_hardware_id()`, `LEGACY_HARDWARE_IDS`, exported from the package.
  - `LEGACY_HARDWARE_LINKS` carries the 13 retired records' `chip_id` / `gpu_id` links, so `Registry.get_gpu_for_hardware()` still finds the Jetson GPUs.
  - Lifecycle: last-time-buy maps to `legacy`. Memory: a system without its own summary reports a contained product's summary, at any depth, before any block memory.
  - It reports the product's peaks (an unpublished zero becomes `None`), memory, mass, size, TDP and one power mode per thermal profile, software, suitability and price.
  - It derives the hardware type and paradigm from the compute blocks, an accelerator ahead of the CPU. It derives quantization support from the precisions the blocks run.
- **Products:** `software` (OS, SDK, frameworks, runtimes) and `market.suitable_for`, carried over from the retired `HardwareEntry` files for the 16 converted platforms. For the Jetson SKUs they come from the generator: `software` per family template, `suitable_for` per SKU. The Raptors' runtimes drop TensorRT, which applies only to the Orin NX option.

### Removed
- **The 16 converted `data/hardware/` files** (7 Jetson, 3 Hailo M.2, 2 Raspberry Pi, JetSys-5330, VPX3-TL, 2 Raptors).
- **Their tests:** `test_legacy_hardware_hailo.py`, `test_legacy_hardware_jetson.py`, and the legacy-agreement tests in the v14 product tests. The products are held to the source DB by their own tests.

### Tests
- New `test_hardware_shim.py` (53 tests): scope, renamed ids, adapter fields, retired chip / GPU links, lifecycle and contained memory, the deprecation warning, compatibility queries by former ids, and that every hardware id the data cites resolves.

## [0.49.0] - 2026-12-13

A CPU's matrix units are a server of their own in the XUE analysis. Apple's AMX units, which run Accelerate's BLAS, sit beside the cores' FP and vector pipes, with their own peak: an M2's two units reach 1758 GFLOP/s FP32, against 604 for its cores' NEON pipes. Measured against the pipes, an Accelerate gemm showed an efficiency of 226%.

### Added
- **`Server.MATRIX` (`"matrix"`):** a CPU's matrix units (Apple AMX, Arm SME, Intel AMX). Like a CPU, it requires `server_units`: its units, one per CPU cluster on Apple silicon.

### Changed
- **`Server.CPU`:** its description says what it covers: the FP and vector pipes of all the cores, which execute scalar and SIMD floating point alike.

## [0.48.0] - 2026-12-13

Six KPU SKUs and three modules stated LPDDR5 at 8000 MT/s, above LPDDR5's 6400 MT/s maximum (JESD209-5): the three 16 nm T64s, the 16 nm T256 and both H64 auto1 SKUs. Their bandwidth is brought down to 6400 MT/s. The 16 nm T64 modules can then compute their DRAM power on the LPDDR5 part they already list (graphs#373).

### Fixed
- **16 nm T64 SKUs and modules:** memory bandwidth at 6400 MT/s. The 64-bit SKU drops from 64 to 51.2 GB/s, the 128-bit from 128 to 102.4 GB/s and the 256-bit from 256 to 204.8 GB/s.
  - SKUs: `kpu_t64_32x32_lp5x{4,8,16}_16nm_tsmc_ffp`, whose memory-PHY note now states the rate.
  - Modules: `branes_kpu_t64_module_16nm_tsmc_ffp` and `branes_kpu_t64_lp5x{8,16}_module_16nm_tsmc_ffp`.
- **`kpu_t256_32x32_lp5x16_16nm_tsmc_ffp`:** 256 to 204.8 GB/s.
- **`kpu_h64_auto1_lp5x4_{16nm_tsmc_ffp,7nm_tsmc_hpc}`:** 64 to 51.2 GB/s, with the rate in the memory-PHY note.
  - Compute, die area, transistors and power are unchanged.

### Tests
- `test_memory_rate_limits.py` (new): no compute product's memory block implies a per-pin rate above its type's JEDEC maximum (LPDDR4 / 4X 4266, LPDDR5 6400). LPDDR5X is left out: it is checked against the rating of the packages a module lists.
- `test_kpu_t64_module.py`: every T64 module, not only the LPDDR5X ones, lists packages of its own memory type rated at its stated rate.
- `test_kpu_performance_rollup_b5.py`: the default-profile test picks a product with a power block. It had failed on main since 0.46.0, when `broadcom_bcm2712` (no power block) became the first product without a KPU block.
The Elma-listed legacy entries (RFC 0001 S3, item 5). Two of them turned out to be other vendors' products: the VPX3-TL card is ADLINK's, which Elma resold, and the Raptor-X5 / R7x systems are Trident Infosol's. Trident's page doesn't mention Elma.

### Added
- **`intel_xeon_w_11865mre`** and **`intel_core_i7_1185gre`** (`chip`), from Intel ARK, CPU block only (D1).
  - **Stated:** cores, threads, (configurable) TDPs and their base clocks, caches, memory types and channels, AVX-512, and the recommended price ($480, $490).
  - **Headline, derived at the default base clock:** 0.666 / 0.230 TFLOPS FP32. Per-core ops (one AVX-512 FMA unit, VNNI) are estimates.
- **`adlink_vpx3_tl_w11865mre_m32`** (`board`, 3U VPX), from ADLINK's datasheet. It contains the Xeon.
  - **Stated:** temperature (-40 to 85 C at the wedge locks), storage, shock, altitude, interfaces, 32 GB DDR4 ECC, conduction cooling.
  - **Unset:** mass, outline, blade power, price.
- **`trident_raptor_x5`** and **`trident_raptor_r7x`** (`system`, VNX+), from Trident's page. Each contains the i7-1185GRE.
  - **Stated:** size, mass (standard configuration), 28 VDC, -40 to 71 C, MIL-STD-810H / 461G / 704F / 1275F.
  - The Orin NX "GPGPU Option" isn't in `contains`.
  - **Unset:** power draw, price.
- **Source DB:**
  - Documents: `intel_ark_xeon_w_11865mre`, `intel_ark_core_i7_1185gre`, `adlink_vpx3_tl_ds`, `trident_raptor_page`.
  - New `observations/embedded_cpus.yaml` (12 observations).
  - 18 observations added to `rugged_systems.yaml`.

### Fixed
- **Legacy `elma_vpx3_tl_xeon_w`:**
  - Vendor is now `adlink`.
  - Removed as unsourced: the mass (400 g), size, power modes and typical power.
  - FP32 corrected from 0.9 to 0.666 TFLOPS: Intel gives 2.6 GHz at 45 W, not 2.8 GHz.
  - PCIe lanes corrected from 8 to 16: the XMC x8 plus the P1 Dataplane x4 and Expansion Plane x4.
  - The SOSA module profile and the ADLINK datasheet are now recorded.
- **Legacy `elma_raptor_x5_vnxplus` / `elma_raptor_r7x_vnxplus`:**
  - Vendor is now `trident`.
  - Removed as unsourced: the power modes, TDP, typical power, storage temperature and interfaces.
  - FP32 corrected from 0.15 to 0.230 TFLOPS; memory bandwidth corrected from 34.1 to 68.3 GB/s.

### Removed
- **Legacy `elma_flexvnx_8slot` and `elma_compacframe_7slot_ai`** (`HardwareEntry`), the two Elma development chassis. They hold no compute, so they can't be a `ComputeProduct` (a `system` needs dies or `contains`), and their mass, size, temperature and power figures had no source. `load_hardware()` now returns 18 entries.

### Tests
- `test_compute_product_v14_elma_conversions.py`: structure, the chips held to ARK observations, the SWaP-C² figures held to the source DB, unpublished values unset, agreement with the legacy entries, and the dropped chassis.
- Catalog counts: CPU products 11 -> 13, Intel 4 -> 6.

## [0.47.0] - 2026-12-13

The NVIDIA Jetson TX2 8GB module (RFC 0001 S3, item 3), from NVIDIA's product page only: the module data sheet (DS-08435) is behind NVIDIA's developer login and was not read.

### Added
- **`nvidia_jetson_tx2_8gb`** (`kind: module`), hand-written (the Jetson generator has Orin and Thor templates only), with the GPU block inline and no CPU block, as the Orin / Thor modules.
  - **Stated:** 256-core Pascal GPU at up to 1.3 GHz, 8GB 128-bit LPDDR4 at 59.7 GB/s, 7.5-15 W.
  - **Headline:** FP32 0.666 TFLOPS, derived as 256 x 2 x 1.3 GHz; FP16 at twice that is NVIDIA's "1.33 TFLOPS". No INT8 figure is published, so `int8_tops` is 0.
  - **Unset:** mass, height (so no `swapc2.size`), operating temperature, input voltage, price, process node, die size, transistors, per-mode clocks.
  - **Estimated, because the GPU block schema requires them:** 2 SMs of 128 cores, L1 / L2, energies, controllers, fabric. The single 15W profile runs at the stated maximum GPU clock.
- **Source DB:** document `nvidia_jetson_tx2_page` and 12 `jetson_som` observations.

### Fixed
- **Legacy `nvidia_jetson_tx2_8gb`** (`HardwareEntry`): the mass (85 g), height (16 mm), per-mode clocks, typical power, INT8 estimate (1.3 TOPS) and price ($399) had no source and are removed. Temperature and input voltage are kept, marked as unverified.

### Tests
- `test_compute_product_v14_jetson_tx2.py`: figures held to the source DB, headline derivation, unpublished figures unset, legacy agreement.
- `test_sources.py`: 10 Jetson modules in the source DB. The TX2 is exempt from the named-power-mode check, since NVIDIA's page gives only a range.

## [0.46.0] - 2026-12-13

The Raspberry Pi 4 and 5 and their Broadcom SoCs (RFC 0001 S3, item 2). Both chips carry a CPU block only: a D1 decision (2026-12-13), since neither Broadcom nor Raspberry Pi publishes a VideoCore GPU structure or peak.

### Added
- **`broadcom_bcm2711`** and **`broadcom_bcm2712`** (`kind: chip`), each one die with one CPU block (4 x Cortex-A72 / Cortex-A76).
  - **Stated:** core count and clock (1.8 GHz from the October 2026 Pi 4 brief, where the 2024 datasheet says 1.5 GHz; 2.4 GHz), caches, memory type and size; for the BCM2712 also 16 nm, a 32-bit LPDDR4X bus and 17 GB/s.
  - **Unset, unpublished (#134):** process node id (the BCM2712's foundry is not stated), die size, transistors, silicon bin, die clocks, package, power envelope.
  - **Estimated, because the CPU block schema requires them:** per-core ops per clock (Arm's optimization guides could not be read), energies, the BCM2711's bus width and the cluster fabric. The headline is derived from them at the stated clock: BCM2711 57.6 GFLOPS FP32 / 115 GOPS INT8, BCM2712 154 GFLOPS / 614 GOPS.
- **`raspberry_pi_4_8gb`** and **`raspberry_pi_5_8gb`** (`kind: board`), containing them, with list price ($165 / $175, 8GB), operating temperature, supply voltage and the Pi 5 size (85 x 56 mm board from the brief, 18.976 mm high from the STEP model's z extent).
  - **Unset:** board mass (no source gives one), the Pi 4 height (the drawing gives component heights, not the PCB thickness or underside, and there is no Pi 4 STEP model), and power envelopes. Raspberry Pi states only a typical bare-board current, so `resolve_swapc2` cannot run on these boards, as for the Arduino Ventuno Q.
- **Source DB:** five Raspberry Pi documents and `observations/single_board_computers.yaml` (category `sbc`, 18 observations), and a `current` quantity (`a`) for the documented typical and recommended-supply currents.

### Fixed
- **Legacy `raspberry_pi_4_8gb` and `raspberry_pi_5_8gb`** (`HardwareEntry`) corrected against the same sources:
  - price $75 / $80 -> $165 / $175 (list, 8GB);
  - Pi 5 operating temperature 0-50 -> 0-70 C; Pi 5 memory bandwidth 34.1 -> 17 GB/s; Pi 5 height 17 -> 18.976 mm;
  - mass (46 g), Pi 4 dimensions, TDP (7.5 / 12 W), storage temperature and the Idle / Active power modes had no source and are removed. The one power mode left, Typical, is the documented bare-board current at 5.1 V (3.06 / 4.08 W);
  - FP32 peak set to the chips' derived estimate.

### Tests
- `test_compute_product_v14_raspberry_pi.py`: structure (CPU block only), headline = cores x ops x the brief's clock, every SWaP-C² value held to the source DB, unpublished figures unset, legacy entries agree with the products.
- Catalog-count tests: CPU products 9 -> 11.

## [0.45.0] - 2026-12-13

What a throughput, utilization and efficiency (XUE) analysis needs from an operator-workload run (branes-ai/embodied-ai-workloads#4).

### Added
- **`BenchmarkResult.utilization`** (`UtilizationMetrics`): the bottleneck operator (`fma`), its work per update in flops (an FMA counts two), the server that executes it, and that server's busy time over the timed window.
  - **X:** throughput, `work_per_update` times the updates, divided by `window_s`.
  - **U:** utilization, `busy_s / (window_s * server_units)`. A record is rejected when `utilization` differs from that quotient by more than a relative 1e-6. A sampled source stores `busy_s` as its mean busy fraction times the window. U is nominally at most 1, but is stored as read, so a sampled counter can read slightly above.
  - **`server_units`:** required for a `cpu` server, since it is the machine's core count: a 1-core run on 12 cores must not claim U = 100%. Any other server defaults to 1.
  - **E:** efficiency, X over the server's peak at 100% utilization. The peak is a property of the hardware, not of the run, so it is not a result field.
- **`Server`:** `cpu`, `gpu`, `npu` or `kpu`. `cpu` means all of the machine's CPU cores, whatever number the run used, so builds on one core and on all cores are measured on one scale.
- **`UtilizationSource`:** where the busy time came from. The workloads read:
  - `process_cpu_time`;
  - `drm_fdinfo`: the process's `drm-engine-*` time;
  - `kgsl_gpubusy`: Qualcomm's busy counters;
  - `tegra_gpu_load`: Jetson sysfs, sampled;
  - `powermetrics`: the GPU's active residency.

  `counters` and `estimate` are also accepted.

The Hailo-8L chip and its M.2 module, the first of the remaining RFC 0001 S3 hardware conversions.

### Added
- **`hailo_hailo_8l`** (`kind: chip`): the Hailo-8L, from Hailo's product pages.
  - **Stated:** 13 TOPS (precision not given; recorded as INT8, as Hailo's other TOPS figures), no external DRAM, 1.5 W typical, -40 to 85 C.
  - **Unset, not published:** process node, die size, transistors, silicon bin, clocks, package, power envelope, INT4, launch date. The legacy chip entry's 7 nm and 2022-01-01 have no source and are not used.
  - **Estimated, because the NPU block schema requires them:** the block is the Hailo-8's with half its dataflow units (16 x 500 INT8 ops/clock at 1.6 GHz = 12.8 TOPS). It states no per-block peak, so the D4 roll-up uses the 13 TOPS headline.
- **`hailo_8l_m2_2280_bm`** (`kind: module`, HM21LB1C2LAE), containing `hailo_hailo_8l`. Size, profile powers (1.4, 1.9 and 6.6 W), TDP, maximum and qty-1 price are the source-DB figures recorded in 0.20.0. No source gives a mass, so `swapc2.weight` is unset and resolution returns no mass, as for the Hailo-10H module. The profiles' 1600 MHz clock is an estimate (Hailo publishes none).

### Tests
- `test_compute_product_v14_hailo_m2_yaml.py` holds the 8L module to the source DB and checks that the chip's unpublished figures stay unset.
- `test_legacy_hardware_hailo.py` compares the legacy `hailo_8l_m2` with the new module.
- Catalog-count tests: Hailo chips 2 -> 3, NPU products 3 -> 4.

## [0.44.0] - 2026-12-13

An LPDDR5X part with datasheet power, so the KPU T64 modules' memory power can be computed (branes-ai/graphs#373).

### Added
- **Micron MT62F1G64D4EK-023 WT:C** (`micron_mt62f1g64d4ek`): 8 GB x64 LPDDR5X at 8533 MT/s, four 16 Gb x16 dies, one channel each, one rank, 441-ball TFBGA (14 x 14 mm).
  - **Source:** Micron Y52P LPDDR5X datasheet, Rev. H 03/2025.
  - **Currents:** 88 from Table 18 (WT, x16 mode, 8533 Mb/s) and Table 20 (self refresh at 25, 45, 65 and 85 C). Table 20 gives VDD2L and VDDQ in uA below 85 C; they are stored in mA.
  - **Typical values:** IDD4RQ, and self refresh at 25, 45 and 65 C (Table 20, note 1). Everything else is the maximum.
  - **Caveat:** Micron's IDD4R/IDD4W pattern is more stringent than JEDEC's, so those values run slightly high (note 6).

### Changed
- **The KPU T64 modules that state LPDDR5X** (7 nm and 12 nm, at 64, 128 and 256 bits) list the new part as their stand-in, in place of the 6400 MT/s LPDDR5 package, which they ran faster than its IDD table.
- **The 16 nm modules keep the LPDDR5 stand-in:** they state LPDDR5 at 64 GB/s per 64 bits, 8000 MT/s, which is above that part's 6400 MT/s, so their memory power stays a gap.
- **Tests:** the variants' parts are compared without the memory part, since it follows the module's memory type. A module stating LPDDR5X must list LPDDR5X packages rated at its rate, with power data.

## [0.43.0] - 2026-12-13

The published high-current bitcells (#142). Version 0.42.0 deferred them because each one revises its library's density.

### Changed
- **`sram_hc` densities from published 6T cells**, replacing ratios to the HD cell. Each library's notes keep the earlier value:

  | Node | Bitcell | Density (Mtx/mm^2) | Source |
  |---|---|---|---|
  | Intel 7 | 0.0441 um^2 | 155.3 -> 136.0 | IEDM 2017 / ISSCC 2018 |
  | N5 | 0.025 um^2 | 233.1 -> 240.0 | IEDM 2019 |
  | GF 12LP | 0.080 um^2, 14LPP's 1:2:2 cell | 77.8 -> 75.0 | IEDM 2017 table |

- **Mapping:** the Intel and GF cells are labelled "high-performance" by their sources. They are single-port, so they belong to this schema's high-current family; `sram_hp` is dual-port.

### Not found in public sources
- **Dual-port (`sram_hp`) bitcell areas** for any node.
- **Register-file bitcell areas.** TSMC's 5 nm register file (ISSCC 2021) gives a 16T cell but not its area, so no node has a `register_file` library.
- **Intel's 0.0367 um^2 low-voltage cell** has no family here.

## [0.42.0] - 2026-12-12

A process node's manufacturing description (#142): its interconnect, its logic libraries' track heights and gate densities, a bitcell per family including register files, its I/O pad and its gate delays. Each carries a source and a confidence, as the densities do. The catalog is filled from public sources only; a value none of them gives stays unset, never guessed. Foundry PDK figures are under NDA and stay out of this repository.

### Added
- **`ProcessNodeEntry.metal_stack`** (`MetalStack`): the metal layer count, the stack's tiers, and `backside_power` (`BacksidePower`: `none`, `bspdn`, `powervia`).
- **`ProcessNodeEntry.io_pad`** (`IOPad`): the pad pitch and size, `arrangement` (`PadArrangement`: inline or staggered), and the flip-chip bump pitch.
- **`ProcessNodeEntry.delay`** (`GateDelays`): the FO4 inverter delay, and the NAND2 FO4 delay per `Corner` (SS, TT, FF), each a `CornerDelay` with its supply and temperature.
- **`LibraryDensity.track_height` and `mgates_per_mm2`**, for logic libraries only (`LOGIC_CLASSES`); a validator rejects them on any other library.
- **`CircuitClass.REGISTER_FILE`**, a bitcell family: `bitcell_um2` and `bitcell_transistors` now apply to it as to the SRAM families (`BITCELL_CLASSES`).
- Unset, every new field stays out of dumps, so entries that do not use them serialize as before.

### Data
- **Every node's `metal_stack`** says it has no backside power, which first ships at the 2 nm class (Intel 20A/18A PowerVia, TSMC A16 Super Power Rail).
  - **Layer counts** where a public source gives one: N65 9 (TSMC), N7 12 with its tiers (IEDM 2016), Intel 7 17 (client dies) and Intel 3 21 (its largest of 14, 18 and 21).
- **Track heights** where the source names the catalog's library:
  - N16: 10.5, 9 and 7.5 (Synopsys DesignWare 16FFC);
  - N12: 6;
  - N7 HD: 6;
  - N5 HD: 6 (WikiChip's estimate);
  - GF 12LP: 9 and 7.5.
- **Corrections from the same sources:**
  - **N7's balanced library** is the 6-track H240 cell, whose density its 91 Mtx/mm^2 is. It was labelled "7.5T HD".
  - **N16's HP library** no longer claims 16-track cells.
- **Not found in public sources**, so unset everywhere:
  - I/O pads, bump pitches and gate delays;
  - gate densities;
  - layer counts for the other twelve nodes.

  The published HC, HP and register-file bitcells (Intel 7, N5, GF 12LP) are not added here: by 0.40.0's convention an SRAM density is its bitcell's, so adding them revises those libraries' densities, which moves graphs' derived figures, a separate change.

## [0.41.0] - 2026-12-12

### Added
- **`PowerSource.INA232`** (`"ina232"`): an INA232 monitor on a board's supply input, as on the Arduino Ventuno Q (its 20 V USB-C input), for embodied-ai-workloads' board-level energy numbers there.

## [0.40.0] - 2026-12-12

SRAM densities become bitcell densities, and the KPU SKUs' derived figures follow graphs' placed-density model (graphs#371): a library's recorded density is what its cells pack, and the tools apply the utilization and macro efficiency that placed silicon reaches.

**Upgrade note:** graphs must move to this release together with its graphs#371 change, which applies a logic utilization and an SRAM array efficiency of 0.65. Without that change, graphs reads these bitcell densities as macro densities and prices SRAM about 1.5x too dense, so too small; its KPU round-trip and TDP-drift tests fail.

### Changed
- **`LibraryDensity` gains `bitcell_um2` and `bitcell_transistors`** for SRAM libraries; an unset count means 6T (`transistors_per_bitcell`). A validator rejects either field on a non-SRAM library, and an SRAM density above its bitcell's limit (`transistors_per_bitcell / bitcell_um2`).

### Data
- **SRAM densities are bitcell densities** (transistors / bitcell area, with no macro periphery) on every process node with a published bitcell. Each records its bitcell, and its notes say graphs applies the array efficiency. For example, N7's HD SRAM is 222.2 Mtx/mm2 (a 0.027 um2 bitcell), N5's 285.7 (0.021), Intel 7's 192.3 (0.0312), GF 28 nm's 48.3 (0.124) and N16's 81.0 (0.074).
  - **What moved:** the old figures mixed conventions. Some were above their bitcell's limit (N7's 280 > 222), and others below it with periphery folded in (GF 28 nm's 28 < 48). The values are floored to 0.1 Mtx/mm2, so they never exceed the limit.
  - **HC and HP libraries** without a cited bitcell are scaled by the HD library's ratio.
  - **GF 12FDX** has no published bitcell and is unchanged.
- **Every KPU SKU's die area and die cost are regenerated by graphs' KPU SKU generator** under the placed-density model.
  - **Die area:** dies grow 19-47%. For example, the T64 at 7 nm goes from 20.8 to 28.1 mm2, the T512 at 7 nm from 136.2 to 193.4 mm2, and the T768 from 190.4 to 252.4 mm2. The memory PHYs, whose area is set by their bump pads, do not grow, so the larger a die's PHY share, the less it grows: the 256-bit T64 at 7 nm grows 19%, the T512 at 12 nm 47%.
  - **Power:** graphs prices leakage on the library cells, not on the placed area, so idle power and TDPs move by at most 0.05 W and 0.1 W, from SRAM's new densities.
  - **Die cost:** `silicon_cost_v1` is recomputed on the 7 nm SKUs.
  - **The T64 modules** mirror their SKU's power figures.

### Tests
- `tests/test_sram_bitcell.py`: every SRAM library with a bitcell is within its limit, and every SRAM HD library has one (GF 12FDX excepted). Pinned SRAM densities in four product tests move to the bitcell values.

## [0.39.0] - 2026-12-12

Operator-workload results in `BenchmarkResult`, for branes-ai/embodied-ai-workloads: linear algebra workloads (state estimation, MPC, a transformer stage) measured on each machine, backend and memory space. Every new field is optional, so existing results still validate.

### Added
- **`Backend`:** `cpu`, `cuda`, `hip`, `metal`, `vulkan`, `kpu`, as MTL5's build options name them. A vendor library under a backend (cuBLAS, MPS) goes in `runtime_version`.
- **`MemorySpace`:** `host`, `device`, `shared`, `copy`, the four spaces of MTL5's `mtl5_bench`. The space says what a time includes (for `copy`, the transfers both ways).
- **`PrecisionMetrics`:** the error of one run against a reference in a higher precision. It has the number format and the reference's, absolute, relative and RMS errors with the norm they use, and a tolerance. For a quantized model it has cosine similarity and KL divergence against the F32 model. `AccuracyMetrics` stays the dataset accuracy of a model. `BenchmarkResult.precision` holds it.
- **`BenchmarkConditions`:** `backend`, `memory_space`, `parameters` (the workload's sizes by name), `compiler`, `compiler_flags`, `threads`, `cpu_governor` and `clocks`.
- **`PowerMetrics`:** `source` (`PowerSource`: INA3221, RAPL, powermetrics, an external meter or an estimate), `scope` (`PowerScope`: board, module, package or one rail), `rail`, and `idle_subtracted`, so each energy number says where it came from and what it covers.
- **`Reproducibility.dependencies`:** the libraries measured, each with its commit or version, such as MTL5 and synapse.
- **Package exports:** these, plus `BenchmarkConditions` and `Reproducibility`, from `embodied_schemas`.

### Changed
- `BenchmarkResult.model_id` and `variant` descriptions: an operator workload puts its workload id in `model_id`, and its number format in `variant`.

## [0.38.0] - 2026-12-12

DRAM device power data for a memory energy model (graphs#373): the rails and the JEDEC IDD currents, as the datasheet states them.

### Added
- **`embodied_schemas.dram_power`:**
  - `DramRail`: VDD1, VDD2, VDD2H, VDD2L and VDDQ, covering LPDDR4X and LPDDR5.
  - `RailVoltage`: nominal voltage with a min/max range.
  - `IddState`: the LPDDR IDD states, from IDD0 through IDD6DS.
  - `IddCurrent`: per die, in mA, `max` or `typical`, with a case temperature for self refresh.
  - `DramPowerSpec`: speed bin, temperature grade, rails, currents, test conditions and source. Its validators reject a duplicate rail, a current on an unlisted rail, a duplicate (state, rail, temperature) and an inverted voltage range. Lookups: `rail_voltage()` and `current()`.
- **`MemoryDeviceSpec`:** `dies`, `ranks` (per channel) and `power`. All three are DRAM-only.

### Data
- **Micron MT62F1G64D8EK and MT62F512M64D4EK (LPDDR5, 6400 Mb/s, AIT):**
  - Die and rank counts: 8 dies in 2 ranks, and 4 dies in 1 rank. Each die is one x16 channel.
  - Rail voltages from the datasheet's Features.
  - 88 per-die IDD currents: Table 7 (Single Die, AIT column) and Table 8 (self refresh and deep sleep at 25, 95, 105 and 125 C).
  - Source: Micron 441b x64 Automotive LPDDR5 datasheet, Rev. G 10/2023.
  - The values are maxima over process, voltage and temperature, with two exceptions, both marked `typical` as the datasheet states them: IDD4RQ (read I/O on VDDQ, at 5 pF and 25 C), and self refresh and deep sleep at 25 C (Table 8, note 1: typical at nominal VDD, reference only).

## [0.37.0] - 2026-12-12

The KPU SKUs' derived figures under graphs' new memory-PHY area (graphs#370): a PHY's area is set by its bump pads and barely shrinks with the node.

**Upgrade note:** graphs must move to this release together with its graphs#370 change. Pinning 0.37.0 without it fails graphs' KPU round-trip and TDP-drift tests, which compare its model against these figures.

### Data
- **Every KPU SKU's die area, power and die cost are regenerated by graphs' KPU SKU generator** with the PHY model of graphs#370. The model takes a PHY's area from its memory type and channel width, scaled weakly with the node: `(node_nm / 16) ** 0.2`. Before, the silicon_bin's PHY transistors were priced at the node's analog density, which shrinks with the node. The anchor is an x32 LPDDR4X PHY in GF 12LP+ at 2.89 mm2 (arXiv:2503.11654), which its authors say is "determined by the number of bump pads".
  - **7 nm LPDDR5 SKUs:** the PHYs about double. For example the T64 goes from 17.9 to 20.8 mm2, the 256-bit T64 from 27.0 to 38.3 mm2, and the T512 from 113.2 to 136.2 mm2.
  - **12 nm and 16 nm SKUs:** a few percent larger.
  - **T768 (eight 512-bit HBM3 controllers, 7 nm):** 330.0 goes to 190.4 mm2. The silicon_bin's 25 mm2 per controller becomes the model's 7.4 mm2, or about 15 mm2 per 1024-bit stack. There is no published HBM3 PHY area; a 2026 estimate of a 1024-bit wide PHY is 8 x 2.5 mm (arXiv:2611.10930).
  - **Power:** leakage follows area, so idle power moves by up to 0.05 W and some TDPs by 0.1 W (the T768's by up to 0.5 W).
  - **Die cost:** `silicon_cost_v1` recomputed on the 7 nm SKUs.
  - **The T64 modules** mirror their SKU's new power figures.
- Transistor counts and the silicon_bin blocks are unchanged.

### Tests
- A wider T64 SKU's TDPs may now rise with its width, from the extra PHYs' leakage, but never fall.

## [0.36.0] - 2026-12-11

A T64 memory-width sweep: 128- and 256-bit versions of the T64 SKUs and module concepts, for the memory-bound (transformer) comparison (graphs#360).

### Data
- **Six KPU SKUs, `kpu_t64_32x32_lp5x8_*` (128-bit) and `kpu_t64_32x32_lp5x16_*` (256-bit),** at 7 nm, 12 nm and 16 nm.
  - **What changes:** each is the lp5x4 SKU with only its memory interface widened. Channels, controllers, capacity and bandwidth scale by 2 or 4, so 7 nm reaches 136 or 272 GB/s and 16 or 32 GB.
  - **Derived figures:** graphs' KPU SKU generator derives the die area, transistors and idle power. The extra memory PHYs grow the 7 nm die from 17.9 to 21.0 and 27.0 mm2.
  - **TDP:** unchanged, because the power model sizes DRAM PHY power from the default workload's traffic, not from the width.
  - **Die cost:** `silicon_cost_v1` fills it at 7 nm, as on the lp5x4 SKUs.
- **Six module concepts, `branes_kpu_t64_lp5x8_module_*` and `branes_kpu_t64_lp5x16_module_*`:** the T64 module with 2 or 4 of the stand-in x64 memory packages, one per 64 bits. Everything else is the same.

### Tests
- The catalog-size pins go from 14 to 20 KPU SKUs, and the expected-id and engineering-sample sets list the new entries.
- The T64 module tests run over all nine node and width variants.
- A new test checks that a wide SKU changes only its memory interface, die area, transistors and idle power.

## [0.35.0] - 2026-12-11

The first part masses in the catalog (graphs#360 G2 calibration data).

### Data
- **`mass_g` on `generic_capacitor_0402`, `_0603` and `_0805`:** each is a representative ceramic capacitor's mass per piece, from Murata datasheets.
  - **0402:** 1.6 mg for a 0.1 uF part (GRM155R61E104KA87). The notes record the 10 uF part's 3.1 mg.
  - **0603:** 6.3 mg for a 1 uF part (GRM188R71C105KA12).
  - **0805:** 19 mg for a 10 uF part (GRM21BR71A106KE51).
  - Each mass works out to about 6 g/cm3 over the datasheet body, which fits a ceramic capacitor.
- **Still gaps:**
  - Resistors: no manufacturer figure verified.
  - The Micron LPDDR5 packages: distributor listings imply 8-11 g/cm3, so they likely include packaging and were rejected.
  - Every connector: Samtec material declarations need a browser, and the Molex, JST and Hirose sites refused automated requests.

## [0.34.0] - 2026-12-11

Datasheet PCB outlines for the Jetson Orin NX and Orin Nano (graphs#360 G2 calibration data).

### Data
- **`board.pcb.outline_mm`** on the four Orin NX and Nano entries: the module size, 69.6 x 45 mm, and the PCB thickness, 1.20 mm.
  - The thickness is the drawing label "1.20+-0.12 PCB THICKNESS". For the Nano it comes from DS-11105-001 v1.5, page 48. For the NX it comes from DS-10712-001 v1.0, page 40, a new source `nvidia_jetson_orin_nx_ds_v1_0`, because the v1.7 copy in hand has no drawing.
  - New observations `height` with the variant `pcb_thickness`, one per SKU.
  - Layers, copper and material stay gaps.
  - The drawings' component heights (4.08 and 5.08 mm max on top, 1.40 mm max on the bottom) are not recorded, because `PCBSpec` has no field for them.

### Fixed
- **`generate_jetson_skus.py`:** the module envelope used any `height` observation, so a variant such as `pcb_thickness` would have become the module's height. It now uses only observations without a variant. The same fix is applied to the check in `test_legacy_hardware_jetson.py`.

## [0.33.0] - 2026-12-11

Unpublished chip figures are gaps, not estimates (resolves #134).

### Changed
- **`Die`:** `process_node_id`, `die_size_mm2`, `transistors_billion`, `silicon_bin` and `clocks` are now optional. None means the vendor doesn't publish the value, and dumps leave the field out.
  - A die with a KPU block must still state all five, because KPU dies are generated.
- **`ComputeProduct.power`:** now optional. None means the vendor publishes no power envelope, and dumps leave it out.
  - A product with a KPU block must still state its power envelope.
- **Readers handle the gaps:**
  - `aggregate_peak` and `block_peak_ops`: a KPU block with no clock has no peak.
  - Thermal-profile checks are skipped when there is no envelope.
  - `resolve_swapc2` raises `ValueError` for a product with no power envelope. With no thermal profile, nothing binds cooling.
  - `swapc2_estimators.die_cost_eligible` skips dies with no size or node.

### Data
- **`qualcomm_iq8275`:**
  - The estimated die figures (node, size, transistors, clocks) and power envelope are removed, and so is the die cost derived from them.
  - The CPU's stated 2.35 GHz boost is kept in the notes.
  - Still estimated, because the DSP block schema requires them: the NPU clock and HMX / HVX split, L1 size, DRAM access energy and the block's thermal profile.
- **`qualcomm_iq8275_evk` and `arduino_ventuno_q`:** the power envelopes that copied the SoC's estimate are removed.
  - With them go the integral cooling entries `qualcomm_iq8275_evk_integral_fan` and `arduino_ventuno_q_integral_fan`, which only those envelopes bound. Each board's size still includes its heatsink and fan.

### Consumers
- Code that reads these fields from any product, not only KPUs, must handle None. In graphs, the vendor resource-model loaders and `cli/list_compute_products.py` read them for every product.

## [0.32.0] - 2026-12-11

Parts lists and placements for the two IQ-8275 boards (resolves #124).

- **`arduino_ventuno_q`: layout from Arduino's STEP model (ABX00181).**
  - **Exact placements:** every part the model names by part number, 35 parts from 22 new board-component entries. They include the RJ45, the stacked USB-A, the M.2 key M socket, HDMI, USB-C, the DC jack, the camera FPCs, the Samtec bottom strips, the UNO and 2 x 5 headers, the JST connectors, switches, spacers and the INA232.
    - Each part's size is its bounding box in the model (basis derived).
    - The three screw terminals are placed as a group, because the model's bodies overlap.
  - **Passives:** listed by package (379 0201 resistors, 258 0201 capacitors, and so on) but not placed, as on VOXL 2. New generic entries: 0201 resistor and capacitor, 0603 and 0805 resistors, 1206 capacitor.
  - **Not catalogued:** 148 parts that the model names only by a generated number. That includes every IC except the INA232, so the SoC and memory are not placed. Also LEDs, ESD arrays and discretes.
- **`qualcomm_iq8275_evk`: illustrative layout.** No CAD model is public, so this layout comes from the labelled mainboard figure on Qualcomm's EVK device-overview page.
  - **PCB outline:** estimated at 100 x 100 x 1.6 mm, inside the 106 x 106 mm base.
  - **28 illustrative placements:** the 26 labelled connectors and switches, the NFA765A M.2 card and the FT4232HL. Sizes are estimated from the figure, and heights are typical values for each part type.
    - Parts with no published part number get EVK-specific entries (`iq8275_evk_*`).
  - **Listed, not placed:** 10 ICs named in the brief (QCA8081, HD3SS3220 x2, GL3590, LT8713SX, ICM-42688, TMP411, MAX98357A x2, TLE9255W, AMC6821, ST33 TPM).
  - **Not placed:** the IQ-8275M module, which holds the SoC, two PMICs and the LPDDR5. It isn't visible from the top.
- **Tests:** `check_board_layout` is clean (no errors, no warnings) for both boards.

## [0.31.0] - 2026-12-10

Qualcomm Dragonwing IQ-8275 and two boards built on it (#124; compute
module SWaP estimator, branes-ai/graphs#360).

- **Added `qualcomm_iq8275`:** the 40 INT8 TOPS QCS8275-0-AA. The 20 TOPS
  QCS8275-0-AC is the same chip at lower clocks, described in the notes.
  - **Stated** (Qualcomm IQ8 product brief, Rev C): CPU clocks, HMX x2 and
    HVX x4, 40 TOPS, 64-bit LPDDR5 / 5x up to 32 GB, FCBGA 25 x 25 mm,
    -40 to 125 C junction, and the I/O.
  - **Estimated, because the schema requires them** and Qualcomm does not
    publish them: process node (N5), die size, transistor count, NPU clock,
    the HMX / HVX split, L1 size, DRAM access energy, and the whole power
    envelope (one 15 W profile on active cooling). Each is marked
    "estimate" in the YAML and listed in the notes. The die cost follows
    from the estimated die size. #134 proposes making these fields
    optional, so they can become gaps.
  - **Derived:** memory bandwidth, 51.2 GB/s (64-bit x 6400 MT/s).
- **Added `qualcomm_iq8275_evk`** (EVK-IQ8275-STARTER-1.0): 106 x 106 x
  46 mm, 12 GB LPDDR5, 12-36 V input, heatsink and fan, from Qualcomm's EVK
  brief.
- **Added `arduino_ventuno_q`** (new vendor `arduino`): 16 GB LPDDR5,
  7-24 V input (screw terminal; USB-C 5 V separate), M.2 on PCIe Gen4 x4. Size 160.7 x 103.0 x 34.2 mm (with heatsink and fan) and a
  160 x 100 x 2.0 mm PCB outline, both measured from Arduino's STEP model
  (ABX00181). The STM32H5 microcontroller is not in the catalog, so it is not
  in `contains`.
- **Gaps on both boards:** mass, price and component placements (the EVK has
  no public CAD model). Their power mirrors the SoC's estimate.
- **Added cooling `arduino_ventuno_q_integral_fan` and
  `qualcomm_iq8275_evk_integral_fan`:** the boards' sizes include their
  heatsink and fan (measured from the STEP model for the Ventuno Q; assumed
  for the EVK, whose brief does not say). So, like
  `elma_jetsys_5330_enclosure`, these add 0 mass, volume and cost and
  `resolve_swapc2` does not count the cooler twice. max_total_w,
  ambient_c_max and power density are placeholders.

## [0.30.0] - 2026-12-10

KPU-T64 module concept (#125; compute module SWaP estimator,
branes-ai/graphs#360).

- **Added:** `branes_kpu_t64_module_16nm_tsmc_ffp` (the default, plan
  decision D1), plus `_7nm_tsmc_hpc` and `_12nm_gf_fdx` as process-node
  variants for a sweep.
  - **Shape:** each is a `module` (vendor `branes`) containing its T64 SKU,
    with power and performance mirrored from the SKU.
  - **Memory:** one 8 GB x64 LPDDR5 package, matching the SKU's 8 GB,
    64-bit memory. The 7 nm and 12 nm SKUs use LPDDR5X, and the catalog has
    no LPDDR5X package yet, so the LPDDR5 package stands in there; the
    entry's memory says LPDDR5X and the part's note says it is a stand-in.
  - **I/O list:** `interfaces` (4 CSI cameras, 1 GbE, 1 USB 3) and the
    carrier and power connectors on the parts list.
  - **No PCB, placement, size, mass or cost:** graphs derives those (G2),
    so here they stay gaps.
- **Concept assumptions, flagged in the notes:**
  - The I/O list and connectors are placeholders for a VOXL 2-class flight
    computer.
  - The T64 die states only a host interface, so where the host processor
    for that I/O lives is open.
  - `lifecycle: engineering_sample`; there is no concept lifecycle.
- **Tests:**
  - `tests/test_kpu_t64_module.py`: containment, mirrored power and
    performance, memory parts adding up to the SKU's memory, and the board
    left to graphs.
  - The engineering-sample inventory test lists the three concepts.

## [0.29.0] - 2026-12-10

Board data for ModalAI VOXL 2 and the Jetson Orin NX / Nano modules (#123;
compute module SWaP estimator, branes-ai/graphs#360).

- **Added:** `modalai_voxl2` (`kind: module`, contains `qualcomm_qrb5165`).
  - **SWaP-C²:** 70 x 36 mm and 16 g from ModalAI's feature matrix. The
    10.32 mm height is from the CAD.
  - **Board layout:** from ModalAI's public STEP model (PVT rev). PCB
    outline 70.0 x 36.0 x 1.0 mm.
  - **Placements (exact):** U1, the QRB5165, at 26.8 x 14.9 x 1.43 mm on the
    bottom; its LPDDR5 is inferred to be inside the package. Also the 11
    connectors named on ModalAI's connector page; J4 and J9 overhang the
    edge.
  - **Parts list:** the connectors plus 370 passives, classified by size in
    the CAD: 206 0402 caps, 145 0402 resistors, 14 0603 and 5 0805 caps.
  - **Not catalogued yet:** 34 other ICs and 87 other parts (diodes,
    inductors, filters, transistors; about 656 mm^2 of footprint), listed in the notes.
  - **Power and performance:** mirror the SoC entry; ModalAI publishes no
    module rating.
- **Added (catalog):** board components for the rest of VOXL 2's
  connectors: JST SH / GH headers, Molex power, Samtec ADF6 120-position,
  CUI USB-C. Also generic 0402 / 0603 / 0805 capacitors and a 0402 resistor.
  Body dimensions are taken from the VOXL 2 CAD (`derived`). The Samtec QSH
  and Hirose DF40 entries gain CAD dimensions. No part mass is known; none
  is set.
- **Added:** Jetson parts lists, through `scripts/jetson_templates/boards.yaml`
  and the generator. Each uses Micron stand-ins of the stated capacity and
  width:
  - Orin NX 16 GB: 2x 8 GB x64 ("2x 8GB" in the datasheet);
  - Orin NX 8 GB: 2x 4 GB x64;
  - Orin Nano 8 GB: 2x 4 GB x64, inferred from the NX 8 GB;
  - Orin Nano 4 GB: 1x 4 GB x64.
  There is no PCB outline (thickness not stated in any source in hand) and
  no placements (NVIDIA publishes only an envelope model).
- **Not done (gaps):**
  - AGX Orin boards, which need a package count and an eMMC source.
  - The reference carriers and the reference heatsink / fan entries: the
    NVIDIA design and thermal guides were not reachable.
  - Part masses.
  - Thermal figures (theta_jc / theta_jb, heatsink resistance curves).
- **Tests:** `tests/test_board_data_voxl2_jetson.py`, including a check
  that each Jetson parts list adds up to the stated capacity and bus width,
  and that the generator is in sync.

## [0.28.0] - 2026-12-10

Thermal-network fields for a lumped steady-state and transient model of a
compute module (#122; compute module SWaP estimator, branes-ai/graphs#360).
All additive and left out of dumps while unset. No catalog entry sets them
yet; seed values come with the board data (#123).

- **Added (`ProcessNodeEntry`):** leakage vs junction temperature.
  - `leakage_ref_temp_c` is the Tj at which `leakage_w_per_mm2` is stated.
  - `leakage_doubling_temp_c` and `leakage_temp_source` give the doubling
    model: leakage(T) = leakage(ref) x 2^((T - ref) / doubling).
  - A doubling temperature needs a reference temperature and a source.
  - `leakage_temp_factor(temp_c)` returns the factor, or None when the node
    has no temperature model. That is a gap, not "flat".
- **Added:** `Packaging.thermal` (`PackageThermalSpec`):
  junction-to-case and junction-to-board resistance (C/W), and die + package
  heat capacity (J/C).
- **Added (`CoolingSolutionEntry`):**
  - **`sink_to_ambient`:** resistance points over airflow, where 0 m/s is
    natural convection. Airflow strictly increasing; resistance never rising
    with more air.
  - **`sink_resistance_at(airflow_m_s)`:** interpolates linearly between
    points and holds the last value above the range (conservative). It
    returns None below the range.
  - **`convection_correlation`:** an id, for sized mechanism-class entries.
  - **Heat capacity and material:** `thermal_capacitance_j_per_c`, and
    `material` (`HeatsinkMaterial`) to derive heat capacity from mass.
  - **TIM resistance:** total (`tim_resistance_c_per_w`) or per area
    (`tim_specific_resistance_k_cm2_per_w`); one of the two, not both.
- **Added:** `thermal.py` with the shared types.
- **Tests:** `tests/test_thermal_fields.py`.

## [0.27.0] - 2026-12-10

Board layout: PCB spec, parts list and part placement on module / board /
system products (#121; compute module SWaP estimator, branes-ai/graphs#360).

- **Added:** `ComputeProduct.board: BoardLayout` (`board_layout.py`).
  - Optional, and rejected on chip / mcm / chiplet.
  - Left out of dumps while unset, so existing entries and graphs' goldens
    serialize as before.
- **Added:** `BoardLayout` has three parts, each optional:
  - **`pcb` (`PCBSpec`):** outline L x W x thickness as `SourcedDimensions`,
    plus layers, outer / inner copper oz and bare-board mass as
    `SourcedValue`. Also material, HDI, mounting holes and keep-outs (side,
    rectangle, height limit or no parts).
  - **`components`:** the parts list, as `BoardComponentRef` (board-component
    id, count, role). Silicon and sub-modules stay in `contains`.
  - **`placements`:** each `Placement` puts one listed component, one
    contained product, or one of the product's own dies (as its package)
    on a side. A die takes its body from `body_mm`; a product from
    `body_mm` when given, else from its SWaP-C² size. `overhangs_edge`
    marks an edge-mount part whose body intentionally extends past the
    outline. It takes a center x / y and a rotation. A
    group (`quantity` > 1) takes a region; a single part may not. Each placement is `exact` or
    `illustrative`.
- **Added:** validation on load:
  - instance ids are unique and parts are listed once;
  - placed components are on the parts list and placed no more often than
    listed;
  - placements need a PCB outline, and centers, holes and keep-outs lie
    inside it.
- **Added:** `check_board_layout(products, components) -> (errors, warnings)`
  checks against the board-component catalog:
  - every parts-list id resolves;
  - placed products are in `contains`;
  - bodies lie inside the outline, do not overlap on a side, and respect
    keep-out heights.
  Overlap and keep-out use the rotated bodies; the outline check uses their
  bounding boxes, which is exact against an axis-aligned outline. Geometry
  findings are errors for `exact` placements and warnings when an
  `illustrative` placement is involved. Parts with unknown dimensions, and
  package-on-package memory, are skipped. `validate_data_integrity()` fails
  on the errors.
- **Tests:** `tests/test_board_layout.py`.

## [0.26.0] - 2026-12-09

Board components: the parts on a compute module's PCB, so module size,
weight, power and BOM cost can be rolled up from parts (#120; compute module
SWaP estimator, branes-ai/graphs#360).

- **Added:** `BoardComponentEntry` (`board_component.py`). One part per
  entry: category (dram, flash, pmic, regulator, inductor, passive,
  oscillator, phy, connector, shield, thermal_interface, mounting, other),
  package, mount, pin count, body dimensions, mass, approximate unit cost
  (`CostSpec` at qty 1 / 1K; `die_cost_usd` rejected) and own power. Every
  figure is a `SourcedValue`. A part without `part_number` is generic (a
  JEDEC outline, a passive size). Quantities belong to the module, not the
  entry.
- **Added:** sub-specs, each allowed only on its categories:
  - `memory` (dram / flash): `dram_type` (the existing `MemoryType`) or
    `flash_type`, capacity, bus width, channels, data rate,
    package-on-package (PoP memory takes no board area).
  - `connector`: kind, positions, pitch, mated height, `mates_with`.
  - `converter` (pmic / regulator): input range, rails, current,
    efficiency in (0, 1].
- **Added:** `load_board_components()` over `data/board-components/<category>/`,
  and a catalog check, `check_board_component_references()`: every
  `mates_with` id is a connector and lists the part back. Both run in
  `validate_data_integrity()`, which also reports a board-component id used
  by more than one file (`find_duplicate_ids()`).
- **Added (catalog):** eight parts, datasheet or vendor-page figures only:
  - Micron LPDDR5 x64 441-ball TFBGA, 4 GB and 8 GB, and a 64 GB eMMC 5.1
    153-ball LFBGA. They stand in for the Jetson Orin DRAM and eMMC, whose
    part numbers NVIDIA does not release.
  - TE 2309413-1, the 260-position SO-DIMM socket for Orin Nano / NX
    carriers.
  - The Samtec QSH/QTH and Hirose DF40 60-position pairs on ModalAI VOXL 2.
  No source states a mass or a dated price for any of them, so none is set.
  The SO-DIMM stack height is left unset because its sources disagree.
- **Tests:** `tests/test_board_component.py`.

## [0.25.0] - 2026-11-14

Recorded after the fact (#118): the rename shipped in #119 without a CHANGELOG entry.

### Changed

- **The project is `embodied-ai-schemas`**, matching the other `embodied-ai-*` repositories.
  - **Repository:** `branes-ai/embodied-ai-schemas`. GitHub redirects the old URL.
  - **PyPI:** a new project, `embodied-ai-schemas`, published by trusted publishing. PyPI cannot rename a project, so `embodied-schemas` stays at 0.24.0. Existing pins and ranges keep resolving to it.
  - **Import package:** still `embodied_schemas`.
- **Moving an environment to the new name:** run `pip uninstall embodied-schemas` first, then install `embodied-ai-schemas`. Both install the same `embodied_schemas/` files, so removing the old package after installing the new one deletes the new one's files. To repair an environment where that happened, run `pip install --force-reinstall embodied-ai-schemas`.

## [0.24.0] - 2026-10-08

The Elma JetSys-5330 is the first `system` product, and the first product
that contains a catalog module (the NVIDIA Jetson AGX Orin 64GB). RFC 0001
phase S3, slice f.

- **Added:** `elma_jetsys_5330_orin` (`kind: system`) contains
  `nvidia_jetson_agx_orin_64gb`. Every SWaP-C² figure comes from Elma's
  datasheet (03.04.26):
  - **Size:** envelope 343.5 x 222.4 x 112.5 mm.
  - **Mass:** 7.6 kg, the upper end of 6.35-7.6 kg.
  - **Power:** input 16.5-50 VDC; system draw 52-130 W, with one 130 W
    profile at the GPU's 1.3 GHz.
  - **Temperature:** operating -40 to 55 C, storage -40 to 85 C.
  - **Ruggedization and I/O:** IP67, 40 g shock, and the I/O counts.
  - **Performance:** the headline is the module GPU at 1.3 GHz; FP32 is
    5.32 TFLOPS, against Elma's 5.3.
  - **Cost:** Elma quotes on request, so the system states no price. D5 rolls
    the 1K cost up from the module, as an estimated lower bound.
- **Added:** cooling entry `elma_jetsys_5330_enclosure`. The sealed
  enclosure is the heatsink, and its mass, size and cost are inside the
  system's own figures. It adds 0 g / 0 cm3 / $0, rated to 130 W and 55 C
  ambient. The fan kit is not modeled.
- **Added (source DB):**
  - New quantity `temperature` (C).
  - Document `elma_jetsys_5330_ds`.
  - `observations/rugged_systems.yaml`, with 16 JetSys-5330 figures.
- **Fixed:** the legacy `HardwareEntry` `elma_jetsys_5330_orin` now matches
  the datasheet:
  - **Input voltage:** 16.5-50 V; was 10-36 V.
  - **Operating temperature:** -40 to 55 C; was an "estimated" -40 to 71 C.
  - **Storage temperature:** -40 to 85 C.
  - **Envelope:** stated; it was missing.
  - **Mass:** 7.6 kg.
  - **FP32:** 5.3 TFLOPS; was 68.75.
  - **Interfaces:** from the datasheet.
  - **Power modes:** 52 / 130 W system configurations. The invented per-mode
    clocks and the typical power are dropped.
- **Tests:** `tests/test_compute_product_v14_elma_jetsys_5330.py`.

## [0.23.1] - 2026-10-08

Legacy `HardwareEntry` Jetson files corrected from the source DB. Data only;
no schema change.

- **Fixed:** the six legacy entries (AGX Orin 64GB / 32GB, Orin NX 16GB /
  8GB, Orin Nano 8GB, AGX Thor 128GB = T5000) now carry NVIDIA's module
  figures:
  - **Mass.** AGX Orin 306 g (was 200), Thor 350 g (was 280), NX / Nano 28 g
    (was 88-90).
  - **Size.** AGX 100 x 87 x 16 mm, Thor 100 x 87 x 15.29 mm, NX / Nano
    69.6 x 45 mm.
  - **Memory and cores.** Memory, bandwidth, CUDA and Tensor cores. Thor's
    Tensor Core count is unset, because NVIDIA withdrew it.
  - **INT8.** Sparse INT8 (FP8 on Thor), at MAXN_SUPER where NVIDIA
    publishes one.
  - **Power.** Maximum module power and NVIDIA's power modes. Thor is
    70 / 90 / 120 W plus MAXN at 130 W. Its 70 / 90 W GPU clocks are
    estimates derived from the 120 W clock.
  - **Price.** Current 1KU price; the old figures were dev-kit-like (e.g.
    AGX Orin 64GB $1999 -> $2999, Thor $2999 -> $4999).
  - **Orin Nano 8GB.** The entry described the Developer Kit and now
    describes the module: 5 V VDD_IN (4.75-5.25 V; was the Dev Kit's
    5-19 V) and the module datasheet URL.
  - **Orin NX.** VDD_IN 5-20 V, and the MAXN_SUPER mode states NVIDIA's
    minimum of 8 V.
- **Removed:** unsourced figures, which are now unset: CPU clocks, per-mode
  GPU clocks NVIDIA doesn't publish, and FP16 / BF16 / FP32 peaks, which
  were overstated by up to ~13x. Thor FP32 is NVIDIA's 8.064 TFLOPS at
  MAXN.
- **Source DB:** new quantity `input_voltage` (V). It holds VDD_IN for the
  Orin NX and Nano modules, quoted from NVIDIA DS-10712 v1.7 and
  DS-11105 v1.5.
- **Tests:** `tests/test_legacy_hardware_jetson.py` holds these entries to
  the NVIDIA observations: exact power-mode lists, each mode's own GPU
  clock, and VDD_IN.

## [0.23.0] - 2026-10-07

All 9 NVIDIA Jetson SKUs as `module` products, generated from a family
template plus the source DB. RFC 0001 phase S3, slice e, part 2.

**Generator** (`scripts/generate_jetson_skus.py --write | --check`). Each
family (NVIDIA Jetson Orin, NVIDIA Jetson Thor) has one hand-authored
template in `scripts/jetson_templates/`: its flagship SKU, with the
silicon, the GPU architecture and the calibrated thermal profiles. Every
SKU is that template plus its source-DB figures. `--check` runs as a test.

- **All SKUs:**
  - `kind: module`, packaging `board` / `som`;
  - `sku` with the NVIDIA name, FAQ part number and floorsweep (SMs, CUDA
    cores, Tensor cores, CPU cores);
  - SWaP-C²: dimensions where NVIDIA gives all three, mass, current 1KU
    price;
  - a memory summary;
  - launch 1KU price, with the launch date taken from that record's
    document.
- **Siblings:**
  - SMs from the floorsweep, checked against TPC × SMs per TPC;
  - memory capacity, bus width and bandwidth;
  - memory controllers and NoC scaled to the SKU;
  - boost clock = NVIDIA's max GPU clock;
  - **one thermal profile:** that clock at the module's maximum power.
    NVIDIA publishes each mode's watts but not its clock, so lower modes
    are omitted rather than guessed.
  - Peaks come from the template's own fabric arithmetic. That arithmetic
    reproduces both flagships' stored peaks and NVIDIA's published FP32:
    T5000 8.064, T4000 4.700 TFLOPS.
- **Flagships** (AGX Orin 64GB, AGX Thor 128GB / T5000) keep their
  calibrated profiles and peaks. Their market data is now sourced:
  - AGX Orin 64GB `launch_msrp_usd` 1999 → **1599**. $1,999 was the dev-kit
    price; NVIDIA's module 1KU launch price is $1,599.
  - Thor `launch_date` 2025-12-01 → **2025-08-25**.
- **Thor flagship (T5000) power modes now follow NVIDIA:**
  - profiles 70 W / 90 W / **120 W (default)** / MAXN, with
    `max_power_watts` **130** (the Total Module Power). These replace the
    projected 30 / 60 / 100 W profiles and their efficiency / Vdd figures,
    which had no Thor silicon behind them.
  - 120 W (1,386 MHz) and MAXN (1,575 MHz) clocks are NVIDIA's.
  - NVIDIA publishes no 70 / 90 W clock. Those are **estimated** as
    f = 1386 × (P/120)^(1/3), from GPU power ~ f³ under DVFS: 1,158 and
    1,259 MHz. They are recorded as derived in the source DB.
  - Die boost clock is 1,575 MHz.
  - Peaks are at the 120 W default: FP32 **7.10** TFLOPS (NVIDIA: 7.096),
    FP16 / INT8 14.19.
  - Cooling stays `active_fan`. No catalog class is rated above 100 W, so
    SWaP-C² resolution warns at 120 W and MAXN, a known gap.
- **Thor Tensor cores:** the floorsweep omits them, because NVIDIA withdrew
  the counts. The reseller's "96" record is annotated as quoting the
  withdrawn spec.
- **New products:** `nvidia_jetson_agx_orin_32gb`,
  `nvidia_jetson_agx_orin_industrial`, `nvidia_jetson_orin_nx_16gb`,
  `nvidia_jetson_orin_nx_8gb`, `nvidia_jetson_orin_nano_8gb`,
  `nvidia_jetson_orin_nano_4gb` and `nvidia_jetson_t4000`.
- **Source DB:** `memory_bus_width` and `fp32_throughput` quantities, the
  Thor module datasheet, and the T4000 bandwidth.

**Downstream (graphs):** `test_soc_compose::test_silicon_die_refuses_several_dies_without_a_kpu_block`
duplicates AGX Orin's die. The floorsweep validator now rejects that
synthetic product (32 SMs against the SKU's 16), so the test should drop
`sku`. The IP templates' version string also needs regenerating. graphs'
AGX Orin parity tests pass unchanged; the Thor contract test's profile
names / TDPs change to 70 / 90 / 120 W / MAXN, with 120 W the default.

**Tests:** per-vendor and GPU counts now expect 9 NVIDIA / GPU products.
`tests/test_jetson_skus.py` adds 26 tests.

## [0.22.0] - 2026-10-07

NVIDIA Jetson SKU data and the SKU floorsweep schema. RFC 0001 phase S3,
slice e, part 1. The SKU products follow in part 2.

**Source DB: all 9 NVIDIA Jetson SKUs, from NVIDIA's own documents.**

- 175 observations in `observations/jetson_modules.yaml` cover:
  - Orin family: AGX Orin 64GB / 32GB / Industrial, Orin NX 16GB / 8GB,
    Orin Nano 8GB / 4GB;
  - Thor family: T5000, T4000.
- Each SKU records:
  - floorsweep: CUDA and Tensor cores, GPC / TPC, CPU cores;
  - GPU max clock (and MAXN_SUPER);
  - memory capacity and bandwidth;
  - INT8 / FP8 throughput, sparse and dense;
  - power modes and module maximum;
  - module dimensions and mass (AGX Orin 306 g, NX / Nano 28 g, Thor
    350 g);
  - 1KU prices at launch and current, a trend: NVIDIA roughly doubled them
    in July 2026, e.g. AGX Orin 64GB $1,599 → $2,999 and T5000 $2,999 →
    $4,999.
- Sources:
  - datasheets DS-10662 (AGX Orin), DS-10712 (Orin NX), DS-11105 (Orin
    Nano) and DS-11945 v1.5 (Thor);
  - the Thor technical brief and the Thor SoC TRM;
  - NVIDIA's FAQ and launch posts.
- Architecture statements:
  - SMs per TPC: Orin and Thor;
  - Thor CUDA cores per SM.
- Thor Tensor cores: NVIDIA's "four per SM" (so 80 on the T5000) stands.
  NVIDIA withdrew its 96 / 64 totals from the datasheet in v1.4 and
  declined to publish counts, which the record notes.
- New quantities: `memory_bandwidth`, `gpc`, `tpc`, `sm_per_tpc`,
  `tensor_cores_per_sm`, `cuda_cores_per_sm`, `frequency` and
  `ai_throughput`.
- `tests/test_sources.py` checks relations NVIDIA's data must satisfy:
  - CUDA = TPC × SMs per TPC × cores per SM;
  - dense = sparse / 2;
  - power modes ≤ module maximum;
  - Super ≥ base;
  - 1KU price trend non-decreasing.

  Mutation-checked.

**SKU schema.**

- `ComputeProduct.sku: SKUSpec` (new, optional) holds the vendor SKU name,
  the part number and a `floorsweep` list of `EnabledUnits`.
- `EnabledUnits` records the unit kind, the units enabled, the physical
  units on the die when published, and its source key.
- A validator holds the floorsweep to the GPU blocks:
  - enabled SMs = `num_sms`;
  - CUDA / Tensor cores = `num_sms` × the per-SM count.
- Unset, `sku` stays out of dumps.

## [0.21.1] - 2026-10-04

**Jetson Thor floorsweep corrected.** The catalog overstated the T5000's
GPU, by 3.2× in the unified entry and 6.8× in the legacy ones. NVIDIA
publishes 2560 CUDA cores and 96 Tensor cores for the Jetson T5000 (AGX
Thor 128GB), and 1536 CUDA cores for the T4000.

- **Source DB.** New `observations/jetson_modules.yaml` holds the T5000 and
  T4000 CUDA cores, Tensor cores, CPU cores and memory, from Connect Tech
  and NVIDIA distributor EDOM. NVIDIA's datasheet DS-11945-001 is behind a
  developer login. New count quantities: `cuda_cores`, `tensor_cores`,
  `cpu_cores` and `memory_capacity`.
- **`nvidia_jetson_agx_thor_128gb`:**
  - `num_sms` 64 → **20** (2560 / 128) and mesh endpoints 64 → 20.
  - Modeled GPU-only dense peaks at 1.1 GHz: FP32 18.0 → **5.63** TFLOPS;
    FP16 / INT8 36.0 → **11.26**.
  - Tensor cores are modeled as 4 per SM, which gives 80. NVIDIA states
    96, which 20 SMs cannot hold at an integer per-SM count; a test pins
    this known gap.
  - The physical-die transistor estimates (silicon_bin) still assume 64
    SMs, because NVIDIA does not publish the physical SM count. They are
    annotated as unverified, not changed.
- **Legacy entries** (`gpus/`, `hardware/`, `chips/`): 17408 CUDA / 544
  Tensor cores (136 SMs) → **2560 / 96 / 20**. FP32 38.3 → 5.63 TFLOPS.
  Required TMU / ROP / fill-rate fields keep the entry's own per-SM ratios
  at 20 SMs and are marked unsourced.
- **Downstream:** graphs' Thor contract test pins 64 SMs / 8192 cores /
  256 Tensor cores / 64 mesh endpoints. It needs 20 / 2560 / 80 / 20 when
  graphs adopts 0.21.1.

## [0.21.0] - 2026-10-03

NVIDIA Jetson entries classified as SKUs of their product families. RFC
0001 D6, phase S3, slice d.

- `market.product_family` is now **NVIDIA Jetson Orin** and **NVIDIA Jetson
  Thor** (was "Jetson Orin" / "Jetson Thor").
- Within a family, SKUs share the silicon and are differentiated by
  floorsweeping (units enabled) and memory configuration. Each entry is a
  SKU and keeps NVIDIA's SKU name as its id (`nvidia_jetson_agx_orin_64gb`,
  `nvidia_jetson_agx_thor_128gb`). A header in each YAML names the fields
  that define the SKU. For the AGX Orin 64GB that is 16 SMs × 128 = 2048
  CUDA cores, 64 Tensor cores, and 64 GB LPDDR5 at 204.8 GB/s.
- **Ids are unchanged.** The `nvidia_orin_soc_*` / `nvidia_thor_soc_*`
  rename proposed during review was withdrawn before release, so consumers
  need no change.
- `tests/test_compute_product_v14_jetson_family.py` pins the family, the
  SKU ids, and the AGX Orin 64GB floorsweep and memory.

## [0.20.0] - 2026-10-03

Cooling solutions take their own footprint, and the legacy Hailo hardware
figures are corrected. RFC 0001 phase S3, slice c.

**Cooling footprint.** `CoolingSolutionEntry.max_height_mm` (new,
optional).

- A cooling solution sized by volume fills the product's footprint up to
  this height. Beyond it, it takes its own, larger footprint at the limit:
  same aspect ratio, volume conserved. A real heatsink overhangs a small
  module the same way.
- The envelope's `notes` say when this happens.
- Set from the entries' existing `height<=Xmm` constraints: small 15, large
  40, fan 60 and vapor chamber 80 mm. A test keeps the two in step.
- Hailo-8 M.2 at 8.65 W: 95.8 × 50.2 × 17.6 mm, instead of a 78 mm stack on
  a 42 × 22 mm card.

**Legacy Hailo hardware corrected** (`data/hardware/hailo/`). Each file is
now anchored to one SKU and holds the source-DB figures:

| Entry | Was | Now |
|---|---|---|
| `hailo_8_m2` (2242 Key M) | 22×30×3.5 mm, 8 g, 5 W TDP, $99 | 22×42×2.626 mm, 6 g, 8.65 W TDP (3.3 W typical, 8.25 W peak), $179.99 |
| `hailo_8l_m2` (2280 B+M) | 22×30×3.5 mm, 6 g, 3 W, PCIe x1, $49 | 22×80×2.626 mm, mass unset, 6.6 W TDP (1.9 W typical), PCIe x2, $89 |
| `hailo_10h_m2` (2280 8 GB) | 22×42×4 mm, 12 g, 5 W, LPDDR4X, $199 | 22×80×2.8 mm, mass unset, 8.25 W max (2.5 W typical), LPDDR4, $229 |

- Source DB: Hailo-8L datasheet and UP Shop listing, plus 8 observations.
- `tests/test_legacy_hardware_hailo.py` holds the legacy files to the
  source DB and to the unified module products.

## [0.19.0] - 2026-10-03

Hailo M.2 modules, verified against Hailo's datasheets. RFC 0001 phase S3,
slice b. Two new `module` products. Source observations now carry a
required `category`.

**Catalog.** Every SWaP-C² value is a source-DB figure
(`observations/m2_modules.yaml`), and a test holds each YAML to it.

- `hailo_8_m2_2242_m` (HM218B1C2HAE) contains `hailo_hailo_8`:
  - 42 × 22 × 2.626 mm;
  - 6 g (reseller listing; Hailo publishes no mass);
  - profiles 2.4 / 3.3 W (MobileNet-SSD / ResNet-50 typical) and 8.65 W
    (datasheet TDP);
  - $179.99 at quantity 1.
- `hailo_10h_m2_2280_8gb` (HM22HB1C2FAE) contains `hailo_hailo_10h`:
  - 80 × 22 × 2.8 mm (1.5 + 0.5 mm components on the 0.8 mm M.2 board);
  - 8 GB LPDDR4;
  - profiles 2.5 W (typical) and 8.25 W (maximum);
  - $229 at quantity 1.
  - Mass is unresolved: no source gives one.
- **The legacy `HardwareEntry` Hailo data is wrong.** The datasheets
  contradict `hailo_8_m2`, `hailo_8l_m2` and `hailo_10h_m2` on:
  - thickness (2.626 mm, not 3.5 mm);
  - TDP (8.65 / 6.6 W, not 5 / 3 W);
  - the Hailo-10H size (2280, not 2242).

  Their masses and prices have no source. None of it is used.
- `hailo_8l_m2` is not converted: there is no Hailo-8L chip product yet.

**Source DB.**

- Six documents: the Hailo-8 and 10H datasheets, the Waveshare and UP Shop
  listings, and Hackaday's M.2 article for the 0.8 mm board.
- 17 observations.
- `Observation.category` (new, required): heatsink, fan, m2_module,
  process_node, method, material or standard. One subject has one category.
- `find(..., category=)` and `subjects(..., category=)` filter on it. The
  estimator and the validation tests use it instead of inferring a
  subject's kind from which quantities it has.

**Tests.** Per-vendor product counts now count chip-level SKUs
(`cp.dies`). Modules contain chips rather than add to them.

**Known limit.** The S1 envelope rule puts cooling on the product's
footprint. A sized passive sink for the Hailo-8 at 8.65 W (68 g, about
69 cm³) becomes a 78 mm stack on a 42 × 22 mm card. The mass is plausible;
the shape is not.

## [0.18.0] - 2026-10-03

Die cost for the products whose silicon can be costed. RFC 0001 phase S3,
slice a. Additive schema; 12 products gain a `swapc2.cost.die_cost_usd`.

- **`CostSpec.die_cost_usd`** (new, optional): the variable cost of the
  product's good die(s) from `silicon_cost_v1`. It is not a unit price,
  because it excludes package, test and margin. `resolve_swapc2` passes it
  through as `ResolvedSWaPC2.die_cost_usd` and never uses it as unit cost.
- **`scripts/swapc2_estimators.py products --write | --check`** (new): writes
  the die cost on every eligible product, and `--check` (also a test) fails
  on drift. A product is eligible when each die is modeled one-to-one
  (`num_dies == len(dies)`, so aggregated chiplets such as EPYC are out) on
  a node with both a sourced wafer price and a sourced D0. Today that means
  TSMC N5 and N7.
- **Catalog: 12 products.** Die-only, against list price where one exists:

  | Product | Die cost |
  |---|---|
  | 7 nm KPU SKUs | $1.83 (H64) to $70.54 (T768, 75% yield) |
  | Google TPU Edge Pro | $25.67 (list $450) |
  | Google TPU v4 | $173.93 |
  | Qualcomm QRB5165 | $12.94 |
  | Qualcomm SA8775P | $51.14 |
  | AmpereOne A128 / A192 | $202.78 (list $3,888 / $5,555) |

- The die-cost writer edits only `swapc2.cost.die_cost_usd`
  (`set_nested`). Sibling fields, comments and blank lines in an existing
  `swapc2` block are kept, and a missing `cost:` or `swapc2:` is created.
  When a file has no anchor key, both writers append the field.
- **`load_process_nodes(include_overlay=True)`** (new keyword). The
  die-cost writer passes `False`, so a confidential PDK overlay
  (`PROCESS_NODE_DATA_DIR`) never feeds figures written into public catalog
  data.
- **Downstream:** graphs' KPU golden snapshots for the six 7 nm SKUs now see
  `.input.swapc2`. That is a declared catalog-data change, and graphs
  regenerates them (`cli/kpu_golden_snapshot.py --update`) when it adopts
  0.18.0.

## [0.17.0] - 2026-10-02

SWaP-C² estimators and their sourced inputs. RFC 0001 phase S2. The cooling
catalog now scales with the heat it removes, and the process nodes carry
wafer-cost inputs. Additive schema; three cooling entries change values.

**Source database** (`embodied_schemas.sources`, `data/sources/`, new). It
holds the cited figures behind every estimated value.

- `documents.yaml` holds 22 source documents.
- `observations/*.yaml` holds 128 quoted figures for wafer price, defect
  density, heatsinks and fans. Each records its exact quote, the date of the
  figure, its basis (datasheet, list price, reported, model estimate,
  disclosed) and conditions such as airflow, quantity break or maturity.
- Query with `load_source_db()`, using `find`, `get` / `value`, `series`
  (trends) and `to_sqlite()` for ad hoc SQL.
- `tests/test_sources.py` validates the figures locally:
  - references, units per quantity and ranges;
  - physical bounds (heatsink density below solid aluminum; catalog R x V
    within Lee's bound; resistance falling with airflow);
  - orderings (fan typ <= max; volume discounts; CSET price rising with
    node);
  - cross-source agreement (wafer prices within 20%);
  - trend ordering.
- `validate_data_integrity()` now loads the source DB.

**Estimators** (`scripts/swapc2_estimators.py`, new). Every parameter is
derived from the source DB, not hard-coded. `nodes --check` holds the
process-node catalog to the DB the way `cooling --check` holds the cooling
catalog, and both run as tests. Per RFC R1.2 they live
in `scripts/`. Each writes `basis: estimated` values from a named, versioned
model whose parameters are sourced.

- `cooling_sizing_v1`: per-W heatsink volume, mass and cost from the
  volumetric-thermal-resistance method, `V / P = R_vol / dT`, with
  mass = V × effective density. A fan adds its own mass, volume, cost and
  electrical load.
  - `cooling --write` rewrites the owned fields in place and keeps comments.
  - `cooling --check` fails if a YAML differs from the model; a test runs it.
- `silicon_cost_v1`: variable cost of one good die = wafer price / (gross
  dies per wafer × Murphy yield). It includes no NRE (D9). Applying it to
  products is S3.

**Cooling catalog.** `passive_heatsink_small`, `passive_heatsink_large` and
`active_fan` are sized by `cooling_sizing_v1`.

- R_vol comes from Lee, "How to Select a Heat Sink" (Electronics Cooling,
  1995).
- Effective density is 0.95 g/cm³, the median of 13 catalog aluminum sinks.
- Cost is a least-squares fit to Alpha Novatech qty-1 prices.
- The `active_fan` fan is the Delta AFB0612EH-A (80 g, 4.56 W).
- dT is each entry's `junction_c_max - ambient_c_max`. That ignores the
  junction-to-sink drop, so the sinks are a lower bound.
- The fixed figures they replace understated small-sink mass at UAV power
  levels:

  | Entry | 0.16.0 | 0.17.0 |
  |---|---|---|
  | `passive_heatsink_small` | 30 g at any power | 40 / 79 / 119 g at 5 / 10 / 15 W |
  | `active_fan` | 400 g | 107-262 g over 15-100 W, plus 4.56 W fan load |

- Not sized, because no source supports it: the vapor chamber (mass), liquid
  and datacenter cooling, the fanless entry (no sink), and the SMARC spreader
  (SGeT leaves the material to the vendor).
- `CoolingSolutionEntry.sizing_source` (new, optional): the estimator id
  and the source of each parameter.

**`CoolingSolutionEntry.ambient_c_max` is now optional** (consumer-visible).

- A surface-rated entry may have no air rating. `smarc_heat_spreader_82x50`
  now carries only `surface_c_max: 85`, the limit SECO rates at the spreader
  plate; its air limit depends on the enclosure.
- An entry needs `ambient_c_max`, `surface_c_max` or both.
- `cooling_sizing_v1` refuses an entry without an air rating.
- Downstream code that formats `ambient_c_max` must handle `None`. graphs'
  cooling CLIs are fixed in branes-ai/graphs#346.

**Process nodes.** These are sourced inputs to `silicon_cost_v1`.

- `wafer_cost_usd` for TSMC N5, N7, N12, N16, 28HPM, 40 and 65 nm. Source:
  CSET (Khan & Mann 2020, Table 9), a 2020 USD model estimate for 300 mm
  wafers that excludes masks.
- `defect_density_per_cm2` from TSMC symposium disclosures:
  - N7: 0.09 at HVM+3Q;
  - N5: 0.10-0.11 at about HVM+1Q (0.10 used);
  - N6: "same defect density as N7".
- Left unset, because no reliable source exists: N4P, Samsung 8LPP, every
  GlobalFoundries node, Intel 7 and Intel 3, and D0 for the mature TSMC
  nodes. Without D0, `silicon_cost_v1` refuses those nodes rather than
  assume a yield.
- The die cost is therefore computable on N5 and N7 only.

## [0.16.0] - 2026-10-02

SWaP-C² (Size, Weight, Power, Cost, Cooling) for compute products, and
modules that contain chips. RFC 0001 phase S1 (requirement R1, decisions
D4, D6-D9). **Additive**: every existing catalog entry validates and
serializes exactly as in 0.15.0.

**SWaP-C²** (`embodied_schemas.swapc2`, new).

- `ComputeProduct.swapc2` (optional) holds the product's own size, mass,
  input power and variable unit cost.
- Every value is a `SourcedValue` with a `basis` (`datasheet`, `measured`,
  `derived` or `estimated`), a confidence and a source, so an estimate never
  reads as a datasheet fact.
- Cost is unit price at quantity 1 and 1K only. NRE never enters (D9).
- `resolve_swapc2(product, profile)` adds the cooling solution that the
  thermal profile binds, and returns:
  - power at the vehicle input rail: TDP / converter efficiency + fan power;
  - mass;
  - the envelope, with cooling on the top face;
  - unit cost.

  Each result keeps the weakest confidence of its inputs. An axis it cannot
  resolve is None, with a reason in `unresolved`.
- A module or board with no mass or price of its own rolls them up from
  `contains`, recursively, as an estimate.

**Levels of integration (D6, D8).**

- `ProductKind.MODULE` (new).
- `ComputeProduct.contains: list[ProductRef]` (with optional slot and role).
- A chip-level product still needs at least one die; a module, board or
  system needs dies or `contains`.
- `check_contains_references` reports unknown ids and cycles, and
  `validate_data_integrity` runs it.
- New optional sections carried over from `HardwareEntry`: `memory`,
  `environmental`, `interfaces`, `software` and `product_url`; packaging
  form-factor fields (`form_factor`, `mounting`, VITA / SOSA, conduction
  cooling, conformal coat); and `market.suitable_for` /
  `target_applications`.
- `FormFactor.SMARC` (new).

**Peak aggregation (D4).** `aggregate_peak(product, products)` and the
`performance_by_aggregation` property report peak ops/s as **sum, min and
max** over compute blocks.

- Aggregation is per precision, over the blocks that support it; a zero peak
  means unsupported.
- Contained products are expanded by count.
- IO blocks are skipped.
- A single-block product without a block peak uses its `performance`
  headline.

GPU, CPU, NPU, CGRA, DPU and TPU blocks gain an optional
`theoretical_performance` for this (DSP already had one; KPU is derived from
tiles).

**Cooling and process nodes.**

- `CoolingSolutionEntry` gains optional SWaP-C² fields:
  - `dimensions_mm` and `volume_cm3`;
  - `parasitic_power_w`, the fan / pump load at the input rail;
  - per-W sizing: `mass_g_per_w`, `volume_cm3_per_w`, `cost_usd_per_w`;
  - `basis`;
  - `surface_c_max`, for solutions rated at a surface (COM heat spreaders).
    `ambient_c_max` may not exceed it.
- `ProcessNodeEntry` gains optional silicon-cost estimator inputs:
  `wafer_cost_usd`, `wafer_diameter_mm`, `defect_density_per_cm2` and
  `wafer_cost_source`.

**Serialization.** New optional fields are left out of `model_dump()` while
unset (`embodied_schemas.serialization.omit_if_default`). Downstream golden
snapshots (graphs' KPU goldens) therefore see no change.

**Catalog.**

- `seco_som_smarc_qcs6490`: the first `module`. It is the SECO SMARC 2.1.1
  module around the Qualcomm QCS6490, and it contains `qualcomm_qcs6490`.
- `smarc_heat_spreader_82x50`: the SMARC standard heat spreader, with
  geometry from SGeT SMARC 2.1.1.
- SWaP-C² for the SECO module resolves power and an 82 x 50 x 8.5 mm
  envelope (34.9 cm³) at each profile.
- Mass and unit cost stay unresolved: SECO publishes no weight or 1K price
  for any SMARC module, and the QCS6490 module has no public price.

**Tests.** Catalog-wide tests that assumed every product has a die now
skip products without dies.

## [0.15.0] - 2026-09-19

FP16 energy per op for every process node, and BF16 re-derived from the same
source. **BF16 figures fall by about 54%**, and the KPU SKUs' declared TDPs
fall by 9-32% to match.

**Derivation** (`embodied_schemas.fp_energy`, new). Every node authors one
floating-point figure per logic library, `<class>:fp32`. The `fp16` and
`bf16` entries are now DERIVED from it, from Horowitz, "Computing's Energy
Problem", ISSCC 2014, Fig. 1.1.9 (45 nm):

- **FP16 = 0.326 x FP32**: an FMA is a multiply plus an add, FP16
  1.1 + 0.4 = 1.5 pJ against FP32 3.7 + 0.9 = 4.6 pJ.
- **BF16 = 0.230 x FP32**. BF16 is not in the table. The multiply is fitted
  as a + b*m^2 and the add as c + d*m in the significand width m, through
  the FP16 (m = 11) and FP32 (m = 24) points, then evaluated at BF16's m = 8.
  That gives 0.774 + 0.285 = 1.059 pJ. It is an extrapolation below the
  fitted range, and the exponent width (5 bits in FP16, 8 in BF16) is not
  modeled.

The previous BF16 figures were FP32 x ~0.5, with no stated source. The
derived figures are rounded to three significant figures and are
THEORETICAL. `tests/test_fp_energy.py` holds every node to the derivation.

**Schema.** `ProcessNodeEntry.energy_per_op_sources` (new, optional) gives a
per-entry source keyed like `energy_per_op_pj`. Each derived entry cites
its ratio and the paper. A key that names no energy entry is rejected.

**KPU tile classes.** Every FP16 mode that charged the BF16 anchor ("no fp16
anchor in the catalog; same width as bf16") now charges `balanced_logic:fp16`:

- `pe_int8_mac_i32`, `pe_bf16_fma` and `pe_fp16_lerp` (the lerp stays at
  1.3x, now of its own format);
- the FP16 mode of both `kpu_h64_auto1` SKUs;
- `pe_lns16_mac`, whose LNS-Madam ratios are relative to an FP16 PE.

**KPU SKU envelopes.** BF16 was every KPU's maximum-power precision. With it
cheaper, FP16 sets the TDP (INT8 on the heterogeneous H64). The model
computes 9-32% less than each profile declared. Holding the envelopes by
re-tuning Vdd, as 0.12.0 did, would put most mid and top profiles above
nominal Vdd, up to 1.05 V on a 0.8 V node. So the envelopes are corrected
instead: every profile's `tdp_watts` and the `tdp_watts`, `max_power_watts`
and `min_power_watts` roll-ups are set to what the power model computes, and
Vdd and clocks are unchanged. Profile names such as `10W` are now labels.
For example, T64 N16 is 2.2 / 4.3 / 7.1 W, and T768 is 21.1 / 41.5 / 68.3 W.

## [0.14.0] - 2026-09-17

The T768 `Matrix` tile class migrated to the `systolic` tile kind
(branes-ai/graphs#268 D8), the first catalog SKU to move onto a new kind
after shipping.

**Data.** `kpu_t768_16x8_hbm3x16_7nm_tsmc_hpc`'s Matrix class was a PE-fabric
tile whose throughput (8192 INT8 ops per clock on an 8x8 array) carried a
systolic mechanism in a note. It is now a `SystolicTile` that states it:

- 8x8 weight-stationary cells in `hp_logic`, each a MAC unit with **64 lanes**
  in INT8 (128 ops per cell per clock) and 32 in BF16 / FP16. That matches
  the 0.3 Mtx per cell the `pe_matrix` silicon block already budgets, about
  4.7K transistors per lane.
- **Throughput unchanged:** 1353.8 INT8 TOPS, 676.9 BF16 TFLOPS, 27.1 FP32,
  756.1 INT4. `performance` now also declares the derived roll-up
  (`peak_ops_per_sec_by_precision`, `by_tile_kind`).
- **Energy basis unchanged:** no mode declares energy, so every op is still
  charged the node's `hp_logic` anchor. A systolic discount (the library's
  `systolic_int8_ws` derives 0.65x) would cut the computed TDP by about 22%
  and need a Vdd re-tune, so it is left to a separate model change.
- **Memory:** a systolic tile does not inherit the chip's L1 / L2, so the
  Matrix class declares its own `local_memory`, 4 KiB L1 and 32 KiB L2, the
  figures it used to inherit. As tile-carried silicon these are priced at
  0.052 Mtx/KiB, where this SKU's `l2_sram` block uses 0.022 (every other
  catalog SKU uses 0.052), so the chip gains about 74 Mtx (13.302 -> 13.376 B
  modeled) and under 3 mW of leakage. No profile's TDP moves by 0.05 W.
- The `pe_matrix` block stays the single count of the cells' logic
  (`mac.mtx` is unset, so nothing is counted twice). Its note no longer
  claims a per-PE L1 (graphs#268 F1).

**Tests.** `tests/test_kpu_catalog.py` adds `MIGRATED_KPU_SKU_IDS` (the T768)
beside the legacy and heterogeneous lists, and `SHIPPED_KPU_SKU_IDS` (legacy
plus migrated) for the contracts that survive a tile-kind change: block
round trip and key order, no overlays, the implicit mesh and its cluster
partition. The contracts that are about every tile being a `KPUTileSpec`
stay on the legacy list. A guard checks the three lists partition the
catalog and say what they claim. `tests/test_kpu_t768_systolic_d8.py` pins
the throughput, lanes, energy basis, single silicon count and memory.
`test_products_without_a_kpu_block_are_not_checked_against_tiles` now picks
a product without a KPU block explicitly; "not a legacy SKU" could have
picked a KPU.

## [0.13.0] - 2026-09-17

The default per-cluster DVFS partition on the twelve uniform KPU SKUs
(branes-ai/graphs#268 F2), from
`graphs/docs/designs/kpu-cluster-organization-for-dvfs-and-floorsweeping.md`.

**Data.** Each uniform SKU gains `power_domains`: one `cluster` domain per
k x k block of compute sites, each naming its own `rail_id` and
`clock_domain_id` (one regulator and one PLL per cluster, as the design
specifies), plus one `uncore` domain for the memory PHYs, IO and control
logic. Following the design's table and its "recommended k=4":

| SKU family | mesh | cluster | clusters |
|---|---|---|---:|
| T64 | 8x8 | 2x2 | 16 |
| T128 | 16x8 | 4x4 | 8 |
| T256 | 16x16 | 4x4 | 16 |
| T512 | 32x16 | 4x4 | 32 |
| T768 | 32x24 | 4x4 | 48 |

No thermal profile declares `domain_operating_points`, so every cluster
runs at its profile's own Vdd and clock: **TDP, performance and area are
unchanged** (unrounded TDP delta 0.0 W on every profile). What a DVFS
policy then does with the clusters is a per-profile choice on top.

**Schema.** A `cluster` domain's `site_ranges` now resolve against the
implicit one-tile-per-site mesh (`noc.mesh_rows x noc.mesh_cols`) when there
is no checkerboard, which is what the `checkerboard` field already
documents `None` to mean. Previously a cluster domain required an explicit
checkerboard, which would have pushed a uniform SKU onto the heterogeneous
floorplan path just to name its DVFS clusters.

**Not modeled** (each needs a schema field or data the catalog does not
carry): the quadrant level, per-cluster regulator and PLL silicon and power,
per-cluster harvest, and process-variation bins. Clusters are not
`gateable`: in the design the tile is the gating unit and the quadrant the
region-gating unit; the cluster is the DVFS and floorsweeping unit.

## [0.12.0] - 2026-09-16

Vdd re-tune for the four `7nm_tsmc_hpc` KPU SKUs (branes-ai/graphs#268 F4).

Their `lp` and `default` profiles declared more TDP than the power model
computes -- the T512's `lp` claimed 10.3 W against a computed 8.9 W -- and
had done since leakage gained its Vdd scaling. `tsmc_n7` carries
`leakage_vdd_exponent: 4.5`, so below nominal Vdd the leakage term falls
steeply; these four SKUs kept the round 0.500 / 0.650 / 0.750 V they were
authored with, while the 16 nm family and the T768 were re-tuned at the
time.

The tell was which profile looked healthy. `boost` sits exactly at the
node's nominal 0.75 V, where the scaling is a no-op, so the one profile
that could not reveal the problem was the one that passed.

The declared envelope is the target and Vdd is the knob, so the Vdds move,
not the envelopes:

| SKU | `lp` | `default` |
|---|---|---|
| kpu_t64_32x32_lp5x4_7nm_tsmc_hpc | 0.500 -> 0.538 | 0.650 -> 0.668 |
| kpu_t128_32x32_lp5x8_7nm_tsmc_hpc | 0.500 -> 0.539 | 0.650 -> 0.663 |
| kpu_t256_32x32_lp5x16_7nm_tsmc_hpc | 0.500 -> 0.534 | 0.650 -> 0.660 |
| kpu_t512_32x32_lp5x32_7nm_tsmc_hpc | 0.500 -> 0.537 | 0.650 -> 0.662 |

All four converge on the same band and stay below the node's nominal
0.75 V. Every KPU profile in the catalog now computes the TDP it declares,
and graphs gains a `declared_tdp_matches_model` validator so this cannot
drift unnoticed again.

## [0.11.0] - 2026-09-16

**Breaking (data model):** `KPUMemorySubsystem.l1_kib_per_pe` is renamed
`l1_kib_per_tile`, and every KPU SKU gains an `l1_sram` silicon_bin block
(branes-ai/graphs#268 F1).

L1 was declared per PE, which is the wrong denominator. The KPU hierarchy
is a streaming pipeline, not a cache hierarchy:

- **L3** is the block linear-algebra reuse scratchpad, allocated to its
  own memory tile;
- **L2** reformats L3 blocks so streaming preparation is easy at fabric
  clock rates, and may sit in the L3 memory tile or the compute tile
  depending on the bank layout needed to feed L1;
- **L1** is tightly coupled to the fabric edges: it turns row and column
  fetches out of L2 into streams of operands pushed into the edges of the
  fabric. It is per compute **tile**.

A PE is an ALU with datapath registers and a small token CAM; it holds no
SRAM. At 0.052 Mtx/KiB the declared 4 KiB/PE is ~208,000 transistors per
PE, against the 6,000 the catalog's own `per_pe` block budgets for "MAC +
reg + sequencing" -- and binning it would have added 835-851% of the die.
The figure was right; the denominator was wrong.

The `l1_sram` block (`count_ref: l1_total_kib`) adds 0.17-0.45% of die
area per SKU. Leakage rises by under 1 mW, two orders of magnitude below
the 0.1 W the thermal profiles declare their TDP at, so **no Vdd re-tune
was needed** -- measured rather than assumed.

The field descriptions now carry the role of each level, so the next
reader does not have to infer the denominator.

## [0.10.0] - 2026-09-16

The first heterogeneous KPU SKUs in the catalog: `kpu_h64_auto1` at
`tsmc_n16` and `tsmc_n7` (branes-ai/graphs#268 E1).

**Data, not schema.** No schema change: these are the first products to
use the capability phases B1-B6 added. 64 compute sites on an 8x8
checkerboard carrying three PE-fabric datapath classes (INT8 MAC, LNS16,
min-plus), a weight-stationary systolic array at a 1x2 footprint, and an
ISP -> SGM -> VIO stream-linked chain of fixed-function cores, the VIO at
2x2 absorbing the memory cells it covers. Every tile class comes from the
tile-class library; the two variants differ only in process node, clock
and thermal envelope, and the systolic accumulator's SRAM library
(`tsmc_n7` offers `sram_hp`, `tsmc_n16` does not).

**What this means for consumers.**
- `load_compute_products()` returns 14 KPU products, not 12.
- `load_kpus()` likewise returns 14, and the legacy `KPUEntry` view is not
  lossy for them: `KPUEntry.kpu_architecture` is the same
  `KPUArchitectureBase`, so tile kinds, the checkerboard and the NoC
  overlays all survive and round-trip.
- Code that assumed every catalog KPU tile is a `KPUTileSpec`, or that no
  catalog SKU declares a checkerboard, overlays or a non-`pe_fabric` tile
  kind, needs to say which SKUs it means. The B1-B6 backward-compatibility
  tests now scope themselves to an explicit list of the twelve SKUs that
  predate this work (`tests/kpu_catalog.py`), rather than to "whatever is
  in the catalog" -- deriving that set would have made the contract
  vacuous the moment a SKU changed shape.

## [0.9.0] - 2026-09-15

Phases B2-B6 of the KPU heterogeneous-tile sprint (branes-ai/graphs#268;
#90-#94):
- interconnect overlays;
- systolic and fixed-function tile kinds, with function cores;
- the checkerboard, power domains and per-domain operating points;
- the performance roll-up by tile kind;
- the tile-class library, with the `tsmc_n40` / `tsmc_n65` anchor nodes.

Additive: every catalog YAML loads unchanged. Three checks are stricter, and
every catalog entry already satisfies them:
- `total_tiles` must equal `sum(num_tiles)`;
- `compute_product.Power.default_thermal_profile` must name a profile;
- `load_kpus()` warns about KPU products it cannot express as a `KPUEntry`.

### Added

- **KPU tile-class library** (branes-ai/graphs#268 Phase B6).
  - New module `kpu_tile_class.py`. `KPUTileClassEntry` is a one-tile
    template (its `tile_class_id` is the entry id, `num_tiles` 1) plus
    provenance (`sources`, `confidence`, `ref_node_id`).
    `instantiate(num_tiles, **overrides)` returns a self-contained SKU tile.
  - `KPUTileBase` gains the optional `tile_class_ref`, which names the
    library entry a tile came from. It is informational only: SKUs stay
    self-contained, so validators never need the library. It is serialized
    last, so existing key positions are unchanged.
  - `load_kpu_tile_classes()` reads `data/kpu-tile-classes/<id>.yaml`. A
    private overlay directory can be named by `KPU_TILE_DATA_DIR`; when an
    id is in both, the higher-confidence entry wins, as for
    `PROCESS_NODE_DATA_DIR`. The two overlays now share one merge helper,
    with behavior unchanged.
  - **Initial entries**, all THEORETICAL and cited:
    - `pe_int8_mac_i32`: the legacy-equivalent INT8-primary tile plus its
      datapath.
    - `pe_bf16_fma`.
    - `pe_lns16_mac`: LNS8 energy from LNS-Madam; the LNS16 energy is an
      assumption, flagged in the entry.
    - `pe_fp16_lerp` and `pe_minplus_i16`: energies derived from the
      Horowitz ISSCC 2014 45 nm table.
    - `systolic_int8_ws`: TPU v1 organization.
    - `ff_isp_raw2yuv`: Darkroom, SIGGRAPH 2014.
    - `ff_vio_stereo_inertial`: Navion, JSSC 2019.
    - `ff_stereo_sgm`: Li et al., ISSCC 2017.
- **Scaling-anchor process nodes** `tsmc_n65` and `tsmc_n40`, both
  THEORETICAL. They are the reference nodes for the 65 nm (Navion) and
  40/45 nm (SGM, Darkroom, Horowitz) figures. Both are derived from
  `tsmc_n28hpm` / `tsmc_n16` by C x V^2 and area scaling, and
  cross-checked against the cited silicon. No KPU SKU targets them.
- `load_kpus()` now **warns** about a product that has a KPU block but
  cannot be expressed as a legacy `KPUEntry` (several dies, or a KPU block
  beside other blocks), and about a KPU product whose process node is
  missing. It no longer drops these silently. Products without a KPU block
  are still skipped silently.

- **Performance roll-up by tile kind** (branes-ai/graphs#268 Phase B5).
  `KPUTheoreticalPerformance` gains three optional fields:
  - `peak_ops_per_sec_by_precision`: ops/s by precision, with the same name
    and meaning as `TheoreticalPerformance`;
  - `by_tile_kind`: the same map per programmable tile kind (`pe_fabric`,
    `systolic`);
  - `fixed_function_throughput`: work units/s per `function_id`.

  Fixed-function tiles never enter the ops/s fields or the legacy TOPS.
  - **Consistency:** when the peak map is set, the legacy
    `int8_tops` / `bf16_tflops` / `fp32_tflops` / `int4_tops` must equal it
    to their stated precision, and `by_tile_kind` must sum to it.
  - **`derive_kpu_performance(tiles, clock_mhz)`:** computes every field
    from the tiles. It reproduces the legacy numbers of all 12 catalog SKUs
    exactly, at the default thermal profile's clock with the graphs
    generator's rounding.
  - **Architecture check:** `KPUEntry` and `ComputeProduct` check a
    declared roll-up against their tiles at the default profile's clock. A
    legacy-only performance block is not checked, as before.
  - New: the `PROGRAMMABLE_TILE_KINDS` export, and a `default_profile`
    property on `KPUPowerSpec` and `compute_product.Power`.
  - `compute_product.Power` now rejects a `default_thermal_profile` that
    names no profile, as `KPUPowerSpec` already did. All 43 catalog
    products pass.
- **Checkerboard** (branes-ai/graphs#268 Phase B4): the new optional
  `KPUArchitectureBase.checkerboard` (`CheckerboardSpec`) makes the
  compute-site grid explicit.
  - Fields: `compute_sites` (rows x cols), an optional `memory_cell`
    (restates `memory.l3_kib_per_tile`), `placement` `auto` / `explicit`,
    `placement_map` (a tile_class_id or `.` per site) and `spare_sites`.
  - Checks: site accounting (`sum(num_tiles * footprint sites) +
    spare_sites == rows * cols`), a NoC mesh equal to the grid, footprints
    that fit the grid, and, for an explicit map, that every class tiles into
    exactly `num_tiles` footprint rectangles.
- **Power domains** (new module `power_domain.py`, re-exported from
  `compute_block_common`; block-kind neutral):
  - `PowerDomain`: a `cluster` (grid `site_ranges`), `tile_class`
    (`members`) or `uncore` domain, with `rail_id`, `clock_domain_id` and
    `gateable`.
  - `SiteRange` and `DomainOperatingPoint` (clock, Vdd, `gated`,
    activity).
  - Exposed as the new optional `KPUArchitectureBase.power_domains`. It
    checks unique ids, known members, one tile_class domain per class,
    cluster ranges inside the grid and not overlapping, and that every tile
    `power_domain_id` names a defined, consistent domain.
- **`KPUThermalProfile`** gains the optional `domain_operating_points`
  (keyed by domain_id) and `tdp_scenario` (the activity of every tile
  class, which the TDP is derived from). `KPUEntry` and `ComputeProduct`
  check both against the architecture: known domains, gating only on
  gateable domains, and every tile class listed exactly once.

- **KPU tile kinds** (branes-ai/graphs#268 Phase B3).
  - `KPUArchitectureBase.tiles` is now `list[AnyKPUTile]`, discriminated on
    `tile_kind`; a missing `tile_kind` means `pe_fabric`, so every catalog
    YAML loads unchanged. `scalar` / `io_bridge` stay reserved and are
    rejected.
  - `KPUTileBase` holds the shared fields: `tile_kind`, `tile_type`,
    `tile_class_id`, `num_tiles`, `notes`, `footprint`, `local_memory`,
    `power_domain_id`, `placement`.
  - `KPUTileSpec` (alias `PEFabricTile`) is the programmable domain-flow
    fabric, unchanged. Its serialized key order is preserved exactly.
  - `SystolicTile`: a fixed-schedule GEMM / conv array, with `array_rows` x
    `array_cols` cells, one `mac` unit (MAC / FMA, one mode per format),
    `dataflow` and `supported_kernels`. `ops_per_tile_per_clock` and
    fill / drain cycles are derived.
  - `FixedFunctionTile`: wraps a `FunctionCore`. Its
    `ops_per_tile_per_clock` is always empty, so it never adds to
    programmable TOPS, and its memory is declared in the core.
  - `KPUArchitectureBase` now rejects a `total_tiles` that differs from
    `sum(num_tiles)` over the tile classes. Every catalog SKU already
    satisfies this.
- **Function cores** (new module `function_core.py`, architecture-neutral):
  `FunctionCore` is one encapsulated compute segment (ISP, SGM, VIO,
  radar, ...). It carries:
  - a dotted `function_id`, an input / output contract with config limits,
    and its numeric formats;
  - throughput in `WorkUnit`s per clock;
  - energy per unit at a reference node, split into logic / SRAM fractions;
  - `ops_equivalent_per_unit` (reporting only), IO bytes per unit, local
    memory, and silicon given as transistors or as an area at a reference
    node.

  The same definition can be placed in a KPU checkerboard or, later, as a
  standalone SoC block.
- **`local_memory.py`**: `LocalMemory` / `LocalMemoryLevel` /
  `LocalMemoryScope` moved out of `kpu.py`, so function cores can use them
  (still importable from `embodied_schemas.kpu`). Adds the `state` level.

- **Interconnect overlays** (new module `overlay.py`; branes-ai/graphs#268
  Phase B2). All are statically configured links: no routed networks and no
  routing tables.
  - **PE level:** `FabricInterconnect`, a nearest-neighbor base plus
    `FabricOverlay`s. The overlay kinds are row/col broadcast, express
    (`span`), reduction tree, transpose, butterfly and segmented bus, each
    with a per-row / col / tile scope. Exposed as the new optional
    `KPUTileSpec.interconnect`.
  - **Tile level:** `NoCOverlay`: express channels (`span` in mesh hops),
    stream links (an ordered producer -> consumer chain of `tile_class_id`s)
    and multicast trees. Exposed as the new optional `KPUNoCSpec.overlays`.
- **Validation:**
  - span limits per overlay kind;
  - overlays must fit the PE array (spans, square arrays for transpose,
    power-of-two axes for butterfly);
  - express channels must fit the mesh;
  - NoC overlay endpoints must reference existing tile classes;
  - overlay ids must be unique.

Backward compatible: every catalog YAML loads unchanged. Downstream,
`model_dump()` gains `noc.overlays` and `tiles[].interconnect` (B2), plus
`checkerboard`, `power_domains` and the thermal profiles'
`domain_operating_points` / `tdp_scenario` (B4), plus `performance`'s
`peak_ops_per_sec_by_precision` / `by_tile_kind` / `fixed_function_throughput`
(B5), plus `tiles[].tile_class_ref` (B6). All are `null` for catalog SKUs.

## [0.8.0] - 2026-09-14

Phase B1 of the KPU heterogeneous-tile sprint (branes-ai/graphs#268, #88).
Additive and backward compatible: every catalog YAML loads unchanged.

### Added

- **Datapath schemas** (new module `datapath.py`; branes-ai/graphs#268 Phase
  B1).
  - Number formats (`parse_number_format`, `NumberFormatName`):
    `int<n>` / `uint<n>`, named floats, `lns<n>`, `posit<n>[_<es>]` and
    `fixed<i>.<f>`.
  - `OpKind`, plus the software-equivalent ops-counting convention
    `DEFAULT_OPS_PER_INVOCATION` (MAC / FMA = 2, lerp = 3, min-plus = 2, ...).
  - `FunctionalUnit` with alternative `UnitMode`s, so a multi-precision unit
    counts its area once.
  - `PEDatapath`, with `ops_per_pe_per_clock()` and a projection onto legacy
    precision keys.
  - `RelativeEnergy` / `AbsoluteEnergy` (`EnergyRef`), energy referenced to a
    ProcessNode anchor op or given at a reference node.
- **New optional `KPUTileSpec` fields**, all backward compatible (every
  catalog YAML loads unchanged):
  - `tile_kind` (`KPUTileKind`; `pe_fabric` for all tiles today).
  - `tile_class_id` (defaults to a slug of `tile_type`).
  - `datapath`: when declared, it must reproduce `ops_per_tile_per_clock`.
  - `footprint`, `local_memory`, `power_domain_id` and `placement`.
- **`KPUArchitectureBase` validation:** `tile_class_id` must be unique, and
  `placement.adjacent_to` must reference existing tile classes.

Downstream note: `model_dump()` of a KPU tile now includes the new keys, so
catalog YAML emitted by the graphs generator and the graphs KPU golden
snapshots' `input` section gain them.

## [0.7.0] - 2026-09-14

First release with the unified `ComputeProduct` schema and the silicon
catalogs (process nodes, cooling, KPU SKUs). The `graphs` estimators need
this release: 0.6.0 predates `compute_product`, `process_node`, `kpu` and
`cooling_solution` entirely.

### Added

- **Unified `ComputeProduct` schema.** RFC 0001
  (`docs/rfcs/0001-compute-product-unification.md`, #7) defines it:
  products, dies, and a discriminated `blocks` union. Loaded with
  `load_compute_products()` (#15, #16). There are nine block kinds:
  - KPU (v1, #15)
  - GPU (v2, #19)
  - CPU (v3, #22)
  - NPU (v4, #25), including `KVCacheSpec` for transformer NPUs (#30)
  - CGRA (v5, #34)
  - DPU (v6, #36)
  - TPU (v7, #38)
  - DSP (v9, #43)
  - IO (v13, #79), the first non-compute block, used for multi-die chiplet
    IODs
- **`compute_block_common`**: vendor-neutral types shared across block kinds
  (#40):
  - a unified `TheoreticalPerformance` (#41, #42);
  - a unified `ThermalProfile` (#45, #46);
  - the `OnDieFabric` inheritance base (#47, #48);
  - the `DramAttachment` discriminator and the `dram_attachment` field
    (#49, #51).
- **Silicon catalogs: `ProcessNodeEntry`, `CoolingSolutionEntry` and KPU
  SKUs** (#9).
  - Per-circuit-class density, leakage and energy per op.
  - Per-profile Vdd, plus SRAM / NoC / DRAM energies.
  - Optional `leakage_vdd_exponent` for Vdd-scaled leakage (#84).
  - The `PROCESS_NODE_DATA_DIR` private overlay (#12, #13).
- **KPU thermal profiles and SKUs:**
  - per-(profile, precision) efficiency on `KPUThermalProfile` (#10);
  - FP16 throughput on KPU tile classes (#11);
  - the KPU SKU naming convention, plus the 12FDX / N7 sweeps (#14).
- **`KPUArchitectureBase`** (#86): the KPU architectural field set, defined
  once and shared by `KPUArchitecture` and `KPUBlock`. Convert between the
  two with `KPUBlock.from_architecture(arch)` and `block.to_architecture()`.
  Serialized output is byte-identical to before.
- **Catalog data** (ComputeProduct YAMLs unless noted):
  - **KPUs:** 12 Stillwater KPU SKUs (#16, #17).
  - **GPUs:** Jetson AGX Orin 64GB (#20), Jetson AGX Thor 128GB (#21),
    H100 PCIe (#73), T4 PCIe (#74).
  - **CPUs:** Core i7-12700K (#24); EPYC 9654 / 9754 / 9965 (#63-#65),
    re-authored as multi-die IOBlock layouts (#80-#82); AmpereOne A192 /
    A128 (#66, #67); Xeon 8490H / 8592+ / 6980P (#69-#71).
  - **NPUs:** Hailo-8 (#26), Hailo-10H (#31), Coral Edge TPU (#33).
  - **CGRA:** Plasticine v2 (#35).
  - **DPU:** Vitis AI B4096 (#37).
  - **TPUs:** v4 (#39), v1 (#75), v3 (#76), v5p (#77), Edge Pro (#78).
  - **DSPs:** Cadence Vision Q8 (#44), Synopsys ARC EV7x (#53), CEVA
    NeuPro-M NPM11 (#54), TI TDA4VM / TDA4AL / TDA4VH / TDA4VL (#55-#58),
    Qualcomm SA8775P / QRB5165 / QCS6490 (#59-#61).
  - **Process nodes:** 14 in total, including GF 28nm (#32), TSMC N4P (#21),
    Intel 7 (#24), TSMC N6 (#61), Intel 3 (#71) and TSMC 28HPM (#75).
  - **Board-level hardware** (`data/hardware/elma`, not ComputeProducts):
    6 Elma Electronic SKUs.

### Changed

- **Breaking:** the legacy `data/kpus/` catalog was retired.
  `load_kpus()` is now a compatibility shim that projects KPU
  ComputeProducts onto `KPUEntry` (#18).
- **Breaking:** the CGRA `host_dram_*` fields were renamed to
  `external_dram_*` (#50).
- **Breaking:** `dram_attachment` is now required when
  `has_external_dram=True` (#52).
- KPU profile Vdd values were re-tuned so the round catalog TDPs still hold
  under Vdd-scaled leakage (#85).

### Fixed

- `memory_bus_width_bits` on the Jetson AGX Thor 128GB (512 -> 256) and the
  Jetson Orin Nano 8GB (64 -> 128) YAMLs (#8, #83).

## [0.6.0] - 2026-04-13

### Added

- Mission-profile, battery and capability-tier schemas, plus the PyPI
  publish workflow. (This entry was reconstructed when 0.7.0 was released;
  0.6.0 shipped without a changelog entry.)

## [0.5.0] - 2026-01-03

### Added

#### CPU Architecture Summaries (`CPUArchitectureSummary`)

New schema for modeling CPU microarchitecture families, similar to `GPUArchitectureSummary`:
- Fields: process node, launch year, predecessor/successor, key features, IPC improvements
- Cache architecture, instruction extensions, memory support, socket compatibility

**Data (6 architectures)**:
- Intel: Raptor Lake (2022), Arrow Lake (2024), Granite Rapids (2024)
- AMD: Zen 4 (2022), Zen 5 (2024)
- ARM: Neoverse V2 (2023)

#### NPU/AI Accelerator Schema (`npu.py`)

New module for dedicated neural processing units and AI accelerators:
- `NPUEntry` - Complete accelerator specification
- `ComputeSpec` - TOPS, MAC units, supported data types, sparsity
- `MemorySpec` - SRAM, external memory, host memory usage
- `PowerSpec` - TDP, efficiency (TOPS/watt)
- `SoftwareSpec` - SDK, frameworks, supported operators
- `PhysicalSpec` - Form factor, interface (M.2, PCIe, USB, integrated)
- Enums: `NPUVendor`, `NPUType`, `NPUInterface`, `DataType`

**Data (4 NPUs)**:
| NPU | Vendor | TOPS | Efficiency |
|-----|--------|------|------------|
| Hailo-8 | Hailo | 26 | 10.4 TOPS/W |
| Hexagon Gen 3 | Qualcomm | 45 | 5.6 TOPS/W |
| Coral Edge TPU | Google | 4 | 2.0 TOPS/W |
| Intel NPU (Meteor Lake) | Intel | 10 | 1.7 TOPS/W |

#### Registry Query Methods

**NPU queries**:
- `get_npus_by_vendor()` - Filter by vendor
- `get_npus_by_type()` - Filter by type (discrete, integrated, datacenter)
- `get_npus_by_tops_range()` - Filter by performance range
- `get_npus_by_efficiency()` - Filter by minimum TOPS/watt

**CPU architecture queries**:
- `get_cpu_architectures_by_vendor()` - Filter by vendor
- `get_cpu_architecture_for_cpu()` - Get architecture for a CPU
- `get_cpus_for_architecture()` - Get CPUs using an architecture

### Changed

- Registry now includes `cpu_architectures` and `npus` CatalogViews
- `summary()` includes counts for new catalogs
- Updated loaders with `load_cpu_architectures()` and `load_npus()`
- Updated `__init__.py` exports with all new types

## [0.4.1] - 2026-01-02

### Added

#### AMD Hawk Point Chip Entries (2 chips)
- `amd_hawk_point_8845hs` - Ryzen 7 8845HS (Zen 4 + RDNA 3, 8 cores, 12 GPU CUs, 16 TOPS NPU)
- `amd_hawk_point_8945hs` - Ryzen 9 8945HS (Zen 4 + RDNA 3, 8 cores, 12 GPU CUs, 16 TOPS NPU)

These chip entries complete the cross-references from CPU entries `amd_hawk_point_8845hs` and `amd_hawk_point_8945hs`.

### Fixed

- Fixed cross-reference validation by adding missing AMD Hawk Point chip entries
- Verified graphs integration: all analysis schemas, adapters, and loaders compatible

### Validated

- **Graphs Integration**: All tests pass
  - Analysis schemas: `RooflineResult`, `EnergyResult`, `MemoryResult`, `GraphAnalysisResult`
  - Adapters: `convert_to_pydantic`, `convert_roofline_to_pydantic`, etc.
  - Data loaders: 14 hardware, 22 GPUs, 36 CPUs, 10 models, 4 sensors, 4 use cases
  - Cross-references: Hardware → GPU links verified

## [0.4.0] - 2025-12-31

### Added

#### ARM CPU Expansion (11 processors)

**Server CPUs**:
- Ampere: Altra Max M128-30 (128 cores, Neoverse N1), AmpereOne A192-32X (192 cores)
- AWS: Graviton3 (64 cores, Neoverse V1), Graviton4 (96 cores, Neoverse V2)
- NVIDIA: Grace CPU (72 cores, Neoverse V2)

**Embedded Processors**:
- NXP: i.MX 8M Plus (Quad A53 + 2.3 TOPS NPU), i.MX 93 (Dual A55 + 0.5 TOPS NPU)
- ST Micro: STM32H7 (Dual-core Cortex-M7 + M4, 480 MHz)

**Mobile SoCs**:
- Qualcomm: Snapdragon 8 Gen 3 (Cortex-X4 + A720 + A520)
- Google: Tensor G4 (Cortex-X4 + A720 + A520, Mali-G715)
- Samsung: Exynos 2400 (10-core, Xclipse 940 GPU)

#### Hardware Platforms (11 devices)

**NVIDIA Jetson**:
- Jetson Orin NX 8GB/16GB, AGX Orin 32GB/64GB, AGX Thor 128GB, TX2 8GB

**Raspberry Pi**:
- Raspberry Pi 5 8GB, Raspberry Pi 4 8GB

**Hailo Accelerators**:
- Hailo-8 M.2 (26 TOPS), Hailo-8L M.2 (13 TOPS), Hailo-10H M.2 (40 TOPS)

#### Embedded GPU Entries (6 GPUs)

Cross-referenced GPUs for hardware platforms:
- Orin NX GPU 8GB/16GB, Orin GPU 32GB/64GB, Thor GPU 128GB, TX2 GPU 8GB

#### Chip/SoC Entries (9 chips)

- NVIDIA: Orin NX SoC, Orin SoC, Thor SoC, Tegra X2 SoC
- Broadcom: BCM2712 (Pi 5), BCM2711 (Pi 4)
- Hailo: Hailo-8, Hailo-8L, Hailo-10H chips

#### CPU Schema Expansion

New vendors: `nxp`, `stmicro`, `google`, `samsung`

New architectures:
- Server: `neoverse_v1`, `neoverse_n1`
- Application: `cortex_a55`, `cortex_a53`
- Microcontroller: `cortex_m7`, `cortex_m4`, `cortex_m33`

New process nodes: `tsmc_n7`, `tsmc_n28`, `samsung_14lpc`, `samsung_3gae`, `custom`

New sockets: `lga4926` (Ampere Altra), `lga5964` (AmpereOne)

#### Software Architecture Schema (`architectures.py`)

New schema for modeling software architectures as operator graphs:
- `SoftwareArchitecture` - Complete architecture with stages and flows
- `ArchitectureStage` - Processing stage with operators and QoS
- `ArchitectureOperator` - Operator instance in stage
- `DataFlow` - Data flow between stages
- Enums: `StageRole`, `DataFlowType`, `StageExecutionMode`

Reference architectures:
- `drone_perception_v1` - Drone perception pipeline
- `simple_adas_v1` - ADAS perception pipeline
- `pick_and_place_v1` - Manipulation pipeline

#### Operator Schema (`operators.py`)

New schema for modeling computational operators:
- `Operator` - Complete operator with compute, I/O, QoS
- `ComputeProfile` - FLOPs, memory, parallelization
- `OperatorIO` - Input/output specifications
- `QoSRequirements` - Latency, throughput, accuracy
- Enums: `OperatorCategory`, `OperatorType`, `ComputeParadigm`

20 reference operators across categories:
- Perception: YOLO detectors (N/S/M/L/X), depth estimation, tracking
- Reasoning: behavior classifier, collision detector, trajectory predictor
- State Estimation: Kalman filters, scene graph manager
- Control: PID controller, A* path planner
- Infrastructure: image preprocessor, NMS postprocessor

### Changed

- GPU-Hardware cross-reference: All embedded GPUs now link to their hardware platforms
- Standardized hardware entry structure with complete cross-references

#### Seed Data: Models, Sensors, Use Cases

**Models (10)**:
- Detection: YOLOv8n, YOLOv8s, YOLOv8m, YOLOv8l, RT-DETR-L
- Depth: MiDaS Small v2.1, Depth Anything V2 Small
- Segmentation: YOLOv8n-seg, SAM ViT-B
- Pose: RTMPose-M

**Sensors (4)**:
- Cameras: Arducam IMX477 (12MP)
- Depth: Intel RealSense D435i, Luxonis OAK-D Pro
- LiDAR: Livox Mid-360

**Use Cases (4)**:
- Drone: obstacle avoidance, visual inspection
- Quadruped: security patrol
- AMR: warehouse navigation

### Fixed

- STM32 power values rounded to integers (schema constraint)
- Mobile SoC `pcie_version: null` changed to `"0"` (string required)
- Mobile SoC `igpu:` renamed to `graphics:` (schema field name)

## [0.3.0] - 2025-12-30

### Added

#### CPU Schema (`cpu.py`)
- Complete CPU schema for server, desktop, and mobile processors
- `CPUEntry` - Full processor specification with cores, clocks, cache, memory, power, platform
- `CoreConfig` - Hybrid architecture support (Intel P+E cores, ARM big.LITTLE)
- `ClockSpeeds` - Base/boost frequencies with per-core-type clocks
- `CacheSpec` - L1/L2/L3 hierarchy with 3D V-Cache support
- `MemorySpec` - Memory controller specs (channels, speed, ECC, computed bandwidth)
- `InstructionExtensions` - AVX-512, AMX, SVE, NEON, security extensions (SGX, SEV)
- `PowerSpec` - TDP with configurable power modes
- `PlatformSpec` - Socket, PCIe lanes, CXL support
- `IntegratedGraphics` - iGPU specs for APUs
- `MarketInfo` - Launch date, MSRP, target market
- Enums: `CPUVendor`, `CPUArchitecture`, `SocketType`, `TargetMarket`, `ProcessNode`
- Computed field: `threads_per_watt` efficiency metric

#### CPU Data (25 processors)
**Datacenter (8)**:
- Intel: Xeon 6980P (Granite Rapids), Xeon 6766E (Sierra Forest), Xeon Platinum 8592+ (Emerald Rapids), Xeon W9-3595X (Sapphire Rapids)
- AMD: EPYC 9965 (Turin 192-core), EPYC 9654 (Genoa), EPYC 9754 (Bergamo 128-core), EPYC 9575F (Turin V-Cache)

**Desktop (10)**:
- Intel: Core Ultra 9 285K (Arrow Lake), Core i9-14900K, i7-14700K, i7-12700K, i5-14600K, i3-14100
- AMD: Ryzen 9 9950X, Ryzen 9 7950X3D, Ryzen 7 9700X, Ryzen 5 9600X, Threadripper 7980X

**Mobile (4)**:
- Intel: Core Ultra 7 268V (Lunar Lake)
- AMD: Ryzen 9 8945HS, Ryzen 7 8845HS (Hawk Point)
- Apple: M4 Pro, M4 Max
- Qualcomm: Snapdragon X Elite X1E-84-100

#### Hardware Platform Data
- `nvidia_jetson_orin_nano_8gb` - Complete dev kit specification
  - Power modes (7W/15W), interfaces (CSI, USB, PCIe, GPIO)
  - Software ecosystem (JetPack, TensorRT, DeepStream)
  - Physical and environmental specs

#### Chip/SoC Data
- `nvidia_orin_nano_soc` - Orin Nano SoC specification (6x A78AE, 1024 CUDA cores, Ampere)

#### GPU Data Expansion (15 GPUs total)
**Datacenter AI GPUs**:
- NVIDIA: H100 SXM5, H200 SXM5, A100 SXM4, V100 SXM2, B100 SXM5, B200 SXM5, L40
- AMD: MI300X, MI250X, MI250
- Qualcomm: Cloud AI 100

**Consumer GPUs**:
- NVIDIA: RTX 4090, RTX 4080
- AMD: RX 7900 XTX
- Intel: Arc A770

#### Architecture Documentation
- `docs/architecture.md` - Explains data ownership split between embodied-schemas (datasheet facts) and graphs/hardware_registry (analysis params)

#### Registry Enhancements
- `cpus` CatalogView in Registry
- CPU query methods: `get_cpus_by_vendor()`, `get_cpus_by_architecture()`, `get_cpus_by_market()`, `get_cpus_by_socket()`

#### Testing
- `test_cpu_integration.py` - 20 tests for CPU loader, registry, data integrity, efficiency
- Total: 81 tests passing

### Changed
- GPU file naming standardized to `{model}_{form_factor}_{memory}_{memtype}.yaml`
- Updated `loaders.py` with `load_cpus()` function
- Updated `registry.py` with CPU catalog and query methods
- Updated `__init__.py` with CPU exports

## [0.2.2] - 2025-12-21

### Added
- `gpu.py` - Comprehensive GPU-specific schemas inspired by TechPowerUp GPU Database
  - `GPUEntry` - Complete GPU specification for discrete graphics cards
  - `DieSpec` - Fabrication specs (foundry, process, transistors, die size, chiplet support)
  - `ComputeResources` - Parallel compute units (shaders, CUDA/Stream processors, TMUs, ROPs, Tensor cores, RT cores)
  - `ClockSpeeds` - Base/boost/memory frequencies
  - `MemorySpec` - VRAM configuration (size, type, bus width, bandwidth, cache)
  - `TheoreticalPerformance` - Peak throughput (FP32/FP16/FP64 TFLOPS, tensor ops, fill rates)
  - `PowerSpec` - Power delivery (TDP, idle/gaming power, connectors, PSU recommendation)
  - `BoardLayout` - Physical card specs (slot width, length, PCIe, display outputs)
  - `FeatureSupport` - API support (DirectX, Vulkan, CUDA, DLSS/FSR, ray tracing)
  - `MarketInfo` - Pricing and availability (MSRP, launch date, target market)
  - `EfficiencyMetrics` - Computed metrics (perf/watt, perf/mm², bandwidth/watt)
  - `GPUArchitectureSummary` - Architecture family reference
  - Enums: `GPUVendor`, `Foundry`, `MemoryType`, `TargetMarket`, `PCIeGen`, `PowerConnector`, `DirectXVersion`, `ShaderModel`
- `data/gpus/` - GPU data directory structure (nvidia/, amd/, intel/)
- Example GPU entry: `data/gpus/nvidia/rtx_4090.yaml` - Complete RTX 4090 specification
- GPU schema tests in `test_schemas.py` - 4 new tests (19 total)
  - Minimal entry validation
  - Efficiency metric computation
  - Transistor density calculation
  - Extra field rejection

### Changed
- Updated `__init__.py` exports to include GPU schemas

## [0.2.1] - 2025-12-21

### Added
- CLAUDE.md - Claude Code guidance file for repository onboarding
  - Documents repository role as shared dependency for graphs and Embodied-AI-Architect
  - Build/test/development commands
  - Schema design patterns (verdict-first outputs, ID conventions)
  - Data ownership boundaries (datasheet specs vs roofline/calibration)
  - Guidelines for adding new data and making schema changes
  - Versioning and downstream compatibility notes

### Fixed
- Fixed date in docs/sessions/2025-12-20-initial-setup.md (was incorrectly 2024)

## [0.2.0] - 2025-12-20

### Added

#### Schema Models
- `hardware.py` - Complete hardware platform schemas
  - `HardwareEntry` - Full platform specification with capabilities, physical, environmental, power, and interface specs
  - `HardwareCapability` - Compute and memory capabilities (TOPS, TFLOPS, memory, bandwidth)
  - `ChipEntry` - Raw SoC/chip specifications
  - `PhysicalSpec` - Weight, dimensions, form factor for embodied systems
  - `EnvironmentalSpec` - Operating temperature, IP rating, vibration/shock ratings
  - `PowerSpec` - Power modes, TDP, battery compatibility
  - `InterfaceSpec` - CSI, USB, PCIe, GPIO, CAN bus counts
  - Enums: `HardwareType`, `FormFactor`, `ComputeParadigm`, `OperationType`, `LifecycleStatus`, `Availability`

- `models.py` - ML model schemas for perception workloads
  - `ModelEntry` - Complete model specification with architecture, I/O, accuracy, variants
  - `ModelVariant` - Quantization variants (fp32, fp16, int8) with accuracy delta
  - `ArchitectureSpec` - Backbone, neck, head, params, FLOPs
  - `AccuracyBenchmark` - mAP, mIoU, accuracy metrics per dataset
  - `MemoryRequirements` - Weights, activations, workspace memory
  - `InputSpec`, `OutputSpec` - Model I/O specifications
  - Enums: `ModelType`, `ModelFormat`, `DataType`

- `sensors.py` - Sensor schemas for perception systems
  - `SensorEntry` - Complete sensor specification
  - `CameraSpec` - Resolution, FPS, dynamic range, shutter type
  - `DepthSpec` - Stereo/ToF/structured light specs, range, accuracy
  - `LidarSpec` - Channels, points/sec, FoV, range
  - `ImuSpec` - Gyro/accel range, noise, sample rate
  - `SensorInterface`, `SensorPower`, `SensorPhysical`, `SensorEnvironmental`
  - Enums: `SensorCategory`, `InterfaceType`, `DepthType`

- `usecases.py` - Use case template schemas
  - `UseCaseEntry` - Application constraint templates for drones, quadrupeds, AMRs, etc.
  - `Constraint` - Min/max values with criticality levels
  - `SuccessCriterion` - Measurable success criteria with operators
  - `PerceptionRequirement` - Required tasks, target classes, detection range
  - `PlatformSpec` - Platform type, size class, indoor/outdoor
  - `RecommendedConfig` - Recommended hardware/model/sensor configurations
  - Enums: `ConstraintCriticality`, `PlatformType`, `Operator`

- `benchmarks.py` - Benchmark result schemas
  - `BenchmarkResult` - Complete benchmark with conditions, metrics, verdict
  - `AnalysisResult` - Tool output format with verdict, confidence, suggestion
  - `LatencyMetrics` - Mean, std, percentiles (p50, p90, p95, p99)
  - `ThroughputMetrics` - FPS, samples/sec, tokens/sec
  - `PowerMetrics` - Mean/peak power, energy per inference
  - `MemoryMetrics` - Model size, peak usage, GPU utilization
  - `ThermalMetrics` - Temperature, throttling status
  - `AccuracyMetrics` - Verification against expected accuracy
  - `BenchmarkConditions` - Power mode, batch size, environment
  - Enums: `Verdict`, `Confidence`

- `constraints.py` - Constraint ontology and tier definitions
  - `LatencyTier` - Ultra real-time (<10ms) to batch (>1s)
  - `PowerClass` - Ultra low power (<2W) to datacenter (>100W)
  - `MemoryClass`, `AccuracyClass` - Additional classifications
  - Pre-defined tier specifications with thresholds and use cases
  - Platform implication rules (drone → battery_powered → low_power)
  - Utility functions: `get_latency_tier()`, `get_power_class()`, `get_platform_implications()`

#### Data Infrastructure
- `loaders.py` - YAML loading with Pydantic validation
  - `load_yaml()`, `load_and_validate()` - Single file loading
  - `load_all_from_directory()` - Batch loading with validation
  - Category-specific loaders: `load_hardware()`, `load_models()`, `load_sensors()`, etc.
  - `validate_data_integrity()` - Full catalog validation

- `registry.py` - Unified data access API
  - `Registry` - Central access point for all catalog data
  - `CatalogView` - Queryable view with filtering support
  - Query methods: `get()`, `find()`, `find_one()`
  - Filter support: exact match, list membership, `_min`/`_max` comparisons
  - Relationship queries: `get_compatible_hardware()`, `get_compatible_models()`
  - Benchmark lookup: `get_benchmark()`, `get_benchmarks_for_model()`

#### Data Directory Structure
- `data/hardware/` - Hardware platforms by vendor (nvidia, qualcomm, hailo, google, intel, amd, raspberry_pi)
- `data/chips/` - Raw SoC specifications by vendor
- `data/models/` - ML models by type (detection, segmentation, depth, pose)
- `data/sensors/` - Sensors by category (cameras, depth, lidar)
- `data/usecases/` - Use case templates by platform (drone, quadruped, biped, amr, edge)
- `data/constraints/` - Tier definitions

#### Testing
- `tests/test_schemas.py` - Comprehensive schema validation tests (15 tests)
  - Hardware schema tests (minimal, full, physical specs, extra field rejection)
  - Model schema tests (variant, entry)
  - Sensor schema tests (camera entry)
  - Use case schema tests (constraint, criterion, entry)
  - Benchmark schema tests (metrics, result)
  - Constraint utility tests (tier classification)

#### Project Configuration
- `pyproject.toml` - Package configuration with dev dependencies
- `README.md` - Usage documentation and examples
- `LICENSE` - MIT license
- `.gitignore` - Python/IDE ignores

## [0.1.0] - 2025-12-20

### Added
- Initial repository creation
- Basic project structure

---

## Architecture Decisions

### Data Split with graphs Repository

This package owns **datasheet specs** (vendor-published facts):
- Hardware capabilities (memory, bandwidth, compute units)
- Power specifications and modes
- Physical specs (weight, dimensions, form factor)
- Environmental specs (temp range, IP rating)
- Interface specs (CSI, USB, PCIe counts)

The `graphs` repository owns **analysis-specific data**:
- `ops_per_clock` - Roofline model parameters
- `theoretical_peaks` - Computed performance ceilings
- Calibration data - Measured performance, efficiency curves
- Operation profiles - GEMM, CONV, attention benchmarks

See `Embodied-AI-Architect/docs/plans/shared-schema-repo-architecture.md` for full details.
