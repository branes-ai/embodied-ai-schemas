# 2026-12-19: issue triage, instruction energy (#29), board glue (#189)

## Done

- **Issue triage** of the 10 open issues, which had sat for weeks.
  - **Closed:** #68 and #72.
  - **#29:** narrowed and retitled.
  - **Status comments:** #123, #4, #5, #6 and #1.
- **#188** (0.67.1, closed #23): `Field(None, ...)` became `Field(default=None, ...)`, 741 sites in 39 files.
- **#191** (0.69.0, part of #29): `CPUComputeFabric.instruction_energy`, the measured energy of one instruction on the core.
  - **Shape:** `InstructionEnergy` holds `energy_nj` (a `SourcedValue`), `fp32_lanes`, and a `scope`: `dynamic`, `package` or `unresolved`.
  - **Data:** sourced measurements in `observations/cpu_instruction_energy.yaml`.
    - Shao and Brooks, ISLPED 2013, Table 2: Xeon Phi (Knights Corner), dynamic energy.
    - Fagan et al., ANL/MCS-P6040-0816 (2016), Table II: i7-4770, RAPL with the domain unnamed, so the scope is `unresolved`.
  - **Catalog:** no catalog CPU carries the field yet. A test refuses a figure borrowed from another chip.
  - **Review fixes:**
    - Non-finite energies are refused.
    - The Haswell scope is `unresolved`, not `package`: the paper names no RAPL domain.
    - The basis must be `measured`.
  - **Paid review:** one on-demand CodeRabbit review ($0.75), within full-cycle's $2 limit.
- **#192** (0.68.1, closed #189): board glue for graphs' glue model (graphs#417 G2, PM-3), from BeagleBoard.org's open-hardware BOMs.
  - **BeagleBone AI-64:** 944 of 1061 fitted parts listed. 2 TPS6594-Q1 PMICs, 4 regulators, 12 power inductors. PCB 102.5 x 80 x 2.0 mm. 192 g with the heatsink.
  - **BeagleY-AI:** 720 of 806 parts listed. 1 TPS6521910 PMIC, 4 regulators, 5 power inductors. PCB 85 x 56 x 1.6 mm, 14 layers.
  - **New chip `ti_am67a`:** CPU block only (D1). The block states its own peak, so the 4 TOPS accelerator headline is not assigned to it.
  - **New parts:** 30 board components and 3 generic passive sizes.
  - **Source data:** quantity `part_count`, with one observation per BOM line, quoting the row.

## Decisions

- **#29: SIMD energy is a per-instruction overhead on the core,** not a process-node circuit class (owner, 2026-12-18). The overhead dwarfs the datapath energy, and SIMD amortizes it over lanes.
- **#189: the two Beagle boards** stand in for the VOXL 2 and Jetson Orin (owner, 2026-12-19). Their BOMs and placement files are public; the VOXL 2's and Orin's are not.
- **Sources for #189:** design files from the GitHub mirrors, because openbeagle.org's raw links serve an anti-bot challenge. TI's material-content pages, which give part masses, need a login and were not used.
- **Rejected review finding (#192):** part dimensions transcribed from a BOM keep `basis: datasheet`. No `ValueBasis` member fits better, and each value's `source` names the BOM.
- **PR CI here is the CLA check only.** The test suite runs locally before each push.

## Still open

- **#29:** no catalog CPU has a measured instruction energy yet, so the field is unset everywhere.
- **#189 follow-ups:**
  - **Part masses:** no public source found, so neither board's mass can be checked bottom-up.
  - **Per-rail currents:** not catalogued; the schematics give the rails.
  - **Part-vendor drawings:** could replace the BOM-description dimensions.
  - **VOXL 2 and Orin:** no public BOM, so they stay gaps.
- **The other open issues** from the triage.
