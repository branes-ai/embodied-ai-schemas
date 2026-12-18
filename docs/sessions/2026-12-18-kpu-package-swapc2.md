# 2026-12-16/18: KPU package size, mass and provenance; the rename docs

## Done

- **#177** (0.62.0): KPU package size and mass (`package_size_v1`, `package_mass_v1`).
  - **Package family per tier**, the owner's choice: FCCSP for the H64 and T64, lidded FCBGA for the T128 to T512, and CoWoS-S for the T768.
  - **Review fixes:** the interposer minimum is rounded up, so the T768 is 39 mm and 27.14 g. A body no larger than its die is refused. The FCCSP mass text was corrected.
  - **Whole-tree black run:** it reformatted 116 files in this PR. The user kept them.
- **#178** (0.63.0): typed observation links.
  - **The field:** `SourcedValue.observations` and `SourcedDimensions.observations` list the source-DB keys a value rests on.
  - **The check:** `check_observation_links` resolves them in `validate_data_integrity`.
  - **The estimators** fill the links on every value they write.
- **#179** (0.64.1): `combine()` gives a computed value the union of its inputs' links, so `resolve_swapc2` keeps them. It was rebased over #180, which took 0.64.0.
- **#181** (0.65.0): the ball count is a pin budget (`package_size_v2`).
  - **Memory:** 37 signal balls per LPDDR5 x16 channel (AMD UG863), plus a RESET_n per device.
  - **I/O per tier**, the owner's choice: the T64 module's edge set (4 CSI-2 x4, USB 3, GbE) on every tier, plus PCIe Gen4 x4 on the T128, x8 on the T256 and T512, and x16 on the T768.
  - **Control:** interface counts from the TI TDA4VM signal tables.
  - **Power and ground:** a memory-width share from the TDA4VM and AM69A ball maps. #183 replaced it.
  - **Die clearance:** at least 1 mm of substrate a side.
- **#182** (0.65.1): the 1 mm die clearance is recorded as the owner's choice.
- **#183** (0.66.0): power and ground by rail (`package_size_v3`), the owner's choice of three models.
  - **Power:** 1.781 CPU + CORE balls per amp of rated rail current, 0.387 DDR I/O balls per memory bit, and a fixed 100.
  - **Ground:** 0.420 per signal or power ball.
  - **Rates:** each is the mean of the TDA4VM and AM69A. Their power balls are split by rail; the rated currents come from TI's J721E and J784S4 reference power designs and the TPS62873-Q1 datasheet.
  - **Effect:** the T512 package is 41 mm and 31.38 g, down from 46 mm.
- **#184** (0.66.1): the T768's 100W profile is cooled by `active_fan`, the owner's choice. The unsourced `liquid_cooled` entry had left the profile with no envelope.
- **#185** (docs, part of #118): the README, `CLAUDE.md` and `docs/architecture.md` use `embodied-ai-schemas`. The CHANGELOG gets the 0.25.0 rename entry that #119 left out.
- **graphs#417:** a tracking issue for KPU module modeling (under graphs#360), for the session that runs graphs.

## Decisions

- **Sources: manufacturers only, plain downloads.**
  - **Not used:** distributor PDFs, user-agent spoofing, or anything behind a login. That rules out TI's material-content data, which redirects to login.ti.com, NXP's LX2160A datasheet (nxp.com/secured) and a Teledyne e2v copy that answered 403.
  - **Also not used:** TI E2E power-design decks marked "TI Confidential".
- **No published FCCSP mass:** the AM625's is behind TI's login. FCCSP keeps the AMD 23 mm package mass without its heat sink.
- **No wider-memory reference chip:** no SoC with more than 128-bit memory and a public full ball map was found. That led to sizing power and ground from current instead of memory width.
- **A chip's current** is `max_power_watts` at the `vdd_v` of its top thermal profile. The first comparison mistakenly used the lowest profile's voltage. With the right voltage, every tier but the T768 (81 A) falls inside TI's 30.5 to 75 A.
- **No paid CodeRabbit reviews.** #178 and #179 merged without a review when CodeRabbit was rate-limited, with CI green and the user's instruction.
- **Black runs on changed files only,** after #177's whole-tree run.

## Open

- **Flagged weak points:**
  - The power and ground rates rest on rated currents, not measured draw.
  - The two TI chips disagree: the AM69A has 47 % more core balls per amp and 72 % more ground per ball. The means split the difference.
  - 16 GPIO balls are assumed.
  - The FCCSP mass is a stand-in.
- **#118:** archive `embodied-schemas` on PyPI and remove its trusted publisher; uninstall the old package in existing environments.
- **PyPI is behind main:** the latest `embodied-ai-schemas` release is 0.44.0, while main is at 0.67.0. graphs can't use the KPU package data (0.62.0 and later) until a release is published.
- **graphs#417:** the pin bump, chip package size and mass in the roll-up, G2 to G4 for the nine T64 modules, the host's dynamic power, and the T768 docstrings.
- **Owner decision:** module concepts for the T128, T256, T512 and T768.
- **Plugin:** `pr-watch.sh` waits forever on a docs-only PR that carries `@coderabbitai ignore` (#185).
