# KPU memory interfaces: driven by the DRAM part

Status: in effect from 0.54.0 (2026-12-14). Tracking issue: #160.

An unreleased KPU SKU states a memory interface: a protocol at a data rate, on the SKU's logic
process node. It is only buildable if a PHY for it exists on that node. The silicon IP catalog
(`data/silicon-ip/`) records the PHYs the sources show, but it is sparse: no source in it states
an LPDDR rate on any KPU node. So the design is driven by the **DRAM part** instead, with an
**integrity rule** that bounds the assumption that makes, and a **flag** that keeps the unconfirmed
IP visible.

## 1. The DRAM part sets the interface

Each KPU SKU's LPDDR interface runs at the rated speed of a DRAM part in the catalog (on TSMC N16,
and on the N7 H64 paired with it, held below it: see below)
(`data/board-components/dram/`). The modules carry that part as their main memory. Each part
records when parts of its type and speed grade were first shipping (`memory.available_since`,
sourced and quoted):

| Part | Type, rated speed | Shipping since | Source |
|---|---|---|---|
| `micron_mt62f1g64d8ek`, `micron_mt62f512m64d4ek` | LPDDR5, 6400 MT/s | 2020 | Micron LPDDR5 media kit |
| `micron_mt62f1g64d4ek` | LPDDR5X, 8533 MT/s | 2022-11 | Micron release, Nov. 15, 2022 |

The date belongs to the vendor's product family at that speed, not to the part number.

## 2. The assumption and the integrity rule

**Assumption:** if a part (or, for an interface with no catalog part, its specification) is
available at a date, the logic processes prevailing at that date have PHYs for it, or will.

**Integrity rule** (`availability.py`): a process prevails at a date if its technology
generation reached volume production no more than `PREVAILING_WINDOW_YEARS` (5) years before.
- **Generations, not derivatives, are dated.** A derivative takes its base generation's year:
  TSMC 12FFC is dated by 16 nm (2015), N6 by 7 nm (2018).
- **Later generations count.** IP vendors port PHYs forward to newer nodes.
- **Older ones are design errors.** `IPFinding.is_design_error` marks them, and
  `test_kpu_memory_ip_rule.py` fails on any unreleased KPU SKU it marks.

Each process node records its generation and its generation's volume-production date
(`generation`, `generation_volume_production`, sourced and quoted). Two cases bound the window:

| Case | Generation in volume | Part / spec | Age | Must be |
|---|---|---|---|---|
| LPDDR5X on TSMC N7 | 2018 (TSMC 2018 Annual Report) | 2022 | 4 | prevailing |
| USB 3.2 on a 22 nm node (28 nm generation) | 2011 | 2017 | 6 | too old |

LPDDR5 on TSMC N16 (2015, TSMC 2015 Annual Report) against 2020 is 5 years old, so it
prevails. LPDDR5X on N16 is 7 years old, so the rule rules it out.

## 3. The flag: IP availability still needs confirming

The assumption never confirms IP. `check_ip_availability()` reports each interface twice:
- **What the catalog shows**, as before: `no_ip`, `rate_not_confirmed`, `unproven`,
  `assumed` or `proven`. Anything short of `proven` is a gap (`finding.is_gap`).
- **The rule's verdict**: `prevailing`, `too_old`, `no_production_date` or `no_component`, with
  what dates the interface (`component_id`, `component_available`): the earliest catalog DRAM
  part of its type at its rate, else the earliest specification at its rate
  (`data/interface-specs/`, `spec_for`).

A catalog row can itself rest on an assumption (`NodeAvailability.assumption`), as when a source
names no foundry. Such a row never counts as proof; an interface it alone supports is `assumed`.

## What the KPU SKUs state

| Node | SKUs | Memory | Rule verdict | Catalog finding (still a gap) |
|---|---|---|---|---|
| TSMC N16 | T64 x4 / x8 / x16, T128, T256, H64 | LPDDR5 4266 (6400 part) | prevailing | `rate_not_confirmed`: PHYs listed (OPENEDGES, Synopsys), no rate on the node |
| TSMC N7 | T64 x4 / x8 / x16, T128, T256, T512 | LPDDR5X 8533 | prevailing | `assumed`: OPENEDGES 7nm PHY, foundry assumed TSMC N7 |
| TSMC N7 | H64 auto1 | LPDDR5 4266 (6400 part), N16's rate: see below | prevailing | `rate_not_confirmed`: Synopsys PHY listed, no rate on the node |
| TSMC N7 | T768 | HBM3 3200 | prevailing, dated by JEDEC JESD238 (2022-01): no HBM3 part is in the catalog | `rate_not_confirmed` |
| GF 12FDX | T64 x4 / x8 / x16, T128, T256, T512 | LPDDR5 6400 | `no_production_date` | `no_ip`; marked to be validated |

**12FDX.** No source found says GF 12FDX reached volume production, so the rule cannot place it
in time, and no PHY is known on it. Its SKUs take LPDDR5, the same part as their 16 nm-class
FinFET peers, and stay flagged on both counts. The designs are kept but marked
`to_be_validated` (a `ComputeProduct` field listing what a design rests on that no source
confirms), with one line for each count.

**The OPENEDGES assumption.** OPENEDGES' Nov 6, 2023 release says its LPDDR5X PHY is
"silicon-proven", demonstrating 8533 Mbps "on its 7nm test chip". It names no foundry. The
project owner assumed TSMC N7 (2026-12-14) so that a KPU design can use LPDDR5X. The catalog row
records that assumption, and the N7 LPDDR5X SKUs are `assumed` until a source names TSMC N7.

**16 nm holds at 4266.** The rule allows the part's 6400 on N16. But on TSMC 12FFC, the same
generation, the catalog shows LPDDR5 silicon proven only to 4266 MT/s (Dolphin), and listed to
4800 (T2M). The N16 SKUs therefore run the 6400 part at 4266, the rate the generation has proven
(project owner's decision, 2026-12-14). On N16 itself that rate is still `rate_not_confirmed`.

**The N7 H64 holds at N16's rate.** The H64 auto1 exists at N16 and N7 so that graphs' E2 ladder
compares two dies that differ only in their process node; its memory subsystem is deliberately
identical on both. N7 could run the part at 6400, but the N16 H64 cannot, so the N7 H64 runs it at
4266 too (project owner's decision, 2026-12-15). It is the one N7 SKU below its part's rated
speed.

Bandwidth is the bus width times the rate:

| Bus | LPDDR5 4266 (N16) | LPDDR5 6400 | LPDDR5X 8533 |
|---|---|---|---|
| 64-bit (x4) | 34.128 GB/s | 51.2 GB/s | 68.264 GB/s |
| 128-bit (x8) | 68.256 GB/s | 102.4 GB/s | 136.528 GB/s |
| 256-bit (x16) | 136.512 GB/s | 204.8 GB/s | 273.056 GB/s |
| 512-bit (x32) | | 409.6 GB/s | 546.112 GB/s |

Product ids keep their `lp5xN` tokens (N x16 channels, for either type).

## Changing a SKU's memory

1. Pick a catalog DRAM part, adding one with a sourced `available_since` if needed.
2. Check that the rule finds the SKU's node prevailing. The checker dates the interface by the
   earliest catalog DRAM part of the same type rated at or above the SKU's rate
   (`dram_component_for`), which may be earlier than the part you picked.
3. State the part's rated speed in the SKU and in its module, with the part as main memory
   (or a lower rate the node's generation has proven, as on N16).
4. If the rule cannot place the node (`no_production_date`), mark the design: list in
   `to_be_validated` what it rests on that no source confirms. On a node the rule places, an
   unconfirmed PHY is carried by the IP finding (`is_gap`) instead, so the design is not marked.
5. Run `tests/test_kpu_memory_ip_rule.py`. A confirmed PHY goes in `data/silicon-ip/` with a
   cited source. Until one does, the finding stays a gap.

## Module I/O interfaces

A module states its ports (`interfaces`). Each port in `IO_PORTS` is checked on the process node
of the processor that serves it, at the per-lane rate the port's name implies, and dated by the
earliest specification at that rate.

**Who serves the ports** (`port_host`):
1. a contained product with `role: host`;
2. else the product's own die, or the first contained product found in depth, whose blocks are not
   all accelerator fabric (`ACCELERATOR_BLOCKS`: KPU, NPU, TPU, CGRA, DPU).

A KPU die carries its own host (next section), so a KPU module's ports are served by the KPU die
and checked on its node. A module holding a KPU-only die, or any other accelerator, with no host
named reports its ports as `no_host` gaps, with no node and no rule verdict. A named host on the
market proves its ports by shipping; one not on the market is checked against `data/silicon-ip/`
on its own node.

The ports and their rates:

| Port | Protocol, rate checked | Why that rate | Dated by |
|---|---|---|---|
| `usb3` | `usb3`, 5000 MT/s (5 GT/s) | any USB 3 port is at least Gen 1 | USB 3.0, 2008-11 |
| `camera_csi` | `mipi_dphy`, 2500 MT/s per lane | D-PHY v1.2, what current image sensors use | MIPI D-PHY v1.2, 2014-09 |

Ethernet is not checked: a GbE port is a MAC on the die and an RGMII link to a PHY chip, and no
module lists that chip yet. The specifications are in `data/interface-specs/` with quoted
sources; USB 3.2 (2017-09, 10 Gb/s lanes) is there too, so a Gen 2 port would be dated 2017 and
ruled out on a 28 nm-generation node, the rule's lower bound.

What the nine modules' ports find (`tests/test_kpu_io_ip_rule.py`):

| Node | USB 3 | CSI (D-PHY receiver) | Rule verdict |
|---|---|---|---|
| TSMC N16 | `proven`: GUC USB 3.1 PHY, silicon proven on 16FF+ to 10 Gb/s | `proven`: T2M C/D-PHY combo Rx, silicon proven on 16FFC to 6 Gb/s per lane | prevailing |
| TSMC N7 | `proven`: T2M USB 3.2 Gen2 PHY, silicon proven on 7FF to 10 Gb/s | `proven`: T2M D-PHY Rx, silicon proven on 7nm to 6 Gb/s per lane | prevailing |
| GF 12FDX | `no_ip` | `no_ip` | `no_production_date`; modules marked `to_be_validated` |

Each N7 proof, and the N16 camera proof, rests on a single T2M reseller page that does not name
the original vendor, and that is a weaker kind of source. The listed Mixel parts (Silvaco's page:
CSI-2 RX on 16FFC, N7 and N6, with per-part rates) back them up, but their silicon claim covers
the page, not each part.

**PHY direction.** A camera port needs a receiver, so the check asks for `rx`
(`IO_PORT_DIRECTION`). Each catalog row records the direction its source states
(`NodeAvailability.direction`: `rx`, `tx` or `rx_tx`):
- a row stated to work the other way does not offer the port;
- a row whose source states no direction offers it, but cannot prove it
  (`direction_not_confirmed`).

Synopsys' 16FF+ D-PHY release, for example, proves 2.5 Gb/s in silicon but does not say the PHY
receives. A USB PHY is a transceiver, so USB ports need no direction.

**Weak points kept visible.**
- **The T2M USB page contradicts itself.** It also calls the part the "smallest USB 3.2 Gen2X1
  PHY IP in 12/16nm process". The row follows its explicit "Silicon Proven in TSMC 7FF" and keeps
  that sentence in a note.
- **M31's 7nm release has no rate.** It proves the Gen2 PHY in silicon, but its row has no rate,
  so it is not counted as proof.

## The on-die host

Every KPU die carries the processor that runs the OS (user design, 2026-12-15): an Andes AX46MPV
RISC-V multicore with 1024-bit vectors, and an AnDLA I370 deep-learning accelerator beside the KPU
tiles. They cooperate with the tiles through shared memory, messages and resource credits, as an
Orin's or IQ8275's CPU does with its accelerators. The link is on the die, so there is no host PHY
to check. The configuration scales with the SKU:

| SKU | AX46MPV cores | I370 MACs |
|---|---|---|
| H64, T64 (x4, x8, x16) | 4 | 512 |
| T128 | 8 | 1024 |
| T256, T512, T768 | 16 | 2048 |

Andes states up to 16 cores per cluster, an 8-stage dual-issue pipeline, BF16, a private L2, and
32 to 2048 MACs for the I370 v2.0. It publishes no area, cache sizes, DLEN or power. So the host's
`silicon_bin` blocks and its CPU / NPU block figures are estimates, marked in the YAMLs:

| Block | Estimate |
|---|---|
| `host_cpu` (balanced logic) | 25 Mtx per core + 5 Mtx of cluster coherence |
| `host_cpu_sram` (SRAM) | 64 KiB L1 + 256 KiB L2 per core, at the die's 0.052 Mtx/KiB |
| `andla_i370` (balanced logic) | 0.012 Mtx per MAC (the die's BF16-PE rate) + 4 Mtx of control and DMA |
| `andla_sram` (SRAM) | MACs / 4 KiB of local memory |
| RVV fabric | DLEN 512 (VLEN / 2): 32 FP32 and 128 INT8 ops per core per clock |

graphs' KPU SKU generator rolls the blocks into die area, transistors and leakage: the host adds
about 10-15% to a 16 nm die (T64 x4: 65.9 to 73.5 mm2) and less at 7 nm. The die and chip costs
follow. **The TDP leaves out the host's dynamic power:** the generator's power model covers the KPU
tiles, so the host adds only its leakage. The host blocks sit on the die's uncore power domain.

## The package

The package family is the project owner's choice (2026-12-16), stated per tier in
`packaging.package_type`:

| Tier | Package | Why |
|---|---|---|
| H64, T64 (x4, x8, x16) | `fccsp` | flip-chip CSP, the edge-SoC class |
| T128, T256, T512 | `fcbga_lidded` | lidded flip-chip BGA for the wide LPDDR buses |
| T768 | `cowos_s` | a CoWoS-class silicon interposer, which HBM3 needs |

`scripts/swapc2_estimators.py packages` writes `swapc2.size.dimensions_mm`
(`package_size_v3`) and `swapc2.weight.mass_g` (`package_mass_v1`), all `estimated`,
from `data/sources/observations/ic_packages.yaml` and `ic_pins.yaml`:

- **Signal balls** are a pin budget. Each interface's balls are counted from a signal table:
  - **LPDDR5 / 5X:** 37 per x16 channel (CK pair, CA[6:0], CS0 and CS1, DQ[15:0], DMI[1:0],
    two WCK and two RDQS pairs: AMD UG863), plus one RESET_n per device, taken as one per
    64 bits. HBM is on the interposer and takes no balls.
  - **I/O:** the project owner's choice for each tier (2026-12-17). Every tier has the T64
    module's edge set: 4 CSI-2 4-lane receive ports (11 balls each), 1 USB 3 (6 + a 4-ball
    SuperSpeed lane) and 1 GbE (RGMII 12 + MDIO 2). The T128 adds PCIe Gen4 x4, the T256
    and T512 x8, and the T768 x16, at 4 balls a lane plus a clock pair and a calibration
    resistor per link. These counts come from the TI TDA4VM signal tables.
  - **Control:** boot flash (OSPI, 14), JTAG (6), oscillator (2), reset and power control
    (6), UART (2) and I2C (2), also from the TDA4VM tables. 16 GPIO are assumed.
- **Power and ground balls** use rates per rail from the two TI 16 nm FCBGA SoCs whose every
  ball is accounted for. The power balls are split by the rail they feed:

  | Rate | TDA4VM (32-bit) | AM69A (128-bit) | Mean |
  |---|---|---|---|
  | CPU + CORE rail balls per amp of rated rail current | 44 / 30.5 A = 1.443 | 159 / 75 A = 2.120 | 1.781 |
  | DDR I/O supply balls per memory bit | 15 / 32 = 0.469 | 39 / 128 = 0.305 | 0.387 |
  | Other power balls (I/O, PHY, PLL, MCU) and CAP | 94 | 105 | 99.5 |
  | Ground balls per signal or power ball | 191 / 619 = 0.309 | 477 / 899 = 0.531 | 0.420 |

  The rated current is TI's reference power design for each chip. The J721E PDN-1A gives
  10.5 A on CPU and 20 A on CORE. The J784S4 PDN-3A gives 3 x 15 A converters on CPU and
  2 x on CORE. These are supply ratings, not measured draw. A KPU chip's current is its
  `max_power_watts` at the `vdd_v` of its top thermal profile: 2.3 A (H64, 7 nm) to 65 A
  (T512, 12 nm), inside TI's 30.5 to 75 A range except the T768 (81 A).

  Power = ceil(1.781 x A) + ceil(0.387 x bits) + 100, and
  ground = ceil(0.420 x (signal + power)).
- **Body:** the full array that holds the balls, `(ceil(sqrt(balls)) + 1) x pitch`, to the
  mm, which gives back both TI bodies (24 and 31 mm). The pitch is 0.4 mm for fcCSP
  (MediaTek Genio 1200) and 0.8 mm for FCBGA (the TI parts). The body is at least the die
  edge plus 1 mm a side (assumed).
- **2.5D:** the interposer is the die plus A100's interposer area per HBM site,
  (1600 - 826) / 6 = 129 mm2. The body is at least the interposer edge times A100's
  55 mm substrate / 40 mm interposer edge ratio, rounded up.
- **Height:** JCET's fcLCSP maximum (1.40 mm) and Hailo-8's heat-spreader FCBGA nominal
  (2.476 mm).
- **Mass:** body area times the areal mass of AMD packages with a declared mass,
  interpolated between a 23 mm and a 45 mm lidded package and held at the ends. fcCSP uses
  the 23 mm package without its copper heat sink, as no fcCSP mass is sourced.
- **Limits:** a die past the family's OSAT die limit (Amkor: 16 mm fcCSP, 31 mm FCBGA), or a
  body past its body limit, is refused.

| SKU | Package | Balls | Body (mm) | Mass (g) |
|---|---|---|---|---|
| H64 | fcCSP | 561 / 565 | 10 x 10 x 1.40 | 0.49 |
| T64 x4 | fcCSP | 565 / 575 | 10 / 11 / 12 x 1.40 (7 / 16 / 12 nm; the die sets 16 and 12 nm) | 0.49 / 0.59 / 0.71 |
| T64 x8 | fcCSP | 812 / 822 | 12 / 12 / 13 x 1.40 (7 / 16 / 12 nm; the die sets 12 nm) | 0.71 / 0.71 / 0.83 |
| T64 x16 | fcCSP | 1305 / 1315 | 15 x 15 x 1.40 | 1.10 |
| T128 | lidded FCBGA | 849 to 869 | 25 x 25 x 2.476 | 7.54 |
| T256 | lidded FCBGA | 1385 to 1443 | 31 x 31 x 2.476 | 13.97 |
| T512 | lidded FCBGA | 2410 / 2495 | 41 x 41 x 2.476 | 31.38 |
| T768 | CoWoS-S | 608 | 39 x 39 x 2.476 (the interposer sets it) | 27.14 |

Balls vary with the node only through the chip's current. This is a pin budget, not a pinout.
The rates come from two SoCs of one family and are averaged, and they disagree: the AM69A
has 47 % more core balls per amp and 72 % more ground per ball than the TDA4VM. The 16 GPIO
are not sourced. The 1 mm die clearance is the project owner's choice (2026-12-17): no
published rule was found.

## Not covered yet

PCIe is not checked: no KPU module states PCIe lanes. Only TSMC N16, N12, N7, N6 and GF 12FDX
carry generation data so far; the rule reports `no_production_date` elsewhere.
