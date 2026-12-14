# KPU memory interfaces and the silicon IP catalog

Status: in effect from 0.54.0 (2026-12-14). Tracking issue: #160.

An unreleased KPU SKU states a memory interface: a protocol (LPDDR5, LPDDR5X, HBM3) at a
data rate, on the SKU's logic process node. That interface is only buildable if someone
licenses a PHY for it on that node, at that rate. The silicon IP catalog
(`data/silicon-ip/`, `silicon_ip.py`) records the IP the sources show, and
`check_ip_availability()` holds every product not on the market to it.

The DRAM die is not the constraint: it is made on the DRAM vendor's own process. The PHY on
the KPU's logic node is.

## The rule

Each unreleased KPU SKU's LPDDR interface is set from the catalog, in this order:

1. **The node's own figure.** Use the highest silicon-proven rate the catalog ties to the
   SKU's node.
2. **The family shrink.** If the node has no rate, use the highest silicon-proven rate on the
   node's family shrink: TSMC 12FFC for TSMC N16. GF 12FDX has no memory IP in the catalog
   at all, so it takes the same 12 nm-class figure.
3. **A listed product's rate.** If neither gives a rate, use the product rate of a PHY listed
   on the node, capped at the protocol's JEDEC maximum.

The protocol is the one a PHY is listed for on the node. No LPDDR5X PHY is mapped to any KPU
node, so every KPU SKU uses LPDDR5. A silicon-proven figure is preferred to a listed one: on
12FFC, LPDDR5 is silicon proven to 4266 MT/s (Dolphin), and a listing (T2M) states 4800.

`tests/test_kpu_memory_ip_rule.py` computes the rule from the catalog and holds every
unreleased KPU SKU to it. When the catalog gains a rate, the test fails until the SKUs follow.

## What the rule gives today

| Node | Rule step | Protocol, rate | Evidence | Check finding |
|---|---|---|---|---|
| TSMC N16 | 2 (12FFC) | LPDDR5, 4266 MT/s | Dolphin combo PHY, silicon proven on 12FFC to 4266 | `rate_not_confirmed`: PHYs listed on N16 (OPENEDGES, Synopsys), with no rate |
| TSMC N7 | 3 | LPDDR5, 6400 MT/s | Synopsys LPDDR5/4/4X PHY listed on N7, "up to 6400 Mbps" for the product | `rate_not_confirmed`: listed, no rate for the node |
| GF 12FDX | 2 (12 nm-class) | LPDDR5, 4266 MT/s | none on the node | `no_ip` |
| TSMC N7 (T768) | unchanged | HBM3, 3200 MT/s | Synopsys HBM3 PHY listed on N7, "up to 7200 Mbps" for the product | `rate_not_confirmed` |

Bandwidth is the bus width times the rate:

| Bus | 4266 MT/s (N16, 12FDX) | 6400 MT/s (N7) |
|---|---|---|
| 64-bit (x4) | 34.128 GB/s | 51.2 GB/s |
| 128-bit (x8) | 68.256 GB/s | 102.4 GB/s |
| 256-bit (x16) | 136.512 GB/s | 204.8 GB/s |
| 512-bit (x32) | 273.024 GB/s | 409.6 GB/s |

Product ids keep their `lp5xN` tokens, meaning LPDDR5 with N x16 channels, as the 16 nm SKUs
already did. Names and notes say `lpddr5`.

## What changed from 0.53.0

- **16 nm SKUs and modules:** LPDDR5 6400 (6000 for the T128) -> 4266 MT/s.
- **N7 SKUs and modules:** LPDDR5X 8500 -> LPDDR5 6400. The H64 was already at 6400.
- **12FDX SKUs and modules:** LPDDR5X 8500 -> LPDDR5 4266.
- **Modules:** the N7 and 12FDX modules' stand-in DRAM changes from the LPDDR5X package
  (`micron_mt62f1g64d4ek`) to the LPDDR5 one the 16 nm modules use (`micron_mt62f1g64d8ek`).

Die area, transistors and TDP are unchanged. Memory PHY transistors are counted per
controller, and graphs' power model sizes DRAM PHY power from the default workload's traffic,
not from the interface's rate. Graphs regenerates SKUs with `cli/generate_kpu_sku.py`; its
rooflines will move with the lower bandwidths.

## Still open (#160)

None of the KPU interfaces is confirmed at its rate; the check reports every one as a gap.
- **A rate on N16 or N7.** A source that ties an LPDDR5 rate to TSMC 16nm or N7 settles step
  1 there. The Cadence brochure for its N7 LPDDR5/4X PHY (HS-6400 in search snippets)
  returned 403, and the Synopsys datasheets need a login.
- **LPDDR5X on N7.** OPENEDGES' November 2023 release says its ORBIT OPHY is
  "silicon-proven" at 8533 Mbps "on its 7nm test chip", but names no foundry. A source
  naming TSMC N7 would allow LPDDR5X 8533 on the N7 SKUs.
- **Anything on GF 12FDX.** No memory PHY is known on the node. Its SKUs stay `no_ip`
  until one is.

To change a SKU's memory, change the catalog first, with a cited source; the rule test then
says what the SKU should state.
