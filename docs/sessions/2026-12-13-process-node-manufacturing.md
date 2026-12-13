# 2026-12-12/13: a process node's manufacturing description, from public sources

## Done

- **#149** (0.42.0, part of #142): a process node's manufacturing description.
  - **New fields:**
    - `metal_stack`: layers, tiers, backside power;
    - `io_pad`;
    - `delay`: FO4, and NAND2 FO4 per SS/TT/FF corner with its supply and temperature;
    - on logic libraries, `track_height` and `mgates_per_mm2`;
    - `CircuitClass.REGISTER_FILE`, a bitcell family.
  - **Data:**
    - every node's backside power (none);
    - layer counts for N65, N7, Intel 7 and Intel 3;
    - track heights for N16, N12, N7, N5 and GF 12LP.
  - **Corrections:** N7's balanced library is the 6-track H240 cell, not "7.5T HD". N16's HP note no longer claims 16-track cells.
- **#150** (0.43.0, part of #142): Intel 7, N5 and GF 12LP's published high-current 6T cells set their `sram_hc` densities. The earlier values stay in the notes.
- **Published:** v0.42.0 and v0.43.0 on PyPI. The user approved each.
- **Closed:** #142, at the user's choice.

## Decisions

- **Public sources only.** The issue rules out PDK figures, which are under NDA. A value no public source gives stays unset, never guessed. Three research passes covered the 16 nodes.
- **Excluded sources:**
  - 22FDX data under the 12FDX entry (a university tutorial, likely derived from the PDK);
  - N6's 13 levels (the slide may not be N6's);
  - N16's 7-level test vehicle;
  - sibling-variant data for N28HPM.
- **High-performance cells are high-current.** Intel and the IEDM 2017 table call these cells "high-performance", but they are single-port. This schema's `sram_hp` is dual-port, so they belong in `sram_hc`. Intel 7's dual-port `sram_hp` stays an estimate.
- **`MetalStack.layers` is a count a source gives**, not necessarily a typical stack; `notes` say which. This answered CodeRabbit's finding on Intel 3's 21, the most layers Intel offers.
- **Every new float field rejects NaN and infinity.** A NaN dumped as `null` and would not load back (CodeRabbit).
- **No `register_file` library.** TSMC's 5 nm register file (ISSCC 2021) gives a 16T cell but not its area, and a library needs a density.

## Downstream

- **kpu-gen #147** writes the new fields into the floorplan's process section (kpu-gen #135).
- **graphs:** its full suite passes against both versions, except `test_generated_templates_match_their_compute_products`. The 13 KPU templates record the schemas version, so moving graphs' pin means regenerating them. That changes only the version string; the templates are built at N7, N16 and 12FDX.

## Open

- **A PDK-backed overlay**, if wanted, would fill the fields public data lacks:
  - I/O pads and gate delays;
  - gate densities;
  - dual-port and register-file bitcell areas;
  - most layer counts.
- **graphs:**
  - move to 0.43.0 and regenerate the templates;
  - add `REGISTER_FILE` to its SRAM set.
