# 2026-12-11: IQ-8275 board layouts, optional die and power fields

## Done

- **#137** (0.32.0, resolves #124): parts lists and placements for both IQ-8275 boards.
  - **`arduino_ventuno_q`:** exact placements from Arduino's STEP model (ABX00181) for the 35 parts the model names by part number, from 22 new board-component entries. Passives are listed by package but not placed.
  - **`qualcomm_iq8275_evk`:** 28 illustrative placements from the labelled mainboard figure on Qualcomm's EVK device-overview page, on an estimated 100 x 100 mm outline. Ten ICs from the product brief are listed but not placed.
- **#138** (0.33.0, resolves #134): `Die` figures (node, size, transistors, silicon bin, clocks) and `ComputeProduct.power` are optional.
  - The IQ-8275's estimated die figures and power envelope are removed, along with the die cost derived from them.
  - The boards' copied power envelopes are removed, along with the integral cooling entries they bound.

## Decisions

- **The EVK layout is illustrative (option 2 of three).** The product brief has no board photo, so the positions come from the device-overview figure. Sizes are scaled from it and heights are typical values for each part type. Parts with no published part number get EVK-specific `iq8275_evk_*` entries, so they aren't mistaken for identified parts.
- **No SoC placement on either board.** The STEP model gives every IC but one only a generated number. On the EVK, the SoC sits on an IQ-8275M module that isn't visible from the top.
- **Ventuno Q screw terminals** are one group placement: Arduino's model overlaps their bodies by up to 5.5 mm.
- **Unidentified vendors:** five Ventuno Q parts have a part name in the model but no vendor I could identify. The schema requires a vendor for a part number, so those entries carry the name but no `part_number`.
- **Version 0.33.0 (minor) for #138**, chosen by the user. CLAUDE.md says a breaking change bumps the major version, but every earlier breaking change in this 0.x repo shipped as a minor bump.
- **KPUs must still state everything.** A die with a KPU block needs all five figures, and a product with a KPU block needs a power envelope: KPU entries are generated, never unpublished.
- **`resolve_swapc2` raises for a product with no power envelope.** With no thermal profile, nothing binds cooling.

## Open

- **The IQ-8275 DSP block still holds estimates the schema requires:** the NPU clock, the HMX / HVX split, L1, DRAM energy and its thermal profile. Making those optional too would need its own issue.
- **graphs: re-pin to 0.33.0.** Its vendor resource-model loaders and `cli/list_compute_products.py` read the now-optional fields for every product and need None handling. The Ventuno Q and EVK goldens will change with their new parts lists.
- **PyPI:** 0.30.0 to 0.33.0 are untagged and not on PyPI.
