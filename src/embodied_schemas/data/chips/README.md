# Legacy SoCs and chips catalog (deprecated)

This directory is the legacy `ChipEntry` catalog. It is superseded by `ComputeProduct`
(`data/compute_products/`, RFC 0001, `docs/rfcs/0001-compute-product-unification.md`), and
its entries were migrated there in #4, apart from those the table marks as not migrated.

- **New data goes to `data/compute_products/`**, never here. Add a `ComputeProduct` YAML, its
  figures in `data/sources/`, and a test that holds the YAML to them (`CLAUDE.md`).
- **The files stay** so that `load_chips()` keeps returning them unchanged for downstream
  users. A migrated entry's figures may differ from its `ComputeProduct`'s: the
  `ComputeProduct` is held to vendor documents, and its YAML notes what it corrected.

Where each file went. `tests/test_legacy_catalog_readmes.py` checks that every file here is
listed once and that each named product exists.

| Legacy file | ComputeProduct | Note |
|---|---|---|
| `amd/hawk_point_8845hs.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/hawk_point_8945hs.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `broadcom/bcm2711.yaml` | `broadcom_bcm2711` |  |
| `broadcom/bcm2712.yaml` | `broadcom_bcm2712` |  |
| `hailo/hailo_10h_chip.yaml` | `hailo_hailo_10h` |  |
| `hailo/hailo_8_chip.yaml` | `hailo_hailo_8` |  |
| `hailo/hailo_8l_chip.yaml` | `hailo_hailo_8l` |  |
| `nvidia/orin_nano_soc.yaml` | `nvidia_jetson_orin_nano_4gb`, `nvidia_jetson_orin_nano_8gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/orin_nx_soc.yaml` | `nvidia_jetson_orin_nx_8gb`, `nvidia_jetson_orin_nx_16gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/orin_soc.yaml` | `nvidia_jetson_agx_orin_32gb`, `nvidia_jetson_agx_orin_64gb`, `nvidia_jetson_agx_orin_industrial` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/tegra_x2_soc.yaml` | `nvidia_jetson_tx2_8gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/thor_soc.yaml` | `nvidia_jetson_agx_thor_128gb`, `nvidia_jetson_t4000` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
