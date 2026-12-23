# Legacy GPUs catalog (deprecated)

This directory is the legacy `GPUEntry` catalog. It is superseded by `ComputeProduct`
(`data/compute_products/`, RFC 0001, `docs/rfcs/0001-compute-product-unification.md`), and
its entries were migrated there in #4, apart from those the table marks as not migrated.

- **New data goes to `data/compute_products/`**, never here. Add a `ComputeProduct` YAML, its
  figures in `data/sources/`, and a test that holds the YAML to them (`CLAUDE.md`).
- **The files stay** so that `load_gpus()` keeps returning them unchanged for downstream
  users. A migrated entry's figures may differ from its `ComputeProduct`'s: the
  `ComputeProduct` is held to vendor documents, and its YAML notes what it corrected.

Where each file went. `tests/test_legacy_catalog_readmes.py` checks that every file here is
listed once and that each named product exists.

| Legacy file | ComputeProduct | Note |
|---|---|---|
| `amd/mi250_oam_128gb_hbm2e.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/mi250x_oam_128gb_hbm2e.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/mi300x_oam_192gb_hbm3.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/rx_7900_xtx_pcie_24gb_gddr6.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `intel/arc_a770_pcie_16gb_gddr6.yaml` | `intel_arc_a770_16gb` |  |
| `nvidia/a100_sxm4_80gb_hbm2e.yaml` | `nvidia_a100_sxm4_80gb` |  |
| `nvidia/b100_sxm5_192gb_hbm3e.yaml` | — | not migrated: no NVIDIA document states its figures (owner's decision, 2026-12-21) |
| `nvidia/b200_sxm5_192gb_hbm3e.yaml` | `nvidia_b200_sxm_180gb` |  |
| `nvidia/h100_pcie_80gb_hbm2e.yaml` | `nvidia_h100_pcie_80gb` |  |
| `nvidia/h100_sxm5_80gb_hbm3.yaml` | `nvidia_h100_sxm5_80gb` |  |
| `nvidia/h200_sxm5_141gb_hbm3e.yaml` | `nvidia_h200_sxm_141gb` |  |
| `nvidia/l40_pcie_48gb_gddr6.yaml` | `nvidia_l40` |  |
| `nvidia/orin_gpu_32gb_lpddr5.yaml` | `nvidia_jetson_agx_orin_32gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/orin_gpu_64gb_lpddr5.yaml` | `nvidia_jetson_agx_orin_64gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/orin_nano_gpu_8gb_lpddr5.yaml` | `nvidia_jetson_orin_nano_8gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/orin_nx_gpu_16gb_lpddr5.yaml` | `nvidia_jetson_orin_nx_16gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/orin_nx_gpu_8gb_lpddr5.yaml` | `nvidia_jetson_orin_nx_8gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/rtx_4080_pcie_16gb_gddr6x.yaml` | `nvidia_rtx_4080` |  |
| `nvidia/rtx_4090_pcie_24gb_gddr6x.yaml` | `nvidia_rtx_4090` |  |
| `nvidia/t4_pcie_16gb_gddr6.yaml` | `nvidia_t4` |  |
| `nvidia/thor_gpu_128gb_lpddr5x.yaml` | `nvidia_jetson_agx_thor_128gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/tx2_gpu_8gb_lpddr4.yaml` | `nvidia_jetson_tx2_8gb` | silicon modeled inline in the Jetson modules, which are how NVIDIA sells it; no `kind: chip` record (owner's decision, 2026-12-23) |
| `nvidia/v100_sxm2_32gb_hbm2.yaml` | `nvidia_v100_sxm2_32gb` |  |
| `qualcomm/cloud_ai_100_pcie_32gb_lpddr4x.yaml` | `qualcomm_cloud_ai_100`, `qualcomm_cloud_ai_100_pro` |  |
