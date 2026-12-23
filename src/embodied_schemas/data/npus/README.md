# Legacy NPUs catalog (deprecated)

This directory is the legacy `NPUEntry` catalog. It is superseded by `ComputeProduct`
(`data/compute_products/`, RFC 0001, `docs/rfcs/0001-compute-product-unification.md`), and
its entries were migrated there in #4, apart from those the table marks as not migrated.

- **New data goes to `data/compute_products/`**, never here. Add a `ComputeProduct` YAML, its
  figures in `data/sources/`, and a test that holds the YAML to them (`CLAUDE.md`).
- **The files stay** so that `load_npus()` keeps returning them unchanged for downstream
  users. A migrated entry's figures may differ from its `ComputeProduct`'s: the
  `ComputeProduct` is held to vendor documents, and its YAML notes what it corrected.

Where each file went. `tests/test_legacy_catalog_readmes.py` checks that every file here is
listed once and that each named product exists.

| Legacy file | ComputeProduct | Note |
|---|---|---|
| `google/coral_tpu.yaml` | `google_coral_edge_tpu` |  |
| `hailo/hailo_8.yaml` | `hailo_hailo_8` |  |
| `intel/npu_meteor_lake.yaml` | `intel_core_ultra_7_155h` | modeled as the NPU block of its Core Ultra chip |
| `qualcomm/hexagon_gen3.yaml` | — | not migrated: Qualcomm's Snapdragon 8 Gen 3 brief states no NPU peak; the entry's 45 TOPS is the Snapdragon X Elite's (the 8 Gen 3 chip, `qualcomm_snapdragon_8_gen3`, is CPU-only) |
