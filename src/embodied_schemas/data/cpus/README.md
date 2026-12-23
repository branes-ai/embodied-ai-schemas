# Legacy CPUs catalog (deprecated)

This directory is the legacy `CPUEntry` catalog. It is superseded by `ComputeProduct`
(`data/compute_products/`, RFC 0001, `docs/rfcs/0001-compute-product-unification.md`), and
its entries were migrated there in #4, apart from those the table marks as not migrated.

- **New data goes to `data/compute_products/`**, never here. Add a `ComputeProduct` YAML, its
  figures in `data/sources/`, and a test that holds the YAML to them (`CLAUDE.md`).
- **The files stay** so that `load_cpus()` keeps returning them unchanged for downstream
  users. A migrated entry's figures may differ from its `ComputeProduct`'s: the
  `ComputeProduct` is held to vendor documents, and its YAML notes what it corrected.

Where each file went. `tests/test_legacy_catalog_readmes.py` checks that every file here is
listed once and that each named product exists.

| Legacy file | ComputeProduct | Note |
|---|---|---|
| `amd/epyc_9575f_sp5.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/epyc_9654_sp5.yaml` | `amd_epyc_9654_sp5` |  |
| `amd/epyc_9754_sp5.yaml` | `amd_epyc_9754_sp5` |  |
| `amd/epyc_9965_sp5.yaml` | `amd_epyc_9965_sp5` |  |
| `amd/ryzen_5_9600x_am5.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/ryzen_7_8845hs_bga.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/ryzen_7_9700x_am5.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/ryzen_9_7950x3d_am5.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/ryzen_9_8945hs_bga.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/ryzen_9_9950x_am5.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `amd/threadripper_7980x_str5.yaml` | — | not migrated: amd.com refuses automated fetches, so no AMD document could be read |
| `ampere/altra_max_m128_30.yaml` | `ampere_altra_max_m128_30` |  |
| `ampere/ampereone_a192_32x.yaml` | `ampere_ampereone_a192_32x` |  |
| `apple/m4_max_bga.yaml` | `apple_m4_max` |  |
| `apple/m4_pro_bga.yaml` | `apple_m4_pro` |  |
| `aws/graviton3.yaml` | `aws_graviton3` |  |
| `aws/graviton4.yaml` | `aws_graviton4` |  |
| `google/tensor_g4.yaml` | — | not migrated: Google states no core counts or clocks, and the catalog takes no chip from trade press alone (owner's decision, 2026-12-22) |
| `intel/core_i3_14100_lga1700.yaml` | `intel_core_i3_14100` |  |
| `intel/core_i5_14600k_lga1700.yaml` | `intel_core_i5_14600k` |  |
| `intel/core_i7_12700k_lga1700.yaml` | `intel_core_i7_12700k` |  |
| `intel/core_i7_14700k_lga1700.yaml` | `intel_core_i7_14700k` |  |
| `intel/core_i9_14900k_lga1700.yaml` | `intel_core_i9_14900k` |  |
| `intel/core_ultra_7_268v_bga.yaml` | `intel_core_ultra_7_268v` |  |
| `intel/core_ultra_9_285k_lga1851.yaml` | `intel_core_ultra_9_285k` |  |
| `intel/xeon_6766e_lga4710.yaml` | `intel_xeon_6766e` |  |
| `intel/xeon_6980p_lga4710.yaml` | `intel_xeon_6980p` |  |
| `intel/xeon_platinum_8592_lga4677.yaml` | `intel_xeon_platinum_8592plus` |  |
| `intel/xeon_w9_3595x_lga4677.yaml` | `intel_xeon_w9_3595x` |  |
| `nvidia/grace_cpu.yaml` | `nvidia_grace_cpu` |  |
| `nxp/imx8m_plus.yaml` | `nxp_imx8m_plus` |  |
| `nxp/imx93.yaml` | `nxp_imx93` |  |
| `qualcomm/snapdragon_8_gen3.yaml` | `qualcomm_snapdragon_8_gen3` |  |
| `qualcomm/snapdragon_x_elite_x1e_84_100_bga.yaml` | `qualcomm_snapdragon_x_elite_x1e_84_100` |  |
| `samsung/exynos_2400.yaml` | `samsung_exynos_2400` |  |
| `stmicro/stm32h7_480mhz.yaml` | `stmicro_stm32h743` |  |
