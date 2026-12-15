# Architecture and migration

The original eight scripts were reorganized without intentionally changing their scientific objectives. Research-time scripts retain their CLI options except obsolete `--common-dir` and `--b2-script`: direct package imports replace search-path mutation and dynamic execution. `report` reconstructs frozen OOF decisions; `predict` executes the CNN for new inputs. These are not interchangeable validation paths.

| Original | New |
|---|---|
| refiner_common.py | components.py |
| metric_utils.py | metrics.py |
| build_component_dataset.py | research/build.py |
| r1_threshold_sweep.py | research/calibrate.py |
| 03_build_b2_catalog.py | research/catalog.py |
| 01_cache_components.py | patches.py + research/cache.py |
| 02_train_evaluate_reference.py | model.py + dataset.py + scoring.py + policy.py + research/train.py |
| 01_evaluate_export_b2_reference.py | research/report.py |

Stage 1 (Confidence Filtering; formerly R1a) is a confidence threshold on mean tumor probability, not a residual U-Net. The 26-connected original label-2 components are unchanged by the geometry features. Stage 2 (Reference-Aware Reassessment; formerly B2) is a shared-weight residual confidence model. Research reporting separately supports 6-connected lesion metrics by default; do not conflate these two conventions. Same-case references use probability, size and deterministic ordering. Float16 cached crops and float32 lookup/feature conversions are retained for live inference. The lazy patch cache is bounded by component count, not bytes. All components are scored, preserving the original score verification scope. This is single-process batch inference, not a network service or concurrent CPU/GPU pipeline.

The new inference grid is the exported segmentation grid. Research preprocessing aligns to the GT grid. If those differ, results cannot be directly assumed equivalent: establish a common grid on the server first and preserve the original interpolation sequence. Avoid arbitrary shape-only matching for other exporters. The NPZ has no physical geometry itself; the accompanying mask defines it. Use only matching exports.

Historical dataset-specific expected counts, bootstrap settings and evaluation defaults remain in the research CLI for reproduction. The inference CLI has no such data-specific checks. The original research code is not included as a second copy. Keep the immutable snapshot independently.

## Stage naming (0.1.1)

Public inference uses `stage1_mask`, `stage2_mask`, `stage1_keep`, `stage2_keep`, and `stage2_score`. CLI mask folders are `stage1/` and `stage2/`. `pack-model` accepts `--stage2-dir` (the previous `--b2-dir` remains an alias) and writes `stage1_thresholds.csv`; existing bundles with `r1_thresholds.csv` remain readable. Research scripts, frozen CSV schemas, checkpoint metadata and original mask filenames retain historical names for experiment reproduction. The verification tools translate original names into the public stage names without changing research artifacts. Existing client code using the 0.1.0 result fields or output folders must update those names.
