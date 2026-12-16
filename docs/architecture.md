# Method and code structure

The implementation reorganizes the original research scripts into shared components, model code, inference and research reproduction modules.

Stage 1 (formerly R1a) applies a calibrated threshold to mean tumor probability for each original 26-connected label-2 component. Stage 2 (formerly B2) uses a shared-weight residual confidence CNN and deterministic same-scan reference selection. A bidirectional decision is permitted only within the calibrated probability band and when the signed CNN score meets the selected gamma. Neither stage adds voxels outside the original tumor mask. Research lesion metrics may use a different connectivity convention; do not conflate them.

| Location | Responsibility |
|---|---|
| `components.py`, `patches.py` | Component extraction, spatial alignment, physical crops and scalar features |
| `model.py`, `dataset.py`, `scoring.py` | CNN, reference selection and batched scoring |
| `policy.py`, `bundle.py` | Fold-specific calibrated decisions and artifacts |
| `pipeline.py`, `cli.py` | Standalone inference and mask export |
| `image_io.py`, `probabilities.py` | Single-pass loading and bounded probability validation |
| `execution.py`, `profiling.py` | Optional bounded input prefetch and runtime reporting |
| `research/`, `metrics.py` | Original research preparation, calibration, training, reporting and metrics |

The model is reused across scans. Patch caching is bounded by component count. Prefetch mode uses a single input-loading thread and a main-thread inference consumer; this is single-process batch processing, not a network service.

The inference grid is defined by the exported segmentation mask; research preprocessing aligns to the ground-truth grid. Establish compatible geometry before asserting equivalence. Historical research artifacts retain their original names and schemas. `predict` runs live inference, while `research.report` reconstructs frozen out-of-fold decisions; these are distinct validation paths.
