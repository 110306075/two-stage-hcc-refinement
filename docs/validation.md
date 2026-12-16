# Research reproduction and validation

## Input conventions

- CT: `images/case_001_0000.nii.gz`.
- nnU-Net exports: `predictions/case_001.nii.gz` and `predictions/case_001.npz`.
- Mask labels: 0 background, 1 liver, 2 tumor. NPZ contains three probability channels on the exported mask grid in ZYX order (or distinguishable XYZ order, following the original loader; cubic shapes are treated as ZYX).
- CT is aligned to the segmentation grid if necessary. No ground truth or pickle file is required for standalone inference.
- A bundle contains trusted fold-specific checkpoints, thresholds, calibrated policies and geometry configuration. Assemble it from the original artifacts using `pack-model`; do not guess policy values or choose a fold by performance. No generally validated single deployment model is supplied.
- Stage outputs are binary 0/1 tumor masks, not multiclass segmentation maps. Use a fresh output directory.

## Regression procedure

Run native or container inference for each original fold using the matching checkpoints. Keep the original data and outputs unchanged. Verify physical geometry of reference and new masks, and confirm complete coverage. Example commands for fold 0:

```bash
hcc-refine verify-oof \
  --reference "$ARTIFACTS/b2_reference/oof_per_component.csv" \
  --reports "$OUTPUT_ROOT/fold_0/reports" --fold 0

python scripts/compare_masks.py \
  --new "$OUTPUT_ROOT/fold_0" --reference "$ARTIFACTS/final_reporting"
```

Repeat for all folds. Score verification uses a default tolerance of 3e-4; component decisions and voxel masks must match, along with physical geometry. Do not compare compressed NIfTI byte streams. Use `scripts/check_coverage.py` to check case and mask completeness (see [container setup](release.md)).

## Original research experiment

The original preparation, calibration, training and reporting modules are in `src/hcc_refinement/research/`. With authorized access to the original data and predictions, the recorded workflow can be invoked using:

```bash
RESULTS_RUN=/path/to/nnunet_results RAW_DIR=/path/to/raw_data \
  OUT_DIR=/path/to/new_experiment bash scripts/reproduce.sh
```

The original training experiment has not been independently rerun as part of this software release. Regression used the saved fold-specific artifacts and original outputs. No external or prospective clinical validation is implied by these checks.
