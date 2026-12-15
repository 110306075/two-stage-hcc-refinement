
#!/usr/bin/env bash

set -euo pipefail

# Original HCC Post-Processing Experimental Workflow
# Run from the original project root.

RESULTS_RUN="${RESULTS_RUN:?Set RESULTS_RUN to the nnU-Net OOF directory}"

RAW_DIR="${RAW_DIR:?Set RAW_DIR to the nnU-Net raw dataset directory}"
LABELS_DIR="${RAW_DIR}/labelsTr"
IMAGES_DIR="${RAW_DIR}/imagesTr"

OUT_DIR="${OUT_DIR:?Set OUT_DIR to a new output directory}"
if [[ -e "$OUT_DIR" ]]; then echo "Output already exists" >&2; exit 1; fi

THRESHOLDS="${OUT_DIR}/r1_thresholds.csv"
BAND=0.05
SEED=2026
DEVICE="cuda"

mkdir -p "$OUT_DIR"

# Step 1: Build component-wise dataset

python -m hcc_refinement.research.build \
    --results-run "$RESULTS_RUN" \
    --labels-dir "$LABELS_DIR" \
    --out "${OUT_DIR}/per_pred_cc.csv"

# Step 2: Optimize R1a thresholds

python -m hcc_refinement.research.calibrate \
    --table "${OUT_DIR}/per_pred_cc.csv" \
    --results-run "$RESULTS_RUN" \
    --labels-dir "$LABELS_DIR" \
    --out-dir "$OUT_DIR" \
    --eps 0.01

# Step 3: Construct B2 reference catalog

python -m hcc_refinement.research.catalog \
    --results-run "$RESULTS_RUN" \
    --labels-dir "$LABELS_DIR" \
    --thresholds "$THRESHOLDS" \
    --out-dir "${OUT_DIR}/b2_catalog"

# Step 4: Cache cropped component patches

python -m hcc_refinement.research.cache \
    --results-run "$RESULTS_RUN" \
    --images-dir "$IMAGES_DIR" \
    --labels-dir "$LABELS_DIR" \
    --core-dir "${OUT_DIR}/b2_catalog" \
    --out-dir "${OUT_DIR}/b2_cache"

# Step 5: Train and evaluate B2 reference models

python -m hcc_refinement.research.train \
    --cache-dir "${OUT_DIR}/b2_cache" \
    --thresholds "$THRESHOLDS" \
    --out-dir "${OUT_DIR}/b2_reference" \
    --band "$BAND" \
    --epochs 20 \
    --inner-folds 2 \
    --gamma-grid 0,0.1,0.25,0.5,0.75,1,1.25,1.5,1.75,2 \
    --seed "$SEED" \
    --device "$DEVICE"

# Step 6: Final three-stage evaluation

python -m hcc_refinement.research.report \
    --b2-dir "${OUT_DIR}/b2_reference" \
    --thresholds "$THRESHOLDS" \
    --results-run "$RESULTS_RUN" \
    --labels-dir "$LABELS_DIR" \
    --images-dir "$IMAGES_DIR" \
    --out-dir "${OUT_DIR}/final_reporting" \
    --band "$BAND" \
    --surface-backend auto \
    --mask-export all \
    --save-delta-masks \
    --max-fig-cases 20 \
    --verify-checkpoints \
    --expected-base-dice 0.7536089444431215 \
    --expected-components 589
