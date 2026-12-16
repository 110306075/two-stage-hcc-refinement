# Two-Stage HCC Segmentation Refinement

Research implementation of reference-aware post-processing for hepatocellular carcinoma (HCC) segmentation from nnU-Net predictions.

## Method

- **Stage 1 — Confidence filtering:** makes component-level decisions using mean tumor probability.
- **Stage 2 — Reference-aware reassessment:** uses a shared-weight 3D CNN and confident components from the same scan to reassess uncertain predictions.

The method operates on existing predicted tumor components and cannot add voxels outside the original tumor mask. See [method and code structure](docs/architecture.md) for details.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[research,dev]'
python -m pytest -q
```

Python 3.10+ is supported by the package metadata. The validated GPU environment used Python 3.12 and PyTorch 2.5.1 with CUDA 12.1 wheels. Install an appropriate PyTorch build for your environment.

## Inference

Inputs are CT scans and matching nnU-Net segmentation masks and probability archives. Inference requires a model bundle assembled from trained fold-specific checkpoints and calibrated policies. Ground-truth masks are not required for inference.

```bash
hcc-refine pack-model \
  --stage2-dir /path/to/b2_reference \
  --thresholds /path/to/r1_thresholds.csv \
  --cache-config /path/to/b2_cache/config.json \
  --output ./bundle

hcc-refine predict \
  --images ./images --predictions ./predictions \
  --bundle ./bundle --fold 0 --device cuda:0 \
  --batch-size 4 --prefetch 1 --output ./outputs
```

Outputs include Stage 1 and Stage 2 binary tumor masks, component-level reports and a runtime summary. Use `--prefetch 0` (default) for sequential processing. Select the fold matching the original experiment. See [input conventions and regression checks](docs/validation.md) and [GPU container setup](docs/release.md).

## Evaluation and runtime

The optimized native implementation (v0.4.0) and the dependency-pinned release candidate were checked against the original research outputs across five folds: 233 CT scans, 589 predicted components and 466 stage masks. Component decisions and voxel-level masks matched the reference; score verification used the configured numerical tolerance. This is implementation regression validation, not prospective clinical evaluation.

Single-pass probability loading and bounded input prefetching were evaluated on 47 scans (RTX 3090, i5-14600K, 62 GiB RAM, batch size 4; three runs per configuration, mean ± sample SD).

| Configuration | Throughput (scans/min) | Peak process RSS (MiB) |
|---|---:|---:|
| Baseline (v0.2.0) | 8.709 ± 0.025 | 7726.660 ± 40.759 |
| Optimized sequential (v0.4.0) | 14.526 ± 0.083 | 5771.592 ± 2.530 |
| Optimized prefetch (v0.4.0) | 17.961 ± 0.014 | 6100.264 ± 5.855 |

Together, these changes increased post-processing throughput by **2.06×** and reduced peak process memory by **21.0%** relative to the baseline. Benchmarks exclude nnU-Net inference and model initialization; baseline and optimized repetitions took place in separate sessions. See [benchmark details](docs/profiling.md).

## Scope

This repository contains research code, not a clinically validated product or a general-purpose segmentation toolkit. Patient data and trained checkpoints are not distributed. Reproducing the real-data experiments requires authorized access to the original data and artifacts. Research reproduction scripts are under `src/hcc_refinement/research/` and `scripts/reproduce.sh`.
