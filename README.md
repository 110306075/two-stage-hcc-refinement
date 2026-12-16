# Reference-Aware HCC Segmentation Refinement

A research toolkit for refining hepatocellular carcinoma segmentation from exported nnU-Net predictions. It preserves the original hard-mask connected components, applies Stage 1 (Confidence Filtering), then uses a shared-weight 3D CNN in Stage 2 (Reference-Aware Reassessment) to reassess uncertain components using confident components from the same scan.

**Release candidate · Research use only.** No clinical deployment or prospective validation is claimed. Model weights and patient data are not distributed with this source snapshot. Version 0.1.1 passed native and Docker five-fold regression checks on the original evaluation set (233 scans, 589 components, 466 stage masks). Version 0.2.0 adds instrumentation and passed fold 0 native regression checks. Version 0.3.0 removes redundant probability decoding and unused channel alignment; fold 0 native regression passed. On that fold, mean latency decreased from 7.091 to 4.161 s and peak process RSS from 7689.65 to 5940.47 MiB (single-run comparison). Version 0.4.0 adds optional bounded input prefetching; its real-data regression and performance remain pending.

## Architecture

```mermaid
flowchart LR
  A[CT + nnU-Net mask + probabilities] --> B[Native-grid 26-connected components]
  B --> C[Stage 1: Confidence Filtering]
  B --> D[Physical patch extraction]
  C --> E[Stage 2: Reference-Aware Reassessment]
  D --> E
  E --> F[Calibrated component decisions]
  F --> G[Binary tumor mask + JSON report]
```

Stage 2 applies a bidirectional decision only inside the calibrated probability band and only when the signed CNN score meets the selected gamma. It cannot add voxels outside the original nnU-Net tumor mask. The original research reproduction commands remain separate from deployment inference.

## Install

Python 3.10+; Python 3.12 and PyTorch 2.5.1 were used in the recorded research environment. For the GPU build, install the PyTorch wheel appropriate for your CUDA driver first. On a CPU-only Mac, use a supported native PyTorch installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[research,dev]'
hcc-refine --help
python -m pytest -q
python examples/quickstart.py
```

## Assemble model artifacts (research server)

```bash
hcc-refine pack-model \
  --stage2-dir /path/to/b2_reference \
  --thresholds /path/to/r1_thresholds.csv \
  --cache-config /path/to/b2_cache/config.json \
  --output /path/to/bundle
```

Use the original cache configuration and saved fold results, not guessed gamma values. The bundle contains the threshold CSV, a reduced fold policy table, geometry configuration, and trusted checkpoints. Each checkpoint is checked against its fold, threshold, band, selected epoch and architecture. The existing outer-fold models are research reproduction artifacts; no single model has been established as a generally validated deployment model. Select the fold explicitly. See [validation](docs/validation.md).

## Predict

Input filenames: `images/case_001_0000.nii.gz`, `predictions/case_001.nii.gz` and `predictions/case_001.npz`. The mask must use label 2 for tumor, 1 for liver, and 0 for background; NPZ must contain `probabilities` with three channels on the exported native grid, in zyx order (or distinguishable xyz order, as in the original loader). Cubic shapes are interpreted as zyx. CT is resampled if necessary. No GT or pickle file is needed.

```bash
hcc-refine predict --images ./images --predictions ./predictions \
  --bundle ./bundle --fold 0 --device cuda:0 --output ./outputs
```

Outputs: `stage1/`, `stage2/` (binary 0/1 tumor masks, not multiclass label maps), `reports/` (component decisions and wall time), and `run.json` (throughput and initialization time). Model instances are reused; a bounded four-component cache avoids materializing all cropped patches simultaneously. Detailed input/export timings, process peak RSS, and CUDA allocator peaks are recorded. The native-grid inference loader decodes the probability archive once, validates all channels in bounded chunks, and aligns only the required tumor channel using the original spatial conversion.

### Optional input prefetching

Add `--prefetch 1` to `predict` to overlap the next scan's CPU loading and decompression with the current scan's refinement and export. The default `--prefetch 0` remains sequential. One loader thread and one main-thread consumer limit the number of simultaneously active scans to two, but do not impose a hard RAM limit. The GPU model is not shared across threads. Use `wall_cases_per_minute` in `run.json` for throughput comparisons; per-case service times can overlap. See [profiling](docs/profiling.md).

## Container

```bash
docker build -t hcc-refinement:0.4.0 .
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/images:/images:ro" -v "$PWD/predictions:/predictions:ro" \
  -v "$PWD/bundle:/bundle:ro" -v "$PWD/outputs:/outputs" \
  hcc-refinement:0.4.0 predict --images /images --predictions /predictions \
  --bundle /bundle --fold 0 --device cuda:0 --output /outputs
```

Create `outputs` before running. Requires Linux NVIDIA GPU host with compatible driver and NVIDIA Container Toolkit. CPU image alternative: build with `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu`, omit `--gpus all`, and use `--device cpu`. The v0.1.1 image was built and GPU-validated on an RTX 3090; rebuild and validate the current version. No weights or medical data are copied into the image.

## Profile

```bash
hcc-refine profile --root ./outputs --output ./profile.json
```

The command summarizes one inference output directory or a root containing `fold_*/reports/`. It reads existing reports without rerunning inference. See [performance profiling](docs/profiling.md) for the validated baseline, timing boundaries, memory measurement semantics and benchmark procedure.

## Source map

| Module | Responsibility |
|---|---|
| `components.py`, `patches.py` | Original connected components, spatial alignment, physical crops and scalar features |
| `model.py`, `dataset.py`, `scoring.py` | Shared CNN, same-case reference selection and batched execution |
| `policy.py`, `bundle.py` | Calibrated decisions and model configuration |
| `pipeline.py`, `image_io.py`, `cli.py` | Standalone inference, native-grid output, batch execution |
| `probabilities.py` | Bounded probability validation and native-grid tumor channel extraction |
| `research/` | Feature preparation, calibration, nested-fold training and frozen OOF reporting |
| `metrics.py` | Original segmentation metrics |
| `execution.py` | Ordered, bounded CPU input prefetching |
| `profiling.py` | Timing aggregation and memory high-water marks |

See [architecture and migration](docs/architecture.md), [regression validation](docs/validation.md), and [implementation status](docs/implementation-status.md). Institution and coauthor approval, publication status, attribution and an appropriate license must be resolved before public release.
