# Reference-Aware HCC Segmentation Refinement

A research toolkit for refining hepatocellular carcinoma segmentation from exported nnU-Net predictions. It preserves the original hard-mask connected components, applies Stage 1 (Confidence Filtering), then uses a shared-weight 3D CNN in Stage 2 (Reference-Aware Reassessment) to reassess uncertain components using confident components from the same scan.

**Release candidate · Research use only.** No clinical deployment or prospective validation is claimed. No trained weights or patient data are distributed. The project developer reported full native and GPU Docker regression for v0.1.1 and full native prefetch regression for v0.4.0 (233 scans, 589 components, 466 stage masks). The current 1.0.0rc1 changes release tooling and documentation, not inference logic; its locked GPU image and CI remain unverified.

## Measured engineering results

Repeated native benchmarks on fold 0 (47 CT scans, RTX 3090, Intel i5-14600K, 62 GiB RAM, batch size 4; three runs per configuration, mean ± sample SD):

| Metric | v0.2.0 baseline | v0.4.0 sequential | v0.4.0 prefetch |
|---|---:|---:|---:|
| Wall scans/min | 8.709 ± 0.025 | 14.526 ± 0.083 | 17.961 ± 0.014 |
| Batch time (s) | 323.791 ± 0.945 | 194.136 ± 1.116 | 157.008 ± 0.126 |
| Peak process RSS (MiB) | 7726.660 ± 40.759 | 5771.592 ± 2.530 | 6100.264 ± 5.855 |

Single-pass input loading and bounded prefetch together achieved 2.06× throughput and 21.0% lower peak RSS relative to the instrumented baseline. Concurrency alone added 23.6% throughput for 5.7% more peak RSS. Baseline and optimized runs were in separate benchmark sessions; concurrency modes were alternated. These measurements are hardware- and dataset-specific, and cover post-processing of existing nnU-Net predictions, not nnU-Net itself. Full five-fold v0.4.0 prefetch inference: 17.707 scans/min, 789.513 s total excluding model initialization, maximum process peak RSS 6055.938 MiB. Component decisions and stage masks matched the original reference. See [profiling](docs/profiling.md) and [release checks](docs/release.md).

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

Outputs: `stage1/`, `stage2/` (binary 0/1 tumor masks, not multiclass label maps), `reports/` (component decisions and service/elapsed timings), and `run.json` (throughput and initialization time). Model instances are reused; a bounded four-component cache avoids materializing all cropped patches simultaneously. Detailed input/export timings, process peak RSS, and CUDA allocator peaks are recorded. The native-grid inference loader decodes the probability archive once, validates all channels in bounded chunks, and aligns only the required tumor channel using the original spatial conversion.

### Optional input prefetching

Add `--prefetch 1` to `predict` to overlap the next scan's CPU loading and decompression with the current scan's refinement and export. The default `--prefetch 0` remains sequential. One loader thread and one main-thread consumer limit the number of simultaneously active scans to two, but do not impose a hard RAM limit. The GPU model is not shared across threads. Use `wall_cases_per_minute` in `run.json` for throughput comparisons; per-case service times can overlap. See [profiling](docs/profiling.md).

## Container

For a release build using the captured native GPU runtime dependency versions, follow [release checks](docs/release.md) and use `Dockerfile.locked`. The standard Dockerfile below is a convenience build with dependency ranges, not the locked release image.

```bash
docker build -t hcc-refinement:1.0.0-rc.1 .
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/images:/images:ro" -v "$PWD/predictions:/predictions:ro" \
  -v "$PWD/bundle:/bundle:ro" -v "$PWD/outputs:/outputs" \
  hcc-refinement:1.0.0-rc.1 predict --images /images --predictions /predictions \
  --bundle /bundle --fold 0 --device cuda:0 --prefetch 1 --output /outputs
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
