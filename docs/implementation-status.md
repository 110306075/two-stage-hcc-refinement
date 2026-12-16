# Implementation status (0.1.0 release candidate)

Validation performed during refactoring in a Linux CPU environment (Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0):

- Five automated tests passed; one NIfTI I/O test skipped because SimpleITK was not installed.
- Direct comparison with original source on synthetic data passed exactly for CNN outputs (nonzero head, same state dict), patch arrays, scalar features and component decision policy.
- Synthetic quickstart executed successfully; no trained weights or medical data used.
- Python syntax compilation, CLI help and Bash reproduction script syntax checks passed.

Not executed: original data/weight inference, full paper reproduction, real NIfTI I/O, clean package installation/build, Docker build, GPU execution, GitHub Actions or measured GPU performance. These are required follow-up checks, not completed milestones. Dependency ranges are not a fully locked environment; the recorded reference versions should be used for initial server regression. Container runtime uses PyTorch 2.5.1 CUDA 12.1 wheels by default.

No publication permission or open-source license is assumed. No trained weights, research records, patient data, raw environment dumps or internal paths from the supplied inventory are distributed. Review source and all artifacts before external publication.

## 0.1.1 stage naming update

The public API, inference output folders and report fields use stage 1 and stage 2 names. Original experiment artifacts and research schemas remain unchanged. Two additional tests cover legacy OOF verification and model-bundle naming. Linux CPU verification of this update: seven tests passed, one NIfTI test skipped (SimpleITK unavailable); synthetic quickstart passed. The user reported all six original 0.1.0 tests passing on their Mac. Re-run the updated suite there and perform the original GPU regression before publication.

## 0.2.0 instrumentation

Research-server validation reported by the project developer: v0.1.1 native and containerized inference passed all five folds on the original evaluation set (233 scan outputs, 589 verified components and 466 verified stage masks). The original v0.1.1 Docker image was 5.78 GB. See the preliminary benchmark in `profiling.md`. These are regression checks, not prospective clinical validation.

Version 0.2.0 adds timings and memory measurements without modifying inference decisions, input conversion, CNN execution, or export format. Local CPU testing of this update is recorded below; GPU regression, NIfTI integration and new performance measurements are still required.

Local verification for this revision: 10 tests passed, 2 skipped (SimpleITK not installed); CLI help, synthetic quickstart and Python compilation passed. No GPU or Docker validation was run for v0.2.0.
