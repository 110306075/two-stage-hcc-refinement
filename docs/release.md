# Release candidate checklist

The RC distribution is `1.0.0rc1` (PEP 440); the Docker tag is `1.0.0-rc.1`. The inference code is unchanged from v0.4.0. Native v0.4.0 passed full regression; do not claim RC container or CI validation until those checks run.

## 1. Capture validated GPU dependencies

On the Linux research host, activate the same environment used in the benchmarks. Install the RC without resolving dependencies (`python -m pip install --no-deps -e .`), run tests, and check `python -m pip check`. Then:

```bash
python scripts/capture_runtime_lock.py
cat requirements-runtime.lock
```

This captures exact versions of the installed inference dependency closure, excluding the project itself and research/dev extras. It deliberately excludes unrelated lab packages, paths, credentials and raw environment dumps. Review the generated file before committing. The locked Dockerfile targets Linux x86_64, Python 3.12 and the PyTorch CUDA 12.1 wheel index. Verify the reported Python minor version, architecture and Torch version (expected `2.5.1+cu121`) before building; if they differ, adapt and revalidate the build rather than assuming compatibility. The capture script requires `packaging` (normally installed with the dev tools). It rejects direct-URL dependencies for manual review.

Version pins are not hashes, do not pin the OS base image digest or apt packages, and do not lock the isolated build tools. This is a platform-specific runtime version lock, not a bit-for-bit reproducible image or a full training environment. CPU development uses the standard Dockerfile or normal package installation. The generated lock is intentionally absent from the distributed RC until captured from the validated server.

## 2. Build and validate the locked GPU image

```bash
docker build -f Dockerfile.locked -t hcc-refinement:1.0.0-rc.1 .
docker run --rm hcc-refinement:1.0.0-rc.1 --version
docker run --rm --gpus all --entrypoint python hcc-refinement:1.0.0-rc.1 \
  -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

Use `sudo` if required by the authorized server configuration. Run all five folds with identical bundle, batch size 4, prefetch 1 and fresh output directories. Mount input data and model bundle read-only. Verify component scores and decisions with `verify-oof`, and voxel/geometry equivalence with `scripts/compare_masks.py`, for each fold. Verify coverage separately:

```bash
python scripts/check_coverage.py --root "$RC_OUT" --predictions "$RESULTS_RUN" \
  --version 1.0.0rc1 --prefetch 1 --expected-cases 233 --expected-components 589
```

Record per-fold run summaries, image ID/size, platform and dependency versions locally; do not publish patient-level outputs. Do not compare compressed NIfTI byte streams: compare arrays and physical geometry.

## 3. Build checks and publication

CPU CI runs tests, builds a wheel and sdist, installs the wheel and runs CLI/quickstart checks. The separate locked GPU container build workflow is manual or triggered by v1 tags; it requires the reviewed lock in the repository. Hosted CPU runners only check image build/import, not CUDA inference. No automatic registry push or public release is configured. Before tagging a stable release, confirm CI status, review the source for internal details, confirm institution/coauthor approval and license rights, and choose an authorized publication scope. No patient data, weights, raw environment dumps or case-level reports should be committed.
