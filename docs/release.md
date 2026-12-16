# Environment and container setup

The Linux x86_64 GPU environment uses the version pins in `requirements-runtime.lock`. The lock was captured from the validated research environment using `scripts/capture_runtime_lock.py`. It is a runtime version lock, not a hash-locked or bit-for-bit reproducible build. The OS image and build tools are not pinned by digest.

## Build and run

Requires a Linux NVIDIA GPU host, Docker and NVIDIA Container Toolkit with a compatible driver.

```bash
docker build -f Dockerfile.locked -t hcc-refinement:1.0.0 .
docker run --rm hcc-refinement:1.0.0 --version
mkdir -p outputs
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD/images:/images:ro" -v "$PWD/predictions:/predictions:ro" \
  -v "$PWD/bundle:/bundle:ro" -v "$PWD/outputs:/outputs" \
  hcc-refinement:1.0.0 predict --images /images --predictions /predictions \
  --bundle /bundle --fold 0 --device cuda:0 --batch-size 4 \
  --prefetch 1 --output /outputs
```

The standard `Dockerfile` is a convenience build with dependency ranges rather than exact pins. Do not use the Linux GPU lock for native macOS installations.

## Validation

The dependency-pinned v1.0.0-rc.1 image passed GPU inference and five-fold regression on the research server. Hosted CPU tests, package builds and the separate locked Docker image build passed for the release candidate. The stable version is a metadata/documentation update; build checks run again after tagging. No registry publication is configured.

For a new build, use the [regression procedure](validation.md) and verify complete fold coverage:

```bash
python scripts/check_coverage.py --root "$OUTPUT_ROOT" --predictions "$RESULTS_RUN" \
  --version 1.0.0 --prefetch 1 --expected-cases 233 --expected-components 589
```

For archived release-candidate reports, use `--version 1.0.0rc1` instead. Keep patient-level reports and trained artifacts outside the repository.
