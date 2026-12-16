# Implementation and validation status

| Version | Main change | Validation |
|---|---|---|
| v0.1.1 | Modular research code, CLI and GPU container | Five-fold native and container regression |
| v0.2.0 | Runtime and memory instrumentation | Fold 0 regression and repeated baseline benchmark |
| v0.3.0 | Single-pass input loading and bounded validation | Fold 0 regression |
| v0.4.0 | Optional bounded input prefetching | Five-fold native regression and repeated benchmarks |
| v1.0.0-rc.1 | Runtime dependency pins, coverage checks and CI workflows | Five-fold locked-container regression; hosted CPU CI and image build passed |

Full regression covered 233 unique scans, 589 predicted components and 466 stage masks. Component decisions and voxel masks matched the original outputs; scores were verified within the configured numerical tolerance. Hosted CI checks package tests and builds; hosted container checks verify build and imports, not GPU execution. Actual GPU regression was performed on the research server.

The stable version changes release metadata and documentation only. No new scientific method, model training, clinical validation or performance improvement is claimed for the version bump. See [benchmark details](profiling.md) and [validation procedure](validation.md).
