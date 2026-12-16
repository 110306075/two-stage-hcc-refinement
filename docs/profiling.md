# Performance profiling

## Reference baseline: v0.1.1

Reported by the project developer on the research server: RTX 3090 (24 GiB), CUDA, batch size 4, sequential scan processing, 233 scans across five folds. Native and GPU Docker regression checks passed for all five folds. The native run produced the following preliminary wall-clock measurements:

| Operation | Mean (s) | P50 (s) | P95 (s) | Share |
|---|---:|---:|---:|---:|
| Components | 0.474 | 0.410 | 1.005 | 7.0% |
| Patches and scoring | 0.077 | 0.051 | 0.220 | 1.1% |
| Reconstruction | 0.187 | 0.162 | 0.385 | 2.8% |
| I/O and overhead (residual) | 6.029 | 5.129 | 13.151 | 89.1% |
| End to end | 6.767 | 5.785 | 14.778 | 100% |

Fold 0 native and Docker latency were 6.926 and 7.207 s/scan, respectively. The v0.1.1 image size was 5.78 GB. These are single-run observations, not isolated Docker overhead or repeated controlled benchmarks. The residual is not direct disk I/O time.

## v0.2.0 instrumentation

No inference or numerical optimization is applied. Use the same existing `predict` command with a fresh output directory, then run:

```bash
hcc-refine profile --root ./outputs --output ./profile.json
```

Use the parent of `fold_*/reports/` to aggregate across folds. Legacy reports are supported, but do not mix timing schemas in one summary. Each row is a wall-clock interval, not a GPU kernel timing.

| Timing field | Boundary |
|---|---|
| `segmentation_read_and_validation` | Read segmentation, convert labels and validate |
| `probability_decode` | Open NPZ and materialize probability array |
| `probability_validation` | Check probability shape, finite values and range |
| `probability_reload_and_alignment` | Existing second NPZ load, reference image read and channel alignment/conversion |
| `ct_read` | Read CT with SimpleITK |
| `ct_alignment_and_conversion` | Geometry checks, optional resample and float32 conversion |
| `components` | Input-array validation and connected-component preparation |
| `patches_and_scoring` | CPU patch/reference construction, transfers and CNN scoring combined |
| `reconstruction` | Apply component decisions and construct masks |
| `stage1_export`, `stage2_export` | Create and compress each output NIfTI |
| `unattributed` | End-to-end minus the above intervals |

`input_total` and `array_total` are subtotals; the profile excludes them from the sum of individual intervals. `end_to_end` retains the original semantics (ends before case report serialization). `wall_seconds_excluding_init` in `run.json` includes report writing and logging during case processing, and `wall_cases_per_minute` uses that interval. Model initialization remains separate.

Memory in `run.json` is measured in MiB. `process_peak_rss_mib` is the process-lifetime resident-set high-water mark on Linux/macOS, including model loading. `cuda_peak_allocated_mib` and `cuda_peak_reserved_mib` are PyTorch allocator peaks on the selected device since resetting peak statistics after initialization, including resident model memory. Neither is total system GPU usage or a device-wide peak. CPU runs report null for CUDA fields. Unsupported RSS platforms report null.

## Benchmark and regression procedure

Keep the reference v0.1.1 checkout, results, and model bundle unchanged. Run v0.2.0 with the same cases, bundle, hardware, batch size, software dependency versions and storage location, using a separate output directory. Run `verify-oof` and `scripts/compare_masks.py` for each fold. Verify case coverage against the original inputs. Aggregate reports and save the per-fold `run.json` summaries. Repeat matched native runs when possible and record filesystem cache conditions, other workloads and system details before claiming speedups.

The current native-grid loader decompresses the same compressed NPZ twice and reads the segmentation again through the shared research loader. A subsequent optimization can reuse the validated probability tensor, preserving the original axis convention and float32 tumor-channel conversion. The instrumentation isolates that redundant path before changing it. Further optimizations (compression settings, concurrent prefetch/export, bounded queue sizes) should be guided by these measurements and validated against the reference masks and decisions.


## Measured v0.2.0 baseline (fold 0)

Reported by the project developer after native GPU execution and successful component and voxel regression checks. RTX 3090, batch size 4, 47 scans.

| Operation | Mean (s) | Share |
|---|---:|---:|
| Segmentation read and validation | 0.202 | 2.8% |
| Probability decode | 2.575 | 36.3% |
| Probability validation | 0.212 | 3.0% |
| Probability reload and alignment | 2.917 | 41.1% |
| CT read | 0.309 | 4.4% |
| CT alignment and conversion | 0.038 | 0.5% |
| Components | 0.494 | 7.0% |
| Patches and scoring | 0.067 | 0.9% |
| Reconstruction | 0.195 | 2.7% |
| Stage 2 export | 0.038 | 0.5% |
| Stage 1 export | 0.037 | 0.5% |
| Unattributed | 0.006 | 0.1% |
| End to end | 7.091 | 100% |

Median latency 5.812 s; P95 12.657 s; wall throughput 8.461 scans/min; process peak RSS 7689.65 MiB; CUDA peak allocated 127.85 MiB and reserved 182 MiB. These are preliminary single-run observations.

## v0.3.0 single-pass input loading

The standalone loader now reads the segmentation and probability archive once each, validates all three probability channels using bounded chunks, extracts an owned tumor-channel array, releases the original full tensor, and performs the same float32 SimpleITK grid conversion as the original native-grid loader. It no longer aligns the unused liver channel. Research loader and training code remain unchanged. No concurrency, reduced precision, input format conversion or model changes are introduced.

The new `probability_extract_and_alignment` field replaces `probability_reload_and_alignment`. It measures extraction and retained tumor-grid conversion, not a second archive load. `profile` supports both versions separately and rejects mixed timing schemas. Compare the sum of decode, validation and alignment as well as end-to-end timing, wall throughput, P95 and peak RSS. `run.json` now identifies the software version.

The old reload-and-alignment interval was 2.917 s/scan; eliminating it entirely would yield an illustrative 1.70x speedup if all other times were unchanged. Some alignment and extraction remain, so this is not an expected or measured speedup. Memory reduction is also unmeasured. Full NPZ decompression is still necessary for the existing input format.

Run matched fold 0 benchmarks with unchanged environment, bundle, batch size and inputs, separate outputs and comparable load/cache conditions. Repeat each version (ideally interleaved) before quantifying gains. Perform component and voxel regression for every fold before promoting v0.3.0 to the reference version. Rebuild and independently validate the GPU container before release. Do not report v0.1.1 container validation as validation of v0.3.0.
