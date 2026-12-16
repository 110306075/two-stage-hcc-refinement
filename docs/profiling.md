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


## v0.3.0 measured single-pass optimization

Project developer's native fold 0 runs on the RTX 3090 (47 scans, batch size 4); both component and mask verification passed in both versions. These are preliminary single-run comparisons, not a controlled repeated benchmark.

| Metric | v0.2.0 | v0.3.0 |
|---|---:|---:|
| Mean latency (s) | 7.091 | 4.161 |
| P50 (s) | 5.812 | 3.455 |
| P95 (s) | 12.657 | 7.018 |
| Wall scans/min | 8.461 | 14.420 |
| Peak process RSS (MiB) | 7689.65 | 5940.47 |
| Peak allocated CUDA memory (MiB) | 127.85 | 127.85 |
| Probability reload/extract and alignment (s) | 2.917 | 0.210 |
| Probability decode (s) | 2.575 | 2.486 |

The remaining probability decode interval accounts for 59.7% of mean latency. End-to-end latency decreased by 41.3%, peak RSS by 22.7%. Full five-fold and container regression for this revision have not been reported.

## v0.4.0 bounded input prefetch

`predict --prefetch 1` runs one CPU loader thread ahead of the main-thread inference and export consumer. No algorithmic changes to input conversion, model, decision policy or mask export are intended. Only one future is submitted at a time, and cases are consumed in sorted order. A loading failure propagates to the caller, and outstanding work is cancelled where possible and joined on exit. A failed run may leave partial outputs; use a fresh output directory for a retry. `--prefetch 0` is the default and runs the same load/consumer functions synchronously. This bounds scan count, not bytes; use sequential mode if host RAM is constrained. Concurrent SimpleITK and NumPy work may compete for CPU threads, memory bandwidth or storage bandwidth.

Timing semantics: `timing_seconds.end_to_end` is the sum of input service and consumer service through mask export, excluding time waiting for the consumer. Under prefetch these per-case intervals overlap across scans. `load_to_export_seconds` includes the ready wait; `ready_wait_seconds` measures time between load completion and start of consumption. `mean_load_to_export_seconds` averages the former. `cases_per_minute_excluding_init` is the legacy reciprocal mean service rate, not concurrent throughput. Use `wall_seconds_excluding_init` and `wall_cases_per_minute` for actual batch throughput, including report writing and pipeline startup/drain. Profile shares are relative to summed service time, not wall time. Do not mix prefetch modes in one profile. Peak process RSS is a process lifetime high-water mark, and CUDA statistics are PyTorch allocator peaks.

Benchmark sequential and prefetched mode in separate fresh processes with identical inputs, bundle, hardware, dependency versions and batch size, using separate output directories. Repeat in alternating order under comparable system load, record available host RAM and report median wall throughput, peak RSS and per-case latency. Compare both modes to frozen OOF decisions and reference masks. The measured gain and memory cost are recorded below. Avoid running both modes concurrently; that would confound the comparison.


## Repeated v0.4.0 benchmarks and full native regression

Reported by the project developer. RTX 3090, Intel Core i5-14600K (20 logical CPUs), 62 GiB system RAM, batch size 4, fold 0 (47 scans), three separate processes per configuration. Mean ± sample SD. Baseline repetitions were conducted in a separate session; v0.4.0 modes alternated order. Filesystem cache was not manually cleared; this is not a cold-cache benchmark.

| Metric | v0.2.0 baseline | v0.4.0 sequential | v0.4.0 prefetch |
|---|---:|---:|---:|
| Wall throughput (scans/min) | 8.709 ± 0.025 | 14.526 ± 0.083 | 17.961 ± 0.014 |
| Batch wall time (s) | 323.791 ± 0.945 | 194.136 ± 1.116 | 157.008 ± 0.126 |
| Mean service time (s) | 6.889 ± 0.020 | 4.128 ± 0.024 | 4.181 ± 0.001 |
| Mean load-to-export latency (s) | Not recorded | 4.128 ± 0.024 | 4.181 ± 0.001 |
| Peak process RSS (MiB) | 7726.660 ± 40.759 | 5771.592 ± 2.530 | 6100.264 ± 5.855 |
| Peak CUDA allocated (MiB) | 127.845 ± 0.000 | 127.845 ± 0.000 | 127.845 ± 0.000 |

Overall throughput ratio 2.06×, wall-time reduction 51.5%, peak RSS reduction 21.0%. Prefetch versus optimized sequential mode: 23.6% higher throughput, 5.7% higher peak RSS, 1.3% higher mean load-to-export latency. Sequential mode remains the default. These are post-processing benchmarks only; peak RSS is per process, not total host usage, and CUDA allocation is not device-wide usage.

Full native v0.4.0 prefetch regression: 233 unique scans, 589 components, 466 stage masks; component and voxel/geometry checks plus complete coverage passed. Sum of fold wall times excluding model initialization: 789.513 s (13.159 min); aggregate throughput 17.707 scans/min; maximum fold peak RSS 6055.938 MiB; maximum peak CUDA allocation 127.845 MiB. These full-dataset measurements are a separate run, not repeated baseline comparisons. Current RC container checks remain pending.
