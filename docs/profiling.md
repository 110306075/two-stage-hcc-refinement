# Runtime evaluation

## Profiling and optimization

Initial profiling of v0.1.1 across 233 scans identified input/output and other overhead (89.1% of summed case time, estimated as a residual). Detailed v0.2.0 instrumentation on fold 0 identified repeated probability decompression and alignment as the main bottleneck.

| Operation (mean seconds, fold 0) | v0.2.0 | v0.3.0 |
|---|---:|---:|
| Probability decode | 2.575 | 2.486 |
| Probability validation | 0.212 | 0.066 |
| Reload / extraction and alignment | 2.917 | 0.210 |
| Patch preparation and scoring | 0.067 | 0.066 |
| End-to-end service time | 7.091 | 4.161 |

These initial measurements are single runs. v0.3.0 avoids duplicate NPZ decoding and segmentation loading, validates all probability channels in bounded chunks, and aligns only the tumor channel. v0.4.0 optionally overlaps loading of one upcoming scan with refinement and export of the current scan using one background worker. The queue bounds scan count, not memory in bytes; sequential processing remains the default.

## Repeated benchmarks

RTX 3090, Intel Core i5-14600K (20 logical CPUs), 62 GiB RAM, batch size 4, fold 0 (47 scans). Three separate runs per configuration; mean ± sample standard deviation. Baseline and optimized runs were conducted in separate sessions, and optimized modes alternated order. The filesystem cache was not manually cleared.

| Metric | v0.2.0 baseline | v0.4.0 sequential | v0.4.0 prefetch |
|---|---:|---:|---:|
| Wall throughput (scans/min) | 8.709 ± 0.025 | 14.526 ± 0.083 | 17.961 ± 0.014 |
| Batch wall time (s) | 323.791 ± 0.945 | 194.136 ± 1.116 | 157.008 ± 0.126 |
| Mean service time (s) | 6.889 ± 0.020 | 4.128 ± 0.024 | 4.181 ± 0.001 |
| Mean load-to-export latency (s) | Not recorded | 4.128 ± 0.024 | 4.181 ± 0.001 |
| Peak process RSS (MiB) | 7726.660 ± 40.759 | 5771.592 ± 2.530 | 6100.264 ± 5.855 |
| Peak CUDA allocated (MiB) | 127.845 ± 0.000 | 127.845 ± 0.000 | 127.845 ± 0.000 |

Overall, prefetch mode achieved 2.06× throughput, 51.5% lower batch time and 21.0% lower peak RSS versus the baseline. Compared with optimized sequential mode, prefetch increased throughput by 23.6%, peak RSS by 5.7% and mean load-to-export latency by 1.3%.

Full native v0.4.0 prefetch evaluation: 233 scans, 589 components and 466 stage masks; all component, mask and coverage checks passed. Total batch time was 789.513 s (13.159 min), aggregate throughput 17.707 scans/min, maximum fold peak RSS 6055.938 MiB and maximum allocated CUDA memory 127.845 MiB. The locked release-candidate container separately passed the five-fold regression. No repeated Docker overhead benchmark is claimed.

## Measurement

```bash
hcc-refine profile --root ./outputs --output ./profile.json
```

The command summarizes existing case reports from one run or five fold directories. Use `wall_cases_per_minute` for actual throughput; per-case service intervals can overlap during prefetching. `mean_case_seconds` excludes ready-queue waiting, whereas `mean_load_to_export_seconds` includes it. Batch wall time includes report writing and pipeline startup/drain but excludes model initialization. Profile shares use summed service times, not batch wall time. RSS is a process high-water mark; CUDA peaks describe the PyTorch allocator rather than device-wide usage. All results cover post-processing of existing nnU-Net outputs only and are specific to the tested hardware and data.
