"""Wall-clock timing aggregation and run-level memory high-water marks."""
import json
import sys
from pathlib import Path

import numpy as np

MIB = 1024**2

DETAIL_FIELDS = (
    'segmentation_read_and_validation', 'probability_decode',
    'probability_validation', 'probability_extract_and_alignment', 'ct_read',
    'ct_alignment_and_conversion', 'components', 'patches_and_scoring',
    'reconstruction', 'stage2_export', 'stage1_export',
)
V020_FIELDS = tuple('probability_reload_and_alignment' if k == 'probability_extract_and_alignment'
                    else k for k in DETAIL_FIELDS)
LEGACY_FIELDS = ('components', 'patches_and_scoring', 'reconstruction')


class MemoryMonitor:
    """Report process-lifetime RSS and PyTorch allocator peaks for a run."""

    def __init__(self, device):
        self.device = device
        if device.type == 'cuda':
            import torch
            torch.cuda.reset_peak_memory_stats(device)

    def summary(self):
        result = {'process_peak_rss_mib': None, 'cuda_peak_allocated_mib': None,
                  'cuda_peak_reserved_mib': None}
        if sys.platform.startswith('linux') or sys.platform == 'darwin':
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result['process_peak_rss_mib'] = peak / MIB if sys.platform == 'darwin' else peak / 1024
        if self.device.type == 'cuda':
            import torch
            result['cuda_peak_allocated_mib'] = torch.cuda.max_memory_allocated(self.device) / MIB
            result['cuda_peak_reserved_mib'] = torch.cuda.max_memory_reserved(self.device) / MIB
        return result


def summarize_reports(root: Path):
    root = Path(root)
    paths = sorted(root.glob('reports/*.json')) + sorted(root.glob('fold_*/reports/*.json'))
    if not paths:
        raise ValueError(f'No case reports under {root}')
    reports = [json.loads(path.read_text()) for path in paths]
    keys = [(r['fold'], r['case_id']) for r in reports]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate fold/case report')
    modes = {r.get('prefetch', 0) for r in reports}
    if len(modes) != 1:
        raise ValueError('Do not mix execution modes in a profile')
    prefetch = modes.pop()
    timings = [r['timing_seconds'] for r in reports]
    schemas = []
    for t in timings:
        if all(k in t for k in DETAIL_FIELDS):
            schemas.append(DETAIL_FIELDS)
        elif all(k in t for k in V020_FIELDS):
            schemas.append(V020_FIELDS)
        elif any(k in t for k in set(DETAIL_FIELDS + V020_FIELDS) - set(LEGACY_FIELDS)):
            raise ValueError('Incomplete detailed timing report')
        else:
            schemas.append(LEGACY_FIELDS)
    if any(schema != schemas[0] for schema in schemas):
        raise ValueError('Do not mix timing schemas in a profile')
    fields = schemas[0]
    residual = 'io_and_overhead' if fields == LEGACY_FIELDS else 'unattributed'
    rows = []
    for t in timings:
        row = {k: float(t[k]) for k in fields}
        row['end_to_end'] = float(t['end_to_end'])
        row[residual] = row['end_to_end'] - sum(row[k] for k in fields)
        if not np.isfinite(list(row.values())).all() or min(row.values()) < -1e-6:
            raise ValueError('Invalid or overlapping timing intervals')
        row[residual] = max(0., row[residual])
        rows.append(row)
    total = sum(r['end_to_end'] for r in rows)
    if total <= 0:
        raise ValueError('Nonpositive total timing')
    metrics = {}
    for key in (*fields, residual, 'end_to_end'):
        values = np.array([r[key] for r in rows], dtype=np.float64)
        metrics[key] = dict(mean_seconds=float(values.mean()),
                            p50_seconds=float(np.percentile(values, 50)),
                            p95_seconds=float(np.percentile(values, 95)),
                            share_percent=float(100*values.sum()/total))
    summary = dict(n_cases=len(rows), total_case_seconds=total,
                   cases_per_minute=60*len(rows)/total, metrics=metrics,
                   prefetch=prefetch, timing_semantics='per-case service time; may overlap' if prefetch else 'sequential case time')
    run_paths = sorted({p.parent.parent / 'run.json' for p in paths})
    if all(p.is_file() for p in run_paths):
        runs = [json.loads(p.read_text()) for p in run_paths]
        if all('wall_seconds_excluding_init' in r for r in runs) and sum(r['n_cases'] for r in runs) == len(rows):
            wall = sum(r['wall_seconds_excluding_init'] for r in runs)
            if wall > 0:
                summary.update(wall_seconds_excluding_init=wall, wall_cases_per_minute=60*len(rows)/wall)
    return summary


def format_summary(summary):
    lines = [f"Cases: {summary['n_cases']}", '',
             f"{'Operation':<36}{'Mean (s)':>10}{'P50 (s)':>10}{'P95 (s)':>10}{'Share':>10}"]
    for key, m in summary['metrics'].items():
        lines.append(f"{key:<36}{m['mean_seconds']:>10.3f}{m['p50_seconds']:>10.3f}"
                     f"{m['p95_seconds']:>10.3f}{m['share_percent']:>9.1f}%")
    if summary.get('prefetch'):
        lines.append('Shares describe summed service times, not batch wall time (input and compute overlap).')
    if 'wall_cases_per_minute' in summary:
        lines.append(f"Wall throughput: {summary['wall_cases_per_minute']:.3f} scans/min")
    return '\n'.join(lines)
