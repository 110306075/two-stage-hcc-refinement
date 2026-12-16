"""CLI for model bundle assembly, batch inference and frozen OOF comparison."""
import argparse
from contextlib import closing
import csv
import json
import logging
from pathlib import Path
import shutil
from time import perf_counter

from . import __version__

LOG = logging.getLogger('hcc_refinement')


def pack(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads(args.cache_config.read_text())
    summary = json.loads((args.stage2_dir / 'summary.json').read_text())
    geometry = {key: config[key] for key in ('patch_shape', 'fov_mm', 'max_views')}
    geometry['band'] = summary['band']
    args.output.mkdir(parents=True)
    with args.thresholds.open(newline='') as source, (args.output / 'stage1_thresholds.csv').open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=['outer_fold', 'tau_star'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(csv.DictReader(source))
    # Only deployment settings, not case-level results or training metrics.
    with (args.stage2_dir / 'fold_results.csv').open(newline='') as source, (args.output / 'fold_results.csv').open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=['outer_fold', 'tau_original', 'selected_epoch', 'flip_gamma'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(csv.DictReader(source))
    (args.output / 'config.json').write_text(json.dumps(geometry, indent=2)+'\n')
    (args.output / 'models').mkdir()
    with (args.output / 'fold_results.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['flip_gamma'].lower() not in ('identity', 'inf', 'infinity'):
                name = f"outer_{int(row['outer_fold'])}.pt"
                shutil.copyfile(args.stage2_dir / 'models' / name, args.output / 'models' / name)
    LOG.info('Bundle assembled at %s; verify permissions before sharing', args.output)


def predict(args):
    from .pipeline import RefinementPipeline
    from .image_io import load_case, save_mask
    from .execution import iter_loaded
    from .profiling import MemoryMonitor
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Output directory must be empty')
    paths = sorted(args.predictions.glob('*.npz'))
    if not paths:
        raise ValueError('No prediction NPZ files found')
    jobs = []
    for p in paths:
        cid = p.stem
        mask = args.predictions / f'{cid}.nii.gz'
        image = args.images / f'{cid}_0000.nii.gz'
        if not mask.is_file() or not image.is_file():
            raise FileNotFoundError(f'Missing mask or CT for {cid}')
        jobs.append((cid, image, mask, p))
    start = perf_counter()
    pipeline = RefinementPipeline.from_pretrained(args.bundle, args.fold, args.device, args.batch_size)
    init_time = perf_counter()-start
    args.output.mkdir(parents=True, exist_ok=True)
    times = []
    monitor = MemoryMonitor(pipeline.device)
    run_start = perf_counter()
    prefetch = args.prefetch
    latencies = []
    with closing(iter_loaded(jobs, load_case, prefetch)) as loaded_cases:
        for loaded in loaded_cases:
            start = perf_counter()
            cid = loaded.case_id
            ct, mask, prob, ref = loaded.arrays
            result = pipeline.predict_arrays(ct, mask, prob, ref.GetSpacing()[::-1], cid)
            result.timing_seconds.update(loaded.timings)
            export_start = perf_counter()
            save_mask(args.output / 'stage2' / f'{cid}.nii.gz', result.stage2_mask, ref)
            result.timing_seconds['stage2_export'] = perf_counter() - export_start
            export_start = perf_counter()
            save_mask(args.output / 'stage1' / f'{cid}.nii.gz', result.stage1_mask, ref)
            result.timing_seconds['stage1_export'] = perf_counter() - export_start
            finished = perf_counter()
            service = loaded.timings['input_total'] + finished - start
            latency = finished - loaded.started
            report = {'case_id': cid, 'fold': args.fold, 'software_version': __version__,
                      'prefetch': prefetch,
                      'timing_seconds': {**result.timing_seconds, 'end_to_end': service},
                      'load_to_export_seconds': latency,
                      'ready_wait_seconds': start - loaded.finished,
                      'components': result.decisions}
            target = args.output / 'reports' / f'{cid}.json'
            target.parent.mkdir(exist_ok=True)
            target.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            times.append(service)
            latencies.append(latency)
            LOG.info('Completed %s (%d components)', cid, len(result.decisions))
            del ct, mask, prob, ref, loaded, result
    elapsed = perf_counter() - run_start
    (args.output / 'run.json').write_text(json.dumps({'software_version': __version__, 'n_cases': len(times), 'model_init_seconds': init_time,
        'mean_case_seconds': sum(times)/len(times), 'cases_per_minute_excluding_init': 60*len(times)/sum(times),
        'device': args.device, 'batch_size': args.batch_size, 'prefetch': prefetch,
        'mean_load_to_export_seconds': sum(latencies)/len(latencies),
        'case_timing_semantics': 'input service + consumer service; excludes ready wait',
        'wall_seconds_excluding_init': elapsed, 'wall_cases_per_minute': 60*len(times)/elapsed,
        'memory': monitor.summary()}, indent=2)+'\n')


def verify(args):
    with args.reference.open(newline='') as handle:
        expected = {(r['case_id'], int(r['cc_id'])): r for r in csv.DictReader(handle) if int(r['outer_fold']) == args.fold}
    if not expected:
        raise ValueError('No reference components for requested fold')
    actual = {}
    for path in sorted(args.reports.glob('*.json')):
        report = json.loads(path.read_text())
        if report['fold'] != args.fold:
            raise ValueError('Report fold mismatch')
        for row in report['components']:
            key = (report['case_id'], row['cc_id'])
            if key in actual:
                raise ValueError(f'Duplicate actual component {key}')
            actual[key] = row
    if set(expected) != set(actual):
        raise ValueError(f'Component sets differ: expected {len(expected)}, found {len(actual)}')
    for key, e in expected.items():
        a = actual[key]
        for original, current in [('R1a_keep', 'stage1_keep'), ('B2_keep', 'stage2_keep'),
                                  ('near_band', 'near_band'), ('flipped', 'flipped')]:
            if int(e[original]) != int(a[current]):
                raise ValueError(f'{key}: {current} mismatch')
        for original, current, tol in [('original_mean_prob', 'original_mean_prob', args.mean_tol),
                                       ('B2_score', 'stage2_score', args.score_tol)]:
            if abs(float(e[original])-float(a[current])) > tol:
                raise ValueError(f'{key}: {current} mismatch')
    LOG.info('Verified %d component scores and decisions; voxel-level mask comparison is separate', len(actual))


def profile(args):
    from .profiling import summarize_reports, format_summary
    summary = summarize_reports(args.root)
    print(format_summary(summary))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


def parser():
    p = argparse.ArgumentParser(prog='hcc-refine', description=__doc__)
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(required=True, dest='command')
    b = sub.add_parser('pack-model', help='assemble a bundle from original research artifacts')
    b.add_argument('--stage2-dir', '--b2-dir', dest='stage2_dir', type=Path, required=True,
                   help='original reference-aware training output directory')
    for name in ['thresholds', 'cache-config', 'output']:
        b.add_argument('--'+name, type=Path, required=True)
    b.set_defaults(func=pack)
    q = sub.add_parser('predict', help='run standalone inference on a directory')
    for name in ['images', 'predictions', 'bundle', 'output']:
        q.add_argument('--'+name, type=Path, required=True)
    q.add_argument('--fold', type=int, required=True)
    q.add_argument('--device', default='cpu')
    q.add_argument('--batch-size', type=int, default=2)
    q.add_argument('--prefetch', type=int, choices=(0, 1), default=0,
                   help='overlap loading of at most one upcoming scan (default: 0)')
    q.set_defaults(func=predict)
    v = sub.add_parser('verify-oof', help='compare live component scores and actions to frozen CSV')
    v.add_argument('--reference', type=Path, required=True)
    v.add_argument('--reports', type=Path, required=True)
    v.add_argument('--fold', type=int, required=True)
    v.add_argument('--mean-tol', type=float, default=1e-6)
    v.add_argument('--score-tol', type=float, default=3e-4)
    v.set_defaults(func=verify)
    r = sub.add_parser('profile', help='summarize timing reports from a run or all folds')
    r.add_argument('--root', type=Path, required=True)
    r.add_argument('--output', type=Path)
    r.set_defaults(func=profile)
    return p


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    args = parser().parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
