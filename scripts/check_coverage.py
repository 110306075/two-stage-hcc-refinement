#!/usr/bin/env python3
"""Check complete five-fold case coverage, independent of voxel/score equivalence."""
import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(root, predictions, version, prefetch, expected_cases=None, expected_components=None):
    all_cases = set()
    total_components = 0
    for fold in range(5):
        out = root / f'fold_{fold}'
        expected = {p.stem for p in (predictions / f'fold_{fold}' / 'validation').glob('*.npz')}
        require(expected, f'Fold {fold}: no input cases')
        reports = [json.loads(p.read_text()) for p in (out / 'reports').glob('*.json')]
        reported = {r['case_id'] for r in reports}
        require(len(reports) == len(reported), f'Fold {fold}: duplicate case report')
        require(expected == reported, f'Fold {fold}: missing/extra case reports')
        for stage in ('stage1', 'stage2'):
            masks = {p.name[:-7] for p in (out / stage).glob('*.nii.gz')}
            require(expected == masks, f'Fold {fold}: {stage} mask coverage mismatch')
        require(not all_cases.intersection(reported), f'Fold {fold}: case occurs in multiple folds')
        require(all(r['fold'] == fold and r['prefetch'] == prefetch and r['software_version'] == version
                    for r in reports), f'Fold {fold}: inconsistent report metadata')
        run = json.loads((out / 'run.json').read_text())
        require(run['software_version'] == version and run['prefetch'] == prefetch and run['n_cases'] == len(reported),
                f'Fold {fold}: inconsistent run metadata')
        all_cases.update(reported)
        n = sum(len(r['components']) for r in reports)
        total_components += n
        print(f'Fold {fold}: {len(reported)} cases, {n} components — PASS')
    if expected_cases is not None:
        require(len(all_cases) == expected_cases, 'Total case count mismatch')
    if expected_components is not None:
        require(total_components == expected_components, 'Total component count mismatch')
    print(f'Complete coverage: PASS | {len(all_cases)} cases | {total_components} components | {2*len(all_cases)} stage masks')
    return len(all_cases), total_components


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--version', required=True)
    p.add_argument('--prefetch', type=int, choices=(0, 1), required=True)
    p.add_argument('--expected-cases', type=int)
    p.add_argument('--expected-components', type=int)
    a = p.parse_args()
    check(a.root, a.predictions, a.version, a.prefetch, a.expected_cases, a.expected_components)


if __name__ == '__main__':
    main()
