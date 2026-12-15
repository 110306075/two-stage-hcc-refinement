"""Construct the original component feature table for threshold calibration."""
import argparse, csv, math
from pathlib import Path
from .. import components as rc
COLUMN_ORDER = ['case_id', 'patient_id', 'phase', 'fold', 'cc_id'] + rc.FEATURES_GEOMETRY + rc.FEATURES_PROB + rc.FEATURES_POSITION + rc.FEATURES_RANK + rc.BLOCK_B

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-run', required=True)
    p.add_argument('--labels-dir', required=True)
    p.add_argument('--out', default='./refiner_hardmask/per_pred_cc.csv')
    args = p.parse_args()
    cases = rc.iter_oof(args.results_run)
    if not cases:
        raise ValueError('No OOF probabilities found')
    rows = []
    num = 0
    for cid, (npz, nii, fold) in sorted(cases.items()):
        if nii is None:
            raise ValueError(f'{cid}: no exported nnU-Net segmentation')
        cc, lab, _, _, _ = rc.process_case(cid, npz, nii, fold, args.labels_dir, features=True)
        if len(cc) != len(set((int(r['cc_id']) for r in cc))):
            raise AssertionError(f'{cid}: duplicated IDs')
        rows.extend(cc)
        num += 1
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = COLUMN_ORDER + sorted(set((k for row in rows for k in row)) - set(COLUMN_ORDER))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: '' if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()})
    print(f'Wrote {len(rows)} original nnU-Net components across {num} cases to {path}')
if __name__ == '__main__':
    main()
