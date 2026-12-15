"""Construct verified component and case catalogs for training."""
import argparse, csv
from pathlib import Path
from .. import components as rc

def read_tau(path):
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        return {int(x['outer_fold']): float(x['tau_star']) for x in r}

def output(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-run', required=True)
    p.add_argument('--labels-dir', required=True)
    p.add_argument('--thresholds', required=True)
    p.add_argument('--out-dir', required=True)
    a = p.parse_args()
    tau = read_tau(a.thresholds)
    components = []
    cases = []
    for cid, (npz, nii, fold) in sorted(rc.iter_oof(a.results_run).items()):
        rr, lab, gt, spacing, voxvol = rc.process_case(cid, npz, nii, fold, a.labels_dir, features=False)
        t = tau[fold]
        r1a = [r for r in rr if float(r['mean_prob']) >= t]
        tp = int(sum((round(r['tp_vox_mm3'] / voxvol) for r in r1a)))
        fp = int(sum((round(r['fp_vox_mm3'] / voxvol) for r in r1a)))
        cases.append({'case_id': cid, 'outer_fold': fold, 'gt_vox': int(gt.sum()), 'r1a_tp_vox': tp, 'r1a_fp_vox': fp})
        for r in rr:
            components.append({'case_id': cid, 'cc_id': int(r['cc_id']), 'fold': fold, 'mean_prob': float(r['mean_prob']), 'n_vox': int(r['n_vox']), 'tp_vox': int(round(r['tp_vox_mm3'] / voxvol)), 'fp_vox': int(round(r['fp_vox_mm3'] / voxvol))})
    if len(cases) != len(set((r['case_id'] for r in cases))):
        raise AssertionError('Repeated case')
    out = Path(a.out_dir)
    output(out / 'verified_components.csv', components)
    output(out / 'oof_per_case.csv', cases)
    print(f'Catalog: {len(components)} nnU-Net hard-mask components, {len(cases)} cases')
if __name__ == '__main__':
    main()
