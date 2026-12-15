"""Calibrate fold-specific R1a confidence thresholds using training folds."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from .. import components as rc

def read_table(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ('mean_prob', 'tp_vox_mm3', 'fp_vox_mm3'):
                r[k] = float(r[k]) if r[k] not in ('', None) else float('nan')
            r['fold'] = int(r['fold'])
            r['cc_id'] = int(r['cc_id'])
            r['is_fp'] = int(r['is_fp'])
            rows.append(r)
    return rows

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--table', default='./refiner/per_pred_cc.csv')
    ap.add_argument('--results-run', required=True)
    ap.add_argument('--labels-dir', required=True)
    ap.add_argument('--out-dir', default='./refiner')
    ap.add_argument('--eps', type=float, default=0.01, help='max fraction of TP volume allowed to be lost (default 0.01)')
    ap.add_argument('--tau-min', type=float, default=0.5)
    ap.add_argument('--tau-max', type=float, default=0.99)
    ap.add_argument('--tau-step', type=float, default=0.01)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = [round(x, 4) for x in np.arange(args.tau_min, args.tau_max + 1e-09, args.tau_step)]
    rows = read_table(args.table)
    folds = sorted({r['fold'] for r in rows})
    by_fold = defaultdict(list)
    for r in rows:
        by_fold[r['fold']].append(r)
    print(f'[r1a] {len(rows)} components across folds {folds}; eps={args.eps}')
    cases = rc.iter_oof(args.results_run)
    tau_star, thr_rows, surv_rows = ({}, [], [])
    for k in folds:
        train = [r for r in rows if r['fold'] != k]
        mp = np.array([r['mean_prob'] for r in train])
        tp = np.array([r['tp_vox_mm3'] for r in train])
        fp = np.array([r['fp_vox_mm3'] for r in train])
        tau, info = rc.select_threshold(mp, tp, fp, grid, args.eps)
        tau_star[k] = tau
        thr_rows.append({'outer_fold': k, 'tau_star': tau, 'eps': args.eps, 'train_V_FP_removed_mm3': round(info['fp_removed'], 1), 'train_V_TP_lost_mm3': round(info['tp_lost'], 1), 'train_V_TP_total_mm3': round(info['tp_total'], 1), 'n_train_cc': len(train)})
        print(f"  fold {k}: tau*={tau:.2f}  FP_removed={info['fp_removed'] / 1000:.1f} mL  TP_lost={info['tp_lost'] / 1000:.3f} mL  (<= {args.eps * info['tp_total'] / 1000:.3f})")
        for r in rows:
            split = 'test' if r['fold'] == k else 'train'
            surv_rows.append({'outer_fold': k, 'case_id': r['case_id'], 'cc_id': r['cc_id'], 'split': split, 'mean_prob': r['mean_prob'], 'survived': int(r['mean_prob'] >= tau)})
    case_fold = {r['case_id']: r['fold'] for r in rows}
    base_per_case, r1a_per_case = (defaultdict(list), defaultdict(list))
    base_all, r1a_all = ([], [])
    eval_cases = sorted(case_fold)
    for n, cid in enumerate(eval_cases, 1):
        if cid not in cases:
            print(f'  [eval] skip {cid}: no OOF prediction on disk')
            continue
        npz, nii, fold = cases[cid]
        try:
            cc_rows, lab, gt_tumor, spacing, voxvol = rc.process_case(cid, npz, nii, fold, args.labels_dir, features=False)
        except Exception as e:
            print(f'  [eval] skip {cid}: {e}')
            continue
        isfp = {r['cc_id']: r['is_fp'] for r in cc_rows}
        all_ids = [r['cc_id'] for r in cc_rows]
        tau = tau_star.get(fold, args.tau_min)
        kept = [r['cc_id'] for r in cc_rows if r['mean_prob'] >= tau]
        mb = rc.case_metrics(lab, gt_tumor, spacing, voxvol, isfp, all_ids)
        mr = rc.case_metrics(lab, gt_tumor, spacing, voxvol, isfp, kept)
        base_per_case[fold].append(mb)
        r1a_per_case[fold].append(mr)
        base_all.append(mb)
        r1a_all.append(mr)
        if n % 25 == 0:
            print(f'  [eval] {n}/{len(eval_cases)} cases')

    def write_csv(name, rows_, order=None):
        if not rows_:
            print(f'  (no rows for {name})')
            return
        order = order or list(rows_[0].keys())
        with open(out_dir / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=order, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows_)
        print(f'  wrote {out_dir / name}')
    write_csv('r1_thresholds.csv', thr_rows)
    write_csv('r1_survivors.csv', surv_rows, ['outer_fold', 'case_id', 'cc_id', 'split', 'mean_prob', 'survived'])
    metric_rows = []
    for k in folds:
        for cfg, pc in (('base', base_per_case[k]), ('r1a', r1a_per_case[k])):
            agg = rc.aggregate_metrics(pc)
            if agg:
                metric_rows.append({'scope': f'fold_{k}', 'config': cfg, 'tau': tau_star[k], **_round(agg)})
    for cfg, pc in (('base', base_all), ('r1a', r1a_all)):
        agg = rc.aggregate_metrics(pc)
        if agg:
            metric_rows.append({'scope': 'pooled_oof', 'config': cfg, 'tau': '', **_round(agg)})
    write_csv('r1a_metrics.csv', metric_rows, ['scope', 'config', 'tau', 'n_cases', 'dice_mean', 'dice_sd', 'dice_pooled', 'hd95_mean', 'assd_mean', 'fp_per_case', 'tp_comp_removed', 'empty_cases'])
    b, r = (rc.aggregate_metrics(base_all), rc.aggregate_metrics(r1a_all))
    if b and r:
        print('\n[r1a] pooled OOF (tumor):')
        print(f"        {'':10s} {'Dice_mean':>10s} {'Dice_pool':>10s} {'FP/case':>8s} {'HD95':>7s} {'ASSD':>7s}")
        for name, m in (('base', b), ('r1a', r)):
            print(f"        {name:10s} {m['dice_mean']:10.4f} {m['dice_pooled']:10.4f} {m['fp_per_case']:8.3f} {m['hd95_mean']:7.2f} {m['assd_mean']:7.2f}")
        print(f"        dDice_mean={r['dice_mean'] - b['dice_mean']:+.4f}  dFP/case={r['fp_per_case'] - b['fp_per_case']:+.3f}  TP_components_removed={r['tp_comp_removed']}")

def _round(agg):
    out = {}
    for k, v in agg.items():
        out[k] = round(v, 4) if isinstance(v, float) and (not math.isnan(v)) else v
    return out
if __name__ == '__main__':
    main()
