"""Train and evaluate B2 with nested fold selection and original R1a calibration."""
from __future__ import annotations
import argparse, csv, json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.nn import functional as F
from ..model import NUM_SCALARS, ComponentReferenceResNet
from ..dataset import PatchData
from ..scoring import loader, infer
from ..policy import sigmoid_logit, component_decision

def dice(tp, fp, g):
    den = float(g) + float(tp) + float(fp)
    return 2.0 * float(tp) / den if den > 0 else 1.0

def csv_in(path, need):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        missing = set(need) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path} missing {sorted(missing)}')
        return list(reader)

def csv_out(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def read_tau(path):
    rows = csv_in(path, ['outer_fold', 'tau_star'])
    out = {}
    for r in rows:
        k = int(r['outer_fold'])
        if k in out:
            raise ValueError('Duplicate R1a tau fold')
        out[k] = float(r['tau_star'])
    return out

def load_index(cache_dir):
    root = Path(cache_dir)
    items = csv_in(root / 'components_METADATA_GT_TRAIN_ONLY.csv', ['case_id', 'patient_id', 'fold', 'cc_id', 'mean_prob', 'n_vox', 'tp_vox_GT_TRAIN_ONLY', 'fp_vox_GT_TRAIN_ONLY', 'gt_vox_GT_TRAIN_ONLY', 'npz_path', 'n_views'])
    cases = csv_in(root / 'cases_METADATA_GT_TRAIN_ONLY.csv', ['case_id', 'patient_id', 'fold', 'gt_vox_GT_TRAIN_ONLY'])
    result = []
    seen = set()
    folds = {}
    patient_folds = {}
    for r in items:
        key = (r['case_id'], int(r['cc_id']))
        if key in seen:
            raise ValueError(f'duplicate component {key}')
        seen.add(key)
        d = {'case_id': r['case_id'], 'patient_id': str(r['patient_id']), 'fold': int(r['fold']), 'cc_id': int(r['cc_id']), 'mean_prob': float(r['mean_prob']), 'n_vox': int(r['n_vox']), 'tp': int(r['tp_vox_GT_TRAIN_ONLY']), 'fp': int(r['fp_vox_GT_TRAIN_ONLY']), 'gt': int(r['gt_vox_GT_TRAIN_ONLY']), 'path': root / r['npz_path'], 'n_views': int(r['n_views'])}
        if d['n_vox'] != d['tp'] + d['fp']:
            raise ValueError(f'bad counts {key}')
        if not np.isfinite(d['mean_prob']) or not 0.0 <= d['mean_prob'] <= 1.0:
            raise ValueError(f'bad mean prob {key}')
        d['voxvol'] = float(r['spacing_z']) * float(r['spacing_y']) * float(r['spacing_x'])
        if not d['path'].is_file():
            raise FileNotFoundError(d['path'])
        if d['case_id'] in folds and folds[d['case_id']] != d['fold']:
            raise ValueError('case spread across folds')
        folds[d['case_id']] = d['fold']
        if d['patient_id'] in patient_folds and patient_folds[d['patient_id']] != d['fold']:
            raise ValueError('PATIENT shared by outer folds; patient-disjoint test violated')
        patient_folds[d['patient_id']] = d['fold']
        result.append(d)
    cases_map = {r['case_id']: r for r in cases}
    if set(cases_map) != set(folds):
        raise ValueError('index case mismatch')
    for r in result:
        c = cases_map[r['case_id']]
        if r['fold'] != int(c['fold']) or r['patient_id'] != str(c['patient_id']) or r['gt'] != int(c['gt_vox_GT_TRAIN_ONLY']):
            raise ValueError('case ID/fold/GT disagreement')
    gt_by_case = {cid: int(r['gt_vox_GT_TRAIN_ONLY']) for cid, r in cases_map.items()}
    benchmark = {cid: (int(r['r1a_tp_original_GT_EVAL_ONLY']), int(r['r1a_fp_original_GT_EVAL_ONLY'])) for cid, r in cases_map.items() if 'r1a_tp_original_GT_EVAL_ONLY' in r and r['r1a_tp_original_GT_EVAL_ONLY'] != ''}
    return (result, gt_by_case, benchmark)

def choose_tau(training, eps):
    """Exact R1a-style volume-constrained train-only threshold sweep."""
    if not training:
        raise ValueError('empty threshold-training components')
    m = np.asarray([r['mean_prob'] for r in training], float)
    tp = np.asarray([r['tp'] * r['voxvol'] for r in training], float)
    fp = np.asarray([r['fp'] * r['voxvol'] for r in training], float)
    denom = float(tp.sum())
    chosen = 0.5
    for tau in np.round(np.arange(0.5, 0.990001, 0.01), 4):
        mask = m < float(tau)
        lost = float(tp[mask].sum())
        if lost <= eps * denom + 1e-10:
            chosen = float(tau)
    return chosen

def case_action_data(records, tau_by_case):
    """All case baselines and per-component keep utility under arbitrary TRAIN-only tau."""
    grouped = defaultdict(list)
    for r in records:
        grouped[r['case_id']].append(r)
    cases = {}
    components = {}
    for cid, items in grouped.items():
        tau = float(tau_by_case[cid])
        gt = items[0]['gt']
        patient = items[0]['patient_id']
        if any((r['gt'] != gt or r['patient_id'] != patient for r in items)):
            raise ValueError(f'inconsistent patient {cid}')
        base_keep = {r['cc_id']: r['mean_prob'] >= tau for r in items}
        tp = sum((r['tp'] for r in items if base_keep[r['cc_id']]))
        fp = sum((r['fp'] for r in items if base_keep[r['cc_id']]))
        cases[cid] = {'patient_id': patient, 'fold': items[0]['fold'], 'gt': gt, 'tp': tp, 'fp': fp, 'dice': dice(tp, fp, gt), 'tau': tau}
        for r in items:
            kept = base_keep[r['cc_id']]
            tp_yes = tp if kept else tp + r['tp']
            fp_yes = fp if kept else fp + r['fp']
            tp_no = tp - r['tp'] if kept else tp
            fp_no = fp - r['fp'] if kept else fp
            if min(tp_no, fp_no) < 0:
                raise ValueError(f'{cid}: invalid per-component utility')
            utility = dice(tp_yes, fp_yes, gt) - dice(tp_no, fp_no, gt)
            components[cid, r['cc_id']] = {'tau': tau, 'kept': kept, 'utility': utility, 'label': 1.0 if utility > 1e-10 else 0.0}
    return (cases, components)

def policy_cases(records, tau_by_case, raw_scores, band, gamma, identity=False):
    case_base, comp = case_action_data(records, tau_by_case)
    cnt = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    decision = {}
    for r in records:
        key = (r['case_id'], r['cc_id'])
        item = comp[key]
        tau = item['tau']
        score = float(raw_scores.get(key, sigmoid_logit(r['mean_prob']) - sigmoid_logit(tau)))
        baseline, candidate, keep = component_decision(r['mean_prob'], tau, score, band, gamma, identity)
        flip = keep != baseline
        decision[key] = {'base_keep': int(baseline), 'final_keep': int(keep), 'eligible': int(candidate), 'score': score, 'flipped': int(flip), 'utility_GT_EVAL_ONLY': item['utility']}
        x = cnt[r['case_id']]
        if keep:
            x[0] += r['tp']
            x[1] += r['fp']
        if flip:
            x[2] += 1
            if keep:
                x[3] += 1
            else:
                x[4] += 1
        x[5] += int(candidate)
    case_out = {}
    for cid, b in case_base.items():
        tp, fp, flips, rescued, removed, eligible = cnt[cid]
        case_out[cid] = {**b, 'final_tp': tp, 'final_fp': fp, 'final_dice': dice(tp, fp, b['gt']), 'delta_dice': dice(tp, fp, b['gt']) - b['dice'], 'n_flips': flips, 'n_rescue': rescued, 'n_remove': removed, 'n_eligible': eligible}
    return (case_out, decision)

def metrics(cases, harm_dice=0.01):
    c = list(cases.values())
    if not c:
        raise ValueError('Empty patient list')
    vals = np.asarray([x['delta_dice'] for x in c])
    return {'n_cases': len(c), 'r1a_dice': float(np.mean([x['dice'] for x in c])), 'b2_dice': float(np.mean([x['final_dice'] for x in c])), 'gain': float(vals.mean()), 'harm_rate': float(np.mean(vals < -harm_dice)), 'improved_cases': int(np.sum(vals > 1e-10)), 'deteriorated_cases': int(np.sum(vals < -1e-10)), 'changed_components': int(sum((x['n_flips'] for x in c))), 'rescue_components': int(sum((x['n_rescue'] for x in c))), 'removed_components': int(sum((x['n_remove'] for x in c)))}

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_model(args, device):
    return ComponentReferenceResNet(args.width, args.residual_limit, args.reference_temperature).to(device)

def train_epoch(model, dl, opt, device, args):
    model.train()
    losses = []
    for batch in dl:
        x = batch['x'].to(device)
        v = batch['valid'].to(device)
        scalar = batch['scalar'].to(device)
        margin = batch['base_margin'].to(device)
        gt = batch['label'].to(device)
        weight = batch['weight'].to(device)
        score, delta = model(x, v, batch['ref_x'].to(device), batch['ref_valid'].to(device), scalar, margin)
        bce = F.binary_cross_entropy_with_logits(score, gt, reduction='none')
        loss = (bce * weight).sum() / weight.sum().clamp_min(1.0) + args.residual_penalty * (delta ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))

def chosen_policy(rows, case_tau, scores, args):
    """Best inner-val conservative flip confidence; identity wins all ties."""
    base_cases, _ = policy_cases(rows, case_tau, {}, args.band, 0, True)
    best = {'epoch': None, 'gamma': 'identity', 'gain': 0.0, 'harm_rate': 0.0, 'baseline_dice': metrics(base_cases)['r1a_dice']}
    for epoch, score in scores.items():
        for gamma in args.gamma_grid:
            pc, _ = policy_cases(rows, case_tau, score, args.band, gamma)
            s = metrics(pc, args.harm_dice)
            if s['harm_rate'] > args.max_harm_rate + 1e-10:
                continue
            if s['gain'] > best['gain'] + args.min_inner_gain + 1e-10:
                best = {'epoch': epoch, 'gamma': float(gamma), 'gain': s['gain'], 'harm_rate': s['harm_rate'], 'baseline_dice': s['r1a_dice']}
    return best

def select_inner_folds(train_folds, k, n):
    fs = sorted(train_folds)
    if n < 1 or n > len(fs):
        raise ValueError('inner folds requested outside 1..outer_train_fold_count')
    order = fs[k % len(fs):] + fs[:k % len(fs)]
    return order[:n]

def make_dataset(rows, tau, targets, max_views, augment, args, seed):
    return PatchData(rows, tau, targets, max_views, augment, seed, max_refs=args.max_refs, min_reference_margin=args.min_reference_margin, min_reference_voxels=args.min_reference_voxels, ref_dropout=args.reference_dropout if augment else 0.0)

def fit_inner_validate(train_rows, k, inner_val_fold, args, device, max_views):
    val = [r for r in train_rows if r['fold'] == inner_val_fold]
    tr = [r for r in train_rows if r['fold'] != inner_val_fold]
    assert val and tr and (not {r['patient_id'] for r in tr} & {r['patient_id'] for r in val})
    tau = choose_tau(tr, args.r1a_eps)
    tr_target = case_action_data(tr, {r['case_id']: tau for r in tr})[1]
    ds_tr = make_dataset(tr, tau, tr_target, max_views, True, args, args.seed + k * 100 + inner_val_fold)
    ds_val = make_dataset(val, tau, None, max_views, False, args, args.seed + k * 100 + inner_val_fold)
    seed_everything(args.seed + k * 100 + inner_val_fold)
    model = get_model(args, device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    dl = loader(ds_tr, args, True, args.seed + k * 100 + inner_val_fold)
    by_epoch = {}
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, dl, optim, device, args)
        scores = infer(model, ds_val, args, device)
        by_epoch[epoch] = scores
        if epoch % 5 == 0 or epoch == 1:
            print(f'    [inner fold {inner_val_fold}] epoch {epoch:02d} loss={loss:.4f}', flush=True)
    return {'tau_inner': tau, 'validation_records': val, 'val_tau': {r['case_id']: tau for r in val}, 'scores': by_epoch}

def refit_outer(train_rows, tau, epochs, k, args, device, max_views, outdir):
    target = case_action_data(train_rows, {r['case_id']: tau for r in train_rows})[1]
    ds = make_dataset(train_rows, tau, target, max_views, True, args, args.seed + 500 + k)
    seed_everything(args.seed + 500 + k)
    model = get_model(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    dl = loader(ds, args, True, args.seed + 500 + k)
    for epoch in range(1, epochs + 1):
        trainloss = train_epoch(model, dl, optimizer, device, args)
        if epoch % 5 == 0 or epoch == epochs:
            print(f'  [outer {k} refit] epoch {epoch}/{epochs} train loss={trainloss:.4f}', flush=True)
    path = outdir / 'models' / f'outer_{k}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'fold': k, 'tau': tau, 'epochs': epochs, 'architecture': 'ComponentReferenceResNet', 'width': args.width, 'residual_limit': args.residual_limit, 'num_scalars': NUM_SCALARS, 'spatial_channels': 4, 'band': args.band, 'seed': args.seed + 500 + k, 'max_refs': args.max_refs, 'min_reference_margin': args.min_reference_margin, 'min_reference_voxels': args.min_reference_voxels, 'reference_temperature': args.reference_temperature}, path)
    return model

def evaluate_surface_metrics(records, case_predictions, args):
    """Optional exact native-grid evaluation via original refiner_common.case_metrics.
    Uses no external CSV component mapping; verifies each case/CC tuple and Dice.
    """
    from .. import components as rc
    cases = rc.iter_oof(args.results_run)
    by_case = defaultdict(list)
    for r in records:
        by_case[r['case_id']].append(r)
    output = []
    all_base = []
    all_b2 = []
    saved = 0
    if args.save_predictions:
        import SimpleITK as sitk
        mdir = Path(args.out_dir) / 'prediction_masks_native_grid'
        mdir.mkdir(parents=True, exist_ok=True)
    for n, cid in enumerate(sorted(by_case), 1):
        if cid not in cases:
            raise ValueError(f'cannot find OOF case {cid}')
        npz, nii, fold = cases[cid]
        rr, lab, gt, spacing, voxvol = rc.process_case(cid, npz, nii, fold, args.labels_dir, features=False)
        source = {int(x['cc_id']): x for x in rr}
        ids = {r['cc_id'] for r in by_case[cid]}
        if ids != set(source):
            raise ValueError(f'{cid}: component IDs changed; stop')
        isfp = {int(x['cc_id']): int(x['is_fp']) for x in rr}
        for r in by_case[cid]:
            if abs(float(source[r['cc_id']]['mean_prob']) - r['mean_prob']) > 0.003:
                raise ValueError(f'{cid}: mean prob different from cache; stop')
        choices = case_predictions[cid]
        baseids = [i for i, v in choices.items() if v['base_keep']]
        newids = [i for i, v in choices.items() if v['final_keep']]
        original = rc.case_metrics(lab, gt, spacing, voxvol, isfp, baseids)
        revised = rc.case_metrics(lab, gt, spacing, voxvol, isfp, newids)
        if args.save_predictions and set(baseids) != set(newids) and (args.max_save_cases == 0 or saved < args.max_save_cases):
            gt_path = Path(args.labels_dir) / f'{cid}.nii.gz'
            if not gt_path.exists():
                gt_path = Path(args.labels_dir) / f'{cid}.nii'
            geom = sitk.ReadImage(str(gt_path))
            for suffix, sel, expected in [('r1a', baseids, by_case[cid][0]['_case_base_dice']), ('b2', newids, by_case[cid][0]['_case_final_dice'])]:
                mask = np.isin(lab, sel)
                pred_d = dice(int((mask & gt).sum()), int((mask & ~gt).sum()), int(gt.sum()))
                if abs(pred_d - expected) > 1e-07:
                    raise ValueError(f'{cid}: saved native {suffix} disagrees with cached Dice')
                result = sitk.GetImageFromArray(mask.astype(np.uint8))
                result.CopyInformation(geom)
                sitk.WriteImage(result, str(mdir / f'{cid}_{suffix}.nii.gz'), useCompression=True)
            saved += 1
        all_base.append(original)
        all_b2.append(revised)
        for name, m, expected in [('r1a', original, by_case[cid][0].get('_case_base_dice')), ('b2', revised, by_case[cid][0].get('_case_final_dice'))]:
            if 'dice' in m and expected is not None and (abs(float(m['dice']) - expected) > 1e-05):
                raise ValueError(f'{cid}: {name} rc.case_metrics Dice differs from count-derived Dice')
        output.append({'case_id': cid, 'outer_fold': fold, **{f'r1a_{k}': v for k, v in original.items() if np.isscalar(v)}, **{f'b2_{k}': v for k, v in revised.items() if np.isscalar(v)}})
        if n % 25 == 0:
            print(f'[surface] {n}/{len(by_case)} cases', flush=True)
    aggregates = {'r1a': rc.aggregate_metrics(all_base), 'b2': rc.aggregate_metrics(all_b2)}
    return (output, aggregates)

def run(args):
    args.gamma_grid = sorted(set((float(s) for s in args.gamma_grid.split(','))))
    if any((x < 0 for x in args.gamma_grid)):
        raise ValueError('gamma must be nonnegative')
    if not 0 < args.band <= 0.15:
        raise ValueError('--band must be (0,.15]')
    if args.epochs < 1:
        raise ValueError('epochs >=1')
    if not 1 <= args.max_refs <= 4 or not 0 <= args.reference_dropout < 1:
        raise ValueError('invalid reference parameters')
    if args.save_predictions and (not args.surface_eval):
        raise ValueError('--save-predictions requires --surface-eval')
    if args.device.startswith('cuda') and (not torch.cuda.is_available()):
        raise ValueError('CUDA requested but unavailable')
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    allrows, gt_by_case, original_r1a_cases = load_index(args.cache_dir)
    expected_n = args.expected_components
    if expected_n and len(allrows) != expected_n:
        raise ValueError(f'{len(allrows)} components != expected {expected_n}')
    if args.expected_cases and len(gt_by_case) != args.expected_cases:
        raise ValueError('wrong case count')
    cfg = json.loads((Path(args.cache_dir) / 'config.json').read_text())
    max_views = int(cfg['max_views'])
    folds = sorted({r['fold'] for r in allrows})
    taus = read_tau(args.thresholds)
    if set(taus) != set(folds):
        raise ValueError(f'R1a tau folds {set(taus)} != cached folds {set(folds)}')
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    outer_rows = []
    inner_rows = []
    case_results = []
    cc_results = []
    all_preds = {}
    for k in folds:
        tr = [r for r in allrows if r['fold'] != k]
        te = [r for r in allrows if r['fold'] == k]
        assert tr and te and (not {r['patient_id'] for r in tr} & {r['patient_id'] for r in te})
        tau = taus[k]
        valfolds = select_inner_folds({r['fold'] for r in tr}, k, args.inner_folds)
        print(f'\n[outer {k}] train {len(tr)} components, test {len(te)} components; tau={tau:.2f}, inner validation folds={valfolds}', flush=True)
        inner_runs = []
        for vf in valfolds:
            info = fit_inner_validate(tr, k, vf, args, device, max_views)
            inner_runs.append(info)
        inner_val_records = [r for info in inner_runs for r in info['validation_records']]
        if len({(r['case_id'], r['cc_id']) for r in inner_val_records}) != len(inner_val_records):
            raise AssertionError('duplicate inner validation examples')
        tau_by_case = {cid: t for info in inner_runs for cid, t in info['val_tau'].items()}
        merged = {}
        for ep in range(1, args.epochs + 1):
            merged[ep] = {key: s for info in inner_runs for key, s in info['scores'][ep].items()}
        choice = chosen_policy(inner_val_records, tau_by_case, merged, args)
        for ep in range(1, args.epochs + 1):
            for gamma in args.gamma_grid:
                mm = metrics(policy_cases(inner_val_records, tau_by_case, merged[ep], args.band, gamma)[0], args.harm_dice)
                inner_rows.append({'outer_fold': k, 'epoch': ep, 'gamma': gamma, **mm})
        train_mode = choice['gamma'] != 'identity'
        if train_mode:
            model = refit_outer(tr, tau, choice['epoch'], k, args, device, max_views, outdir)
            test_ds = make_dataset(te, tau, None, max_views, False, args, args.seed + 500 + k)
            scores = infer(model, test_ds, args, device)
        else:
            scores = {}
            print(f'  [outer {k}] inner validation chose IDENTITY (no correction)', flush=True)
        reference_dataset = make_dataset(te, tau, None, max_views, False, args, args.seed + 500 + k)
        ref_lookup = {key: [v['cc_id'] for v in references] for key, references in reference_dataset.reference_rows.items()}
        test_case_tau = {r['case_id']: tau for r in te}
        cc, choices = policy_cases(te, test_case_tau, scores, args.band, float(choice['gamma']) if train_mode else 0.0, identity=not train_mode)
        mm = metrics(cc, args.harm_dice)
        for cid, cs in cc.items():
            if cid in original_r1a_cases and (cs['tp'], cs['fp']) != original_r1a_cases[cid]:
                raise ValueError(f"{cid}: R1a original benchmark TP/FP mismatch {(cs['tp'], cs['fp'])} != {original_r1a_cases[cid]}")
        print(f"  [outer {k}] selection={choice}, TEST ΔDice={mm['gain']:+.5f}, flips={mm['changed_components']} ({mm['rescue_components']} restored; {mm['removed_components']} removed)", flush=True)
        outer_rows.append({'outer_fold': k, 'tau_original': tau, 'inner_val_folds': ';'.join(map(str, valfolds)), 'selected_epoch': choice['epoch'] if train_mode else '', 'flip_gamma': choice['gamma'], 'inner_mean_gain': choice['gain'], 'inner_harm_rate': choice['harm_rate'], 'n_eligible_with_reference': sum((len(ref_lookup[r['case_id'], r['cc_id']]) > 0 for r in te if abs(r['mean_prob'] - tau) <= args.band + 1e-10)), **mm})
        for cid, m in cc.items():
            case_results.append({'case_id': cid, 'patient_id': m['patient_id'], 'outer_fold': k, 'tau': tau, 'r1a_dice': m['dice'], 'b2_dice': m['final_dice'], 'delta_dice': m['delta_dice'], 'r1a_tp': m['tp'], 'r1a_fp': m['fp'], 'b2_tp': m['final_tp'], 'b2_fp': m['final_fp'], 'gt_vox': m['gt'], 'n_flips': m['n_flips'], 'n_rescue': m['n_rescue'], 'n_remove': m['n_remove'], 'n_eligible': m['n_eligible']})
        for r in te:
            key = (r['case_id'], r['cc_id'])
            item = choices[key]
            cc_results.append({'case_id': r['case_id'], 'patient_id': r['patient_id'], 'outer_fold': k, 'cc_id': r['cc_id'], 'original_mean_prob': r['mean_prob'], 'tau': tau, 'near_band': item['eligible'], 'R1a_keep': item['base_keep'], 'B2_keep': item['final_keep'], 'flipped': item['flipped'], 'B2_score': item['score'], 'n_references': len(ref_lookup[key]), 'reference_cc_ids': ';'.join(map(str, ref_lookup[key])), 'component_tp_GT_EVAL_ONLY': r['tp'], 'component_fp_GT_EVAL_ONLY': r['fp'], 'keep_minus_remove_delta_dice_GT_EVAL_ONLY': item['utility_GT_EVAL_ONLY']})
            all_preds[r['case_id'], r['cc_id']] = item
    if len(cc_results) != len(allrows) or len(case_results) != len(gt_by_case):
        raise AssertionError('OOF predictions incomplete')
    agg = metrics({x['case_id']: {'dice': x['r1a_dice'], 'final_dice': x['b2_dice'], 'delta_dice': x['delta_dice'], 'n_flips': x['n_flips'], 'n_rescue': x['n_rescue'], 'n_remove': x['n_remove']} for x in case_results}, args.harm_dice)
    all_cc_by_case = defaultdict(dict)
    for r in cc_results:
        if not r['near_band'] and r['R1a_keep'] != r['B2_keep']:
            raise AssertionError('B2 edited component outside the selected band')
        all_cc_by_case[r['case_id']][r['cc_id']] = {'base_keep': r['R1a_keep'], 'final_keep': r['B2_keep']}
    pooled_r1a = dice(sum((r['r1a_tp'] for r in case_results)), sum((r['r1a_fp'] for r in case_results)), sum((r['gt_vox'] for r in case_results)))
    pooled_b2 = dice(sum((r['b2_tp'] for r in case_results)), sum((r['b2_fp'] for r in case_results)), sum((r['gt_vox'] for r in case_results)))
    fp_r1a = sum((r['R1a_keep'] and r['component_tp_GT_EVAL_ONLY'] == 0 for r in cc_results)) / len(case_results)
    fp_b2 = sum((r['B2_keep'] and r['component_tp_GT_EVAL_ONLY'] == 0 for r in cc_results)) / len(case_results)
    delta = np.asarray([r['delta_dice'] for r in case_results], dtype=float)
    rng = np.random.default_rng(args.seed)
    bvals = rng.choice(delta, (args.bootstrap, len(delta)), replace=True).mean(1)
    bootstrap_ci = [float(np.quantile(bvals, 0.025)), float(np.quantile(bvals, 0.975))]
    if args.expected_r1a_dice is not None and abs(agg['r1a_dice'] - args.expected_r1a_dice) > args.expected_dice_tol:
        raise ValueError(f"R1a regression failed: found {agg['r1a_dice']:.6f}, expected {args.expected_r1a_dice:.6f}; check cache/thresholds")
    csv_out(outdir / 'inner_epoch_gamma_sweep.csv', inner_rows, ['outer_fold', 'epoch', 'gamma', 'n_cases', 'r1a_dice', 'b2_dice', 'gain', 'harm_rate', 'improved_cases', 'deteriorated_cases', 'changed_components', 'rescue_components', 'removed_components'])
    csv_out(outdir / 'fold_results.csv', outer_rows, ['outer_fold', 'tau_original', 'inner_val_folds', 'selected_epoch', 'flip_gamma', 'inner_mean_gain', 'inner_harm_rate', 'n_eligible_with_reference', 'n_cases', 'r1a_dice', 'b2_dice', 'gain', 'harm_rate', 'improved_cases', 'deteriorated_cases', 'changed_components', 'rescue_components', 'removed_components'])
    csv_out(outdir / 'oof_per_case.csv', case_results, list(case_results[0]))
    csv_out(outdir / 'oof_per_component.csv', cc_results, list(cc_results[0]))
    surface_info = None
    if args.surface_eval:
        if not args.results_run or not args.labels_dir:
            raise ValueError('surface-eval requires results-run and labels-dir')
        record_by_case = defaultdict(list)
        for r in allrows:
            record_by_case[r['case_id']].append(r)
        cs = {r['case_id']: r for r in case_results}
        for cid, rs in record_by_case.items():
            for r in rs:
                r['_case_base_dice'] = cs[cid]['r1a_dice']
                r['_case_final_dice'] = cs[cid]['b2_dice']
        surf, aggs = evaluate_surface_metrics(allrows, all_cc_by_case, args)
        csv_out(outdir / 'oof_original_surface_metrics.csv', surf, list(dict.fromkeys((k for row in surf for k in row))))
        surface_info = aggs
    summary = {'method': 'B2-reference shared-weight 3D residual CNN; same-case confident survivor references; bidirectional corrections within original ±band', 'n_cases': len(case_results), 'n_components': len(allrows), 'r1a_original_tau_by_fold': taus, 'band': args.band, 'mean_patient_dice_R1a': agg['r1a_dice'], 'mean_patient_dice_B2': agg['b2_dice'], 'pooled_voxel_dice_R1a': pooled_r1a, 'pooled_voxel_dice_B2': pooled_b2, 'whole_fp_components_per_case_R1a': fp_r1a, 'whole_fp_components_per_case_B2': fp_b2, 'bootstrap_95CI_delta_patient_dice': bootstrap_ci, 'delta_mean_patient_dice_B2_minus_R1a': agg['gain'], 'reference_params': {'max_refs': args.max_refs, 'min_reference_margin': args.min_reference_margin, 'min_reference_voxels': args.min_reference_voxels, 'reference_dropout': args.reference_dropout, 'reference_temperature': args.reference_temperature}, 'n_eligible_components_with_reference': sum((r['near_band'] and r['n_references'] > 0 for r in cc_results)), 'n_all_components_with_reference': sum((r['n_references'] > 0 for r in cc_results)), 'n_changed_components': agg['changed_components'], 'n_rescues': agg['rescue_components'], 'n_additional_removals': agg['removed_components'], 'harm_rate': agg['harm_rate'], 'surface_metrics_if_requested': surface_info, 'outer_fold_settings': [{key: r[key] for key in ['outer_fold', 'tau_original', 'selected_epoch', 'flip_gamma']} for r in outer_rows], 'evaluation_note': 'Patient-held-out OOF nnU-Net source cases. Inner-val chooses CNN epoch + confidence; final CNN refit excludes every outer test fold. GT enters training and retrospective metrics only. No test-fold selection.', 'baseline': 'original R1a survivor masks unchanged outside ±band; no-rescue/identity always possible. References selected using same-case R0 mean scores only; never GT.'}
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2, default=lambda x: float(x)) + '\n')
    print(f"\n[OOF] R1a={agg['r1a_dice']:.5f}; B2={agg['b2_dice']:.5f}; Δ={agg['gain']:+.5f}; changed={agg['changed_components']}", flush=True)
    return summary

def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--cache-dir', type=Path, required=True)
    p.add_argument('--thresholds', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--inner-folds', type=int, default=2, help='number of held-out ORIGINAL training folds used for inner epoch/threshold selection (1..4)')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--eval-batch-size', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--weight-decay', type=float, default=1e-05)
    p.add_argument('--residual-penalty', type=float, default=0.002)
    p.add_argument('--residual-limit', type=float, default=3.0)
    p.add_argument('--width', type=int, default=12)
    p.add_argument('--band', type=float, default=0.02)
    p.add_argument('--max-refs', type=int, default=2)
    p.add_argument('--min-reference-margin', type=float, default=0.02, help='mean probability must be >= applicable R1a tau plus this margin')
    p.add_argument('--min-reference-voxels', type=int, default=100)
    p.add_argument('--reference-dropout', type=float, default=0.15, help='random reference masking during training only')
    p.add_argument('--reference-temperature', type=float, default=0.25)
    p.add_argument('--gamma-grid', default='0,0.25,0.5,1,1.5', help='min confidence in logit units for a sign-flipping CNN correction')
    p.add_argument('--max-harm-rate', type=float, default=0.1)
    p.add_argument('--harm-dice', type=float, default=0.01)
    p.add_argument('--min-inner-gain', type=float, default=0.0)
    p.add_argument('--r1a-eps', type=float, default=0.01, help='original R1a max TRAIN TP-volume fraction lost, for INNER TRAIN-only tau')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--expected-cases', type=int, default=233)
    p.add_argument('--expected-components', type=int, default=0, help='set actual hard-mask component count to enforce; 0 skips check')
    p.add_argument('--expected-r1a-dice', type=float, default=None, help='optional check against newly rerun hard-mask R1a')
    p.add_argument('--expected-dice-tol', type=float, default=0.001)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--surface-eval', action='store_true', help='rebuild native-grid R1a/B2 and score full patient ASSD/HD95 via refiner_common')
    p.add_argument('--save-predictions', action='store_true', help='with --surface-eval, save native-grid binary R1a/B2 masks for edited cases')
    p.add_argument('--max-save-cases', type=int, default=30, help='save this many changed cases (0=all)')
    p.add_argument('--results-run', type=Path)
    p.add_argument('--labels-dir', type=Path)
    return p
if __name__ == '__main__':
    run(parser().parse_args())
