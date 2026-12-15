"""Reconstruct frozen out-of-fold decisions and report segmentation metrics. Optional score verification reruns the shared CNN."""
from __future__ import annotations
import argparse, csv, json, math, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from ..metrics import confusion, surface_metrics, lesion_metrics, summary_stage, fmean, dice_from_counts

def csv_load(path, required):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline='') as f:
        rd = csv.DictReader(f)
        missing = set(required) - set(rd.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(rd)

def csv_save(path, rows, cols=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if cols is None:
        cols = list(dict.fromkeys((k for row in rows for k in row)))
    with path.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)

def check_float(a, b, tol=1e-05, msg='values'):
    if not np.isfinite(float(a)) or abs(float(a) - float(b)) > tol:
        raise ValueError(f'{msg}: {a} vs {b}, tol={tol}')

def read_catalog(args):
    path = Path(args.b2_dir)
    b2 = csv_load(path / 'oof_per_component.csv', ['case_id', 'patient_id', 'outer_fold', 'cc_id', 'original_mean_prob', 'tau', 'near_band', 'R1a_keep', 'B2_keep', 'flipped', 'B2_score'])
    case_rows = csv_load(path / 'oof_per_case.csv', ['case_id', 'patient_id', 'outer_fold', 'r1a_dice', 'b2_dice', 'r1a_tp', 'r1a_fp', 'b2_tp', 'b2_fp', 'gt_vox'])
    fold_rows = csv_load(path / 'fold_results.csv', ['outer_fold', 'tau_original', 'flip_gamma', 'selected_epoch', 'b2_dice', 'r1a_dice'])
    taus = {int(r['outer_fold']): float(r['tau_star']) for r in csv_load(args.thresholds, ['outer_fold', 'tau_star'])}
    folds = {int(r['outer_fold']): r for r in fold_rows}
    if len(folds) != len(fold_rows) or set(folds) != set(taus):
        raise ValueError('folds or tau duplicates/mismatch')
    mapping = {}
    case_meta = {}
    patients = {}
    for r in case_rows:
        cid = r['case_id']
        fold = int(r['outer_fold'])
        pid = str(r['patient_id'])
        if cid in case_meta:
            raise ValueError(f'duplicate case {cid}')
        if fold not in folds:
            raise ValueError(f'{cid}: unexpected fold {fold}')
        if pid in patients and patients[pid] != fold:
            raise ValueError(f'patient {pid} in different folds')
        patients[pid] = fold
        case_meta[cid] = r
    for r in b2:
        cid = r['case_id']
        fold = int(r['outer_fold'])
        i = int(r['cc_id'])
        key = (cid, i)
        if key in mapping:
            raise ValueError(f'duplicate component {key}')
        if cid not in case_meta or fold != int(case_meta[cid]['outer_fold']):
            raise ValueError(f'{cid}: fold/case mismatch')
        if str(r['patient_id']) != str(case_meta[cid]['patient_id']):
            raise ValueError(f'{cid}: patient mismatch')
        check_float(r['tau'], taus[fold], 1e-05, f'{cid}: R1a tau')
        check_float(folds[fold]['tau_original'], taus[fold], 1e-05, f'{cid}: fold tau')
        mean = float(r['original_mean_prob'])
        band = args.band
        rk = int(r['R1a_keep'])
        bk = int(r['B2_keep'])
        eligible = int(r['near_band'])
        flip = int(r['flipped'])
        if rk != int(mean >= taus[fold]) or eligible != int(abs(mean - taus[fold]) <= band + 1e-10):
            raise ValueError(f'{key}: R1a keep/band mismatch; wrong B2 CSV?')
        if bk not in (0, 1) or rk not in (0, 1) or flip != int(bk != rk) or (flip and (not eligible)):
            raise ValueError(f'{key}: invalid B2 action or outside band')
        gamma = folds[fold]['flip_gamma']
        score = float(r['B2_score'])
        if str(gamma).lower() not in ('identity', 'inf', 'infinity'):
            g = float(gamma)
            predicted_flip = eligible and int(score >= 0) != rk and (abs(score) + 1e-06 >= g)
            if int(predicted_flip) != flip:
                raise ValueError(f'{key}: B2 action does not follow score/gamma={g} (score={score})')
        elif flip:
            raise ValueError(f'{key}: identity policy must not flip')
        mapping[key] = r
    if not case_meta or {r['case_id'] for r in b2} != set(case_meta):
        raise ValueError('component/case catalog missing cases')
    if args.expected_cases is not None and len(case_meta) != args.expected_cases:
        raise ValueError('wrong case count')
    if args.expected_components is not None and len(mapping) != args.expected_components:
        raise ValueError('wrong component count')
    return (mapping, case_meta, folds, taus)

def _file_by_case(root, cid, suffixes):
    root = Path(root)
    for suffix in suffixes:
        p = root / (cid + suffix)
        if p.is_file():
            return p
    raise FileNotFoundError(f'Cannot find {cid} under {root} with suffixes {suffixes}')

def _same_grid(a, b):
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=0.0001, rtol=0) and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-05, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-05, rtol=0)

def load_case_native(cid, prediction, args, rc, sitk, actions):
    npz, nii, fold = prediction
    rows, lab, gt, sp, vv = rc.process_case(cid, npz, nii, fold, args.labels_dir, features=False)
    lab = np.asarray(lab)
    gt = np.asarray(gt, dtype=bool)
    sp = np.asarray(sp, dtype=float)
    if lab.ndim != 3 or lab.shape != gt.shape or sp.shape != (3,) or np.any(sp <= 0):
        raise ValueError(f'{cid}: bad native-grid arrays or spacing')
    gt_im = sitk.ReadImage(str(_file_by_case(args.labels_dir, cid, ('.nii.gz', '.nii'))))
    if tuple(reversed(gt_im.GetSize())) != lab.shape:
        raise ValueError(f'{cid}: GT NIfTI shape does not match native lab')
    raw_gt = np.asarray(sitk.GetArrayFromImage(gt_im))
    gt_candidates = [raw_gt > 0, raw_gt == 1, raw_gt == 2]
    if not any((np.array_equal(x, gt) for x in gt_candidates)):
        raise ValueError(f'{cid}: rc tumor GT does not match NIfTI nonzero/label1/label2; abort')
    _, prob = rc.load_probs(npz, nii, gt_im)
    prob = np.asarray(prob, dtype=np.float32)
    if prob.shape != lab.shape:
        raise ValueError(f'{cid}: probability spatial shape differs from original nnU-Net label map')
    exported = rc.load_exported_tumor_mask(nii, gt_im)
    if not np.array_equal(exported, lab > 0):
        raise ValueError(f'{cid}: original nnU-Net hard mask and component foreground differ')
    cids = {int(i) for i in np.unique(lab) if i > 0}
    src = {int(r['cc_id']): r for r in rows}
    if cids != set(src) or cids != set(actions):
        raise ValueError(f'{cid}: frozen B2 component IDs incompatible with native voxels')
    for i in cids:
        score = float(np.mean(prob[lab == i], dtype=np.float64))
        check_float(score, src[i]['mean_prob'], args.score_tol, f'{cid}/cc{i}: rc mean')
        check_float(score, actions[i]['original_mean_prob'], args.score_tol, f'{cid}/cc{i}: B2 mean')
        if 'component_tp_GT_EVAL_ONLY' in actions[i] and actions[i]['component_tp_GT_EVAL_ONLY'] != '':
            gt_tp = int(np.count_nonzero((lab == i) & gt))
            gt_fp = int(np.count_nonzero((lab == i) & ~gt))
            if (gt_tp, gt_fp) != (int(actions[i]['component_tp_GT_EVAL_ONLY']), int(actions[i]['component_fp_GT_EVAL_ONLY'])):
                raise ValueError(f'{cid}/cc{i}: B2 GT count mismatch, possible label/order mismatch')
    return (lab, gt, sp, gt_im, prob)

def create_masks(lab, actions):
    max_id = int(lab.max(initial=0))
    if max_id and set(actions) != set(range(1, max_id + 1)):
        raise ValueError('native CC IDs nonconsecutive')
    keep1 = np.zeros(max_id + 1, np.uint8)
    keep2 = np.zeros(max_id + 1, np.uint8)
    for cc, r in actions.items():
        keep1[cc] = int(r['R1a_keep'])
        keep2[cc] = int(r['B2_keep'])
    return (keep1[lab].astype(bool), keep2[lab].astype(bool))

def save_mask(path, mask, ref, sitk):
    m = sitk.GetImageFromArray(mask.astype(np.uint8))
    m.CopyInformation(ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(m, str(path), useCompression=True)

def save_filtered_prob(path, prob, lab, selected, ref, sitk):
    """Masked tumor confidence for visualization, NOT a hard-mask-equivalent map.

    Original nnU-Net argmax-class tumor voxels can have tumor p<0.5.
    The authoritative binary output is the separately exported mask.
    """
    retained = np.where(selected, np.asarray(prob, dtype=np.float32), 0.0)
    m = sitk.GetImageFromArray(retained)
    m.CopyInformation(ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(m, str(path), useCompression=True)

def verify_checkpoint_meta(args, folds, taus):
    if not args.verify_checkpoints and (not args.verify_model_scores):
        return
    import torch
    for k, record in sorted(folds.items()):
        ck = Path(args.b2_dir) / 'models' / f'outer_{k}.pt'
        if not ck.is_file():
            if args.verify_model_scores or str(record['flip_gamma']).lower() not in ('identity', 'inf', 'infinity'):
                raise FileNotFoundError(f'fold {k} chose nonidentity but saved checkpoint is missing: {ck}')
            print(f'[checkpoint] fold{k}: no checkpoint (identity policy)', flush=True)
            continue
        data = torch.load(ck, map_location='cpu', weights_only=True)
        if int(data['fold']) != k:
            raise ValueError(f'{ck}: fold metadata mismatch')
        check_float(data['tau'], taus[k], 1e-05, f'{ck}: tau')
        check_float(data['band'], args.band, 1e-06, f'{ck}: band')
        if str(record['selected_epoch']).strip():
            if int(data['epochs']) != int(record['selected_epoch']):
                raise ValueError(f'{ck}: selected epoch mismatch')
        print(f"[checkpoint] fold{k}: epoch={data['epochs']}, tau={data['tau']}, band={data['band']} verified")

def verify_model_scores(args, mapping, folds, taus):
    if not args.verify_model_scores:
        return
    if not args.cache_dir:
        raise ValueError('--verify-model-scores needs --cache-dir')
    import torch
    from . import train as mod
    rows, _, _ = mod.load_index(Path(args.cache_dir))
    cfg = json.loads((Path(args.cache_dir) / 'config.json').read_text())
    device = torch.device(args.model_device)
    for k, fold in sorted(folds.items()):
        if str(fold['flip_gamma']).lower() in ('identity', 'inf', 'infinity'):
            print(f'[checkpoint score] fold{k}: identity policy; no model inference required')
            continue
        ck = Path(args.b2_dir) / 'models' / f'outer_{k}.pt'
        if not ck.is_file():
            raise FileNotFoundError(f'nonidentity fold missing checkpoint {ck}')
        data = torch.load(ck, map_location='cpu', weights_only=True)
        model = mod.ComponentReferenceResNet(int(data['width']), float(data['residual_limit']), float(data['reference_temperature'])).to(device)
        model.load_state_dict(data['model_state_dict'])
        rec = [r for r in rows if r['fold'] == k]
        dset = mod.PatchData(rec, taus[k], None, int(cfg['max_views']), False, max_refs=int(data['max_refs']), min_reference_margin=float(data['min_reference_margin']), min_reference_voxels=int(data['min_reference_voxels']), ref_dropout=0.0)
        opt = argparse.Namespace(eval_batch_size=args.eval_batch_size, batch_size=args.eval_batch_size, num_workers=0, device=args.model_device)
        scores = mod.infer(model, dset, opt, device)
        for key, s in scores.items():
            check_float(s, mapping[key]['B2_score'], args.model_score_tol, f'checkpoint score {key}')
        print(f'[checkpoint score] fold{k}: {len(scores)} inference scores agree with frozen CSV', flush=True)

def summary_aggregate(stage_rows, gt_rows, bootstrap=2000, seed=2026):
    allrows = [r for r in stage_rows if r['stage'] == 'R1a']
    b2rows = [r for r in stage_rows if r['stage'] == 'B2_reference']
    if not allrows or len(allrows) != len(b2rows):
        raise ValueError('missing R1a/B2 rows')
    by_case = {r['case_id']: r for r in allrows}
    other = {r['case_id']: r for r in b2rows}
    if set(by_case) != set(other):
        raise ValueError('stage mismatched cases')
    bypat = defaultdict(list)
    for r in stage_rows:
        bypat[r['patient_id'], r['stage']].append(r)
    patients = sorted({r['patient_id'] for r in stage_rows})
    patient_rows = []
    stage_names = ('R0', 'R1a', 'B2_reference') if any((r['stage'] == 'R0' for r in stage_rows)) else ('R1a', 'B2_reference')
    for pid in patients:
        for stage in stage_names:
            rr = bypat[pid, stage]
            if not rr:
                raise ValueError(f'patient {pid} missing stage {stage}')
            tp = sum((r['tp_vox'] for r in rr))
            fp = sum((r['fp_vox'] for r in rr))
            g = sum((r['gt_vox'] for r in rr))
            patient_rows.append({'patient_id': pid, 'outer_fold': rr[0]['outer_fold'], 'stage': stage, 'n_cases': len(rr), 'dice': dice_from_counts(tp, fp, g), 'tp_vox': tp, 'fp_vox': fp, 'gt_vox': g, 'mean_surface_dice_2mm': fmean(rr, 'surface_dice_2mm'), 'mean_surface_dice_3mm': fmean(rr, 'surface_dice_3mm')})
    lookup = {(r['patient_id'], r['stage']): r for r in patient_rows}
    paired = []
    for pid in patients:
        a = lookup[pid, 'R1a']
        b = lookup[pid, 'B2_reference']
        paired.append({'patient_id': pid, 'outer_fold': a['outer_fold'], 'r1a_dice': a['dice'], 'b2_dice': b['dice'], 'delta_dice': b['dice'] - a['dice'], 'r1a_surface_dice_2mm': a['mean_surface_dice_2mm'], 'b2_surface_dice_2mm': b['mean_surface_dice_2mm'], 'delta_surface_dice_2mm': b['mean_surface_dice_2mm'] - a['mean_surface_dice_2mm'], 'r1a_surface_dice_3mm': a['mean_surface_dice_3mm'], 'b2_surface_dice_3mm': b['mean_surface_dice_3mm'], 'delta_surface_dice_3mm': b['mean_surface_dice_3mm'] - a['mean_surface_dice_3mm'], 'r1a_fp_vox': a['fp_vox'], 'b2_fp_vox': b['fp_vox']})
    ds = np.asarray([p['delta_dice'] for p in paired])
    rng = np.random.default_rng(seed)
    if bootstrap > 0:
        idx = rng.integers(0, len(ds), size=(bootstrap, len(ds)))
        means = ds[idx].mean(axis=1)
        ci = [float(x) for x in np.quantile(means, [0.025, 0.975])]
    else:
        ci = None
    stages = {s: summary_stage([r for r in stage_rows if r['stage'] == s]) for s in stage_names}
    for s in stages:
        sub = [p for p in patient_rows if p['stage'] == s]
        stages[s]['mean_patient_dice'] = float(np.mean([r['dice'] for r in sub]))
        gtles = [r['lesion_dice'] for r in gt_rows if r['stage'] == s]
        stages[s]['mean_GT_lesion_dice'] = float(np.mean(gtles)) if gtles else float('nan')
    fold_metrics = []
    for k in sorted({r['outer_fold'] for r in paired}):
        sub = [r for r in paired if r['outer_fold'] == k]
        fold_metrics.append({'outer_fold': k, 'n_patients': len(sub), 'r1a_dice': float(np.mean([r['r1a_dice'] for r in sub])), 'b2_dice': float(np.mean([r['b2_dice'] for r in sub])), 'gain': float(np.mean([r['delta_dice'] for r in sub]))})
    summ = {'method': 'Frozen original R1a + B2-Reference ±0.05, native-grid OOF evaluation', 'n_patients': len(patients), 'n_cases': len(allrows), 'stages': stages, 'paired': {'mean_patient_delta_dice': float(ds.mean()), 'bootstrap_95CI_delta_dice': ci, 'improved_patients': int((ds > 1e-10).sum()), 'worsened_patients': int((ds < -1e-10).sum()), 'unchanged_patients': int((np.abs(ds) <= 1e-10).sum())}, 'fold_metrics': fold_metrics, 'definitions': {'lesions': 'GT and prediction connected components (default 6 connectivity); one-to-one Hungarian IoU matching', 'lesion_recall_any_overlap': 'matched GT lesions / all GT lesions; any nonzero intersection', 'lesion_recall_iou_0p1': 'one-to-one matched GT lesions with IoU>=0.1 / all GT lesions', 'FP_component_zero_GT_overlap': 'retained original R0 components with zero GT overlap (independent of predicted lesion connectivity)', 'FP_lesion_unmatched': 'predicted connected components unmatched in one-to-one lesion assignment', 'voxel_FPR_full_image': 'FP voxels divided by all non-tumor voxels in CT grid; tiny because TN is large', 'voxel_FPR_liver_ROI': 'optional ROI-restricted FP / GT-negative ROI voxel count (requires liver ROI)', 'surface_dice_2mm_3mm': 'symmetric surface Dice at physical tolerances 2 and 3 mm; see surface backend', 'hd95': 'max of bidirectional 95th percentile surface distances, millimeters', 'assd': 'average symmetric surface distance, millimeters', 'surface_undefined': 'when exactly one mask is empty, HD95 and ASSD are NaN; both empty give 0 mm and surface Dice 1'}, 'caution': 'GT appears only in retrospective evaluation. Repeated OOF experimental development requires independent-cohort confirmation.'}
    return (summ, patient_rows, paired)

def save_figure_for_case(cid, gt_image, gt, r1a, b2, args, sitk):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    name = cid + '_0000'
    raw = _file_by_case(args.images_dir, name, ('.nii.gz', '.nii'))
    ct_image = sitk.ReadImage(str(raw))
    if not _same_grid(ct_image, gt_image):
        ct_image = sitk.Resample(ct_image, gt_image, sitk.Transform(), sitk.sitkLinear, -1024.0, sitk.sitkFloat32)
    img = np.asarray(sitk.GetArrayFromImage(ct_image), dtype=np.float32)
    if img.shape != gt.shape:
        raise ValueError(f'{cid}: CT not on GT grid')
    ch = r1a != b2
    counts = ch.sum(axis=(1, 2))
    if not np.any(counts):
        counts = (gt | r1a | b2).sum(axis=(1, 2))
    ranked = np.argsort(counts)[::-1]
    selected = []
    for z in ranked:
        if counts[z] <= 0:
            break
        if all((abs(int(z) - zz) >= max(2, int(round(4.0 / float(gt_image.GetSpacing()[2])))) for zz in selected)):
            selected.append(int(z))
        if len(selected) == args.fig_slices:
            break
    if not selected:
        selected = [int(gt.shape[0] // 2)]
    selected.sort()

    def draw(ax, z, base=None, edge=None, add=None, remove=None):
        sl = np.clip(img[z], args.hu_low, args.hu_high)
        ax.imshow(sl, cmap='gray', vmin=args.hu_low, vmax=args.hu_high, interpolation='nearest')

        def outline(mask, color, lw=1.2):
            x = mask[z]
            if x.any() and (not x.all()):
                ax.contour(x.astype(float), levels=[0.5], colors=[color], linewidths=lw)
        if base is not None:
            rgba = np.zeros((*sl.shape, 4), dtype=float)
            rgba[base[z]] = [0.1, 0.8, 0.95, 0.25]
            ax.imshow(rgba)
        if add is not None:
            rgba = np.zeros((*sl.shape, 4), dtype=float)
            rgba[add[z]] = [0.15, 0.95, 0.25, 0.55]
            rgba[remove[z]] = [1.0, 0.25, 0.2, 0.55]
            ax.imshow(rgba)
        outline(gt, '#f8fafc', 1.1)
        if edge is not None:
            outline(edge, '#f59e0b', 1.3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')
    fig, axs = plt.subplots(len(selected), 4, figsize=(15, 3.8 * len(selected)), squeeze=False, facecolor='#101820', constrained_layout=True)
    for row, z in enumerate(selected):
        for col in range(4):
            ax = axs[row, col]
            ax.set_facecolor('#101820')
            if col == 0:
                draw(ax, z)
            elif col == 1:
                draw(ax, z, base=r1a, edge=r1a)
            elif col == 2:
                draw(ax, z, base=b2, edge=b2)
            else:
                draw(ax, z, add=b2 & ~r1a, remove=r1a & ~b2)
            if row == 0:
                ax.set_title(('CT + GT', 'R1a (cyan fill)', 'B2-Reference (cyan fill)', 'B2 changes: green add / red remove')[col], color='white', fontsize=11)
            if col == 0:
                ax.set_ylabel(f'axial z={z}', color='white')
    fig.suptitle(f'{cid}  |  Original native CT grid  |  GT white contour', color='white', fontsize=13)
    dst = Path(args.out_dir) / 'overlays_png' / f'{cid}.png'
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=args.fig_dpi, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)

def run(args):
    mapping, case_meta, folds, taus = read_catalog(args)
    verify_checkpoint_meta(args, folds, taus)
    verify_model_scores(args, mapping, folds, taus)
    from .. import components as rc
    import SimpleITK as sitk
    for key in ('iter_oof', 'process_case', 'load_probs', 'load_exported_tumor_mask'):
        if not hasattr(rc, key):
            raise AttributeError(f'refiner_common lacks {key}')
    source = rc.iter_oof(args.results_run)
    if set(source) != set(case_meta):
        raise ValueError(f'OOF cases differ: missing={sorted(set(case_meta) - set(source))[:5]}, extra={sorted(set(source) - set(case_meta))[:5]}')
    rows_by_case = defaultdict(dict)
    for (cid, cc), r in mapping.items():
        rows_by_case[cid][cc] = r
    if args.mask_export not in ('all', 'changed', 'none'):
        raise ValueError('bad export mode')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    gt_lesions = []
    pred_lesions = []
    change_manifest = []
    for num, cid in enumerate(sorted(source), 1):
        npz, nii, fold = source[cid]
        meta = case_meta[cid]
        actions = rows_by_case[cid]
        if fold != int(meta['outer_fold']):
            raise ValueError(f'{cid}: OOF fold changed')
        lab, gt, spacing, gt_image, prob = load_case_native(cid, source[cid], args, rc, sitk, actions)
        r1a, b2 = create_masks(lab, actions)
        r0 = lab > 0
        case_metrics = {}
        stage_groups = {'R0': r0} if args.include_base else {}
        stage_groups.update({'R1a': r1a, 'B2_reference': b2})
        roi = None
        if args.liver_masks_dir:
            liver = sitk.ReadImage(str(_file_by_case(args.liver_masks_dir, cid, ('.nii.gz', '.nii'))))
            if not _same_grid(liver, gt_image):
                raise ValueError(f'{cid}: liver ROI must be on exact native grid')
            roi = sitk.GetArrayFromImage(liver) > 0
        for stage, mask in stage_groups.items():
            cm = confusion(mask, gt, roi, spacing)
            sm = surface_metrics(mask, gt, spacing, backend=args.surface_backend)
            lm, gtrows, predrows = lesion_metrics(mask, gt, spacing, connectivity=args.connectivity, stage=stage, case_id=cid, patient_id=meta['patient_id'], fold=fold, include_surface=not args.no_lesion_surface, backend=args.surface_backend)
            gt_lesions.extend(gtrows)
            pred_lesions.extend(predrows)
            keepkey = 'R1a_keep' if stage == 'R1a' else 'B2_keep'
            kept = list(actions) if stage == 'R0' else [cc for cc, r in actions.items() if int(r[keepkey])]
            orig_fp = sum((not np.any(gt[lab == cc]) for cc in kept))
            orig_fp_candidates = sum((not np.any(gt[lab == cc]) for cc in actions))
            m = {'case_id': cid, 'patient_id': meta['patient_id'], 'outer_fold': fold, 'stage': stage, 'spacing_z_mm': spacing[0], 'spacing_y_mm': spacing[1], 'spacing_x_mm': spacing[2], 'n_original_kept_components': len(kept), 'FP_original_component_zero_overlap': orig_fp, 'original_R0_FP_components': orig_fp_candidates, 'component_FP_retention_rate': orig_fp / orig_fp_candidates if orig_fp_candidates else float('nan'), **cm, **sm, **lm}
            metric_rows.append(m)
            case_metrics[stage] = m
            if stage == 'R0':
                continue
            pref = 'r1a' if stage == 'R1a' else 'b2'
            for nm in ('tp', 'fp', 'gt_vox'):
                key = pref + '_tp' if nm == 'tp' else pref + '_fp' if nm == 'fp' else nm
                expected = cm['tp_vox'] if nm == 'tp' else cm['fp_vox'] if nm == 'fp' else cm['gt_vox']
                if int(meta[key]) != expected:
                    raise ValueError(f'{cid}: GT TP/FP mismatch with saved B2 results for {stage} {nm}: {meta[key]} vs {expected}')
            check_float(cm['dice'], meta[pref + '_dice'], 1e-07, f'{cid} {stage} Dice')
        nflip = sum((int(r['flipped']) for r in actions.values()))
        delta = float(case_metrics['B2_reference']['dice'] - case_metrics['R1a']['dice'])
        change_manifest.append({'case_id': cid, 'patient_id': meta['patient_id'], 'outer_fold': fold, 'n_flips': nflip, 'n_rescued_components': sum((int(r['B2_keep']) > int(r['R1a_keep']) for r in actions.values())), 'n_removed_components': sum((int(r['B2_keep']) < int(r['R1a_keep']) for r in actions.values())), 'r1a_dice': case_metrics['R1a']['dice'], 'b2_dice': case_metrics['B2_reference']['dice'], 'delta_dice': delta, 'changed_vox': int(np.count_nonzero(r1a != b2))})
        if args.mask_export == 'all' or (args.mask_export == 'changed' and nflip):
            if args.include_base:
                save_mask(out / 'nifti_R0' / f'{cid}_R0.nii.gz', r0, gt_image, sitk)
            save_mask(out / 'nifti_R1a' / f'{cid}_R1a.nii.gz', r1a, gt_image, sitk)
            save_mask(out / 'nifti_B2_reference' / f'{cid}_B2_reference.nii.gz', b2, gt_image, sitk)
            if args.save_filtered_probability_maps:
                if args.include_base:
                    im = sitk.GetImageFromArray(np.asarray(prob, dtype=np.float32))
                    im.CopyInformation(gt_image)
                    dst = out / 'nifti_prob_R0' / f'{cid}_R0_tumor_prob.nii.gz'
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    sitk.WriteImage(im, str(dst), useCompression=True)
                save_filtered_prob(out / 'nifti_prob_R1a' / f'{cid}_R1a_tumor_prob.nii.gz', prob, lab, r1a, gt_image, sitk)
                save_filtered_prob(out / 'nifti_prob_B2_reference' / f'{cid}_B2_tumor_prob.nii.gz', prob, lab, b2, gt_image, sitk)
            if args.save_delta_masks:
                save_mask(out / 'nifti_B2_rescued_only' / f'{cid}_B2_rescued.nii.gz', b2 & ~r1a, gt_image, sitk)
                save_mask(out / 'nifti_B2_removed_only' / f'{cid}_B2_removed.nii.gz', r1a & ~b2, gt_image, sitk)
        if num % 20 == 0:
            print(f'[evaluate] {num}/{len(source)} verified', flush=True)
    summ, patient_rows, paired = summary_aggregate(metric_rows, gt_lesions, args.bootstrap, args.seed)
    summ['n_original_components'] = len(mapping)
    summ['n_B2_changed_components'] = sum((x['n_flips'] for x in change_manifest))
    summ['band'] = args.band
    summ['tau_by_fold'] = taus
    summ['surface_backend_requested'] = args.surface_backend
    summ['surface_method_used'] = dict(Counter((r['surface_method'] for r in metric_rows)))
    summ['component_connectivity'] = args.connectivity
    summ['mask_export'] = args.mask_export
    r1 = summ['stages']['R1a']['mean_patient_dice']
    b2 = summ['stages']['B2_reference']['mean_patient_dice']
    if args.include_base and args.expected_base_dice is not None:
        check_float(summ['stages']['R0']['mean_patient_dice'], args.expected_base_dice, args.expected_dice_tol, 'R0 regression')
    if args.expected_r1a_dice is not None:
        check_float(r1, args.expected_r1a_dice, args.expected_dice_tol, 'R1a regression')
    if args.expected_b2_dice is not None:
        check_float(b2, args.expected_b2_dice, args.expected_dice_tol, 'B2 regression')
    csv_save(out / 'per_case_metrics.csv', metric_rows)
    csv_save(out / 'per_patient_metrics.csv', patient_rows)
    csv_save(out / 'paired_patient_deltas.csv', paired)
    csv_save(out / 'per_GT_lesion_metrics.csv', gt_lesions, ['case_id', 'patient_id', 'outer_fold', 'stage', 'gt_lesion_id', 'gt_vox', 'gt_volume_ml', 'matched_pred_lesion_id', 'pred_vox_matched', 'intersection_vox', 'lesion_dice', 'lesion_iou', 'detected_any_overlap', 'detected_iou_0p1', 'gt_coverage', 'surface_dice_2mm', 'surface_dice_3mm', 'hd95_mm', 'assd_mm', 'surface_distance_defined', 'surface_method'])
    csv_save(out / 'per_pred_lesion_metrics.csv', pred_lesions, ['case_id', 'patient_id', 'outer_fold', 'stage', 'pred_lesion_id', 'pred_vox', 'pred_volume_ml', 'matched_gt_lesion_id', 'overlap_any_GT_vox', 'zero_GT_overlap', 'unmatched_one_to_one'])
    csv_save(out / 'change_manifest.csv', change_manifest)
    csv_save(out / 'per_fold_metrics.csv', summ['fold_metrics'])
    (out / 'summary.json').write_text(json.dumps(_json_clean(summ), indent=2, allow_nan=False) + '\n')
    if args.images_dir and args.max_fig_cases != 0:
        changed = sorted((x for x in change_manifest if x['n_flips']), key=lambda x: -abs(x['delta_dice']))
        top = changed[:args.max_fig_cases] if args.max_fig_cases > 0 else changed
        for ii, r in enumerate(top, 1):
            cid = r['case_id']
            lab, gt, _, im, _ = load_case_native(cid, source[cid], args, rc, sitk, rows_by_case[cid])
            r1a, b2 = create_masks(lab, rows_by_case[cid])
            save_figure_for_case(cid, im, gt, r1a, b2, args, sitk)
            print(f'[overlay] {ii}/{len(top)} {cid}', flush=True)
    final_r1a = summ['stages']['R1a']['mean_patient_dice']
    final_b2 = summ['stages']['B2_reference']['mean_patient_dice']
    r0txt = f"R0={summ['stages']['R0']['mean_patient_dice']:.6f}, " if args.include_base else ''
    print(f"[final] patients={len(paired)} {r0txt}R1a={final_r1a:.6f}, B2-reference={final_b2:.6f}, delta={final_b2 - final_r1a:+.6f}, flips={summ['n_B2_changed_components']}")
    print(f'[final] case/lesion/patient CSVs, summary and masks at {out}')
    return summ

def _json_clean(x):
    if isinstance(x, dict):
        return {str(k): _json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_clean(v) for v in x]
    if isinstance(x, np.generic):
        return _json_clean(x.item())
    if isinstance(x, float) and (not math.isfinite(x)):
        return None
    return x

def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--b2-dir', type=Path, required=True, help='Frozen ±0.05 B2-reference run directory containing OOF CSVs and models/')
    p.add_argument('--thresholds', type=Path, required=True, help='Original R1a fold tau CSV')
    p.add_argument('--results-run', type=Path, required=True, help='nnU-Net OOF results directory')
    p.add_argument('--labels-dir', type=Path, required=True, help='GT tumor NIfTI directory')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--band', type=float, default=0.05)
    p.add_argument('--images-dir', type=Path, help='raw imagesTr; if supplied, create CT overlay figures for changed cases')
    p.add_argument('--liver-masks-dir', type=Path, help='optional native-aligned binary liver ROI NIfTI directory')
    p.add_argument('--surface-backend', choices=['auto', 'surface-distance', 'scipy'], default='auto')
    p.add_argument('--no-lesion-surface', action='store_true', help='skip per-GT-lesion HD95/ASSD/surface Dice to speed up evaluation')
    p.add_argument('--connectivity', type=int, choices=[6, 26], default=6)
    p.add_argument('--mask-export', choices=['all', 'changed', 'none'], default='all')
    p.add_argument('--skip-base', dest='include_base', action='store_false', help='omit R0; default evaluates original nnU-Net mask as third stage')
    p.set_defaults(include_base=True)
    p.add_argument('--save-delta-masks', action='store_true')
    p.add_argument('--save-filtered-probability-maps', action='store_true', help='also export original continuous tumor probabilities with rejected foreground CCs set to zero; unaltered elsewhere')
    p.add_argument('--max-fig-cases', type=int, default=20, help='0=none; -1=all changed')
    p.add_argument('--fig-slices', type=int, default=3)
    p.add_argument('--fig-dpi', type=int, default=160)
    p.add_argument('--hu-low', type=float, default=-100.0)
    p.add_argument('--hu-high', type=float, default=250.0)
    p.add_argument('--verify-checkpoints', action='store_true', help='read saved fold-model metadata and verify tau/band/epoch')
    p.add_argument('--verify-model-scores', action='store_true', help='run saved CNNs and compare exact OOF scores; requires cache + model script, no training')
    p.add_argument('--cache-dir', type=Path, help='original b2_base_cache used during training (score verification only)')
    p.add_argument('--model-device', default='cpu')
    p.add_argument('--model-score-tol', type=float, default=0.0003)
    p.add_argument('--eval-batch-size', type=int, default=2)
    p.add_argument('--score-tol', type=float, default=0.003)
    p.add_argument('--expected-cases', type=int, default=233)
    p.add_argument('--expected-components', type=int, default=0, help='use count from new hard-mask run; 0 disables count check')
    p.add_argument('--expected-base-dice', type=float, default=0.7536089444431215)
    p.add_argument('--expected-r1a-dice', type=float, default=None)
    p.add_argument('--expected-b2-dice', type=float, default=None)
    p.add_argument('--expected-dice-tol', type=float, default=0.0003)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--seed', type=int, default=2026)
    return p
if __name__ == '__main__':
    run(parser().parse_args())
