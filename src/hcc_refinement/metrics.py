"""Metrics for native-grid binary tumor masks. No GT enters any decision logic.

Boundary distances: prefer the DeepMind `surface-distance` package for area-weighted
surfel metrics. If unavailable, use a clearly-labelled area-weighted *boundary
voxel center* approximation with scipy EDT. HD95 = maximum of the two one-sided
area-weighted 95th percentiles; ASSD = pooled area-weighted symmetric mean.
"""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
try:
    from surface_distance import metrics as surface_metrics_library
except ImportError:
    surface_metrics_library = None

def dice_from_counts(tp: int, fp: int, gt: int) -> float:
    return float(2 * tp / (gt + tp + fp)) if gt + tp + fp else 1.0

def confusion(pred, gt, roi=None, spacing=None):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError('3D pred/GT shapes differ')
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(gt & ~pred))
    tn = int(np.count_nonzero(~pred & ~gt))
    g = tp + fn
    m = {'dice': dice_from_counts(tp, fp, g), 'tp_vox': tp, 'fp_vox': fp, 'fn_vox': fn, 'tn_vox': tn, 'gt_vox': g, 'pred_vox': tp + fp, 'voxel_precision': tp / (tp + fp) if tp + fp else 1.0 if g == 0 else 0.0, 'voxel_recall': tp / g if g else 1.0, 'voxel_FPR_full_image': fp / (fp + tn) if fp + tn else 0.0, 'voxel_specificity_full_image': tn / (fp + tn) if fp + tn else 1.0}
    if spacing is not None:
        vv = float(np.prod(spacing))
        m.update({'gt_volume_ml': g * vv / 1000, 'pred_volume_ml': (tp + fp) * vv / 1000, 'fp_volume_ml': fp * vv / 1000, 'fn_volume_ml': fn * vv / 1000, 'tp_volume_ml': tp * vv / 1000})
    if roi is not None:
        roi = np.asarray(roi, dtype=bool)
        if roi.shape != pred.shape:
            raise ValueError('ROI grid differs')
        roi = roi | gt
        neg = roi & ~gt
        den = int(np.count_nonzero(neg))
        fp_roi = int(np.count_nonzero(pred & neg))
        m['voxel_FPR_liver_ROI'] = fp_roi / den if den else float('nan')
        m['fp_vox_in_liver_ROI'] = fp_roi
        m['liver_ROI_negative_vox'] = den
    return m

def _nonempty_bbox_union(a, b, pad=2):
    located = ndi.find_objects((a | b).astype(np.uint8))
    if not located or located[0] is None:
        return tuple((slice(0, min(1, x)) for x in a.shape))
    bounds = located[0]
    lo = np.maximum(0, np.array([sl.start for sl in bounds]) - pad)
    hi = np.minimum(np.asarray(a.shape), np.array([sl.stop for sl in bounds]) + pad)
    return tuple((slice(int(i), int(j)) for i, j in zip(lo, hi)))

def _face_area_at_surface(mask, spacing):
    """Area of exposed axis-aligned voxel faces assigned to each surface voxel.

    Used only for fallback weight, not a substitute for true subvoxel surfels.
    """
    mask = np.asarray(mask, dtype=bool)
    pp = np.pad(mask, 1, mode='constant', constant_values=False)
    out = np.zeros(mask.shape, np.float32)
    for ax in range(3):
        face_area = float(np.prod([spacing[k] for k in range(3) if k != ax]))
        for direction in (-1, 1):
            idx = [slice(1, -1)] * 3
            idx[ax] = slice(0, -2) if direction == -1 else slice(2, None)
            missing = mask & ~pp[tuple(idx)]
            out += missing.astype(np.float32) * face_area
    return out

def _weighted_percentile(data, weights, pct):
    if not len(data):
        return float('nan')
    si = np.argsort(data)
    d = np.asarray(data)[si]
    w = np.asarray(weights)[si]
    total = float(w.sum())
    if total <= 0:
        return float('nan')
    return float(d[min(int(np.searchsorted(np.cumsum(w), pct * total, side='left')), len(d) - 1)])

def surface_metrics(pred, gt, spacing, tolerances=(2.0, 3.0), backend='auto'):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    spacing = np.asarray(spacing, dtype=float)
    if pred.ndim != 3 or pred.shape != gt.shape or spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError('surface_metrics requires matched 3D images and positive zyx spacing')
    if backend not in ('auto', 'scipy', 'surface-distance'):
        raise ValueError('unknown backend')
    empty_p = not np.any(pred)
    empty_g = not np.any(gt)
    base = {'hd95_mm': 0.0 if empty_g and empty_p else float('nan'), 'assd_mm': 0.0 if empty_g and empty_p else float('nan'), 'surface_distance_defined': int(not (empty_g or empty_p)), 'surface_method': 'empty_mask_convention'}
    for tol in tolerances:
        base[f"surface_dice_{(int(tol) if float(tol).is_integer() else str(tol).replace('.', 'p'))}mm"] = 1.0 if empty_g and empty_p else 0.0
    if empty_g or empty_p:
        return base
    sl = _nonempty_bbox_union(pred, gt, 2)
    p = pred[sl]
    g = gt[sl]
    if backend != 'scipy' and surface_metrics_library is not None:
        sd = surface_metrics_library.compute_surface_distances(g, p, spacing_mm=spacing)
        av = surface_metrics_library.compute_average_surface_distance(sd)
        base['assd_mm'] = float(np.mean(av))
        base['hd95_mm'] = float(surface_metrics_library.compute_robust_hausdorff(sd, 95))
        base['surface_method'] = 'surface-distance_area_weighted_surfels'
        for tol in tolerances:
            key = f"surface_dice_{(int(tol) if float(tol).is_integer() else str(tol).replace('.', 'p'))}mm"
            base[key] = float(surface_metrics_library.compute_surface_dice_at_tolerance(sd, float(tol)))
        return base
    if backend == 'surface-distance':
        raise ImportError('pip install surface-distance for exact area-weighted surfel metrics')
    structure = ndi.generate_binary_structure(3, 1)
    p = np.pad(p, 1)
    g = np.pad(g, 1)
    surf_p = p & ~ndi.binary_erosion(p, structure=structure, border_value=0)
    surf_g = g & ~ndi.binary_erosion(g, structure=structure, border_value=0)
    wp = _face_area_at_surface(p, spacing)[surf_p].astype(np.float64)
    wg = _face_area_at_surface(g, spacing)[surf_g].astype(np.float64)
    dp = ndi.distance_transform_edt(~surf_g, sampling=spacing)[surf_p]
    dg = ndi.distance_transform_edt(~surf_p, sampling=spacing)[surf_g]
    base['assd_mm'] = float((np.dot(dp, wp) + np.dot(dg, wg)) / (wp.sum() + wg.sum()))
    base['hd95_mm'] = max(_weighted_percentile(dp, wp, 0.95), _weighted_percentile(dg, wg, 0.95))
    base['surface_method'] = 'scipy_area_weighted_boundary_voxel_center_approximation'
    for tol in tolerances:
        key = f"surface_dice_{(int(tol) if float(tol).is_integer() else str(tol).replace('.', 'p'))}mm"
        base[key] = float((wp[dp <= tol].sum() + wg[dg <= tol].sum()) / (wp.sum() + wg.sum()))
    return base

def _overlaps(gtlab, ng, predlab, npred):
    gtcount = np.bincount(gtlab.ravel(), minlength=ng + 1)[1:].astype(np.int64)
    pc = np.bincount(predlab.ravel(), minlength=npred + 1)[1:].astype(np.int64)
    joint = np.zeros((ng, npred), np.int64)
    if ng and npred:
        idx = (gtlab > 0) & (predlab > 0)
        joint = np.bincount((gtlab[idx].astype(np.int64) - 1) * npred + (predlab[idx].astype(np.int64) - 1), minlength=ng * npred).reshape(ng, npred)
    return (gtcount, pc, joint)

def _assign(gt_sizes, p_sizes, overlap, min_iou):
    ng, npred = overlap.shape
    if not ng or not npred:
        return {}
    union = gt_sizes[:, None] + p_sizes[None, :] - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap, dtype=float), where=union > 0)
    acceptable = (overlap > 0) & (iou + 1e-12 >= min_iou)
    score = np.where(acceptable, iou, 0.0)
    r, c = linear_sum_assignment(-score)
    return {int(a): int(b) for a, b in zip(r, c) if acceptable[a, b]}

def lesion_metrics(pred, gt, spacing, connectivity=6, stage='', case_id='', patient_id='', fold=None, include_surface=True, backend='auto'):
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if connectivity not in (6, 26):
        raise ValueError('connectivity must be 6 or 26')
    structure = ndi.generate_binary_structure(3, 1 if connectivity == 6 else 3)
    gl, ng = ndi.label(gt, structure=structure)
    pl, npred = ndi.label(pred, structure=structure)
    gs, ps, overlap = _overlaps(gl, ng, pl, npred)
    map_any = _assign(gs, ps, overlap, min_iou=0.0)
    map_strict = _assign(gs, ps, overlap, min_iou=0.1)
    reverse = {j: i for i, j in map_any.items()}
    v = float(np.prod(spacing))
    gt_rows = []
    pred_rows = []
    ctx = {'case_id': case_id, 'patient_id': patient_id, 'outer_fold': fold, 'stage': stage}
    gboxes = ndi.find_objects(gl) if include_surface else []
    pboxes = ndi.find_objects(pl) if include_surface else []
    for i in range(ng):
        j = map_any.get(i)
        inter = int(overlap[i, j]) if j is not None else 0
        gcount = int(gs[i])
        pcount = int(ps[j]) if j is not None else 0
        dice_i = 2 * inter / (gcount + pcount) if j is not None else 0.0
        iou_i = inter / (gcount + pcount - inter) if j is not None else 0.0
        surf = {}
        if include_surface:
            gslic = gboxes[i]
            if j is None:
                sub_gt = gl[gslic] == i + 1
                sub_pred = np.zeros_like(sub_gt, dtype=bool)
            else:
                pslic = pboxes[j]
                region = tuple((slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(gslic, pslic)))
                sub_gt = gl[region] == i + 1
                sub_pred = pl[region] == j + 1
            surf = surface_metrics(sub_pred, sub_gt, spacing, backend=backend)
        gt_rows.append({**ctx, 'gt_lesion_id': i + 1, 'gt_vox': gcount, 'gt_volume_ml': gcount * v / 1000, 'matched_pred_lesion_id': j + 1 if j is not None else 0, 'pred_vox_matched': pcount, 'intersection_vox': inter, 'lesion_dice': dice_i, 'lesion_iou': iou_i, 'detected_any_overlap': int(j is not None), 'detected_iou_0p1': int(i in map_strict), 'gt_coverage': inter / gcount if gcount else 0.0, **surf})
    for j in range(npred):
        i = reverse.get(j)
        overlap_vox = int(overlap[:, j].sum())
        pred_rows.append({**ctx, 'pred_lesion_id': j + 1, 'pred_vox': int(ps[j]), 'pred_volume_ml': float(ps[j] * v / 1000), 'matched_gt_lesion_id': i + 1 if i is not None else 0, 'overlap_any_GT_vox': overlap_vox, 'zero_GT_overlap': int(overlap_vox == 0), 'unmatched_one_to_one': int(i is None)})
    tp = len(map_any)
    fn = ng - tp
    fp = npred - tp
    strict_tp = len(map_strict)
    out = {'n_GT_lesions': ng, 'n_pred_lesions': npred, 'lesion_TP_any_overlap': tp, 'lesion_FN_any_overlap': fn, 'lesion_FP_one_to_one': fp, 'lesion_FP_zero_GT_overlap': sum((x['zero_GT_overlap'] for x in pred_rows)), 'lesion_recall_any_overlap': tp / ng if ng else 1.0, 'lesion_precision_any_overlap': tp / npred if npred else 1.0 if ng == 0 else 0.0, 'lesion_F1_any_overlap': 2 * tp / (2 * tp + fn + fp) if tp + fn + fp else 1.0, 'lesion_TP_iou_0p1': strict_tp, 'lesion_recall_iou_0p1': strict_tp / ng if ng else 1.0, 'lesion_precision_iou_0p1': strict_tp / npred if npred else 1.0 if ng == 0 else 0.0, 'mean_GT_lesion_dice_including_misses': float(np.mean([x['lesion_dice'] for x in gt_rows])) if ng else float('nan')}
    return (out, gt_rows, pred_rows)

def fmean(rows, key):
    vals = np.array([float(r[key]) for r in rows if key in r], dtype=float)
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else float('nan')

def summary_stage(rows):
    if not rows:
        return {}
    lesgt = sum((int(r['n_GT_lesions']) for r in rows))
    lesp = sum((int(r['n_pred_lesions']) for r in rows))
    tp = sum((int(r['lesion_TP_any_overlap']) for r in rows))
    tp01 = sum((int(r['lesion_TP_iou_0p1']) for r in rows))
    out = {'n_cases': len(rows), 'mean_patient_dice': fmean(rows, 'dice'), 'median_patient_dice': float(np.median([r['dice'] for r in rows])), 'pooled_voxel_dice': dice_from_counts(sum((r['tp_vox'] for r in rows)), sum((r['fp_vox'] for r in rows)), sum((r['gt_vox'] for r in rows))), 'mean_surface_dice_2mm': fmean(rows, 'surface_dice_2mm'), 'mean_surface_dice_3mm': fmean(rows, 'surface_dice_3mm'), 'mean_hd95_mm_finite': fmean(rows, 'hd95_mm'), 'mean_assd_mm_finite': fmean(rows, 'assd_mm'), 'n_defined_surface_distance': sum((r['surface_distance_defined'] for r in rows)), 'n_undefined_surface_distance': sum((not r['surface_distance_defined'] for r in rows)), 'mean_voxel_FPR_full_image': fmean(rows, 'voxel_FPR_full_image'), 'mean_voxel_FPR_liver_ROI_if_supplied': fmean(rows, 'voxel_FPR_liver_ROI'), 'mean_FP_volume_ml': fmean(rows, 'fp_volume_ml'), 'mean_FP_zero_GT_overlap_components_per_case': fmean(rows, 'FP_original_component_zero_overlap'), 'mean_component_FP_retention_rate': fmean(rows, 'component_FP_retention_rate'), 'pooled_component_FP_retention_rate': sum((r['FP_original_component_zero_overlap'] for r in rows)) / sum((r['original_R0_FP_components'] for r in rows)) if sum((r['original_R0_FP_components'] for r in rows)) > 0 else float('nan'), 'mean_pred_lesions_per_case': lesp / len(rows), 'mean_GT_lesions_per_case': lesgt / len(rows), 'lesion_recall_micro_any_overlap': tp / lesgt if lesgt else 1.0, 'lesion_precision_micro_any_overlap': tp / lesp if lesp else 1.0 if lesgt == 0 else 0.0, 'lesion_recall_micro_iou_0p1': tp01 / lesgt if lesgt else 1.0, 'lesion_precision_micro_iou_0p1': tp01 / lesp if lesp else 1.0 if lesgt == 0 else 0.0, 'lesion_FP_unmatched_per_case': (lesp - tp) / len(rows), 'lesion_FP_zero_GT_overlap_per_case': sum((r['lesion_FP_zero_GT_overlap'] for r in rows)) / len(rows), 'mean_GT_lesion_dice': float(np.mean([r['lesion_dice'] for row in rows for r in row.get('_GT_lesion_rows', [])])) if any(('_GT_lesion_rows' in r for r in rows)) else float('nan')}
    return out
