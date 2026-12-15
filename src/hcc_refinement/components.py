"""Component features and native-grid alignment for exported nnU-Net masks. Components use 26-connectivity and tumor label 2. Ground-truth features are restricted to research preparation and evaluation."""
import glob
import json
import math
import re
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
BACKGROUND_IDX = 0
LIVER_IDX = 1
TUMOR_IDX = 2
THR = 0.5
DETECT_IOU = 0.1
STRUCT = np.ones((3, 3, 3), int)
PROB_KEYS = ('probabilities',)
_RNG = np.random.RandomState(0)
FEATURES_GEOMETRY = ['vol_mm3', 'n_vox', 'longest_axis_mm', 'surface_area_mm2', 'sphericity', 'elongation', 'bbox_x_mm', 'bbox_y_mm', 'bbox_z_mm']
FEATURES_POSITION = ['centroid_x', 'centroid_y', 'centroid_z', 'dist_to_liver_surface_mm', 'frac_inside_liver', 'dist_to_nearest_other_cc_mm']
FEATURES_RANK = ['n_cc_in_case', 'cc_rank_by_mean_prob_in_case', 'cc_rank_by_vol_in_case']
FEATURES_PROB = ['mean_prob', 'max_prob', 'prob_p10', 'prob_p50', 'prob_p90', 'prob_mass', 'prob_std']
BLOCK_B = ['is_fp', 'best_iou', 'n_matching_gt_cc', 'matched_gt_lesion_id', 'dist_to_nearest_gt_mm', 'tp_vox_mm3', 'fp_vox_mm3']

def dice_bool(a, b):
    s = a.sum() + b.sum()
    return float(2.0 * (a & b).sum() / s) if s else float('nan')

def _bbox_slices(mask, margin_vox, shape):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    if np.isscalar(margin_vox):
        margin_vox = (margin_vox, margin_vox, margin_vox)
    lo = idx.min(0)
    hi = idx.max(0) + 1
    return tuple((slice(max(0, lo[a] - margin_vox[a]), min(shape[a], hi[a] + margin_vox[a])) for a in range(3)))

def long_axis_hull_mm(mask, spacing_zyx):
    """Convex-hull max caliper (world mm)."""
    idx = np.argwhere(mask)
    if len(idx) < 2:
        return 0.0
    pts = idx * np.asarray(spacing_zyx)[None, :]
    try:
        from scipy.spatial import ConvexHull
        if len(pts) > 4:
            pts = pts[ConvexHull(pts).vertices]
    except Exception:
        pass
    if len(pts) > 2000:
        pts = pts[_RNG.choice(len(pts), 2000, replace=False)]
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d2.max()))

def surface_area_mm2(mask, spacing_zyx):
    """Surface area in mm^2. Marching cubes if scikit-image is present, else the
    exact voxel-face count (staircase, overestimates but is consistent)."""
    if mask.sum() == 0:
        return 0.0
    sl = _bbox_slices(mask, 1, mask.shape)
    sub = mask[sl]
    try:
        from skimage import measure
        verts, faces, _, _ = measure.marching_cubes(np.pad(sub, 1).astype(np.uint8), level=0.5, spacing=tuple(spacing_zyx))
        return float(measure.mesh_surface_area(verts, faces))
    except Exception:
        pass
    sz, sy, sx = spacing_zyx
    ax_area = (sy * sx, sz * sx, sz * sy)
    m = np.pad(sub, 1)
    total = 0.0
    for ax in range(3):
        s1 = [slice(None)] * 3
        s2 = [slice(None)] * 3
        s1[ax] = slice(1, None)
        s2[ax] = slice(None, -1)
        total += np.logical_xor(m[tuple(s1)], m[tuple(s2)]).sum() * ax_area[ax]
    return float(total)

def sphericity(vol_mm3, area_mm2):
    if area_mm2 <= 0 or vol_mm3 <= 0:
        return float('nan')
    return float(math.pi ** (1.0 / 3.0) * (6.0 * vol_mm3) ** (2.0 / 3.0) / area_mm2)

def elongation(mask, spacing_zyx):
    """PyRadiomics-style elongation = sqrt(lambda2 / lambda1) of the physical-coordinate
    covariance (1 = isotropic in-plane extent, -> 0 = needle)."""
    idx = np.argwhere(mask).astype(float)
    if len(idx) < 2:
        return float('nan')
    pts = idx * np.asarray(spacing_zyx)[None, :]
    pts -= pts.mean(0)
    ev = np.sort(np.clip(np.linalg.eigvalsh(np.cov(pts.T)), 0, None))[::-1]
    return float(math.sqrt(ev[1] / ev[0])) if ev[0] > 0 else float('nan')

def surface_distances(a, b, spacing_zyx):
    if a.sum() == 0 or b.sum() == 0:
        return (None, None)
    sl = _bbox_slices(a | b, 1, a.shape)
    a, b = (a[sl], b[sl])
    a_surf = a ^ ndi.binary_erosion(a, STRUCT)
    b_surf = b ^ ndi.binary_erosion(b, STRUCT)
    dt_b = ndi.distance_transform_edt(~b_surf, sampling=spacing_zyx)
    dt_a = ndi.distance_transform_edt(~a_surf, sampling=spacing_zyx)
    return (dt_b[a_surf], dt_a[b_surf])

def hd95_assd(a, b, spacing_zyx):
    da, db = surface_distances(a, b, spacing_zyx)
    if da is None or len(da) == 0 or len(db) == 0:
        return (float('nan'), float('nan'))
    alld = np.concatenate([da, db])
    hd95 = float(np.percentile(alld, 95))
    assd = float((da.sum() + db.sum()) / (len(da) + len(db)))
    return (hd95, assd)

def patient_id_from_case(cid):
    parts = cid.split('_')
    return parts[1] if len(parts) >= 3 else cid

def phase_from_case(cid):
    parts = cid.split('_')
    return parts[-1] if len(parts) >= 3 else ''

def iter_oof(results_run):
    """Map case_id -> (npz_path, nii_path_or_None, fold) from fold_*/validation/*.npz."""
    out = {}
    for npz in sorted(glob.glob(str(Path(results_run) / 'fold_*' / 'validation' / '*.npz'))):
        p = Path(npz)
        cid = p.name[:-4]
        m = re.search('fold_(\\d+)', str(p))
        fold = int(m.group(1)) if m else -1
        nii = p.with_suffix('.nii.gz')
        if not nii.exists():
            nii = p.parent / f'{cid}.nii.gz'
        out[cid] = (p, nii if nii.exists() else None, fold)
    return out

def _to_grid(arr_zyx, ref_img, gt_img):
    """Wrap a (z,y,x) channel in ref_img's geometry and resample onto gt_img's grid."""
    im = sitk.GetImageFromArray(np.ascontiguousarray(arr_zyx.astype(np.float32)))
    im.CopyInformation(ref_img)
    rs = sitk.Resample(im, gt_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(rs)

def load_probs(npz_path, nii_path, gt_img):
    """Return (prob_liver, prob_tumor) as float arrays on the GT grid (z,y,x)."""
    with np.load(npz_path, allow_pickle=False) as d:
        key = next((k for k in PROB_KEYS if k in d), d.files[0])
        p = d[key]
    if p.ndim != 4:
        raise ValueError(f'{npz_path}: expected 4D probabilities, got {p.shape}')
    liver, tumor = (p[LIVER_IDX], p[TUMOR_IDX])
    ref_img = sitk.ReadImage(str(nii_path)) if nii_path else gt_img
    ref_shape = tuple(ref_img.GetSize()[::-1])

    def fix(a):
        if a.shape == ref_shape:
            return a
        if a.shape == ref_shape[::-1]:
            return np.transpose(a, (2, 1, 0))
        return None
    fl, ft = (fix(liver), fix(tumor))
    if ft is None:
        gshape = tuple(gt_img.GetSize()[::-1])
        if tumor.shape == gshape:
            return (liver.astype(np.float32), tumor.astype(np.float32))
        if tumor.shape == gshape[::-1]:
            return (np.transpose(liver, (2, 1, 0)).astype(np.float32), np.transpose(tumor, (2, 1, 0)).astype(np.float32))
        raise ValueError(f'{npz_path}: cannot align prob shape {tumor.shape} to ref {ref_shape} or gt {gshape}')
    return (_to_grid(fl, ref_img, gt_img), _to_grid(ft, ref_img, gt_img))

def same_sitk_grid(a, b):
    """Compare full physical grids, not just voxel array shapes."""
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-05, rtol=0) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=0.0001, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-05, rtol=0)

def load_exported_tumor_mask(nii_path, gt_img):
    """Authoritative original nnU-Net hard segmentation (label 2) on GT grid.

    Same mask definition and connectivity as failure_analysis.py. The original
    segmentation is used directly when physical grids match. If a resample is
    necessary, use nearest-neighbor interpolation only (never probability
    thresholding or linear interpolation of labels).
    """
    if nii_path is None:
        raise FileNotFoundError('Original nnU-Net validation .nii.gz is required')
    pred_img = sitk.ReadImage(str(nii_path))
    if not same_sitk_grid(pred_img, gt_img):
        pred_img = sitk.Resample(pred_img, gt_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, pred_img.GetPixelID())
    pred = sitk.GetArrayFromImage(pred_img)
    if pred.shape != tuple(reversed(gt_img.GetSize())):
        raise ValueError(f'prediction/GT shape mismatch after alignment: {pred.shape}')
    return pred == TUMOR_IDX

def process_case(cid, npz_path, nii_path, fold, labels_dir, features=True, thr=THR):
    """
    Returns (rows, lab, gt_tumor, spacing_zyx, voxvol).

    rows  : list of per-component dicts.
            features=True  -> full Block-A + Block-B schema (dataset build).
            features=False -> light rows (identity + mean_prob + Block-B volumes),
                              enough to re-derive masks and the sweep objective.
    lab   : int label map of predicted tumor components on the GT grid (cc_id = value).
    """
    gt_img = sitk.ReadImage(str(Path(labels_dir) / f'{cid}.nii.gz'))
    gt = sitk.GetArrayFromImage(gt_img)
    sx, sy, sz = gt_img.GetSpacing()
    spacing_zyx = (sz, sy, sx)
    voxvol = sx * sy * sz
    if not np.isclose(float(thr), float(THR), atol=1e-12):
        raise ValueError('--thr no longer changes component construction; use default 0.5')
    tumor_mask = load_exported_tumor_mask(nii_path, gt_img)
    prob_liver, prob_tumor = load_probs(npz_path, nii_path, gt_img)
    if prob_tumor.shape != tumor_mask.shape:
        raise ValueError(f'{cid}: probability grid does not match exported segmentation')
    lab, n = ndi.label(tumor_mask, STRUCT)
    gt_tumor = gt == TUMOR_IDX
    gt_lab, _ = ndi.label(gt_tumor, STRUCT)
    gt_dt = ndi.distance_transform_edt(~gt_tumor, sampling=spacing_zyx) if gt_tumor.any() else None
    sdf = None
    liver_env = None
    union_sl = None
    if features and n > 0:
        liver_env = prob_liver + prob_tumor >= 0.5
        if liver_env.any():
            inside = ndi.distance_transform_edt(liver_env, sampling=spacing_zyx)
            outside = ndi.distance_transform_edt(~liver_env, sampling=spacing_zyx)
            sdf = (inside - outside).astype(np.float32)
        else:
            sdf = np.full(gt.shape, -np.inf, np.float32)
        union_sl = _bbox_slices(lab > 0, 2, lab.shape)
    pid = patient_id_from_case(cid)
    phase = phase_from_case(cid)
    rows = []
    for i in range(1, n + 1):
        pc = lab == i
        nvox = int(pc.sum())
        vol = nvox * voxvol
        pin = prob_tumor[pc]
        over_ids = [g for g in np.unique(gt_lab[pc]) if g != 0]
        is_fp = len(over_ids) == 0
        tp_vox = int((pc & gt_tumor).sum())
        fp_vox = nvox - tp_vox
        best_iou = 0.0
        matched = ''
        for g in over_ids:
            gl = gt_lab == g
            u = int((pc | gl).sum())
            iou = int((pc & gl).sum()) / u if u else 0.0
            if iou > best_iou:
                best_iou, matched = (iou, g)
        dnear = 0.0 if not is_fp else float(gt_dt[pc].min()) if gt_dt is not None else float('nan')
        row = {'case_id': cid, 'patient_id': pid, 'phase': phase, 'fold': fold, 'cc_id': i, 'n_vox': nvox, 'vol_mm3': vol, 'mean_prob': float(pin.mean()), 'max_prob': float(pin.max()), 'prob_p10': float(np.percentile(pin, 10)), 'prob_p50': float(np.percentile(pin, 50)), 'prob_p90': float(np.percentile(pin, 90)), 'prob_mass': float(pin.sum() * voxvol), 'prob_std': float(pin.std()), 'is_fp': int(is_fp), 'best_iou': round(best_iou, 4), 'n_matching_gt_cc': len(over_ids), 'matched_gt_lesion_id': matched, 'dist_to_nearest_gt_mm': dnear, 'tp_vox_mm3': tp_vox * voxvol, 'fp_vox_mm3': fp_vox * voxvol}
        if features:
            area = surface_area_mm2(pc, spacing_zyx)
            cen = ndi.center_of_mass(pc)
            wx, wy, wz = gt_img.TransformContinuousIndexToPhysicalPoint((float(cen[2]), float(cen[1]), float(cen[0])))
            idx = np.argwhere(pc)
            ext = idx.max(0) - idx.min(0) + 1
            if n > 1 and union_sl is not None:
                others = (lab[union_sl] > 0) & (lab[union_sl] != i)
                if others.any():
                    dt = ndi.distance_transform_edt(~others, sampling=spacing_zyx)
                    d_other = float(dt[lab[union_sl] == i].min())
                else:
                    d_other = float('nan')
            else:
                d_other = float('nan')
            row.update({'longest_axis_mm': long_axis_hull_mm(pc, spacing_zyx), 'surface_area_mm2': area, 'sphericity': sphericity(vol, area), 'elongation': elongation(pc, spacing_zyx), 'bbox_z_mm': float(ext[0] * sz), 'bbox_y_mm': float(ext[1] * sy), 'bbox_x_mm': float(ext[2] * sx), 'centroid_x': float(wx), 'centroid_y': float(wy), 'centroid_z': float(wz), 'dist_to_liver_surface_mm': float(sdf[pc].mean()) if sdf is not None else float('nan'), 'frac_inside_liver': float(liver_env[pc].mean()) if liver_env is not None else float('nan'), 'dist_to_nearest_other_cc_mm': d_other})
        rows.append(row)
    if features and rows:
        order_p = sorted(range(len(rows)), key=lambda j: rows[j]['mean_prob'], reverse=True)
        order_v = sorted(range(len(rows)), key=lambda j: rows[j]['vol_mm3'], reverse=True)
        rank_p = {j: r + 1 for r, j in enumerate(order_p)}
        rank_v = {j: r + 1 for r, j in enumerate(order_v)}
        for j, row in enumerate(rows):
            row['n_cc_in_case'] = n
            row['cc_rank_by_mean_prob_in_case'] = rank_p[j]
            row['cc_rank_by_vol_in_case'] = rank_v[j]
    return (rows, lab, gt_tumor, spacing_zyx, voxvol)

def case_metrics(lab, gt_tumor, spacing_zyx, voxvol, isfp_by_cc, kept_ids):
    """kept_ids : iterable of cc_id kept in the refined mask. isfp_by_cc : {cc_id:is_fp}."""
    kept = set((int(k) for k in kept_ids))
    if kept:
        refined = np.isin(lab, np.fromiter(kept, dtype=int))
    else:
        refined = np.zeros_like(lab, dtype=bool)
    tp = float((refined & gt_tumor).sum()) * voxvol
    fp = float(refined.sum()) * voxvol - tp
    fn = float(gt_tumor.sum()) * voxvol - tp
    if refined.any() and gt_tumor.any():
        hd95, assd = hd95_assd(refined, gt_tumor, spacing_zyx)
    else:
        hd95, assd = (float('nan'), float('nan'))
    n_fp_kept = sum((int(isfp_by_cc[c]) for c in kept))
    tp_comp_removed = sum((1 for c, f in isfp_by_cc.items() if f == 0 and c not in kept))
    return {'dice': dice_bool(refined, gt_tumor), 'tp_mm3': tp, 'fp_mm3': fp, 'fn_mm3': fn, 'hd95_mm': hd95, 'assd_mm': assd, 'n_fp_kept': n_fp_kept, 'tp_comp_removed': tp_comp_removed, 'empty': int(not refined.any())}

def aggregate_metrics(per_case):
    """per_case : list of case_metrics dicts -> summary dict."""
    if not per_case:
        return {}
    d = np.array([m['dice'] for m in per_case], float)
    hd = np.array([m['hd95_mm'] for m in per_case], float)
    ad = np.array([m['assd_mm'] for m in per_case], float)
    TP = sum((m['tp_mm3'] for m in per_case))
    FP = sum((m['fp_mm3'] for m in per_case))
    FN = sum((m['fn_mm3'] for m in per_case))
    pooled = 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN else float('nan')
    return {'n_cases': len(per_case), 'dice_mean': float(np.nanmean(d)), 'dice_sd': float(np.nanstd(d, ddof=1)) if len(d) > 1 else float('nan'), 'dice_pooled': float(pooled), 'hd95_mean': float(np.nanmean(hd)) if np.isfinite(hd).any() else float('nan'), 'assd_mean': float(np.nanmean(ad)) if np.isfinite(ad).any() else float('nan'), 'fp_per_case': float(np.mean([m['n_fp_kept'] for m in per_case])), 'tp_comp_removed': int(sum((m['tp_comp_removed'] for m in per_case))), 'empty_cases': int(sum((m['empty'] for m in per_case)))}

def select_threshold(mean_prob, tp_vox, fp_vox, grid, eps):
    """mean_prob, tp_vox, fp_vox : 1D arrays over TRAIN components.
    Returns (tau*, info). A component is REMOVED at tau when mean_prob < tau."""
    mean_prob = np.asarray(mean_prob, float)
    tp_vox = np.asarray(tp_vox, float)
    fp_vox = np.asarray(fp_vox, float)
    tp_total = float(tp_vox.sum())
    budget = eps * tp_total
    best = None
    for tau in grid:
        removed = mean_prob < tau
        tp_lost = float(tp_vox[removed].sum())
        fp_removed = float(fp_vox[removed].sum())
        feasible = tp_lost <= budget
        if feasible and (best is None or fp_removed > best['fp_removed'] + 1e-09):
            best = {'tau': float(tau), 'fp_removed': fp_removed, 'tp_lost': tp_lost, 'tp_total': tp_total}
    if best is None:
        best = {'tau': float(grid[0]), 'fp_removed': 0.0, 'tp_lost': 0.0, 'tp_total': tp_total}
    return (best['tau'], best)
