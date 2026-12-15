"""Build training-only component patch caches using shared inference features."""
from __future__ import annotations
from ..patches import bbox_coords, component_views, scalar_inputs, load_ct
import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

def csv_rows(path, need):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if not set(need).issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns {sorted(set(need) - set(reader.fieldnames or []))}')
        return list(reader)

def write_rows(path, rows, cols):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def run(args):
    import SimpleITK as sitk
    from .. import components as rc
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'components').mkdir(exist_ok=True)
    catalog = csv_rows(Path(args.core_dir) / 'verified_components.csv', ['case_id', 'cc_id', 'fold', 'mean_prob', 'n_vox', 'tp_vox', 'fp_vox'])
    cases_catalog = csv_rows(Path(args.core_dir) / 'oof_per_case.csv', ['case_id', 'outer_fold', 'gt_vox', 'r1a_tp_vox', 'r1a_fp_vox'])
    case_ref = {r['case_id']: r for r in cases_catalog}
    cc_ref = {}
    for r in catalog:
        key = (r['case_id'], int(r['cc_id']))
        if key in cc_ref:
            raise ValueError(f'duplicate A0 component {key}')
        cc_ref[key] = r
    predictions = rc.iter_oof(args.results_run)
    if set(predictions) != set(case_ref):
        raise ValueError(f'OOF case sets disagree: missing={sorted(set(case_ref) - set(predictions))[:5]}, extra={sorted(set(predictions) - set(case_ref))[:5]}')
    out = []
    seen = set()
    case_out = []
    for n, cid in enumerate(sorted(case_ref), 1):
        npz, nii, fold = predictions[cid]
        cc_rows, lab, gt, sp, voxvol = rc.process_case(cid, npz, nii, fold, args.labels_dir, features=False)
        lab = np.asarray(lab)
        gt = np.asarray(gt, dtype=bool)
        gtpath = Path(args.labels_dir) / f'{cid}.nii.gz'
        if not gtpath.exists():
            gtpath = Path(args.labels_dir) / f'{cid}.nii'
        if not gtpath.exists():
            raise FileNotFoundError(gtpath)
        gt_image = sitk.ReadImage(str(gtpath))
        if tuple(reversed(gt_image.GetSize())) != lab.shape or lab.shape != gt.shape:
            raise ValueError(f'{cid}: native label/GT grid mismatch')
        _, prob = rc.load_probs(npz, nii, gt_image)
        prob = np.asarray(prob, dtype=np.float32)
        if prob.shape != lab.shape:
            raise ValueError(f'{cid}: probability spatial shape differs from component map')
        exported = rc.load_exported_tumor_mask(nii, gt_image)
        if not np.array_equal(lab > 0, exported):
            raise ValueError(f'{cid}: component foreground differs from original nnU-Net hard mask')
        ct, resampled = load_ct(args.images_dir, cid, gt_image, sitk)
        if ct.shape != lab.shape:
            raise ValueError(f'{cid}: CT alignment failed')
        sp_zyx = np.asarray(gt_image.GetSpacing()[::-1], dtype=np.float32)
        if not np.allclose(sp_zyx, sp, atol=0.0001, rtol=0):
            raise ValueError(f'{cid}: spacing differs between refiner_common and GT image')
        rr = {int(x['cc_id']): x for x in cc_rows}
        ids = sorted((int(v) for v in np.unique(lab) if v > 0))
        if ids != sorted(rr) or ids != list(range(1, len(ids) + 1)):
            raise ValueError(f'{cid}: component ID mismatch/nonconsecutive IDs')
        if int(case_ref[cid]['outer_fold']) != int(fold) or int(case_ref[cid]['gt_vox']) != int(gt.sum()):
            raise ValueError(f'{cid}: fold/GT count disagreement against A0')
        means = {k: float(r['mean_prob']) for k, r in rr.items()}
        counts = {k: int((lab == k).sum()) for k in ids}
        mean_lut = np.zeros(max(ids, default=0) + 1, dtype=np.float32)
        for i, m in means.items():
            mean_lut[i] = m
        if max(ids, default=0) > 2048:
            raise ValueError(f'{cid}: CC ID >2048 not exactly representable by float16')
        if sum(counts.values()) != int((lab > 0).sum()):
            raise AssertionError('label partition mismatch')
        bboxes = ndi.find_objects(lab)
        for ccid in ids:
            key = (cid, ccid)
            if key not in cc_ref:
                raise ValueError(f'A0 catalog missing {key}')
            src = cc_ref[key]
            slc = bboxes[ccid - 1]
            if slc is None:
                raise ValueError(f'{cid}: missing CC {ccid} bbox')
            roi = lab[slc] == ccid
            qty = counts[ccid]
            tp = int((roi & gt[slc]).sum())
            fp = qty - tp
            mp = float(prob[slc][roi].mean(dtype=np.float64))
            if qty != int(src['n_vox']) or tp != int(src['tp_vox']) or fp != int(src['fp_vox']):
                raise ValueError(f'{key}: GT/pred voxel counts differ from A0; no unsafe ID remapping')
            if abs(mp - means[ccid]) > args.mean_tol or abs(means[ccid] - float(src['mean_prob'])) > args.mean_tol:
                raise ValueError(f"{key}: mean_prob alignment error ({mp},{means[ccid]},{src['mean_prob']})")
            coords = bbox_coords(roi) + np.array([s.start for s in slc], dtype=np.int64)
            views = component_views(ct, prob, lab, ccid, sp_zyx, args.patch_shape, args.fov_mm, args.max_views, coords=coords)
            scalar = scalar_inputs(ccid, coords, sp_zyx, counts)
            fname = f'{cid}__cc{ccid:04d}.npz'
            np.savez_compressed(root / 'components' / fname, views=views, scalar=scalar, other_mean_lut=mean_lut)
            out.append({'case_id': cid, 'patient_id': str(rc.patient_id_from_case(cid)), 'fold': int(fold), 'cc_id': ccid, 'mean_prob': means[ccid], 'n_vox': qty, 'tp_vox_GT_TRAIN_ONLY': tp, 'fp_vox_GT_TRAIN_ONLY': fp, 'gt_vox_GT_TRAIN_ONLY': int(gt.sum()), 'n_views': int(views.shape[0]), 'npz_path': f'components/{fname}', 'spacing_z': float(sp_zyx[0]), 'spacing_y': float(sp_zyx[1]), 'spacing_x': float(sp_zyx[2]), 'CT_resampled': int(resampled)})
            seen.add(key)
        case_out.append({'case_id': cid, 'patient_id': str(rc.patient_id_from_case(cid)), 'fold': int(fold), 'gt_vox_GT_TRAIN_ONLY': int(gt.sum()), 'n_components': len(ids), 'r0_tp': int(sum((v['tp_vox_GT_TRAIN_ONLY'] for v in out if v['case_id'] == cid))), 'r0_fp': int(sum((v['fp_vox_GT_TRAIN_ONLY'] for v in out if v['case_id'] == cid))), 'r1a_tp_original_GT_EVAL_ONLY': int(case_ref[cid]['r1a_tp_vox']), 'r1a_fp_original_GT_EVAL_ONLY': int(case_ref[cid]['r1a_fp_vox'])})
        if n % 10 == 0 or n == len(case_ref):
            print(f'[cache] {n}/{len(case_ref)} cases, {len(out)} components', flush=True)
    if seen != set(cc_ref):
        raise ValueError(f'component catalog set mismatch: missing={set(cc_ref) - seen}')
    cols = list(out[0]) if out else []
    write_rows(root / 'components_METADATA_GT_TRAIN_ONLY.csv', out, cols)
    write_rows(root / 'cases_METADATA_GT_TRAIN_ONLY.csv', case_out, list(case_out[0]))
    (root / 'config.json').write_text(json.dumps({'patch_shape': args.patch_shape, 'fov_mm': args.fov_mm, 'max_views': args.max_views, 'n_cases': len(case_out), 'n_components': len(out), 'source_core_dir': str(args.core_dir), 'original_grid': 'GT/native nnUNet OOF', 'component_source': 'exported_nnunet_hard_segmentation', 'image_channels': ['CT_HU_fixed_window', '2_probability_minus_1', 'target_component_mask', 'other_component_ID_plus_float32_mean_lookup_to_be_thresholded_at_training']}, indent=2) + '\n')
    print(f'[cache] DONE: {len(out)} original components, {len(case_out)} patients, native IDs strictly aligned')

def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--results-run', type=Path, required=True)
    p.add_argument('--images-dir', type=Path, required=True)
    p.add_argument('--labels-dir', type=Path, required=True)
    p.add_argument('--core-dir', type=Path, required=True, help='A0 output dir with verified_components.csv/oof_per_case.csv')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--patch-shape', type=int, nargs=3, default=[48, 64, 64], metavar=('D', 'H', 'W'))
    p.add_argument('--fov-mm', type=float, nargs=3, default=[96.0, 128.0, 128.0], metavar=('Z', 'Y', 'X'))
    p.add_argument('--max-views', type=int, default=2, help='1 center and an additional distant tumor portion for large components')
    p.add_argument('--mean-tol', type=float, default=0.003)
    return p
if __name__ == '__main__':
    run(parser().parse_args())
