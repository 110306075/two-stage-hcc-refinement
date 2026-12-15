"""Physical-field-of-view crops and component features shared by training and inference. Float16 component IDs must not exceed 2048."""
import numpy as np
from scipy import ndimage as ndi
from pathlib import Path

def bbox_coords(mask):
    coords = np.argwhere(mask)
    if len(coords) == 0:
        raise ValueError('empty component')
    return coords

def view_centers(mask, sp, n_views, fov_mm):
    """Choose an actual component voxel near median + farther component voxels.
    No GT-derived information influences centers.
    """
    if n_views < 1 or n_views > 4:
        raise ValueError('n_views must be 1..4')
    c = np.asarray(mask) if np.asarray(mask).ndim == 2 else bbox_coords(mask)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) == 0:
        raise ValueError('view centers require nonempty Nx3 component coords')
    target = np.median(c, axis=0)
    k = np.argmin(np.sum(((c - target) * sp) ** 2, axis=1))
    first = c[k].astype(float)
    centers = [first]
    extent = (c.max(axis=0) - c.min(axis=0) + 1) * sp
    if np.max(extent / np.asarray(fov_mm)) < 0.65:
        return centers
    nearest = np.sum(((c - first) * sp) ** 2, axis=1)
    for _ in range(n_views - 1):
        j = int(np.argmax(nearest))
        if nearest[j] < 8.0 ** 2:
            break
        nxt = c[j].astype(float)
        centers.append(nxt)
        nearest = np.minimum(nearest, np.sum(((c - nxt) * sp) ** 2, axis=1))
    return centers

def physical_crop(vol, center, spacing, shape, fov_mm, order, cval):
    """Physical FOV in (z,y,x) mm; nearest for masks/CC scores, linear for CT,p.
    Endpoint grid sampling, identical center in mm across all 4 channels.
    """
    axes = []
    for ax, (n, fov, sp) in enumerate(zip(shape, fov_mm, spacing)):
        if n < 4:
            raise ValueError('each patch dimension must >=4')
        offsets = np.linspace(-fov / 2.0, fov / 2.0, n, dtype=np.float32)
        axes.append(center[ax] + offsets / float(sp))
    mesh = np.meshgrid(*axes, indexing='ij', sparse=True)
    coords = np.broadcast_arrays(*mesh)
    out = ndi.map_coordinates(vol, np.asarray(coords, dtype=np.float32), order=order, mode='constant', cval=cval, prefilter=False)
    return out.astype(np.float32, copy=False)

def component_views(ct_hu, prob, lab, ccid, spacing, shape, fov_mm, n_views, coords=None):
    if coords is None:
        coords = bbox_coords(lab == ccid)
    arr = []
    for cen in view_centers(coords, np.asarray(spacing, float), n_views, fov_mm):
        hu = physical_crop(ct_hu, cen, spacing, shape, fov_mm, 1, -1024.0)
        hu = np.clip((hu - 50.0) / 250.0, -1.0, 1.0)
        p = physical_crop(prob, cen, spacing, shape, fov_mm, 1, 0.0)
        p = np.clip(2 * p - 1.0, -1.0, 1.0)
        sampled_ids = physical_crop(lab, cen, spacing, shape, fov_mm, 0, 0.0)
        tgt = (sampled_ids == ccid).astype(np.float32)
        oth = sampled_ids.copy()
        oth[tgt > 0.5] = 0.0
        arr.append(np.stack([hu, p, tgt, oth], axis=0))
    return np.asarray(arr, dtype=np.float16)

def scalar_inputs(ccid, coords, spacing, all_counts):
    size = len(coords)
    vol = float(size * np.prod(spacing))
    extent = (coords.max(0) - coords.min(0) + 1) * spacing
    other = [v for k, v in all_counts.items() if k != ccid]
    biggest = max(other) if other else 0
    bbox_count = int(np.prod(coords.max(0) - coords.min(0) + 1))
    return np.array([np.log1p(vol) / 15.0, np.log1p(max(extent)) / 6.0, np.log1p(size / (biggest + 1.0)), size / max(bbox_count, 1), np.log1p(len(other)) / 4.0], dtype=np.float32)

def same_sitk_grid(a, b):
    return a.GetSize() == b.GetSize() and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-05, rtol=0) and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=0.0001, rtol=0) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-05, rtol=0)

def load_ct(image_dir, cid, gt_image, sitk):
    candidate = [Path(image_dir) / f'{cid}_0000.nii.gz', Path(image_dir) / f'{cid}_0000.nii']
    path = next((x for x in candidate if x.is_file()), None)
    if path is None:
        raise FileNotFoundError(f'No CT for {cid}, checked {candidate}')
    image = sitk.ReadImage(str(path))
    resampled = not same_sitk_grid(image, gt_image)
    if resampled:
        image = sitk.Resample(image, gt_image, sitk.Transform(), sitk.sitkLinear, -1024.0, sitk.sitkFloat32)
    return (sitk.GetArrayFromImage(image).astype(np.float32), resampled)
