"""Explicit native-grid input and output conventions for nnU-Net exports."""
from pathlib import Path
from time import perf_counter
import numpy as np
import SimpleITK as sitk
from .components import load_probs, same_sitk_grid, TUMOR_IDX


def load_case(image, segmentation, probabilities, timings=None):
    """Load inputs, optionally recording non-overlapping wall-clock intervals."""
    if timings is None:
        timings = {}
    start = perf_counter()
    ref = sitk.ReadImage(str(segmentation))
    if ref.GetDimension() != 3 or ref.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Expected scalar 3D segmentation')
    labels = sitk.GetArrayFromImage(ref)
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError('Expected nnU-Net labels 0=background, 1=liver, 2=tumor')
    mask = labels == TUMOR_IDX
    timings['segmentation_read_and_validation'] = perf_counter() - start
    start = perf_counter()
    with np.load(probabilities, allow_pickle=False) as archive:
        if 'probabilities' not in archive:
            raise ValueError('NPZ must contain probabilities')
        raw = archive['probabilities']
        timings['probability_decode'] = perf_counter() - start
        start = perf_counter()
        shape = tuple(ref.GetSize()[::-1])
        if raw.ndim != 4 or raw.shape[0] != 3 or raw.shape[1:] not in (shape, shape[::-1]):
            raise ValueError('Expected three native-grid probability channels (zyx or xyz)')
        if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
            raise ValueError('Invalid probability tensor')
    del raw
    timings['probability_validation'] = perf_counter() - start
    start = perf_counter()
    _, prob = load_probs(probabilities, segmentation, ref)
    timings['probability_reload_and_alignment'] = perf_counter() - start
    start = perf_counter()
    ct = sitk.ReadImage(str(image))
    timings['ct_read'] = perf_counter() - start
    start = perf_counter()
    if ct.GetDimension() != 3 or ct.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError('Expected scalar 3D CT')
    if not same_sitk_grid(ct, ref):
        ct = sitk.Resample(ct, ref, sitk.Transform(), sitk.sitkLinear, -1024., sitk.sitkFloat32)
    ct_array = sitk.GetArrayFromImage(ct).astype(np.float32)
    timings['ct_alignment_and_conversion'] = perf_counter() - start
    return ct_array, mask, prob, ref


def save_mask(path: Path, mask: np.ndarray, reference):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = sitk.GetImageFromArray(mask.astype(np.uint8))
    output.CopyInformation(reference)
    sitk.WriteImage(output, str(path), useCompression=True)
