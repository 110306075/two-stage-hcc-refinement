"""Ground-truth-free, case-local inference on original nnU-Net tumor components."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
import torch

from .bundle import ModelBundle
from .dataset import PatchData
from .patches import component_views, scalar_inputs
from .policy import component_decision, sigmoid_logit
from .scoring import infer


@dataclass
class RefinementResult:
    stage1_mask: np.ndarray
    stage2_mask: np.ndarray
    decisions: list[dict]
    timing_seconds: dict


class RefinementPipeline:
    """Load once and reuse a fold-specific model for multiple independent scans."""

    def __init__(self, bundle: ModelBundle, device: str = 'cpu', batch_size: int = 2):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.bundle = bundle
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if bundle.model is not None:
            bundle.model.to(self.device).eval()
        self.options = SimpleNamespace(eval_batch_size=batch_size, batch_size=batch_size,
                                       num_workers=0, device=str(self.device))

    @classmethod
    def from_pretrained(cls, directory: Path, fold: int, device: str = 'cpu', batch_size: int = 2):
        return cls(ModelBundle.load(directory, fold, device), device, batch_size)

    def predict_arrays(self, ct: np.ndarray, tumor_mask: np.ndarray, probabilities: np.ndarray,
                       spacing_zyx: tuple[float, float, float], case_id: str = 'case') -> RefinementResult:
        start = perf_counter()
        ct = np.asarray(ct, dtype=np.float32)
        prob = np.asarray(probabilities, dtype=np.float32)
        mask = np.asarray(tumor_mask)
        spacing = np.asarray(spacing_zyx, dtype=np.float32)
        if ct.ndim != 3 or ct.shape != prob.shape or ct.shape != mask.shape:
            raise ValueError('CT, mask and probability must share a 3D grid')
        if not np.isfinite(ct).all() or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError('Nonfinite CT or invalid probabilities')
        if not np.isin(mask, [0, 1]).all() or spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError('Expected a binary tumor mask and positive zyx spacing')
        lab, n = ndi.label(mask.astype(bool), np.ones((3, 3, 3), dtype=int))
        if n > 2048:
            raise ValueError('Component IDs exceed exact float16 representation (2048)')
        boxes = ndi.find_objects(lab)
        counts = {i: int((lab[box] == i).sum()) for i, box in enumerate(boxes, 1)}
        means = {i: float(prob[box][lab[box] == i].mean()) for i, box in enumerate(boxes, 1)}
        lut = np.zeros(n + 1, dtype=np.float32)
        for i, mean in means.items():
            lut[i] = mean
        b = self.bundle
        rows = [dict(case_id=case_id, patient_id=case_id, fold=b.fold, cc_id=i,
                     mean_prob=means[i], n_vox=counts[i]) for i in counts]
        prepared = perf_counter()
        scores = {}
        if rows and not b.identity:
            @lru_cache(maxsize=4)
            def load_patch(i):
                box = boxes[i - 1]
                coords = np.argwhere(lab[box] == i) + np.array([s.start for s in box], dtype=np.int64)
                return (component_views(ct, prob, lab, i, spacing, b.patch_shape, b.fov_mm,
                                        b.max_views, coords=coords),
                        scalar_inputs(i, coords, spacing, counts), lut)

            dataset = PatchData(rows, b.tau, None, b.max_views, max_refs=b.max_refs,
                                min_reference_margin=b.min_reference_margin,
                                min_reference_voxels=b.min_reference_voxels,
                                view_loader=lambda row: load_patch(row['cc_id']))
            if b.model is None:
                raise ValueError('Non-identity bundle requires model')
            try:
                scores = infer(b.model, dataset, self.options, self.device)
            finally:
                load_patch.cache_clear()
        scored = perf_counter()
        keep1 = np.zeros(n + 1, dtype=bool)
        keep2 = np.zeros(n + 1, dtype=bool)
        decisions = []
        for i, mean in means.items():
            score = scores.get((case_id, i), sigmoid_logit(mean) - sigmoid_logit(b.tau))
            if not np.isfinite(score):
                raise ValueError('Nonfinite stage 2 score')
            baseline, eligible, final = component_decision(mean, b.tau, score, b.band, b.gamma, b.identity)
            keep1[i], keep2[i] = baseline, final
            decisions.append(dict(cc_id=i, n_vox=counts[i], original_mean_prob=mean, stage2_score=score,
                                  stage1_keep=int(baseline), stage2_keep=int(final), near_band=int(eligible),
                                  flipped=int(baseline != final)))
        stage1_mask, stage2_mask = keep1[lab], keep2[lab]
        finished = perf_counter()
        return RefinementResult(stage1_mask, stage2_mask, decisions, {'components': prepared-start,
                                'patches_and_scoring': scored-prepared, 'reconstruction': finished-scored,
                                'array_total': finished-start})

    def predict(self, image: Path, segmentation: Path, probabilities: Path, case_id: str = 'case'):
        from .image_io import load_case
        timings = {}
        start = perf_counter()
        ct, mask, prob, ref = load_case(image, segmentation, probabilities, timings=timings)
        timings['input_total'] = perf_counter() - start
        result = self.predict_arrays(ct, mask, prob, ref.GetSpacing()[::-1], case_id)
        result.timing_seconds.update(timings)
        return result, ref
