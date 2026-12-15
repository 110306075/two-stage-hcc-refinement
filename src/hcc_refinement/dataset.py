"""Shared target/reference tensor assembly for cached and live inference inputs."""
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Dataset
from .policy import sigmoid_logit

class PatchData(Dataset):
    """Inputs only from the declared split (inner-tr, inner-val, outer-tr, or outer-test).

    References are selected from *the same case*, which guarantees patient AND CT
    phase matching, with mean probability >= tau + min_reference_margin.
    The GT-derived tp/fp/utility values are never read for reference selection.
    """

    def __init__(self, records, tau, component_targets, max_views, augment=False, seed=2026, max_refs=2, min_reference_margin=0.02, min_reference_voxels=100, ref_dropout=0.0, view_loader=None):
        self.view_loader = view_loader
        self.rows = list(records)
        self.tau = float(tau)
        self.targets = component_targets
        self.max_views = int(max_views)
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.max_refs = int(max_refs)
        self.ref_dropout = float(ref_dropout)
        if not 1 <= self.max_refs <= 4:
            raise ValueError('max_refs must be 1..4')
        if not 0 <= self.ref_dropout < 1:
            raise ValueError('ref_dropout must be in [0,1)')
        if min_reference_margin < 0 or min_reference_voxels < 1:
            raise ValueError('reference constraints invalid')
        groups = defaultdict(list)
        for r in self.rows:
            groups[r['case_id']].append(r)
        self.reference_rows = {}
        for r in self.rows:
            pool = [v for v in groups[r['case_id']] if v['cc_id'] != r['cc_id'] and v['mean_prob'] >= self.tau + min_reference_margin and (v['n_vox'] >= min_reference_voxels)]
            pool.sort(key=lambda z: (-z['mean_prob'], -z['n_vox'], z['cc_id']))
            choice = pool[:self.max_refs]
            if any((v['case_id'] != r['case_id'] or v['patient_id'] != r['patient_id'] or v['fold'] != r['fold'] or (v['cc_id'] == r['cc_id']) for v in choice)):
                raise ValueError('cross-case/fold or self reference; leakage risk')
            self.reference_rows[r['case_id'], r['cc_id']] = choice

    def __len__(self):
        return len(self.rows)

    def _load_views(self, r, only_first=False):
        if self.view_loader is None:
            with np.load(r['path'], allow_pickle=False) as f:
                raw = (f['views'], f['scalar'], f['other_mean_lut'])
        else:
            raw = self.view_loader(r)
        x, scalar, other_mean_lut = (a.astype(np.float32) for a in raw)
        if x.ndim != 5 or x.shape[1] != 4 or scalar.shape != (5,) or (len(x) > self.max_views) or (len(x) < 1):
            raise ValueError(f"{r['cc_id']}: cached input has invalid shape")
        if not np.isfinite(x).all() or not np.isfinite(scalar).all():
            raise ValueError('nonfinite cached CNN inputs')
        ids = x[:, 3].astype(np.int64)
        if ids.min() < 0 or ids.max() >= len(other_mean_lut) or (not np.array_equal(ids.astype(np.float32), x[:, 3])):
            raise ValueError('invalid cached other-component IDs')
        x[:, 3] = ((ids > 0) & (other_mean_lut[ids] >= self.tau)).astype(np.float32)
        return (x[:1] if only_first else x, scalar)

    def __getitem__(self, idx):
        r = self.rows[idx]
        key = (r['case_id'], r['cc_id'])
        x, scalar = self._load_views(r)
        view_valid = np.zeros(self.max_views, dtype=np.float32)
        view_valid[:len(x)] = 1.0
        if len(x) < self.max_views:
            x = np.pad(x, [(0, self.max_views - len(x)), (0, 0), (0, 0), (0, 0), (0, 0)])
        refs = self.reference_rows[key]
        shape = x.shape[2:]
        ref_x = np.zeros((self.max_refs, 4, *shape), np.float32)
        ref_valid = np.zeros(self.max_refs, np.float32)
        for j, ref in enumerate(refs):
            image, _ = self._load_views(ref, only_first=True)
            if image.shape[2:] != shape:
                raise ValueError('reference patch geometry differs from target')
            ref_x[j] = image[0]
            ref_valid[j] = 1.0
        if self.augment:
            for ax in (2, 3, 4):
                if self.rng.random() < 0.5:
                    x = np.flip(x, axis=ax)
                    ref_x = np.flip(ref_x, axis=ax)
            shift = float(self.rng.uniform(-0.04, 0.04))
            x[:, 0] += shift * view_valid[:, None, None, None]
            ref_x[:, 0] += shift * ref_valid[:, None, None, None]
            for j in range(self.max_refs):
                if ref_valid[j] and self.rng.random() < self.ref_dropout:
                    ref_valid[j] = 0.0
                    ref_x[j] = 0.0
        scalar = np.concatenate([scalar, [r['mean_prob'], self.tau]]).astype(np.float32)
        if self.targets is None:
            obj = {'label': 0.0, 'utility': 0.0}
            weight = 1.0
        else:
            obj = self.targets[key]
            difficulty = 2.0 if abs(r['mean_prob'] - self.tau) <= 0.05 else 1.0
            utility = float(abs(obj['utility']))
            weight = (0.2 if utility < 1e-06 else 1.0) * difficulty * (1.0 + min(utility / 0.03, 3.0))
        return {'x': torch.from_numpy(x.copy()), 'valid': torch.from_numpy(view_valid), 'ref_x': torch.from_numpy(ref_x.copy()), 'ref_valid': torch.from_numpy(ref_valid), 'scalar': torch.from_numpy(scalar), 'base_margin': torch.tensor(sigmoid_logit(r['mean_prob']) - sigmoid_logit(self.tau), dtype=torch.float32), 'label': torch.tensor(obj['label'], dtype=torch.float32), 'weight': torch.tensor(weight, dtype=torch.float32), 'index': idx}
