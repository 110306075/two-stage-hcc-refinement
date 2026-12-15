"""Load a calibrated fold policy and its trusted checkpoint."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math

import torch
from .model import ComponentReferenceResNet


def _fold_row(path: Path, fold: int) -> dict:
    with path.open(newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if int(r['outer_fold']) == fold]
    if len(rows) != 1:
        raise ValueError(f'{path}: expected exactly one row for fold {fold}')
    return rows[0]


@dataclass(frozen=True)
class ModelBundle:
    fold: int
    tau: float
    band: float
    gamma: float
    identity: bool
    patch_shape: tuple[int, int, int]
    fov_mm: tuple[float, float, float]
    max_views: int
    max_refs: int
    min_reference_margin: float
    min_reference_voxels: int
    model: ComponentReferenceResNet | None

    @classmethod
    def load(cls, directory: Path, fold: int, device: str = 'cpu') -> 'ModelBundle':
        directory = Path(directory)
        threshold_file = directory / 'stage1_thresholds.csv'
        if not threshold_file.exists():
            threshold_file = directory / 'r1_thresholds.csv'
        tau = float(_fold_row(threshold_file, fold)['tau_star'])
        row = _fold_row(directory / 'fold_results.csv', fold)
        config = json.loads((directory / 'config.json').read_text())
        if not math.isclose(tau, float(row['tau_original']), abs_tol=1e-6, rel_tol=0):
            raise ValueError('Stage 1 threshold and stage 2 fold settings disagree')
        band = float(config['band'])
        shape = tuple(config['patch_shape'])
        fov = tuple(config['fov_mm'])
        max_views = int(config['max_views'])
        if not (0 <= tau <= 1 and 0 < band <= .15 and len(shape) == len(fov) == 3
                and all(isinstance(x, int) and x >= 4 for x in shape)
                and all(math.isfinite(x) and x > 0 for x in fov) and 1 <= max_views <= 4):
            raise ValueError('Invalid bundle geometry or threshold settings')
        identity = row['flip_gamma'].lower() in ('identity', 'inf', 'infinity')
        gamma = 0. if identity else float(row['flip_gamma'])
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError('Invalid stage 2 gamma')
        if identity:
            return cls(fold, tau, band, gamma, True, shape, fov, max_views, 2, .02, 100, None)
        checkpoint = torch.load(directory / 'models' / f'outer_{fold}.pt', map_location='cpu', weights_only=True)
        if (checkpoint['architecture'] != 'ComponentReferenceResNet' or int(checkpoint['fold']) != fold
                or int(checkpoint['num_scalars']) != 7 or int(checkpoint['spatial_channels']) != 4
                or not math.isclose(float(checkpoint['tau']), tau, abs_tol=1e-6, rel_tol=0)
                or not math.isclose(float(checkpoint['band']), band, abs_tol=1e-6, rel_tol=0)
                or int(checkpoint['epochs']) != int(row['selected_epoch'])):
            raise ValueError('Checkpoint metadata and calibrated settings disagree')
        model = ComponentReferenceResNet(int(checkpoint['width']), float(checkpoint['residual_limit']),
                                         float(checkpoint['reference_temperature']))
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        model.to(device).eval()
        refs = int(checkpoint['max_refs'])
        margin = float(checkpoint['min_reference_margin'])
        voxels = int(checkpoint['min_reference_voxels'])
        if not 1 <= refs <= 4 or not math.isfinite(margin) or margin < 0 or voxels < 1:
            raise ValueError('Invalid checkpoint reference settings')
        return cls(fold, tau, band, gamma, False, shape, fov, max_views, refs, margin, voxels, model)
