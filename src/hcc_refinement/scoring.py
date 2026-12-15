"""Data loading and model score execution."""
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

def loader(ds, args, training=False, seed=2026):
    if training:
        labels = np.asarray([ds.targets[r['case_id'], r['cc_id']]['label'] for r in ds.rows])
        count1 = max(1, int((labels > 0.5).sum()))
        count0 = max(1, int((labels <= 0.5).sum()))
        weights = np.where(labels > 0.5, 1.0 / count1, 1.0 / count0)
        gen = torch.Generator()
        gen.manual_seed(seed)
        sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), len(ds), replacement=True, generator=gen)
    else:
        sampler = None
    return DataLoader(ds, batch_size=args.batch_size if training else args.eval_batch_size, sampler=sampler, shuffle=False, drop_last=False, num_workers=args.num_workers, pin_memory=args.device.startswith('cuda'))

@torch.no_grad()
def infer(model, ds, args, device):
    model.eval()
    dl = loader(ds, args)
    out = {}
    for b in dl:
        score, delta = model(b['x'].to(device), b['valid'].to(device), b['ref_x'].to(device), b['ref_valid'].to(device), b['scalar'].to(device), b['base_margin'].to(device))
        for ix, s in zip(b['index'].tolist(), score.detach().cpu().tolist()):
            r = ds.rows[ix]
            out[r['case_id'], r['cc_id']] = float(s)
    if len(out) != len(ds):
        raise AssertionError('missing inference scores')
    return out
