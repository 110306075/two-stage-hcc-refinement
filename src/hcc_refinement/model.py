"""Shared-weight 3D reference-aware residual confidence network."""
import math
import torch
from torch import nn
from torch.nn import functional as F
NUM_SCALARS = 7

class ResBlock(nn.Module):

    def __init__(self, a, b, stride=1):
        super().__init__()
        groups = lambda x: math.gcd(x, 8)
        self.net = nn.Sequential(nn.Conv3d(a, b, 3, stride=stride, padding=1, bias=False), nn.GroupNorm(groups(b), b), nn.SiLU(), nn.Conv3d(b, b, 3, padding=1, bias=False), nn.GroupNorm(groups(b), b))
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Conv3d(a, b, 1, stride=stride, bias=False)

    def forward(self, x):
        return F.silu(self.net(x) + self.skip(x))

class ComponentReferenceResNet(nn.Module):
    """Shared 3D encoder; zero-initialized residual score preserves the stage 1 decision at initialization.

    The same encoder processes the candidate and other SAME-CASE confident survivor
    crops. Learned cosine attention aggregates references. The head also receives
    embedding differences, max cosine similarity, and a reference-present flag.
    """

    def __init__(self, width=12, residual_limit=3.0, reference_temperature=0.25):
        super().__init__()
        self.residual_limit = float(residual_limit)
        if reference_temperature <= 0:
            raise ValueError('reference_temperature must >0')
        self.reference_temperature = float(reference_temperature)
        self.encoder = nn.Sequential(nn.Conv3d(4, width, 3, stride=2, padding=1, bias=False), nn.GroupNorm(math.gcd(width, 8), width), nn.SiLU(), ResBlock(width, width), ResBlock(width, 2 * width, 2), ResBlock(2 * width, 3 * width, 2), ResBlock(3 * width, 4 * width, 2), nn.AdaptiveAvgPool3d(1), nn.Flatten())
        d = 4 * width
        self.head = nn.Sequential(nn.Linear(4 * d + NUM_SCALARS + 2, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, valid, ref_x, ref_valid, scalar, base_margin):
        b, v, c, d, h, w = x.shape
        target = self.encoder(x.reshape(b * v, c, d, h, w)).reshape(b, v, -1)
        active = valid.unsqueeze(-1)
        z = (target * active).sum(1) / active.sum(1).clamp_min(1.0)
        zmax = target.masked_fill(~valid.bool().unsqueeze(-1), torch.finfo(target.dtype).min).max(1).values
        if not torch.isfinite(zmax).all():
            raise ValueError('target must have at least one valid view')
        b2, r, c2, d2, h2, w2 = ref_x.shape
        if (b, c, d, h, w) != (b2, c2, d2, h2, w2):
            raise ValueError('reference and target shapes disagree')
        flat = ref_x.reshape(b * r, c, d, h, w)
        has = ref_valid.reshape(-1).bool()
        ref_embeddings = z.new_zeros((b * r, z.shape[-1]))
        if bool(has.any()):
            features = self.encoder(flat[has])
            ref_embeddings = ref_embeddings.index_copy(0, torch.nonzero(has, as_tuple=False).flatten(), features)
        refs = ref_embeddings.reshape(b, r, -1)
        cosine = F.cosine_similarity(z[:, None, :], refs, dim=-1, eps=1e-07)
        valid_ref = ref_valid.bool()
        logits = (cosine / self.reference_temperature).masked_fill(~valid_ref, -10000.0)
        weights = torch.softmax(logits, dim=1) * ref_valid
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-08)
        pooled = (refs * weights.unsqueeze(-1)).sum(1)
        present = valid_ref.any(1)
        similarity = cosine.masked_fill(~valid_ref, -2.0).max(1).values
        similarity = torch.where(present, similarity, torch.zeros_like(similarity))
        head_in = torch.cat([z, zmax, pooled, torch.abs(z - pooled) * present.float().unsqueeze(-1), scalar, similarity.unsqueeze(-1), present.float().unsqueeze(-1)], dim=-1)
        raw = self.head(head_in).flatten()
        delta = self.residual_limit * torch.tanh(raw / self.residual_limit)
        return (base_margin + delta, delta)
