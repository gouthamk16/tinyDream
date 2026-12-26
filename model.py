import torch
import torch.nn.functional as F
from torch import nn


class Res(nn.Module):
    def __init__(self, dim, kern):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(1, dim), nn.Conv1d(dim, dim, kern, padding=kern // 2), nn.GELU(), nn.Conv1d(dim, dim, 1))

    def forward(self, x):
        return x + self.f(x)


class Retriever(nn.Module):
    """EEG and image embeddings in a shared space, one per image target (CLIP layer).

    Both sides return (B, targets * out) scaled so that a dot product is the mean cosine over targets.
    The temporal-conv reader and the trainable image projections follow arXiv:2612.16287.
    """

    def __init__(self, target_dims, ch=32, dim=128, bins=16, hidden=512, out=1024, drop=0.0, res=0, kern=11):
        super().__init__()
        self.reader = nn.Sequential(
            nn.Conv1d(ch, 256, 1), nn.GELU(), nn.Conv1d(256, dim, 1), nn.GELU(),
            *([Res(dim, kern) for _ in range(res)] or [nn.Conv1d(dim, dim, kern, padding=kern // 2), nn.GELU(), nn.Conv1d(dim, dim, kern, padding=kern // 2), nn.GELU()]),
            nn.AdaptiveAvgPool1d(bins), nn.Flatten(), nn.Dropout(drop), nn.Linear(dim * bins, hidden),
        )
        self.heads = nn.ModuleList(nn.Linear(hidden, out) for _ in target_dims)
        self.proj = nn.ModuleList(nn.Linear(d, out) for d in target_dims)

    def eeg(self, x):
        h = self.reader(x)
        return self.join([f(h) for f in self.heads])

    def image(self, feats):
        return self.join([p(f) for p, f in zip(self.proj, feats)])

    @staticmethod
    def join(zs):
        return torch.cat([F.normalize(z, dim=-1) for z in zs], -1) / len(zs) ** 0.5
