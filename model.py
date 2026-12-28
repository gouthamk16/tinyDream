import torch
import torch.nn.functional as F
from torch import nn


class Retriever(nn.Module):
    """EEG and image embeddings in a shared space, one per image target (CLIP layer).

    Both sides return (B, targets * out) scaled so that a dot product is the mean cosine over targets.
    The temporal-conv reader and the trainable image projections follow arXiv:2612.16287.
    """

    def __init__(self, target_dims, ch=32, dim=128, bins=16, kern=11, readers=1, hidden=512, out=1024, drop=0.0):
        super().__init__()
        self.readers = nn.ModuleList(nn.Sequential(
            nn.Conv1d(ch, 256, 1), nn.GELU(), nn.Conv1d(256, dim, 1), nn.GELU(),
            nn.Conv1d(dim, dim, kern, padding=kern // 2), nn.GELU(), nn.Conv1d(dim, dim, kern, padding=kern // 2), nn.GELU(),
            nn.AdaptiveAvgPool1d(bins), nn.Flatten(), nn.Dropout(drop), nn.Linear(dim * bins, hidden),
        ) for _ in range(readers))
        self.heads = nn.ModuleList(nn.ModuleList(nn.Linear(hidden, out) for _ in target_dims) for _ in range(readers))
        self.proj = nn.ModuleList(nn.Linear(d, out) for d in target_dims)

    def eeg(self, x):
        """(readers, B, targets * out)"""
        hs = [r(x) for r in self.readers]
        return torch.stack([self.join([f(h) for f in fs]) for h, fs in zip(hs, self.heads)])

    def image(self, feats):
        return self.join([p(f) for p, f in zip(self.proj, feats)])

    @staticmethod
    def join(zs):
        return torch.cat([F.normalize(z, dim=-1) for z in zs], -1) / len(zs) ** 0.5
