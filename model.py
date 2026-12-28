import torch
import torch.nn.functional as F
from torch import nn


class Retriever(nn.Module):
    """EEG and image embeddings in a shared space, one per image target (CLIP layer).

    Both sides return (B, targets * out) scaled so that a dot product is the mean cosine over targets.
    The temporal-conv reader and the trainable image projections follow arXiv:2612.16287.
    """

    def __init__(self, target_dims, ch=32, dim=128, bins=16, hidden=512, out=1024, drop=0.0, ln=False, skip=False):
        super().__init__()
        self.reader = nn.Sequential(
            nn.Conv1d(ch, 256, 1), nn.GELU(), nn.Conv1d(256, dim, 1), nn.GELU(),
            nn.Conv1d(dim, dim, 11, padding=5), nn.GELU(), nn.Conv1d(dim, dim, 11, padding=5), nn.GELU(),
            nn.AdaptiveAvgPool1d(bins), nn.Flatten(), nn.Dropout(drop), nn.LayerNorm(dim * bins) if ln else nn.Identity(), nn.Linear(dim * bins, hidden),
        )
        self.skip = nn.Sequential(nn.AdaptiveAvgPool1d(32), nn.Flatten(), nn.Linear(ch * 32, hidden)) if skip else None
        self.heads = nn.ModuleList(nn.Linear(hidden, out) for _ in target_dims)
        self.proj = nn.ModuleList(nn.Linear(d, out) for d in target_dims)

    def eeg(self, x):
        h = self.reader(x)
        if self.skip:
            h = h + self.skip(x)
        return self.join([f(h) for f in self.heads])

    def image(self, feats):
        return self.join([p(f) for p, f in zip(self.proj, feats)])

    @staticmethod
    def join(zs):
        return torch.cat([F.normalize(z, dim=-1) for z in zs], -1) / len(zs) ** 0.5
