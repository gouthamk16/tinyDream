import torch
from torch import nn


def mlp(dim, out, drop=0.25):
    return nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Dropout(drop), nn.Linear(512, out))


class EEGEncoder(nn.Module):
    """EEGNet-style temporal/spatial conv -> 16 ms tokens -> attention-pooled CLIP heads.

    early:  extra head on the 0-200 ms tokens predicting an intermediate CLIP layer.
    future: number of training-only heads predicting the CLIP embedding of the next images
            in the RSVP stream (+200, +400, ... ms). Inference only uses the main output.
    """

    def __init__(self, ch=32, t=250, dim=128, out=768, mid=1024, early=False, future=0, clip=15.0, drop=0.25):
        super().__init__()
        self.clip = clip
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), padding=(0, 12), bias=False), nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, (ch, 1), groups=32, bias=False), nn.BatchNorm2d(64), nn.ELU(),
        )
        self.body = nn.Sequential(
            nn.Conv1d(64, dim, 9, padding=4, bias=False), nn.BatchNorm1d(dim), nn.ELU(), nn.AvgPool1d(2), nn.Dropout(drop),
            nn.Conv1d(dim, dim, 9, padding=4, bias=False), nn.BatchNorm1d(dim), nn.ELU(), nn.AvgPool1d(2), nn.Dropout(drop),
        )
        self.pos = nn.Parameter(torch.zeros(1, dim, t // 4))
        self.attn = nn.Linear(dim, 1 + future)  # one pooling query per target image
        self.head = mlp(dim, out, drop)
        self.future = nn.ModuleList(nn.Linear(dim, out) for _ in range(future))
        self.n_early = 200 // 16 if early else 0  # 250 Hz pooled 4x -> 16 ms per token
        self.early = mlp(dim, mid, drop) if early else None
        self.logit_scale = nn.Parameter(torch.tensor(2.659))  # log(1 / 0.07), as in CLIP

    def forward(self, x):
        x = x.clamp(-self.clip, self.clip).unsqueeze(1)
        h = self.body(self.stem(x).squeeze(2)) + self.pos  # (B, dim, T)
        w = self.attn(h.transpose(1, 2)).softmax(1)  # (B, T, Q)
        q = torch.einsum("bct,btq->bqc", h, w)
        mid = self.early(h[..., :self.n_early].mean(-1)) if self.early else None
        fut = [f(q[:, i + 1]) for i, f in enumerate(self.future)]
        return self.head(q[:, 0]), mid, fut
