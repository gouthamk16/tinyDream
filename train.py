import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import Retriever

ROOT = Path(os.environ.get("EEG_ROOT", "data"))
DEV = "cuda"


# ---- the ruler: data, split and metric are frozen during autoresearch ----

def load(sub):
    """{split: (single trials, image index per trial, category per trial)}"""
    d = ROOT / "preprocessed_eeg" / sub
    m = pd.read_parquet(d / "experiment_metadata_categories.parquet")
    out = {}
    for split, name in [("train", "training"), ("test", "test")]:
        k = m[(m.partition == f"stim_{split}") & ~m.dropped]
        x = torch.from_numpy(np.load(d / f"preprocessed_eeg_{name}_flat_f32.npy")).to(DEV)
        assert len(x) == len(k)
        img = k.image_path.str.rsplit("/", n=1).str[-1].str[:-4].astype(int).to_numpy(dtype=np.int64)
        out[split] = x, torch.tensor(img, device=DEV), torch.tensor(k.category_num.to_numpy(dtype=np.int64), device=DEV)
    return out


def average(x, img, cat):
    """Mean over all repetitions of each image -> (x, img, cat), one row per image."""
    ids, inv = img.unique(return_inverse=True)
    n = torch.bincount(inv)
    s = torch.zeros(len(ids), *x.shape[1:], device=DEV).index_add_(0, inv, x)
    return s / n[:, None, None], ids, torch.zeros_like(ids).scatter_(0, inv, cat)


def retrieval(sim, cat):
    """200-way top-1/top-5 (%) from a square query x image similarity, distractors from other categories only.

    With exactly 199 distractors this is the plain rank. With more, it is the expected accuracy over
    random 200-way galleries, which is far less noisy than drawing a few of them.
    """
    other = cat[:, None] != cat[None]
    n = other.sum(1)
    own = sim.diag()[:, None]
    better = (((sim > own) + 0.5 * (sim == own)) * other).sum(1)  # ties cost half, so a collapsed model can't win
    if (n == 199).all():
        return [(better < k).float().mean().item() * 100 for k in (1, 5)]
    pmf = torch.distributions.Binomial(199, (better / n).double().clamp(1e-12, 1 - 1e-12))
    cdf = torch.stack([pmf.log_prob(torch.tensor(float(k), device=DEV)).exp() for k in range(5)]).cumsum(0)
    return [cdf[0].mean().item() * 100, cdf[4].mean().item() * 100]


# ---- everything below is fair game ----

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--sub", default="sub-01")
    p.add_argument("--targets", nargs="+", default=[f"rn50.l{i}.blur" for i in range(1, 5)], help="keys of feats.pt")
    p.add_argument("--reps", choices=["avg", "mix", "single"], default="avg", help="how an image's repeats form one sample")
    p.add_argument("--t0", type=int, default=0)
    p.add_argument("--t1", type=int, default=125, help="window in samples of 4 ms")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--drop", type=float, default=0.5)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--bins", type=int, default=16)
    p.add_argument("--kern", type=int, default=5)
    p.add_argument("--ema", type=float, default=0.0, help="score a running average of the weights")
    p.add_argument("--snorm", action="store_true", help="z-score channels within each recording session")
    p.add_argument("--clip", type=float, default=0.0, help="clip single trials at this many sd before averaging")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--test", action="store_true", help="milestones only: train on every category, score the test set")
    return p.parse_args()


def clean(a, x, split):
    """Per-session scaling and outlier clipping of single trials, using no labels."""
    m = pd.read_parquet(ROOT / "preprocessed_eeg" / a.sub / "experiment_metadata_categories.parquet")
    ses = torch.tensor(m[(m.partition == f"stim_{split}") & ~m.dropped].session.to_numpy(), device=DEV)
    for s in ses.unique() if a.snorm else [None]:
        k = slice(None) if s is None else (ses == s).nonzero()[:, 0]
        v = x[k]
        v = (v - v.mean((0, 2), keepdim=True)) / v.std((0, 2), keepdim=True)
        x[k] = v.clamp(-a.clip, a.clip) if a.clip else v
    return x


def train(a, seed, x, img, feats, ev):
    """ev: (averaged EEG, image index, category) to score. Returns the final query x image similarity."""
    torch.manual_seed(seed)
    ids, inv = img.unique(return_inverse=True)
    order, cnt = inv.argsort(), torch.bincount(inv)
    pos = torch.arange(len(inv), device=DEV) - (cnt.cumsum(0) - cnt)[inv[order]]
    reps = torch.full((len(ids), int(cnt.max())), -1, device=DEV)  # trials of image ids[i], padded with -1
    reps[inv[order], pos] = order

    model = Retriever([f.shape[1] for f in feats], dim=a.dim, bins=a.bins, drop=a.drop, kern=a.kern).to(DEV)
    avg = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema)) if a.ema else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()

    def score():
        net = avg.module if avg else model
        net.eval()
        with torch.no_grad():
            sim = net.eeg(ev[0]) @ net.image([f[ev[1]] for f in feats]).T
        model.train()
        return sim

    for step in range(1, a.steps + 1):
        b = torch.randperm(len(ids), device=DEV)[:a.bs]
        r = reps[b]
        w = (r >= 0).float() * (1 if a.reps == "avg" else torch.rand(r.shape, device=DEV))
        w = (w == w.amax(1, keepdim=True)).float() if a.reps == "single" else w / w.sum(1, keepdim=True)
        xb = torch.einsum("bk,bkct->bct", w, x[r.clamp(min=0)])
        with torch.autocast("cuda", torch.float16):
            z, t = model.eeg(xb), model.image([f[ids[b]] for f in feats])
        logits = z.float() @ t.float().T / a.tau
        y = torch.arange(len(b), device=DEV)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if avg:
            avg.update_parameters(model)
        sched.step()
        if step % (a.steps // 6) == 0 and not a.test:
            print(f"seed {seed} step {step} loss {loss.item():.3f} val {retrieval(score(), ev[2])[1]:.2f}", flush=True)
    return score()


def main():
    a, t0 = parse(), time.time()
    allf = torch.load(ROOT / "feats.pt")
    feats = [allf[k].float().to(DEV) for k in a.targets]
    data = load(a.sub)
    if a.snorm or a.clip:
        data = {s: (clean(a, d[0], s), *d[1:]) for s, d in data.items()}
    x, img, cat = data.pop("train")
    if a.test:
        ev = average(*data["test"])
    else:
        del data["test"]
        # zero-shot validation: 200 whole categories (10 images each), same split for every seed and experiment
        held = torch.isin(cat, torch.tensor(np.random.default_rng(0).choice(cat.unique().cpu().numpy(), 200, replace=False), device=DEV))
        ev = average(x[held], img[held], cat[held])
        x, img = x[~held], img[~held]
    mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True)
    x, ev = x.sub_(mu).div_(sd)[..., a.t0:a.t1], (((ev[0] - mu) / sd)[..., a.t0:a.t1], *ev[1:])

    sims = [train(a, s, x, img, feats, ev) for s in a.seeds]
    res = np.array([retrieval(s, ev[2]) for s in sims])
    ens = retrieval(sum(sims), ev[2])
    print(f"FINAL {'TEST' if a.test else 'val'} top1 {res[:, 0].mean():.2f} top5 {res[:, 1].mean():.2f} "
          f"| seed sd {res[:, 0].std():.2f}/{res[:, 1].std():.2f} | seed-ensemble {ens[0]:.2f}/{ens[1]:.2f} "
          f"| gpu {torch.cuda.max_memory_allocated() / 2**30:.1f}GB | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
