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
    """{split: (single trials, image index, category, session, position in the image stream), one row per trial}"""
    d = ROOT / "preprocessed_eeg" / sub
    m = pd.read_parquet(d / "experiment_metadata_categories.parquet")
    out = {}
    for split, name in [("train", "training"), ("test", "test")]:
        k = m[(m.partition == f"stim_{split}") & ~m.dropped]
        x = torch.from_numpy(np.load(d / f"preprocessed_eeg_{name}_flat_f32.npy")).to(DEV)
        assert len(x) == len(k)
        img = k.image_path.str.rsplit("/", n=1).str[-1].str[:-4].astype(int).to_numpy(dtype=np.int64)
        out[split] = x, torch.tensor(img, device=DEV), *(torch.tensor(k[c].to_numpy(dtype=np.int64), device=DEV) for c in ("category_num", "session", "sequence_image_id"))
    return out


def average(x, img, cat, w):
    """Weighted mean over all repetitions of each image -> (x, img, cat), one row per image."""
    ids, inv = img.unique(return_inverse=True)
    n = torch.zeros(len(ids), *w.shape[1:], device=DEV).index_add_(0, inv, w)
    s = torch.zeros(len(ids), *x.shape[1:], device=DEV).index_add_(0, inv, x * w)
    return s / n, ids, torch.zeros_like(ids).scatter_(0, inv, cat)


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
    p.add_argument("--targets", nargs="+", default=["rn50.l1.g4.blur", "rn50.l2.g4.blur", "rn50.l3.g2.blur", "rn50.l4.g2.blur",
                            "rn50z.l1.g4.blur", "rn50z.l2.g4.blur", "rn50z.l3.g2.blur", "dino.l6", "dino.l9"],
                   help="keys of feats*.pt; .gN keeps an N x N grid of positions")
    p.add_argument("--t0", type=int, default=0)
    p.add_argument("--t1", type=int, default=150, help="window in samples of 4 ms")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=20.0)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=2.0, help="clip single trials at this many sd before averaging")
    p.add_argument("--iv", type=float, default=0.5, help="weight trials by power ** -iv when averaging")
    p.add_argument("--ivdim", choices=["trial", "chan"], default="chan")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--noise", type=float, default=0.3, help="scale of added EEG noise, the difference of two trials of one image")
    p.add_argument("--drift", type=int, default=1, help="remove this many slowest cosines from each trial, 1 is the mean")
    p.add_argument("--align", type=float, default=0.5, help="how far to map each session's channel covariance onto the average one")
    p.add_argument("--pca", type=int, default=256, help="keep this many principal directions of each target")
    p.add_argument("--encoder", action="store_true", help="also score with a model that predicts EEG from images")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--test", action="store_true", help="milestones only: train on every category, score the test set")
    return p.parse_args()


def align(data, mu, sd, s):
    """Move each session's channel covariance a fraction s of the way to the average over sessions, in place."""
    x, sess = data["train"][0], data["train"][3]
    eye = torch.eye(x.shape[1], device=DEV)
    covs = {}
    for g in sess.unique().tolist():
        i = (sess == g).nonzero()[:, 0]
        covs[g] = sum(torch.einsum("nct,ndt->cd", z, z) for z in ((x[j] - mu) / sd for j in i.split(4096))) / (len(i) * x.shape[2]) + 0.05 * eye
    root = lambda c, p: (lambda e, v: v * e**p @ v.T)(*torch.linalg.eigh(c))
    mean = root(sum(covs.values()) / len(covs), 0.5)
    for g, c in covs.items():
        w = s * mean @ root(c, -0.5) + (1 - s) * eye
        for d in data.values():
            for j in (d[3] == g).nonzero()[:, 0].split(4096):
                d[0][j] = w @ ((d[0][j] - mu) / sd) * sd + mu


def train(a, seed, x, img, tw, feats, ev):
    """ev: (averaged EEG, image index, category) to score. Returns the final query x image similarity."""
    torch.manual_seed(seed)
    ids, inv = img.unique(return_inverse=True)
    order, cnt = inv.argsort(), torch.bincount(inv)
    pos = torch.arange(len(inv), device=DEV) - (cnt.cumsum(0) - cnt)[inv[order]]
    reps = torch.full((len(ids), int(cnt.max())), -1, device=DEV)  # trials of image ids[i], padded with -1
    reps[inv[order], pos] = order

    model = Retriever([f.shape[1] for f in feats], drop=a.drop, hidden=a.hidden).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()

    def merge(r, w):
        """Weighted mean of the trials in each row of r."""
        i, k = (r >= 0).nonzero(as_tuple=True)
        w = w / w.sum(1, keepdim=True)
        return torch.zeros(len(r), *x.shape[1:], device=DEV).index_add_(0, i, x[r[i, k]] * w[i, k, :, None])

    def score():
        model.eval()
        with torch.no_grad():
            t = model.image([f[ev[1]].float() for f in feats]).T
            ref = torch.cat([model.eeg(merge(r, (r >= 0)[..., None] * tw[r.clamp(min=0), :, 0])) @ t for r in reps.split(1024)])
            # some images match any EEG, so discount each one by how well it matches the training EEG
            sim = model.eeg(ev[0]) @ t - a.tau * (ref / a.tau).logsumexp(0)
        model.train()
        return sim

    for step in range(1, a.steps + 1):
        b = torch.randperm(len(ids), device=DEV)[:a.bs]
        r = reps[b]
        xb = merge(r, (r >= 0)[..., None] * tw[r.clamp(min=0), :, 0])
        if a.noise:
            q = reps[torch.randperm(len(ids), device=DEV)[:a.bs], :2]
            xb += a.noise / 2**0.5 * (x[q[:, 0]] - x[q[:, 1].clamp(min=0)]) * (q[:, 1] >= 0)[:, None, None]
        with torch.autocast("cuda", torch.float16):
            z, t = model.eeg(xb), model.image([f[ids[b]].float() for f in feats])
        logits = z.float() @ t.float().T / a.tau
        y = torch.arange(len(b), device=DEV)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % (a.steps // 6) == 0 and not a.test:
            print(f"seed {seed} step {step} loss {loss.item():.3f} val {retrieval(score(), ev[2])[1]:.2f}", flush=True)
    return score()


def encoding_scores(train_eeg, train_features, query_eeg, gallery_features, ridge, shrinkage):
    """Log-likelihood ratio of each query EEG under the EEG a ridge regression predicts for each gallery image.

    train_eeg and query_eeg are images x (channels * time), averaged over trials.
    """
    feature_mean = train_features.mean(0)
    eeg_mean = train_eeg.mean(0)
    features = train_features - feature_mean
    eeg = train_eeg - eeg_mean
    penalty = ridge * len(features) * torch.eye(features.shape[1], device=DEV)
    weights = torch.linalg.solve(features.T @ features + penalty, features.T @ eeg)

    residual = eeg - features @ weights
    noise_cov = residual.T @ residual / len(residual)
    noise_cov += shrinkage * noise_cov.diag().mean() * torch.eye(len(noise_cov), device=DEV)

    predicted = (gallery_features - feature_mean) @ weights
    whitened = torch.linalg.solve(noise_cov, predicted.T)
    return (query_eeg - eeg_mean) @ whitened - (predicted.T * whitened).sum(0) / 2


def compare_encoders(train_trials, train_images, train_categories, trial_weights, feats, ev, sims):
    """Print how the encoding model scores alone and mixed with the trained models."""
    train_eeg, image_ids, _ = average(train_trials, train_images, train_categories, trial_weights)
    scaled = []
    for target in feats:
        target = target.float()
        spread = target[image_ids].var(0).sum().sqrt()  # every target gets the same total variance
        scaled.append(target / spread)
    features = torch.cat(scaled, 1)

    mixes = {"seed 0": sims[0], "all seeds": sum(sims)}
    for ridge in (0.001, 0.01, 0.1, 1.0):
        for shrinkage in (0.01, 0.1, 1.0):
            encoded = encoding_scores(train_eeg.flatten(1), features[image_ids], ev[0].flatten(1), features[ev[1]], ridge, shrinkage)
            results = ["alone {:.2f}/{:.2f}".format(*retrieval(encoded, ev[2]))]
            for name, sim in mixes.items():
                for share in (0.1, 0.25, 0.5):
                    mixed = (1 - share) * sim / sim.std() + share * encoded / encoded.std()
                    results.append("{} + {} {:.2f}/{:.2f}".format(name, share, *retrieval(mixed, ev[2])))
            print(f"encoder ridge {ridge} shrinkage {shrinkage}: " + " | ".join(results), flush=True)


def main():
    a, t0 = parse(), time.time()
    data = load(a.sub)
    n = data["train"][0].shape[2]
    q = torch.cos(torch.pi / n * (torch.arange(n, device=DEV) + 0.5)[:, None] * torch.arange(a.drift, device=DEV))
    q /= q.norm(dim=0)
    for d in data.values():
        for c in d[0].split(4096):
            c -= c @ q @ q.T
    # the response also depends on where in its stream of 20 an image falls, which says nothing about the image
    pos = {k: d[3] * 100 + d[4] for k, d in data.items()}
    for g in pos["train"].unique():
        m = data["train"][0][pos["train"] == g].mean(0)
        for k, d in data.items():
            d[0][pos[k] == g] -= m
    mu, sd = data["train"][0].mean((0, 2), keepdim=True), data["train"][0].std((0, 2), keepdim=True)
    for d in data.values():
        d[0].clamp_(mu - a.clip * sd, mu + a.clip * sd)
    if a.align:
        align(data, mu, sd, a.align)
    tw = {k: torch.cat([((c - mu) / sd).square().mean((1, 2) if a.ivdim == "trial" else 2, keepdim=True) for c in d[0].split(4096)]) ** -a.iv for k, d in data.items()}
    assert all(w.isfinite().all() for w in tw.values())
    x, img, cat = data.pop("train")[:3]
    if a.test:
        ev = average(*data["test"][:3], tw["test"])
    else:
        del data["test"]
        # zero-shot validation: 200 whole categories (10 images each), same split for every seed and experiment
        held = torch.isin(cat, torch.tensor(np.random.default_rng(0).choice(cat.unique().cpu().numpy(), 200, replace=False), device=DEV))
        ev = average(x[held], img[held], cat[held], tw["train"][held])
        x, img, tw["train"] = x[~held], img[~held], tw["train"][~held]
    mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True)
    x, ev = x.sub_(mu).div_(sd)[..., a.t0:a.t1].half(), (((ev[0] - mu) / sd)[..., a.t0:a.t1], *ev[1:])
    torch.cuda.empty_cache()  # the setup copies would otherwise crowd out the targets
    allf = {k: v for f in sorted(ROOT.glob("feats*.pt")) for k, v in torch.load(f, mmap=True).items()}
    feats = []
    for k in a.targets:
        f = allf[k].to(DEV).float()
        g = f[img.unique()]
        feats.append((f @ torch.linalg.eigh(g.T @ g)[1][:, -a.pca:]).half())  # not centred, that costs accuracy

    sims = [train(a, s, x, img, tw["train"], feats, ev) for s in a.seeds]
    if a.encoder:
        compare_encoders(x, img, cat[~held], tw["train"], feats, ev, sims)
    res = np.array([retrieval(s, ev[2]) for s in sims])
    ens = retrieval(sum(sims), ev[2])
    print(f"FINAL {'TEST' if a.test else 'val'} top1 {res[:, 0].mean():.2f} top5 {res[:, 1].mean():.2f} "
          f"| seed sd {res[:, 0].std():.2f}/{res[:, 1].std():.2f} | seed-ensemble {ens[0]:.2f}/{ens[1]:.2f} "
          f"| gpu {torch.cuda.max_memory_allocated() / 2**30:.1f}GB | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
