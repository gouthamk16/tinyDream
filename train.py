import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import EEGEncoder, EEGTransformer

ROOT = Path(os.environ.get("EEG_ROOT", "data"))
DEV = "cuda"


@torch.no_grad()
def clip_feats():
    """Frozen CLIP ViT-L/14 features for every stimulus, computed once. Row i = images/{i:05d}.jpg."""
    out = ROOT / "clip_vitl14.pt"
    if out.exists():
        return torch.load(out)
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel

    name = "openai/clip-vit-large-patch14"
    clip = CLIPModel.from_pretrained(name, torch_dtype=torch.float16).to(DEV).eval()
    proc = CLIPImageProcessor.from_pretrained(name)
    files = sorted((ROOT / "stimuli/images").glob("*.jpg"))
    assert all(int(f.stem) == i for i, f in enumerate(files))
    final, mid = [], []
    for i in range(0, len(files), 128):
        px = proc(images=[Image.open(f).convert("RGB") for f in files[i:i + 128]], return_tensors="pt").pixel_values
        o = clip.vision_model(pixel_values=px.to(DEV, torch.float16), output_hidden_states=True)
        final.append(clip.visual_projection(o.pooler_output).float().cpu())
        mid.append(o.hidden_states[12][:, 1:].mean(1).float().cpu())  # mid-depth layer, mean over patches
    feats = {"final": F.normalize(torch.cat(final), dim=-1), "mid": F.normalize(torch.cat(mid), dim=-1)}
    torch.save(feats, out)
    return feats


def load(sub, n_future):
    """EEG + image index per trial, plus the image indices shown at the next n_future positions."""
    d = ROOT / "preprocessed_eeg" / sub
    m = pd.read_parquet(d / "experiment_metadata_categories.parquet")  # rows are in presentation order
    img = m.image_path.str.rsplit("/", n=1).str[-1].str[:-4].astype(int).to_numpy()
    seq = m.groupby(["session", "block_id", "sequence_id"], sort=False).ngroup().to_numpy()
    nxt = np.full((len(m), n_future), -1)
    for k in range(1, n_future + 1):
        same = seq[k:] == seq[:-k]
        nxt[:-k, k - 1] = np.where(same, img[k:], -1)

    out = {}
    for split, part, fname in [("train", "stim_train", "preprocessed_eeg_training_flat_f32.npy"),
                               ("test", "stim_test", "preprocessed_eeg_test_flat_f32.npy")]:
        keep = ((m.partition == part) & ~m.dropped).to_numpy()
        x = torch.from_numpy(np.load(d / fname)).to(DEV)
        assert len(x) == keep.sum()
        out[split] = (x, torch.from_numpy(img[keep]).to(DEV), torch.from_numpy(nxt[keep]).to(DEV))
    # RSVP sequences are pure train or pure test, so future targets never touch test images
    assert not np.isin(out["train"][2].cpu().numpy(), out["test"][1].cpu().numpy()).any()
    return out


def nce(z, t, scale):
    logits = scale * F.normalize(z, dim=-1) @ t.T
    y = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def align(z, t, scale, w_mse=0.1):
    return nce(z, t, scale) + w_mse * (F.normalize(z, dim=-1) - t).pow(2).sum(-1).mean()


@torch.no_grad()
def evaluate(model, x, img, bank):
    """200-way retrieval. 'avg' averages all repetitions of each image first (standard); 'single' is per trial."""
    model.eval()
    ids = img.unique()
    bank = bank[ids]

    def topk(z, tgt):
        sim = F.normalize(z, dim=-1) @ bank.T
        rank = (sim > sim.gather(1, tgt[:, None])).sum(1)
        return (rank < 1).float().mean().item() * 100, (rank < 5).float().mean().item() * 100

    avg = torch.stack([x[img == i].mean(0) for i in ids])
    res = {"avg": topk(model(avg)[0], torch.arange(len(ids), device=DEV))}
    z = torch.cat([model(c)[0] for c in x.split(512)])
    res["single"] = topk(z, torch.searchsorted(ids, img))
    model.train()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sub", default="sub-01")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--early", action="store_true", help="0-200 ms head -> intermediate CLIP layer")
    p.add_argument("--future", type=int, default=0, help="aux heads for the next N images (+200 ms each)")
    p.add_argument("--w_aux", type=float, default=0.3)
    p.add_argument("--wd", type=float, default=1.0)
    p.add_argument("--drop", type=float, default=0.5)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--arch", choices=["tiny", "big"], default="tiny")
    p.add_argument("--win", type=int, default=1000, help="keep the first N ms of each epoch")
    p.add_argument("--single", action="store_true", help="train on one random single trial per image, no mixing")
    p.add_argument("--shuffle_ch", action="store_true", help="randomly permute channel order per training sample")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    feats = {k: v.to(DEV) for k, v in clip_feats().items()}
    data = load(a.sub, a.future)
    t = a.win // 4  # 250 Hz
    data["test"] = (data["test"][0][..., :t], *data["test"][1:])
    x, img, nxt = data["train"]
    x = x[..., :t]

    # hold out 1000 train images (5 x 200-way) to tune without peeking at test
    ids = img.unique()
    val_ids = ids[torch.randperm(len(ids), device=DEV)[:1000]]
    is_val = torch.isin(img, val_ids)
    xv, iv = x[is_val], img[is_val]
    val_chunks = [torch.isin(iv, c) for c in val_ids.view(5, 200)]
    x, img, nxt = x[~is_val], img[~is_val], nxt[~is_val]

    # reps[i] = trial indices of train image ids[i], padded with -1
    ids, inv = img.unique(return_inverse=True)
    order = inv.argsort()
    cnt = torch.bincount(inv)
    pos = torch.arange(len(inv), device=DEV) - (cnt.cumsum(0) - cnt)[inv[order]]
    reps = torch.full((len(ids), int(cnt.max())), -1, device=DEV)
    reps[inv[order], pos] = order

    if a.arch == "big":
        model = EEGTransformer(t=t, drop=a.drop).to(DEV)
    else:
        model = EEGEncoder(t=t, dim=a.dim, early=a.early, future=a.future, drop=a.drop).to(DEV)
    print(f"{a} | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | train images {len(ids)}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler()
    n_steps = len(ids) // a.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * n_steps, pct_start=0.1)

    for ep in range(a.epochs):
        perm = torch.randperm(len(ids), device=DEV)
        tot = 0.0
        for b in perm[:n_steps * a.bs].view(-1, a.bs):
            # Single trials are mostly noise, so each sample is a random convex mix of one image's reps.
            # Future targets get the same mix of each rep's neighbour embeddings.
            r = reps[b]
            w = torch.rand(r.shape, device=DEV) * (r >= 0)
            w = (w == w.max(1, keepdim=True).values).float() if a.single else w / w.sum(1, keepdim=True)
            r = r.clamp(min=0)
            xb = torch.einsum("bk,bkct->bct", w, x[r])
            if a.shuffle_ch:
                xb = xb.gather(1, torch.rand(xb.shape[:2], device=DEV).argsort(1)[..., None].expand_as(xb))
            with torch.autocast("cuda", torch.float16):  # fp16, not bf16: Kaggle T4/P100 lack bf16
                z, mid, fut = model(xb)
            scale = model.logit_scale.clamp(max=4.6).exp()
            loss = align(z.float(), feats["final"][ids[b]], scale)
            if mid is not None:
                loss = loss + a.w_aux * align(mid.float(), feats["mid"][ids[b]], scale)
            for k, zf in enumerate(fut):
                nb = nxt[r, k]
                wk = w * (nb >= 0)
                t = torch.einsum("bk,bkd->bd", wk, feats["final"][nb.clamp(min=0)])
                ok = wk.sum(1) > 0
                loss = loss + a.w_aux / len(fut) * nce(zf[ok].float(), F.normalize(t[ok], dim=-1), scale)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == a.epochs - 1:
            v = np.mean([evaluate(model, xv[m], iv[m], feats["final"])["avg"] for m in val_chunks], 0)
            print(f"ep {ep + 1:3d} loss {tot / n_steps:.3f} | val avg top1/5 {v[0]:.1f}/{v[1]:.1f}")

    t = evaluate(model, *data["test"][:2], feats["final"])
    print(f"TEST 200-way | averaged reps: top1 {t['avg'][0]:.1f} top5 {t['avg'][1]:.1f} "
          f"| single trial: top1 {t['single'][0]:.1f} top5 {t['single'][1]:.1f} (chance 0.5/2.5)")


if __name__ == "__main__":
    main()
