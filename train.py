"""EEG to image retrieval on Alljoined-1.6M.

python train.py --prepare sub-01 ...   clean and average raw recordings into data/prepared (once per subject, CPU is fine)
python train.py                        train a model for each prepared subject and score them
python train.py --shared               train one model on all of them together
"""
import argparse
import copy
import os
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model import Retriever

ROOT = Path(os.environ.get("EEG_ROOT", "data"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 4096  # trials handled at once
NOISE_STRIDE = 4  # noise of every 4th image is plenty and saves GPU memory

WINDOW = 150  # samples of 4 ms, so 600 ms from image onset
CLIP_SD = 2.0  # single trials are clipped at this many standard deviations
ALIGN_SHARE = 0.5  # how far each session's channel covariance moves towards the average one
COVARIANCE_RIDGE = 0.05
POWER_EXPONENT = -0.5  # weight of a trial's channel in an average, as a power of its mean square

VALIDATION_CATEGORIES = 200
TARGETS = ["rn50.l1.g4.blur", "rn50.l2.g4.blur", "rn50.l3.g2.blur", "rn50.l4.g2.blur",
           "rn50z.l1.g4.blur", "rn50z.l2.g4.blur", "rn50z.l3.g2.blur", "dino.l6", "dino.l9"]
TARGET_DIRECTIONS = 256  # principal directions kept of each target
TEMPERATURE = 0.1
EVALUATIONS_PER_RUN = 4


# ---- preparing one subject ----

class Trials(NamedTuple):
    eeg: torch.Tensor  # (trials, channels, samples)
    image: torch.Tensor
    category: torch.Tensor
    session: torch.Tensor
    position: torch.Tensor  # place of the image in its stream of 20


def load_trials(folder, metadata, split, file_name):
    rows = metadata[(metadata.partition == split) & ~metadata.dropped]
    raw = np.load(folder / file_name, allow_pickle=True)
    eeg = torch.from_numpy(np.asarray(raw["preprocessed_eeg_data"], dtype=np.float32))
    assert len(eeg) == len(rows), (folder, split, len(eeg), len(rows))
    image = rows.image_path.str.rsplit("/", n=1).str[-1].str[:-4].astype(int)
    columns = [image, rows.category_num, rows.session, rows.sequence_image_id]
    return Trials(eeg, *(torch.tensor(column.to_numpy(dtype=np.int64)) for column in columns))


def remove_position_response(train, test):
    """The response also depends on where in its stream an image falls, which says nothing about the image."""
    train_group = train.session * 100 + train.position
    test_group = test.session * 100 + test.position
    for group in train_group.unique():
        response = train.eeg[train_group == group].mean(0)
        train.eeg[train_group == group] -= response
        test.eeg[test_group == group] -= response


def symmetric_power(matrix, exponent):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors * values**exponent @ vectors.T


def align_sessions(train, test):
    """Move each session's channel covariance part of the way to the average over sessions, in place."""
    identity = torch.eye(train.eeg.shape[1])
    covariances = {}
    for session in train.session.unique().tolist():
        eeg = train.eeg[train.session == session]
        total = sum(torch.einsum("nct,ndt->cd", chunk, chunk) for chunk in eeg.split(CHUNK))
        covariances[session] = total / (len(eeg) * eeg.shape[2]) + COVARIANCE_RIDGE * identity
    target = symmetric_power(sum(covariances.values()) / len(covariances), 0.5)
    for session, covariance in covariances.items():
        full_move = target @ symmetric_power(covariance, -0.5)
        mixing = ALIGN_SHARE * full_move + (1 - ALIGN_SHARE) * identity
        for trials in (train, test):
            for rows in (trials.session == session).nonzero()[:, 0].split(CHUNK):
                trials.eeg[rows] = mixing @ trials.eeg[rows]


def average_repeats(trials):
    """Weighted mean over the repeats of each image, quieter trials counting more -> (eeg, image, category)."""
    weight = trials.eeg.square().mean(2, keepdim=True) ** POWER_EXPONENT
    assert weight.isfinite().all()
    images, row = trials.image.unique(return_inverse=True)
    weight_sum = torch.zeros(len(images), *weight.shape[1:]).index_add_(0, row, weight)
    eeg_sum = torch.zeros(len(images), *trials.eeg.shape[1:]).index_add_(0, row, trials.eeg * weight)
    category = torch.zeros_like(images).scatter_(0, row, trials.category)
    return eeg_sum / weight_sum, images, category


def repeat_noise(trials):
    """Difference of two repeats of each image, scaled to the noise of one trial. Zero where an image has one trial."""
    images, row = trials.image.unique(return_inverse=True)
    order = row.argsort(stable=True)
    count = torch.bincount(row)
    first = count.cumsum(0) - count
    second = first + (count > 1)
    return (trials.eeg[order[first]] - trials.eeg[order[second]]) / 2**0.5


def prepare(subject):
    folder = ROOT / "preprocessed_eeg" / subject
    metadata = pd.read_parquet(folder / "experiment_metadata_categories.parquet")
    train = load_trials(folder, metadata, "stim_train", "preprocessed_eeg_training_flat.npy")
    test = load_trials(folder, metadata, "stim_test", "preprocessed_eeg_test_flat.npy")
    for trials in (train, test):
        trials.eeg.sub_(trials.eeg.mean(2, keepdim=True))
    remove_position_response(train, test)
    mean = train.eeg.mean((0, 2), keepdim=True)
    sd = train.eeg.std((0, 2), keepdim=True)
    for trials in (train, test):
        trials.eeg.sub_(mean).div_(sd).clamp_(-CLIP_SD, CLIP_SD)
    align_sessions(train, test)

    train_eeg, train_image, train_category = average_repeats(train)
    test_eeg, test_image, test_category = average_repeats(test)
    noise = repeat_noise(train)
    mean = train.eeg.mean((0, 2), keepdim=True)
    sd = train.eeg.std((0, 2), keepdim=True)
    out = ROOT / "prepared" / f"{subject}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({
        "train_eeg": ((train_eeg - mean) / sd)[..., :WINDOW].half(), "train_noise": (noise / sd)[..., :WINDOW].half(),
        "train_image": train_image, "train_category": train_category,
        "test_eeg": ((test_eeg - mean) / sd)[..., :WINDOW].half(), "test_image": test_image, "test_category": test_category,
    }, out)
    print(f"{subject} train {tuple(train_eeg.shape)} test {tuple(test_eeg.shape)} channel sd {sd.min():.3f} to {sd.max():.3f}", flush=True)


# ---- scoring, frozen during autoresearch ----

def retrieval(similarity, category):
    """200-way top-1/top-5 (%) from a square query x image similarity, distractors from other categories only.

    With exactly 199 distractors this is the plain rank. With more, it is the expected accuracy over
    random 200-way galleries, which is far less noisy than drawing a few of them.
    """
    other = category[:, None] != category[None]
    distractors = other.sum(1)
    own = similarity.diag()[:, None]
    # ties cost half, so a collapsed model can't win
    better = (((similarity > own) + 0.5 * (similarity == own)) * other).sum(1)
    if (distractors == 199).all():
        return [(better < k).float().mean().item() * 100 for k in (1, 5)]
    share_better = (better / distractors).double().clamp(1e-12, 1 - 1e-12)
    ranks = torch.distributions.Binomial(199, share_better)
    chance = torch.stack([ranks.log_prob(torch.tensor(float(k), device=similarity.device)).exp() for k in range(5)])
    return [chance[0].mean().item() * 100, chance.sum(0).mean().item() * 100]


# ---- training ----

class Dataset(NamedTuple):
    """Subjects come first in every EEG tensor; the images are the same for all of them."""
    eeg: torch.Tensor  # (subjects, images, channels, samples), mean over repeats
    noise: torch.Tensor  # the difference of two repeats, for every NOISE_STRIDE-th image
    image: torch.Tensor
    query_eeg: torch.Tensor  # (subjects, queries, channels, samples)
    query_image: torch.Tensor
    query_category: torch.Tensor


def load_dataset(subjects, use_test):
    """Queries are the test images, or 200 whole training categories that are then left out of training."""
    for index, subject in enumerate(subjects):
        saved = torch.load(ROOT / "prepared" / f"{subject}.pt")
        if index == 0:
            train_image, train_category = saved["train_image"], saved["train_category"]
            categories = train_category.unique().numpy()
            held_categories = np.random.default_rng(0).choice(categories, VALIDATION_CATEGORIES, replace=False)
            held = torch.isin(train_category, torch.tensor(held_categories))
            test_image, test_category = saved["test_image"], saved["test_category"]
            kept = torch.ones_like(held) if use_test else ~held
            query_count = len(test_image) if use_test else int(held.sum())
            shape = saved["train_eeg"].shape[1:]
            # filled in place, because stacking 20 subjects would need twice the GPU memory for a moment
            eeg = torch.empty(len(subjects), int(kept.sum()), *shape, dtype=torch.half, device=DEVICE)
            noise = torch.empty(len(subjects), len(range(0, eeg.shape[1], NOISE_STRIDE)), *shape, dtype=torch.half, device=DEVICE)
            query_eeg = torch.empty(len(subjects), query_count, *shape, dtype=torch.half, device=DEVICE)
        assert torch.equal(saved["train_image"], train_image) and torch.equal(saved["test_image"], test_image), subject
        eeg[index] = saved["train_eeg"][kept]
        noise[index] = saved["train_noise"][kept][::NOISE_STRIDE]
        query_eeg[index] = saved["test_eeg"] if use_test else saved["train_eeg"][held]
    query_image = test_image if use_test else train_image[held]
    query_category = test_category if use_test else train_category[held]
    return Dataset(eeg, noise, train_image[kept].to(DEVICE), query_eeg, query_image.to(DEVICE), query_category.to(DEVICE))


def load_targets(names, train_image):
    """Image features by image number, reduced to the main directions of the training images."""
    stored = {}
    for path in sorted(ROOT.glob("feats*.pt")):
        stored.update(torch.load(path, mmap=True))
    targets = []
    for name in names:
        features = stored[name].to(DEVICE).float()
        seen = features[train_image]
        directions = torch.linalg.eigh(seen.T @ seen)[1][:, -TARGET_DIRECTIONS:]  # not centred, that costs accuracy
        targets.append((features @ directions).half())
    return targets


@torch.no_grad()
def score(model, data, targets):
    """[top-1, top-5] of every subject, as a (subjects, 2) array."""
    images = model.image([target[data.query_image].float() for target in targets]).T
    results = []
    for index in range(len(data.eeg)):
        subject = torch.tensor([index], device=DEVICE)
        reference = torch.cat([model.eeg(chunk.float(), subject) @ images for chunk in data.eeg[index].split(1024)])
        # some images match any EEG, so discount each one by how well it matches this subject's training EEG
        popularity = TEMPERATURE * (reference / TEMPERATURE).logsumexp(0)
        similarity = model.eeg(data.query_eeg[index].float(), subject) @ images - popularity
        results.append(retrieval(similarity, data.query_category))
    return np.array(results)


def fit(model, data, targets, args, steps, lr, wd):
    subjects, images = data.eeg.shape[:2]
    model.remix.requires_grad_(subjects > 1 and not args.no_remix)
    shared = [parameter for name, parameter in model.named_parameters() if name != "remix"]
    optimizer = torch.optim.AdamW([{"params": shared, "weight_decay": wd},
                                   {"params": [model.remix], "weight_decay": args.remix_wd}], lr=lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(DEVICE)
    answer = torch.arange(min(args.bs, images), device=DEVICE)

    for step in range(1, steps + 1):
        # every image at most once per batch, so that all others are true negatives
        chosen = torch.randperm(images, device=DEVICE)[:args.bs]
        subject = torch.randint(subjects, chosen.shape, device=DEVICE)
        noise_source = torch.randint(data.noise.shape[1], chosen.shape, device=DEVICE)
        eeg = data.eeg[subject, chosen].float() + args.noise * data.noise[subject, noise_source].float()
        with torch.autocast(DEVICE, torch.float16):
            eeg_embedding = model.eeg(eeg, subject)
            image_embedding = model.image([target[data.image[chosen]].float() for target in targets])
        logits = eeg_embedding.float() @ image_embedding.float().T / TEMPERATURE
        loss = (F.cross_entropy(logits, answer) + F.cross_entropy(logits.T, answer)) / 2
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step % (steps // EVALUATIONS_PER_RUN) == 0 and step < steps and not args.test:
            print(f"step {step} loss {loss.item():.3f} val {score(model, data, targets)[:, 1].mean():.2f}", flush=True)


def train(args, seed, data, targets):
    """Scores of every subject in data, from one model or from a copy of it fine-tuned on each of them."""
    torch.manual_seed(seed)
    subjects = len(data.eeg)
    model = Retriever([target.shape[1] for target in targets], subjects, hidden=args.hidden).to(DEVICE)
    fit(model, data, targets, args, args.steps, args.lr, args.wd)
    results = score(model, data, targets)
    if not args.finetune:
        return results

    print(f"before fine-tuning top1 {results[:, 0].mean():.2f} top5 {results[:, 1].mean():.2f}", flush=True)
    for index in range(subjects):
        own_data = data._replace(eeg=data.eeg[index:index + 1], noise=data.noise[index:index + 1],
                                 query_eeg=data.query_eeg[index:index + 1])
        own_model = copy.deepcopy(model)
        own_model.remix = torch.nn.Parameter(model.remix[index:index + 1].detach().clone())
        fit(own_model, own_data, targets, args, args.finetune, args.finetune_lr, args.finetune_wd)
        results[index] = score(own_model, own_data, targets)[0]
    return results


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", nargs="+", metavar="SUBJECT", help="clean these raw recordings, then stop")
    parser.add_argument("--subjects", nargs="+", help="default: all prepared ones")
    parser.add_argument("--shared", action="store_true", help="train one model on all subjects instead of one each")
    parser.add_argument("--targets", nargs="+", default=TARGETS, help="keys of feats*.pt; .gN keeps an N x N grid of positions")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--bs", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=20.0)
    parser.add_argument("--no-remix", action="store_true", help="treat all subjects as one person")
    parser.add_argument("--remix-wd", type=float, default=1.0)
    parser.add_argument("--finetune", type=int, default=0, metavar="STEPS", help="after --shared, train a copy on each subject")
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--finetune-wd", type=float, default=20.0)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--noise", type=float, default=0.3, help="scale of added single-trial noise")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--test", action="store_true", help="milestones only: train on every category, score the test set")
    return parser.parse_args()


def main():
    args, start = parse_arguments(), time.time()
    if args.prepare:
        for subject in args.prepare:
            prepare(subject)
        return

    subjects = args.subjects or sorted(path.stem for path in (ROOT / "prepared").glob("sub-*.pt"))
    groups = [subjects] if args.shared else [[subject] for subject in subjects]
    results = []  # one (seeds, subjects, 2) array per group
    for group in groups:
        data = load_dataset(group, args.test)
        targets = load_targets(args.targets, data.image)
        results.append(np.stack([train(args, seed, data, targets) for seed in args.seeds]))
        del data
    results = np.concatenate(results, axis=1)

    for subject, (top1, top5) in zip(subjects, results.mean(0)):
        print(f"{subject} top1 {top1:.2f} top5 {top5:.2f}")
    top1, top5 = results.mean((0, 1))
    sd1, sd5 = results.mean(1).std(0)
    memory = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0
    print(f"FINAL {'TEST' if args.test else 'val'} top1 {top1:.2f} top5 {top5:.2f} | seed sd {sd1:.2f}/{sd5:.2f} "
          f"| {len(subjects)} subjects | gpu {memory:.1f}GB | {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
