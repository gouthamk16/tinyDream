# autoresearch: tinyDream

An autonomous search for the best EEG -> image retrieval model on Alljoined-1.6M, sub-01. Same method as
tinyDiffusion and lc-act, adapted to a noisy metric and to Kaggle.

**Goal:** beat the best published Alljoined 200-way result, 23.43 top-1 / 48.88 top-5 (arXiv:2612.16287, 20-subject
average, so only a rough target for one subject). Published ENIGMA: 6.00 / 16.25.

## The ruler (frozen, do not modify)

`load`, `average`, `retrieval` and the held-out split in `train.py`.

- **`val top5`** decides. 200 training categories (2,000 images) are held out whole, so val is zero-shot like the test
  set. It is the expected 200-way accuracy over random galleries. Chance is 0.5 / 2.5.
- Val EEG averages ~4 repeats, test ~81, so val numbers are far below test numbers. Compare val only with val.
- **Test is not for choosing.** Run `--test` only on a new champion at a milestone, and report every such run.
- Neighbouring images in the RSVP stream are never inputs.

## Rules

- Edit `model.py` and the "fair game" half of `train.py`. Two code files, lean. No new packages.
- Every experiment runs 3 seeds and at most 20 minutes on one T4. Never on the laptop.
- **Keep** when mean val top5 beats the champion by more than the noise floor. On a tie, the simpler or faster side wins.
- Batches are parallel, so ideas in one batch all start from the same champion. Re-test winners together before keeping both.
- Prefer ideas about signal and architecture over knobs. Knobs once ideas stall.

## Loop

1. Commit the idea on `autoresearch/<tag>` (local), or use a flag on the champion commit.
2. `python runs/kaggle/launch.py <slug> '[["tag", "<commit>", "--flags"], ...]'`
3. Read each `FINAL` line. No `FINAL` line means a crash: read the log, fix or drop.
4. Append every run to `runs/results.tsv` (untracked): `commit val_top1 val_top5 seed_sd ens_top5 status description`.
5. Better: make it the default and advance the branch. Otherwise: revert.
