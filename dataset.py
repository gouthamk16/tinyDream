import bisect
import os
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SPLIT_CFG = {
    "train": ("stim_train", "preprocessed_eeg_training_flat.npy"),
    "test": ("stim_test", "preprocessed_eeg_test_flat.npy"),
}


def ensure_f32_npy(src: Path) -> Path:
    """Unpack Alljoined pickled float64 dict once into a memmap-able float32 .npy."""
    dst = src.with_name(f"{src.stem}_f32.npy")
    if dst.exists():
        return dst
    if not src.exists():
        raise FileNotFoundError(f"Missing EEG file: {src}")

    print(f"Caching float32 memmap: {src.name} -> {dst.name}", flush=True)
    with src.open("rb") as f:
        payload = pickle.load(f)
    arr = np.asarray(payload.pop("preprocessed_eeg_data"), dtype=np.float32)
    del payload

    tmp = dst.with_name(f"{dst.stem}.tmp.npy")
    np.save(tmp, arr)
    del arr
    os.replace(tmp, dst)
    return dst


def discover_subjects(eeg_root: Path, split: str) -> list[str]:
    _, fname = SPLIT_CFG[split]
    f32_name = f"{Path(fname).stem}_f32.npy"
    subs = []
    for sub_dir in sorted(eeg_root.glob("sub-*")):
        has_eeg = (sub_dir / fname).exists() or (sub_dir / f32_name).exists()
        has_meta = (sub_dir / "experiment_metadata_categories.parquet").exists()
        if has_eeg and has_meta:
            subs.append(sub_dir.name)
    return subs


def _load_subject_meta(sub_dir: Path, split: str) -> tuple[Path, pd.DataFrame]:
    part, fname = SPLIT_CFG[split]
    arr_path = ensure_f32_npy(sub_dir / fname)
    df = pd.read_parquet(sub_dir / "experiment_metadata_categories.parquet")
    df = df[(df["partition"] == part) & (~df["dropped"])].reset_index(drop=True)

    shape = np.load(arr_path, mmap_mode="r").shape
    if len(df) != shape[0]:
        raise ValueError(f"{sub_dir.name}/{split}: {len(df)} meta rows != {shape[0]} EEG trials")
    return arr_path, df


class AlljoinedDataset(Dataset):
    """Multi-subject PyTorch Dataset over Alljoined-1.6M preprocessed EEG trials."""

    def __init__(
        self,
        root: str | Path = "data",
        subjects: Sequence[str] | None = None,
        split: str = "train",
        load_images: bool = False,
        image_transform: Callable | None = None,
        eeg_transform: Callable | None = None,
    ) -> None:
        if split not in SPLIT_CFG:
            raise ValueError(f"split must be one of {list(SPLIT_CFG)}, got {split!r}")

        self.root = Path(root)
        self.stim_dir = self.root / "stimuli" / "images"
        self.split = split
        self.load_images = load_images
        self.image_transform = image_transform
        self.eeg_transform = eeg_transform

        eeg_root = self.root / "preprocessed_eeg"
        self.subjects = list(subjects) if subjects is not None else discover_subjects(eeg_root, split)
        if not self.subjects:
            raise FileNotFoundError(f"No subjects found for split={split!r} under {eeg_root}")

        self._arr_paths: list[Path] = []
        self._meta: list[dict[str, np.ndarray]] = []
        self._offsets: list[int] = [0]
        self._mmaps: dict[int, np.ndarray] = {}

        for sub in self.subjects:
            arr_path, df = _load_subject_meta(eeg_root / sub, split)
            self._arr_paths.append(arr_path)
            self._meta.append({
                "image_fname": np.array([p.rsplit("/", 1)[-1] for p in df["image_path"]], dtype=object),
                "subject_id": df["subject"].to_numpy(dtype=np.int64),
                "category_id": df["category_num"].to_numpy(dtype=np.int64),
                "super_category_id": df["super_category_id"].to_numpy(dtype=np.int64),
                "session": df["session"].to_numpy(dtype=np.int64),
            })
            self._offsets.append(self._offsets[-1] + len(df))

    def __len__(self) -> int:
        return self._offsets[-1]

    def _get_mmap(self, sub_idx: int) -> np.ndarray:
        arr = self._mmaps.get(sub_idx)
        if arr is None:
            arr = np.load(self._arr_paths[sub_idx], mmap_mode="r")
            self._mmaps[sub_idx] = arr
        return arr

    def _load_image(self, img_path: Path) -> torch.Tensor:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            if self.image_transform is not None:
                return self.image_transform(rgb)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx: int) -> dict:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)

        sub_idx = bisect.bisect_right(self._offsets, idx) - 1
        local_idx = idx - self._offsets[sub_idx]

        eeg = torch.from_numpy(np.array(self._get_mmap(sub_idx)[local_idx], copy=True))
        if self.eeg_transform is not None:
            eeg = self.eeg_transform(eeg)

        m = self._meta[sub_idx]
        img_path = self.stim_dir / m["image_fname"][local_idx]
        sample = {
            "eeg": eeg,
            "subject_id": int(m["subject_id"][local_idx]),
            "category_id": int(m["category_id"][local_idx]),
            "super_category_id": int(m["super_category_id"][local_idx]),
            "session": int(m["session"][local_idx]),
            "image_path": str(img_path),
        }
        if self.load_images:
            sample["image"] = self._load_image(img_path)
        return sample


def make_dataloader(
    root: str | Path = "data",
    subjects: Sequence[str] | None = None,
    split: str = "train",
    batch_size: int = 64,
    shuffle: bool | None = None,
    num_workers: int = 0,
    load_images: bool = False,
    image_transform: Callable | None = None,
    eeg_transform: Callable | None = None,
) -> DataLoader:
    ds = AlljoinedDataset(
        root=root,
        subjects=subjects,
        split=split,
        load_images=load_images,
        image_transform=image_transform,
        eeg_transform=eeg_transform,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train") if shuffle is None else shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Smoke-test Alljoined-1.6M DataLoader.")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    for sp in ("train", "test"):
        loader = make_dataloader(
            root=args.root,
            subjects=args.subjects,
            split=sp,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            load_images=True,
        )
        batch = next(iter(loader))
        print(
            f"[{sp}] subjects={loader.dataset.subjects} total={len(loader.dataset):,} "
            f"eeg={tuple(batch['eeg'].shape)} {batch['eeg'].dtype} "
            f"img={tuple(batch['image'].shape)}",
            flush=True,
        )
