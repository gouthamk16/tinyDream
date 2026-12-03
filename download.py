import argparse
import zipfile
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "Alljoined/Alljoined-1.6M"


def parse_subjects(raw: list[str]) -> list[str]:
    out = []
    for item in raw:
        item = item.strip()
        if item.isdigit():
            out.append(f"sub-{int(item):02d}")
        else:
            out.append(item)
    return out


def download(
    out_dir: Path,
    subjects: list[str],
    include_stimuli: bool = True,
    extract_stimuli: bool = True,
) -> None:
    patterns = [
        "preprocessed_eeg/experiment_metadata_categories.parquet",
        *[f"preprocessed_eeg/{s}/*" for s in subjects],
    ]
    if include_stimuli:
        patterns.append("stimuli.zip")

    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=patterns,
    )

    zip_path = out_dir / "stimuli.zip"
    stim_dir = out_dir / "stimuli"
    if include_stimuli and extract_stimuli and zip_path.exists() and not stim_dir.exists():
        print(f"Extracting {zip_path} -> {stim_dir}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(stim_dir)


def main() -> None:
    p = argparse.ArgumentParser(description="Download Alljoined-1.6M preprocessed EEG and stimuli.")
    p.add_argument("--out", type=Path, default=Path("data"), help="Output directory")
    p.add_argument(
        "--subjects",
        nargs="+",
        default=[f"sub-{i:02d}" for i in range(1, 9)],
        help="Subject IDs (e.g. sub-01 sub-02 or 1 2)",
    )
    p.add_argument("--no-stimuli", action="store_true", help="Skip stimuli.zip")
    p.add_argument("--no-extract", action="store_true", help="Keep stimuli.zip zipped")
    args = p.parse_args()

    subs = parse_subjects(args.subjects)
    print(f"Downloading {len(subs)} subject(s): {', '.join(subs)} -> {args.out}")
    download(
        out_dir=args.out,
        subjects=subs,
        include_stimuli=not args.no_stimuli,
        extract_stimuli=not args.no_extract,
    )
    print("Done.")


if __name__ == "__main__":
    main()
