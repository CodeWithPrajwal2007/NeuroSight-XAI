"""Clean, deduplicate, and split the 4-class brain MRI dataset into CSVs."""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import LABEL_TO_IDX, SEED, SPLITS_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_ALIASES = {
    **{k: k for k in LABEL_TO_IDX},
    "no_tumor": "notumor",
    "no tumor": "notumor",
}


def compute_image_hash(path: Path) -> str | None:
    """Return an MD5 hash of the decoded RGB image, or None if corrupted."""
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return hashlib.md5(rgb.tobytes()).hexdigest()
    except Exception:
        return None


def collect_images(data_dir: Path) -> tuple[list[dict], int, int]:
    """Scan data_dir for class folders, verify images, and deduplicate."""
    records: list[dict] = []
    seen_hashes: set[str] = set()
    corrupted = 0
    duplicates = 0

    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        raw_class = path.parent.name.strip().lower()
        class_name = CLASS_ALIASES.get(raw_class)
        if class_name is None:
            continue

        img_hash = compute_image_hash(path)
        if img_hash is None:
            corrupted += 1
            continue

        if img_hash in seen_hashes:
            duplicates += 1
            continue

        seen_hashes.add(img_hash)
        records.append(
            {
                "image_path": path.relative_to(data_dir).as_posix(),
                "label": LABEL_TO_IDX[class_name],
                "class_name": class_name,
            }
        )

    return records, corrupted, duplicates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean, deduplicate, and split the 4-class brain MRI dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(r"D:\Projects\college\.Isolated\NeuroSight XAI"),
        help="Path to the root dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SPLITS_DIR,
        help="Directory to write train.csv, val.csv, and test.csv.",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    args = parser.parse_args()

    if not args.data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    print(f"Scanning {args.data_dir} ...")
    records, corrupted, duplicates = collect_images(args.data_dir)
    if not records:
        raise RuntimeError(
            "No valid images found. Expected class folders: "
            f"{list(LABEL_TO_IDX.keys())}"
        )

    df = pd.DataFrame(records)
    print(f"Valid unique images: {len(df)}")
    print(f"Corrupted skipped:   {corrupted}")
    print(f"Duplicates removed:  {duplicates}")
    print("\nClass distribution:")
    print(df["class_name"].value_counts().to_string())

    holdout_size = args.val_size + args.test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout_size,
        stratify=df["label"],
        random_state=SEED,
    )
    relative_test_size = args.test_size / holdout_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df["label"],
        random_state=SEED,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = args.output_dir / f"{name}.csv"
        split_df.reset_index(drop=True).to_csv(out_path, index=False)
        print(f"Saved {len(split_df):5d} rows -> {out_path}")


if __name__ == "__main__":
    main()
