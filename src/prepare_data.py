"""Clean the Fashion Product Images metadata, split by product, and draw a fixed stratified sample.

Usage:
    python -m src.prepare_data --styles data/raw/styles.csv --images data/raw/images
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

COLUMNS = [
    "id", "gender", "masterCategory", "subCategory", "articleType",
    "baseColour", "season", "year", "usage", "productDisplayName",
]
# Labels used for relevance judgments and the TF-IDF baseline; rows missing any of these are dropped.
REQUIRED = ["gender", "masterCategory", "subCategory", "articleType", "baseColour", "productDisplayName"]
SEED = 42


def load_styles(path: Path) -> pd.DataFrame:
    """Read styles.csv, re-joining product names that contain unquoted commas."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        rows = [r[:9] + [",".join(r[9:])] for r in reader if r]
    df = pd.DataFrame(rows, columns=COLUMNS).replace("", pd.NA)
    df["id"] = df["id"].astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return df


def is_valid_image(path: Path) -> bool:
    """True if the file exists and PIL can fully decode it."""
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except (OSError, ValueError):
        return False


def clean(df: pd.DataFrame, images_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop duplicate ids, rows with empty required labels, and missing/corrupt images."""
    report = {"raw_rows": len(df)}
    df = df.drop_duplicates("id")
    report["dropped_duplicate_id"] = report["raw_rows"] - len(df)

    n = len(df)
    df = df.dropna(subset=REQUIRED)
    report["dropped_missing_label"] = n - len(df)

    paths = df["id"].map(lambda i: images_dir / f"{i}.jpg")
    exists = paths.map(Path.exists)
    report["dropped_missing_image"] = int((~exists).sum())
    df, paths = df[exists], paths[exists]

    valid = paths.map(is_valid_image)
    report["dropped_corrupt_image"] = int((~valid).sum())
    df = df[valid].copy()
    df["image_path"] = paths[valid].map(lambda p: p.relative_to(images_dir).as_posix())

    report["clean_rows"] = len(df)
    return df.reset_index(drop=True), report


def split(df: pd.DataFrame, val: float = 0.15, test: float = 0.15, seed: int = SEED) -> pd.Series:
    """Assign each product to train/val/test, stratified by articleType (rare types pooled)."""
    def strata(labels: pd.Series) -> pd.Series:
        pooled = labels.where(labels.map(labels.value_counts()) >= 10, "__rare__")
        # A pool with a single member still breaks stratification; merge it into the largest class.
        return pooled.replace("__rare__", pooled.mode()[0]) if (pooled == "__rare__").sum() < 2 else pooled

    train_idx, rest_idx = train_test_split(
        df.index, test_size=val + test, stratify=strata(df["articleType"]), random_state=seed
    )
    rest = df.loc[rest_idx, "articleType"]
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=test / (val + test), stratify=strata(rest), random_state=seed
    )
    out = pd.Series("train", index=df.index)
    out[val_idx], out[test_idx] = "val", "test"
    return out


def stratified_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Proportional sample per articleType; every type keeps at least one product."""
    frac = min(1.0, n / len(df))
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby("articleType")]
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--styles", type=Path, default=Path("data/raw/styles.csv"))
    p.add_argument("--images", type=Path, default=Path("data/raw/images"))
    p.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--sample-size", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    df, report = clean(load_styles(args.styles), args.images)
    df["split"] = split(df, seed=args.seed)
    sample = stratified_sample(df, args.sample_size, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_dir / "products.parquet", index=False)
    sample.to_parquet(args.out_dir / f"sample_{args.sample_size // 1000}k.parquet", index=False)

    report |= {
        "split_counts": df["split"].value_counts().to_dict(),
        "sample_rows": len(sample),
        "sample_split_counts": sample["split"].value_counts().to_dict(),
        "seed": args.seed,
    }
    (args.out_dir / "prepare_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
