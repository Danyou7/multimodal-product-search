"""Assemble a self-contained Hugging Face Space in `space/` from the prebuilt clip_b32 index.

The bundle holds the app, the `src` modules it imports, catalog metadata with JPEG thumbnails and the FAISS index,
so the Space never embeds the catalog at start-up.

Usage:
    python -m src.export_demo [--data data/processed/sample_10k.parquet] [--out space]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from src.embed import IMAGES_DIR, load_or_embed
from src.index import build_index, index_paths, save_index

MODEL_KEY = "clip_b32"
CATALOG_COLS = ["id", "productDisplayName", "articleType", "baseColour", "gender", "usage", "masterCategory"]
SRC_FILES = ["__init__.py", "embed.py", "index.py", "search.py", "translate.py"]
APP_FILES = {"app.py": "app.py", "requirements.txt": "requirements.txt", "SPACE_README.md": "README.md"}
EXAMPLE_TYPES = ["Tshirts", "Casual Shoes", "Handbags"]
SEED = 42


def catalog_with_images(products: pd.DataFrame, images_dir: Path = IMAGES_DIR) -> pd.DataFrame:
    """Metadata the app shows, plus each product's JPEG bytes."""
    out = products[CATALOG_COLS].copy()
    out["image"] = [(images_dir / p).read_bytes() for p in products["image_path"]]
    return out


def index_for(data_path: Path) -> tuple[faiss.Index, np.ndarray]:
    """Reuse the saved full-dataset index, or build it from (cached) embeddings."""
    idx_path, ids_path = index_paths(MODEL_KEY, data_path.stem, None)
    if idx_path.exists():
        return faiss.read_index(str(idx_path)), np.load(ids_path)
    emb, ids = load_or_embed(MODEL_KEY, data_path)
    index = build_index(emb)
    save_index(index, ids, MODEL_KEY, data_path.stem, None)
    return index, ids


def pick_examples(products: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """One test product per example type, as query images for the Image tab."""
    test = products[products["split"] == "test"]
    return pd.concat([test[test["articleType"] == t].sample(1, random_state=seed) for t in EXAMPLE_TYPES])


def export(data_path: Path, out: Path) -> None:
    products = pd.read_parquet(data_path)
    index, ids = index_for(data_path)
    assert set(ids) == set(products["id"]), "index and catalog cover different products"

    if out.exists():
        shutil.rmtree(out)
    assets = out / "assets"
    (assets / "examples").mkdir(parents=True)
    (out / "src").mkdir()
    for name in SRC_FILES:
        shutil.copy(Path("src") / name, out / "src" / name)
    for name, dest in APP_FILES.items():
        shutil.copy(Path("app") / name, out / dest)

    catalog_with_images(products).to_parquet(assets / "catalog.parquet", index=False)
    faiss.write_index(index, str(assets / "index.faiss"))
    np.save(assets / "index_ids.npy", ids)
    for _, p in pick_examples(products).iterrows():
        shutil.copy(IMAGES_DIR / p["image_path"], assets / "examples" / f"{p['articleType'].replace(' ', '_')}.jpg")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Space bundle: {out} ({len(products)} products, {size:.0f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed/sample_10k.parquet"))
    p.add_argument("--out", type=Path, default=Path("space"))
    args = p.parse_args()
    export(args.data, args.out)


if __name__ == "__main__":
    main()
