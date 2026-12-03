"""Build the demo asset bundle in `demo_assets/` for the best method, clip_b32_ft (+ translation in the app).

The bundle holds catalog metadata with JPEG thumbnails, the fine-tuned checkpoint, its FAISS index and a few example
query images, so the demo never embeds the catalog at start-up. Needs artifacts/models/clip_b32_ft.pt
(python -m src.finetune --mode full). Upload it as a Hugging Face dataset repo for the hosted demo:
    huggingface-cli upload USER/REPO demo_assets . --repo-type=dataset

Usage:
    python -m src.export_demo [--data data/processed/sample_10k.parquet] [--out demo_assets]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from src.embed import IMAGES_DIR, MODELS, load_or_embed
from src.index import build_index

MODEL_KEY = "clip_b32_ft"
CATALOG_COLS = ["id", "productDisplayName", "articleType", "baseColour", "gender", "usage", "masterCategory"]
EXAMPLE_TYPES = ["Tshirts", "Casual Shoes", "Handbags"]
SEED = 42


def catalog_with_images(products: pd.DataFrame, images_dir: Path = IMAGES_DIR) -> pd.DataFrame:
    """Metadata the app shows, plus each product's JPEG bytes."""
    out = products[CATALOG_COLS].copy()
    out["image"] = [(images_dir / p).read_bytes() for p in products["image_path"]]
    return out


def index_for(data_path: Path) -> tuple[faiss.Index, np.ndarray]:
    """Exact index over the (cached) catalogue embeddings; the cache is invalidated when the checkpoint changes."""
    emb, ids = load_or_embed(MODEL_KEY, data_path)
    return build_index(emb), ids


def pick_examples(products: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """One test product per example type, as query images for the Image tab."""
    test = products[products["split"] == "test"]
    return pd.concat([test[test["articleType"] == t].sample(1, random_state=seed) for t in EXAMPLE_TYPES])


def export(data_path: Path, out: Path) -> None:
    checkpoint = Path(MODELS[MODEL_KEY][1])
    if not checkpoint.is_file():
        raise SystemExit(f"{checkpoint} not found: train it with `python -m src.finetune --mode full`")
    products = pd.read_parquet(data_path)
    index, ids = index_for(data_path)
    assert set(ids) == set(products["id"]), "index and catalog cover different products"

    if out.exists():
        shutil.rmtree(out)
    (out / "examples").mkdir(parents=True)

    catalog_with_images(products).to_parquet(out / "catalog.parquet", index=False)
    faiss.write_index(index, str(out / "index.faiss"))
    np.save(out / "index_ids.npy", ids)
    shutil.copy(checkpoint, out / "model.pt")
    shutil.copy(checkpoint.with_suffix(".json"), out / "model.json")  # training log, for provenance
    for _, p in pick_examples(products).iterrows():
        shutil.copy(IMAGES_DIR / p["image_path"], out / "examples" / f"{p['articleType'].replace(' ', '_')}.jpg")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Demo assets: {out} ({len(products)} products, {size:.0f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed/sample_10k.parquet"))
    p.add_argument("--out", type=Path, default=Path("demo_assets"))
    args = p.parse_args()
    export(args.data, args.out)


if __name__ == "__main__":
    main()
