"""Search the product index with a text query or an image.

Usage:
    python -m src.search "red checked shirt" --k 10
    python -m src.search --image path/to/photo.jpg --k 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from PIL import Image

from src.embed import MODELS, Encoder
from src.index import load_index

META_COLS = ["articleType", "baseColour", "gender", "usage", "productDisplayName", "image_path"]


def top_k(index: faiss.Index, ids: np.ndarray, query_emb: np.ndarray, k: int,
          exclude_id: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (product ids, scores) of the k nearest rows, optionally skipping one product id."""
    scores, rows = index.search(query_emb.reshape(1, -1).astype(np.float32), k + (exclude_id is not None))
    hits = [(ids[r], s) for r, s in zip(rows[0], scores[0]) if r >= 0 and ids[r] != exclude_id][:k]
    return np.array([h[0] for h in hits]), np.array([h[1] for h in hits], dtype=np.float32)


class Searcher:
    """Encoder + FAISS index + product metadata, ready to answer queries."""

    def __init__(self, model_key: str = "clip_b32", data_path: Path = Path("data/processed/sample_10k.parquet"),
                 split: str | None = None, enc: Encoder | None = None):
        self.index, self.ids = load_index(model_key, data_path.stem, split)
        self.products = pd.read_parquet(data_path).set_index("id")
        self.enc = enc or Encoder.load(model_key)

    def encode(self, query: str | Image.Image) -> np.ndarray:
        if isinstance(query, str):
            return self.enc.encode_texts([query])[0]
        return self.enc.encode_images([query])[0]

    def search(self, query: str | Image.Image, k: int = 10, exclude_id: int | None = None) -> pd.DataFrame:
        """Top-k products with cosine score and metadata, best first."""
        hit_ids, scores = top_k(self.index, self.ids, self.encode(query), k, exclude_id)
        out = self.products.loc[hit_ids, META_COLS].reset_index()
        out.insert(1, "score", scores)
        return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query", nargs="?", help="text query")
    p.add_argument("--image", type=Path, help="image query instead of text")
    p.add_argument("--model", default="clip_b32", choices=MODELS)
    p.add_argument("--data", type=Path, default=Path("data/processed/sample_10k.parquet"))
    p.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()
    if bool(args.query) == bool(args.image):
        p.error("give exactly one of: a text query or --image")

    searcher = Searcher(args.model, args.data, args.split)
    query = args.query or Image.open(args.image)
    res = searcher.search(query, args.k)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(res.drop(columns="image_path").to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
