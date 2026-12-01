"""Build and persist a FAISS inner-product index over cached CLIP embeddings.

Usage:
    python -m src.index --model clip_b32 --data data/processed/sample_10k.parquet [--split test]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from src.embed import ARTIFACTS, MODELS, load_or_embed


def build_index(emb: np.ndarray) -> faiss.IndexFlatIP:
    """Exact search; on L2-normalized vectors inner product equals cosine similarity."""
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.ascontiguousarray(emb, dtype=np.float32))
    return index


def index_paths(model_key: str, dataset: str, split: str | None) -> tuple[Path, Path]:
    stem = ARTIFACTS / "index" / model_key / f"{dataset}_{split or 'all'}"
    return stem.with_suffix(".faiss"), stem.with_name(stem.name + "_ids.npy")


def save_index(index: faiss.Index, ids: np.ndarray, model_key: str, dataset: str, split: str | None) -> Path:
    idx_path, ids_path = index_paths(model_key, dataset, split)
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(idx_path))
    np.save(ids_path, ids)
    return idx_path


def load_index(model_key: str, dataset: str, split: str | None) -> tuple[faiss.Index, np.ndarray]:
    """Return (index, product id of each index row)."""
    idx_path, ids_path = index_paths(model_key, dataset, split)
    if not idx_path.exists():
        raise FileNotFoundError(f"{idx_path} not found; run `python -m src.index --model {model_key}` first")
    return faiss.read_index(str(idx_path)), np.load(ids_path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="clip_b32", choices=MODELS)
    p.add_argument("--data", type=Path, default=Path("data/processed/sample_10k.parquet"))
    p.add_argument("--split", choices=["train", "val", "test"], help="index only this split (default: all)")
    args = p.parse_args()

    emb, ids = load_or_embed(args.model, args.data)
    if args.split:
        mask = (pd.read_parquet(args.data, columns=["split"])["split"] == args.split).to_numpy()
        emb, ids = emb[mask], ids[mask]
    path = save_index(build_index(emb), ids, args.model, args.data.stem, args.split)
    print(f"Indexed {len(ids)} products -> {path}")


if __name__ == "__main__":
    main()
