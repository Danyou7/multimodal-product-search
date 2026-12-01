"""Encode product images and text queries with CLIP; cache catalog embeddings per (model, dataset).

Usage:
    python -m src.embed --model clip_b32 --data data/processed/sample_10k.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

# Experiment code -> (open_clip architecture, pretrained tag).
MODELS: dict[str, tuple[str, str]] = {
    "clip_b32": ("ViT-B-32-quickgelu", "openai"),  # OpenAI weights were trained with QuickGELU
}
ARTIFACTS = Path("artifacts")
IMAGES_DIR = Path("data/raw/images")


def _normalize(x: torch.Tensor) -> np.ndarray:
    """L2-normalize so inner product == cosine similarity."""
    return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()


@dataclass
class Encoder:
    key: str
    model: torch.nn.Module
    preprocess: Callable
    tokenizer: Callable
    device: str

    @classmethod
    def load(cls, key: str, device: str | None = None) -> "Encoder":
        arch, pretrained = MODELS[key]
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
        return cls(key, model.eval(), preprocess, open_clip.get_tokenizer(arch), device)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        x = torch.stack([self.preprocess(im.convert("RGB")) for im in images]).to(self.device)
        return _normalize(self.model.encode_image(x))

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.model.encode_text(self.tokenizer(texts).to(self.device)))


def embed_catalog(enc: Encoder, image_paths: list[str], images_dir: Path = IMAGES_DIR,
                  batch_size: int = 64) -> np.ndarray:
    """Embed images in batches; returns float32 array of shape (n, dim)."""
    out, t0 = [], time.perf_counter()
    for i in range(0, len(image_paths), batch_size):
        batch = [Image.open(images_dir / p) for p in image_paths[i:i + batch_size]]
        out.append(enc.encode_images(batch))
        done = i + len(batch)
        if done % (batch_size * 20) < batch_size or done == len(image_paths):
            print(f"  {done}/{len(image_paths)} images ({done / (time.perf_counter() - t0):.0f} img/s)")
    return np.concatenate(out).astype(np.float32)


def cache_paths(model_key: str, dataset: str) -> tuple[Path, Path]:
    d = ARTIFACTS / "embeddings" / model_key
    return d / f"{dataset}.npy", d / f"{dataset}_ids.npy"


def load_or_embed(model_key: str, data_path: Path, batch_size: int = 64,
                  enc: Encoder | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings, product ids), reusing the cache when its model and ids match."""
    products = pd.read_parquet(data_path)
    ids = products["id"].to_numpy()
    emb_path, ids_path = cache_paths(model_key, data_path.stem)
    meta_path = emb_path.with_suffix(".json")
    arch, pretrained = MODELS[model_key]
    if emb_path.exists() and ids_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if (meta["arch"], meta["pretrained"]) == (arch, pretrained) and np.array_equal(np.load(ids_path), ids):
            return np.load(emb_path), ids

    enc = enc or Encoder.load(model_key)
    print(f"Embedding {len(ids)} images with {model_key} on {enc.device}")
    t0 = time.perf_counter()
    emb = embed_catalog(enc, products["image_path"].tolist(), batch_size=batch_size)
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    np.save(ids_path, ids)
    meta = {"model_key": model_key, "arch": arch, "pretrained": pretrained,
            "open_clip_version": open_clip.__version__, "dataset": str(data_path), "n": len(ids),
            "dim": emb.shape[1], "device": enc.device, "seconds": round(time.perf_counter() - t0, 1),
            "date": date.today().isoformat()}
    meta_path.write_text(json.dumps(meta, indent=2))
    return emb, ids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="clip_b32", choices=MODELS)
    p.add_argument("--data", type=Path, default=Path("data/processed/sample_10k.parquet"))
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    emb, _ = load_or_embed(args.model, args.data, args.batch_size)
    print(f"Embeddings: {emb.shape} -> {cache_paths(args.model, args.data.stem)[0]}")


if __name__ == "__main__":
    main()
