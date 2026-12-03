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
    "clip_large": ("ViT-L-14-quickgelu", "openai"),
    # Fine-tuned checkpoints written by src.finetune (RQ4); `pretrained` is then a local file.
    "clip_b32_ft": ("ViT-B-32-quickgelu", "artifacts/models/clip_b32_ft.pt"),
    "clip_b32_ft_partial": ("ViT-B-32-quickgelu", "artifacts/models/clip_b32_ft_partial.pt"),
}
# Multilingual text encoders trained to match an open_clip image space: key -> (HF model, image model key).
TEXT_ENCODERS: dict[str, tuple[str, str]] = {
    "mclip": ("sentence-transformers/clip-ViT-B-32-multilingual-v1", "clip_b32"),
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
    def load(cls, key: str, device: str | None = None, weights: str | None = None) -> "Encoder":
        """`weights` overrides where the checkpoint is read from (e.g. the demo's downloaded bundle)."""
        arch, pretrained = MODELS[key]
        pretrained = weights or pretrained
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


class MultilingualTextEncoder:
    """Text-only encoder whose embeddings live in the image space of TEXT_ENCODERS[key][1]."""

    def __init__(self, key: str):
        from sentence_transformers import SentenceTransformer  # heavy import, only needed for mclip

        self.model = SentenceTransformer(TEXT_ENCODERS[key][0], device="cpu")

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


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


def weights_tag(model_key: str) -> str:
    """Identifies the weights: the pretrained tag, or file name + size + mtime for a local checkpoint,
    so re-training a checkpoint invalidates embeddings cached with the old weights."""
    pretrained = MODELS[model_key][1]
    path = Path(pretrained)
    if not path.is_file():
        return pretrained
    stat = path.stat()
    return f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}"


def cache_paths(model_key: str, dataset: str) -> tuple[Path, Path]:
    d = ARTIFACTS / "embeddings" / model_key
    return d / f"{dataset}.npy", d / f"{dataset}_ids.npy"


def _load_cache(model_key: str, name: str, ids: np.ndarray) -> np.ndarray | None:
    """Cached embeddings if they exist for this model and exactly these product ids."""
    emb_path, ids_path = cache_paths(model_key, name)
    meta_path = emb_path.with_suffix(".json")
    if not (emb_path.exists() and ids_path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    if (meta["arch"], meta["pretrained"]) != MODELS[model_key] or not np.array_equal(np.load(ids_path), ids):
        return None
    if meta.get("weights", meta["pretrained"]) != weights_tag(model_key):
        return None
    return np.load(emb_path)


def load_or_embed(model_key: str, data_path: Path, split: str | None = None, batch_size: int = 64,
                  enc: Encoder | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (embeddings, product ids) for the dataset, or one split of it, reusing caches when valid."""
    products = pd.read_parquet(data_path)
    if split:
        in_split = (products["split"] == split).to_numpy()
        # A cache of the whole dataset already covers every split.
        if (full := _load_cache(model_key, data_path.stem, products["id"].to_numpy())) is not None:
            return full[in_split], products["id"].to_numpy()[in_split]
        products = products[in_split]
    ids = products["id"].to_numpy()
    name = data_path.stem + (f"_{split}" if split else "")
    if (cached := _load_cache(model_key, name, ids)) is not None:
        return cached, ids

    enc = enc or Encoder.load(model_key)
    print(f"Embedding {len(ids)} images with {model_key} on {enc.device}")
    t0 = time.perf_counter()
    emb = embed_catalog(enc, products["image_path"].tolist(), batch_size=batch_size)
    emb_path, ids_path = cache_paths(model_key, name)
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    np.save(ids_path, ids)
    arch, pretrained = MODELS[model_key]
    meta = {"model_key": model_key, "arch": arch, "pretrained": pretrained, "weights": weights_tag(model_key),
            "open_clip_version": open_clip.__version__, "dataset": str(data_path), "split": split, "n": len(ids),
            "dim": emb.shape[1], "device": enc.device, "seconds": round(time.perf_counter() - t0, 1),
            "date": date.today().isoformat()}
    emb_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return emb, ids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="clip_b32", choices=MODELS)
    p.add_argument("--data", type=Path, default=Path("data/processed/sample_10k.parquet"))
    p.add_argument("--split", choices=["train", "val", "test"], help="embed only this split (default: all)")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    emb, _ = load_or_embed(args.model, args.data, args.split, args.batch_size)
    print(f"Embeddings: {emb.shape}")


if __name__ == "__main__":
    main()
