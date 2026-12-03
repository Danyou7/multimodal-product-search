"""Contrastive fine-tuning of CLIP ViT-B/32 on (product photo, product caption) pairs (RQ4: clip_b32_ft).

Trains on the train split of the full catalogue, early-stops on validation loss and saves the best weights in fp16.
Test products are never seen: the 10k sample's splits are identical to the full catalogue's.

Modes:
    full     every weight is trained
    partial  only the last transformer block of each tower, the final layer norms, the projections and the
             temperature are trained (cheaper; less risk of forgetting what CLIP already knows)

Usage (GPU recommended, see notebooks/04_finetune_colab.ipynb):
    python -m src.finetune --mode full
    python -m src.finetune --mode partial --epochs 2 --max-train 512   # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.embed import IMAGES_DIR, MODELS

BASE = "clip_b32"
MODELS_DIR = Path("artifacts/models")
SEED = 42
DEFAULT_LR = {"full": 1e-5, "partial": 3e-5}  # full fine-tuning needs a small LR to avoid forgetting


def caption(row: pd.Series) -> str:
    """Training text: the product name plus its type, colour, gender and usage in plain words."""
    usage = f", {row.usage.lower()} wear" if isinstance(row.usage, str) and row.usage not in ("", "NA") else ""
    return f"{row.productDisplayName}. A {row.baseColour.lower()} {row.articleType.lower()} for {row.gender.lower()}{usage}."


class PairDataset(Dataset):
    def __init__(self, products: pd.DataFrame, preprocess, tokenizer, images_dir: Path = IMAGES_DIR):
        self.paths = [images_dir / p for p in products["image_path"]]
        self.tokens = tokenizer([caption(r) for r in products.itertuples()])
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.preprocess(Image.open(self.paths[i]).convert("RGB")), self.tokens[i]


def clip_loss(img: torch.Tensor, txt: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE: the i-th image should match the i-th caption against every other caption in the batch."""
    logits = logit_scale * img @ txt.T
    target = torch.arange(len(img), device=img.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def set_trainable(model: torch.nn.Module, mode: str) -> int:
    """Freeze weights according to the mode; returns the number of trainable parameters."""
    if mode == "partial":
        model.requires_grad_(False)
        for m in (model.visual.transformer.resblocks[-1], model.visual.ln_post,
                  model.transformer.resblocks[-1], model.ln_final):
            m.requires_grad_(True)
        for p in (model.visual.proj, model.text_projection, model.logit_scale):
            p.requires_grad_(True)
    elif mode != "full":
        raise ValueError(f"unknown mode {mode!r}")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay only on weight matrices: decaying gains, biases or the temperature (logit_scale) hurts CLIP."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or "logit_scale" in name else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def run_epoch(model, loader, device, optimizer=None, scheduler=None, scaler=None) -> float:
    """One pass over the loader; trains when an optimizer is given. Returns the mean loss."""
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for images, texts in loader:
            images, texts = images.to(device, non_blocking=True), texts.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = clip_loss(model.encode_image(images, normalize=True), model.encode_text(texts, normalize=True),
                                 model.logit_scale.exp())
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                with torch.no_grad():  # same clamp as CLIP pre-training: temperature at most 100
                    model.logit_scale.clamp_(0, math.log(100))
            total, n = total + loss.item() * len(images), n + len(images)
    return total / n


def finetune(mode: str, data_path: Path, out: Path, epochs: int, batch_size: int, lr: float, weight_decay: float,
             patience: int, max_train: int | None, max_val: int | None, workers: int, seed: int) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arch, pretrained = MODELS[BASE]
    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(arch, pretrained=pretrained,
                                                                                    device=device)
    tokenizer = open_clip.get_tokenizer(arch)
    trainable = set_trainable(model, mode)

    products = pd.read_parquet(data_path)
    train_df = products[products["split"] == "train"].sample(frac=1, random_state=seed).head(max_train)
    val_df = products[products["split"] == "val"].sample(frac=1, random_state=seed).head(max_val)
    loader = lambda df, pre, shuffle: DataLoader(PairDataset(df, pre, tokenizer), batch_size=batch_size,  # noqa: E731
                                                 shuffle=shuffle, drop_last=shuffle, num_workers=workers,
                                                 pin_memory=device == "cuda")
    train_dl, val_dl = loader(train_df, preprocess_train, True), loader(val_df, preprocess_val, False)

    optimizer = torch.optim.AdamW(param_groups(model, weight_decay), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_dl))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    history = [{"epoch": 0, "val_loss": run_epoch(model, val_dl, device)}]
    print(f"[{mode}] {trainable:,} trainable params · {len(train_df)} train / {len(val_df)} val · "
          f"zero-shot val loss {history[0]['val_loss']:.4f}")
    info = {"base": BASE, "arch": arch, "pretrained": pretrained, "mode": mode, "trainable_params": trainable,
            "data": str(data_path), "n_train": len(train_df), "n_val": len(val_df), "epochs_max": epochs,
            "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay, "no_decay": "biases, gains, logit_scale",
            "schedule": "cosine, no warmup", "patience": patience, "amp": device == "cuda", "seed": seed,
            "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "open_clip_version": open_clip.__version__, "torch_version": torch.__version__,
            "date": date.today().isoformat(), "caption_example": caption(train_df.iloc[0]), "finished": False}

    def save_info() -> None:
        """Written after every epoch, so a disconnected run still documents the checkpoint it left behind."""
        best_h = min(history, key=lambda h: h["val_loss"])
        info.update(best_val_loss=best_h["val_loss"], best_epoch=best_h["epoch"], history=history)
        out.with_suffix(".json").write_text(json.dumps(info, indent=2))

    best, bad, t0 = history[0]["val_loss"], 0, time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_dl, device, optimizer, scheduler, scaler)
        val_loss = run_epoch(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "logit_scale": model.logit_scale.exp().item(), "minutes": (time.perf_counter() - t0) / 60})
        print(f"[{mode}] epoch {epoch}: train {train_loss:.4f} · val {val_loss:.4f}", flush=True)
        if val_loss < best:
            best, bad = val_loss, 0
            torch.save({k: v.half() for k, v in model.state_dict().items()}, out)  # fp16 halves the download
        else:
            bad += 1
        save_info()
        if bad >= patience:
            print(f"[{mode}] early stop: no val improvement for {patience} epochs")
            break

    info["finished"] = True
    save_info()
    if info["best_epoch"] == 0:
        print(f"[{mode}] fine-tuning never beat zero-shot on val; no checkpoint written")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["full", "partial"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/processed/products.parquet"))
    p.add_argument("--out", type=Path, help="checkpoint path (default artifacts/models/clip_b32_ft[_partial].pt)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, help="default 1e-5 (full) or 3e-5 (partial)")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max-train", type=int, help="use only the first N shuffled train products (smoke runs)")
    p.add_argument("--max-val", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    out = a.out or MODELS_DIR / ("clip_b32_ft.pt" if a.mode == "full" else "clip_b32_ft_partial.pt")
    finetune(a.mode, a.data, out, a.epochs, a.batch_size, a.lr or DEFAULT_LR[a.mode], a.weight_decay, a.patience,
             a.max_train, a.max_val, a.workers, a.seed)


if __name__ == "__main__":
    main()
