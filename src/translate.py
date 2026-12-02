"""Translate Indonesian queries to English before CLIP encoding (RQ3: clip_b32_translate).

Usage:
    python -m src.translate "kemeja putih pria" "sepatu lari"
"""

from __future__ import annotations

import argparse

import torch
from transformers import MarianMTModel, MarianTokenizer

TRANSLATOR = "Helsinki-NLP/opus-mt-id-en"


class Translator:
    """MarianMT id -> en with beam search (deterministic)."""

    def __init__(self, model_name: str = TRANSLATOR):
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> list[str]:
        batch = self.tokenizer(texts, return_tensors="pt", padding=True)
        out = self.model.generate(**batch, num_beams=4, max_new_tokens=64)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("texts", nargs="+")
    texts = p.parse_args().texts
    for src, dst in zip(texts, Translator()(texts)):
        print(f"{src!r} -> {dst!r}")


if __name__ == "__main__":
    main()
