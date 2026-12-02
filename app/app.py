"""Gradio demo: search fashion products by text (English or Indonesian) or by image.

Loads a prebuilt bundle (catalog metadata + thumbnails, FAISS index) instead of embedding the catalog at start-up.
Build the bundle with `python -m src.export_demo`, then run `python space/app.py`.
"""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # `src` sits next to app.py on Spaces, one level up in the repo

import faiss  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src.embed import Encoder  # noqa: E402
from src.search import top_k  # noqa: E402
from src.translate import Translator  # noqa: E402

ASSETS = HERE / "assets"
MODEL_KEY = "clip_b32"
K = 12
MAX_QUERY_CHARS = 200
MAX_UPLOAD_MB = 5
MAX_SIDE_PX = 4096
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
LANGS = {"English": "en", "Indonesian (translated to English)": "id"}
TEXT_EXAMPLES = [["red checked shirt for men", "English"], ["something to wear at the beach", "English"],
                 ["kemeja putih pria", "Indonesian (translated to English)"],
                 ["tas ransel hitam", "Indonesian (translated to English)"]]


def validate_query(text: str | None) -> str:
    """Strip the query and reject empty or overly long input."""
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type a query first, e.g. 'blue denim jacket'.")
    if len(text) > MAX_QUERY_CHARS:
        raise gr.Error(f"Query is too long ({len(text)} characters); keep it under {MAX_QUERY_CHARS}.")
    return text


def validate_upload(path: str | None) -> Image.Image:
    """Open an uploaded file as RGB after checking presence, size, format and dimensions."""
    if not path:
        raise gr.Error("Upload a product photo first (JPEG, PNG or WebP).")
    size_mb = Path(path).stat().st_size / 1e6
    if size_mb > MAX_UPLOAD_MB:
        raise gr.Error(f"File is {size_mb:.1f} MB; the limit is {MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(path) as im:
            im.verify()  # detects truncated or non-image files
        im = Image.open(path)
    except Exception:
        raise gr.Error("This file is not a readable image. Use JPEG, PNG or WebP.") from None
    if im.format not in ALLOWED_FORMATS:
        raise gr.Error(f"Unsupported image type {im.format}; use JPEG, PNG or WebP.")
    if max(im.size) > MAX_SIDE_PX:
        raise gr.Error(f"Image is {im.size[0]}x{im.size[1]} px; the limit is {MAX_SIDE_PX} px per side.")
    return im.convert("RGB")


def caption(row: pd.Series, score: float) -> str:
    return f"{score:.3f} · {row.articleType} · {row.baseColour} · {row.gender}\n{row.productDisplayName}"


class Demo:
    """Encoder, translator, index and catalog loaded once at start-up."""

    def __init__(self, assets: Path = ASSETS):
        self.catalog = pd.read_parquet(assets / "catalog.parquet").set_index("id")
        self.index = faiss.read_index(str(assets / "index.faiss"))
        self.ids = np.load(assets / "index_ids.npy")
        self.enc = Encoder.load(MODEL_KEY, device="cpu")
        self.translator = Translator()

    def results(self, query_emb: np.ndarray) -> list[tuple[Image.Image, str]]:
        hit_ids, scores = top_k(self.index, self.ids, query_emb, K)
        rows = self.catalog.loc[hit_ids]
        return [(Image.open(io.BytesIO(r.image)), caption(r, s)) for (_, r), s in zip(rows.iterrows(), scores)]

    def search_text(self, text: str, lang: str) -> tuple[list, str]:
        text = validate_query(text)
        t0 = time.perf_counter()
        query = self.translator([text])[0] if LANGS[lang] == "id" else text
        hits = self.results(self.enc.encode_texts([query])[0])
        ms = (time.perf_counter() - t0) * 1000
        info = f"Translated to: **{query}** · " if query != text else ""
        return hits, f"{info}{ms:.0f} ms"

    def search_image(self, path: str | None) -> tuple[list, str]:
        im = validate_upload(path)
        t0 = time.perf_counter()
        hits = self.results(self.enc.encode_images([im])[0])
        return hits, f"{(time.perf_counter() - t0) * 1000:.0f} ms"


def build_ui(demo: Demo) -> gr.Blocks:
    with gr.Blocks(title="Multimodal Product Search (CLIP)") as ui:
        gr.Markdown(
            "# Multimodal Product Search\n"
            f"Search {len(demo.catalog):,} fashion products by text or by photo. Text and images are embedded with "
            "CLIP ViT-B/32 into one vector space; FAISS returns the nearest products by cosine similarity. "
            "Indonesian queries are machine-translated to English first (the best method in the evaluation). "
            "Each result shows its similarity score, then type · colour · gender and the product name.")
        with gr.Tab("Text"):
            with gr.Row():
                text = gr.Textbox(label="Query", placeholder="e.g. black leather belt", scale=4)
                lang = gr.Radio(list(LANGS), value="English", label="Query language", scale=2)
            text_btn = gr.Button("Search", variant="primary")
            gr.Examples(TEXT_EXAMPLES, inputs=[text, lang])
            text_info = gr.Markdown()
            text_out = gr.Gallery(label="Top 12", columns=6, height="auto", object_fit="contain")
        with gr.Tab("Image"):
            image = gr.Image(label=f"Product photo (JPEG/PNG/WebP, max {MAX_UPLOAD_MB} MB)", type="filepath",
                             sources=["upload"], height=260)
            image_btn = gr.Button("Search", variant="primary")
            examples = sorted((ASSETS / "examples").glob("*.jpg"))
            if examples:
                gr.Examples([[str(p)] for p in examples], inputs=[image])
            image_info = gr.Markdown()
            image_out = gr.Gallery(label="Top 12", columns=6, height="auto", object_fit="contain")
        gr.Markdown("Data: [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/"
                    "fashion-product-images-small) by Param Aggarwal, MIT licence. "
                    "Code: [github.com/Danyou7/multimodal-product-search]"
                    "(https://github.com/Danyou7/multimodal-product-search).")

        for trigger in (text.submit, text_btn.click):
            trigger(demo.search_text, [text, lang], [text_out, text_info])
        image_btn.click(demo.search_image, [image], [image_out, image_info])
    return ui


if __name__ == "__main__":
    build_ui(Demo()).launch(max_file_size=f"{MAX_UPLOAD_MB}mb")
