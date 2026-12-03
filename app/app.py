"""Streamlit demo: search fashion products by text (English or Indonesian) or by image.

Loads a prebuilt asset bundle (catalog metadata + thumbnails, FAISS index) instead of embedding the catalog at
start-up. The bundle is read from `demo_assets/` if present (build it with `python -m src.export_demo`), otherwise
downloaded once from the Hugging Face dataset repo named by the ASSETS_REPO environment variable / Streamlit secret.

Run locally: streamlit run app/app.py
"""

from __future__ import annotations

import io
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `src` importable when Streamlit runs this file directly

import faiss  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src.embed import Encoder  # noqa: E402
from src.search import top_k  # noqa: E402
from src.translate import Translator  # noqa: E402

LOCAL_ASSETS = ROOT / "demo_assets"
MODEL_KEY = "clip_b32_ft"  # best method in the evaluation, used with translation for Indonesian
K, COLS = 12, 6
MAX_QUERY_CHARS = 200
MAX_UPLOAD_MB = 5  # also enforced by server.maxUploadSize in .streamlit/config.toml
MAX_SIDE_PX = 4096
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
LANGS = {"English": "en", "Indonesian (translated to English)": "id"}
TEXT_EXAMPLES = {"red checked shirt for men": "English", "something to wear at the beach": "English",
                 "kemeja putih pria": "Indonesian (translated to English)",
                 "tas ransel hitam": "Indonesian (translated to English)"}
DATA_URL = "https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small"
CODE_URL = "https://github.com/Danyou7/multimodal-product-search"


def validate_query(text: str | None) -> str:
    """Strip the query and reject empty or overly long input."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Type a query first, e.g. 'blue denim jacket'.")
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(f"Query is too long ({len(text)} characters); keep it under {MAX_QUERY_CHARS}.")
    return text


def validate_upload(data: bytes | None) -> Image.Image:
    """Open uploaded bytes as RGB after checking presence, size, format and dimensions."""
    if not data:
        raise ValueError("Upload a product photo first (JPEG, PNG or WebP).")
    size_mb = len(data) / 1e6
    if size_mb > MAX_UPLOAD_MB:
        raise ValueError(f"File is {size_mb:.1f} MB; the limit is {MAX_UPLOAD_MB} MB.")
    try:
        Image.open(io.BytesIO(data)).verify()  # detects truncated or non-image files
        im = Image.open(io.BytesIO(data))
    except Exception:
        raise ValueError("This file is not a readable image. Use JPEG, PNG or WebP.") from None
    if im.format not in ALLOWED_FORMATS:
        raise ValueError(f"Unsupported image type {im.format}; use JPEG, PNG or WebP.")
    if max(im.size) > MAX_SIDE_PX:
        raise ValueError(f"Image is {im.size[0]}x{im.size[1]} px; the limit is {MAX_SIDE_PX} px per side.")
    return im.convert("RGB")


def caption(row: pd.Series, score: float) -> str:
    """Result caption; two trailing spaces make a Markdown line break."""
    return f"{score:.3f} · {row.articleType} · {row.baseColour} · {row.gender}  \n{row.productDisplayName}"


def assets_dir() -> Path:
    """Local bundle if built, else a cached download from the Hugging Face dataset repo."""
    if (LOCAL_ASSETS / "catalog.parquet").exists():
        return LOCAL_ASSETS
    repo = os.environ.get("ASSETS_REPO")
    if not repo:
        raise RuntimeError("No demo assets: run `python -m src.export_demo` or set ASSETS_REPO.")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, repo_type="dataset"))


@dataclass
class Demo:
    catalog: pd.DataFrame
    index: faiss.Index
    ids: np.ndarray
    enc: Encoder
    translator: Translator
    examples: list[Path]

    def search(self, query_emb: np.ndarray) -> pd.DataFrame:
        hit_ids, scores = top_k(self.index, self.ids, query_emb, K)
        return self.catalog.loc[hit_ids].assign(score=scores)

    def search_text(self, text: str, lang: str) -> tuple[pd.DataFrame, str]:
        """Results plus the text actually encoded (the translation for Indonesian queries)."""
        query = self.translator([text])[0] if LANGS[lang] == "id" else text
        return self.search(self.enc.encode_texts([query])[0]), query

    def search_image(self, im: Image.Image) -> pd.DataFrame:
        return self.search(self.enc.encode_images([im])[0])


@st.cache_resource(show_spinner="Loading models and catalog (first start takes a minute)...")
def load_demo() -> Demo:
    assets = assets_dir()
    return Demo(catalog=pd.read_parquet(assets / "catalog.parquet").set_index("id"),
                index=faiss.read_index(str(assets / "index.faiss")), ids=np.load(assets / "index_ids.npy"),
                enc=Encoder.load(MODEL_KEY, device="cpu", weights=str(assets / "model.pt")), translator=Translator(),
                examples=sorted((assets / "examples").glob("*.jpg")))


def show_results(hits: pd.DataFrame, seconds: float, note: str = "") -> None:
    st.caption(f"{note}{seconds * 1000:.0f} ms · score = cosine similarity")
    for start in range(0, len(hits), COLS):
        for col, (_, row) in zip(st.columns(COLS), hits.iloc[start:start + COLS].iterrows()):
            col.image(row.image, use_container_width=True)
            col.caption(caption(row, row.score))


def text_tab(demo: Demo) -> None:
    pick = st.pills("Examples", list(TEXT_EXAMPLES), key="text_example")
    with st.form("text_search"):
        left, right = st.columns([3, 2])
        text = left.text_input("Query", value=pick or "", placeholder="e.g. black leather belt")
        langs = list(LANGS)
        lang = right.radio("Query language", langs, index=langs.index(TEXT_EXAMPLES[pick]) if pick else 0)
        submitted = st.form_submit_button("Search", type="primary")
    if submitted:
        try:
            text = validate_query(text)
        except ValueError as e:
            st.error(str(e))
            return
        t0 = time.perf_counter()
        hits, query = demo.search_text(text, lang)
        show_results(hits, time.perf_counter() - t0, f"Translated to: **{query}** · " if query != text else "")


def image_tab(demo: Demo) -> None:
    upload = st.file_uploader(f"Product photo (JPEG, PNG or WebP, max {MAX_UPLOAD_MB} MB)",
                              type=["jpg", "jpeg", "png", "webp"])
    example = None
    if demo.examples:
        st.write("Or try an example:")
        for col, path in zip(st.columns(COLS), demo.examples):
            col.image(str(path), use_container_width=True)
            if col.button(path.stem.replace("_", " "), key=f"ex_{path.stem}", use_container_width=True):
                example = path
    data = example.read_bytes() if example else (upload.getvalue() if upload else None)
    if data is None:
        return
    try:
        im = validate_upload(data)
    except ValueError as e:
        st.error(str(e))
        return
    st.image(im, caption="Query", width=120)
    t0 = time.perf_counter()
    hits = demo.search_image(im)
    show_results(hits, time.perf_counter() - t0)


def sidebar(n_products: int) -> None:
    with st.sidebar:
        st.header("About")
        st.markdown(
            f"A semantic search engine over **{n_products:,} fashion products**. Describe what you want in words, "
            "or upload a photo, and it returns the 12 most similar products.\n\n"
            "**How it works**\n"
            "1. Every product photo was embedded once with **CLIP ViT-B/32**, which maps images and text into the "
            "same vector space. The model was **fine-tuned** on 31k catalogue photos paired with their product "
            "descriptions.\n"
            "2. Your query is embedded with the same model. Indonesian queries are first translated to English "
            "with `opus-mt-id-en`.\n"
            "3. **FAISS** finds the nearest products by cosine similarity, which is the score under each result.\n\n"
            "**Evaluation** (nDCG@10 on 100 text queries, unseen test products)\n"
            "- This setup: **0.65**, vs 0.45 for off-the-shelf CLIP and 0.26 for keyword search (TF-IDF)\n"
            "- Indonesian queries: 0.60, vs 0.27 for off-the-shelf CLIP\n\n"
            "**Limits**: it matches what products *look like*, so queries about purpose or season "
            "(\"something for winter\") work less well, and near shades (black/grey, blue/navy) still get mixed up.")
        st.caption(f"[Code, evaluation and full results]({CODE_URL}) · "
                   f"[Dataset]({DATA_URL}) (MIT) · Built by Danu Tirta")


def main() -> None:
    st.set_page_config(page_title="Multimodal Product Search (CLIP)", page_icon="👕", layout="wide")
    st.title("Multimodal Product Search")
    try:
        demo = load_demo()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    st.write(f"Search {len(demo.catalog):,} fashion products by text (English or Indonesian) or by photo.")
    sidebar(len(demo.catalog))
    text, image = st.tabs(["Text", "Image"])
    with text:
        text_tab(demo)
    with image:
        image_tab(demo)
    st.divider()
    st.caption(f"Data: [Fashion Product Images (Small)]({DATA_URL}) by Param Aggarwal, MIT licence. "
               f"Code and evaluation: [{CODE_URL.removeprefix('https://')}]({CODE_URL}).")


if __name__ == "__main__":
    main()
