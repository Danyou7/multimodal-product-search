"""Evaluate text -> image and image -> image retrieval for a config; save the run to eval/results/<run_id>/.

Usage:
    python -m src.evaluate --config configs/experiments.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import open_clip
import pandas as pd
import sklearn
import yaml
from PIL import Image

from src.baselines import TfidfSearcher
from src.embed import (IMAGES_DIR, MODELS, TEXT_ENCODERS, Encoder, MultilingualTextEncoder, load_or_embed,
                       weights_tag)
from src.index import build_index
from src.search import top_k
from src.translate import TRANSLATOR, Translator
from src.validate_queries import load_queries, relevant_mask, validate

DEPTH = 10  # ranking depth used for every metric
RECALL_K, PRECISION_K = (1, 5, 10), (5, 10)
METRICS = [f"recall@{k}" for k in RECALL_K] + [f"precision@{k}" for k in PRECISION_K] + ["map@10", "ndcg@10"]
RESULTS = Path("eval/results")
# Image -> image relevance: strict needs the same type and colour, loose only the same type.
IMAGE_RELEVANCE = {"strict": ["articleType", "baseColour"], "loose": ["articleType"]}


class Method(Protocol):
    name: str
    def encode(self, query: str) -> Any: ...
    def search(self, q: Any, k: int) -> np.ndarray: ...
    def index_bytes(self) -> int: ...


class ClipMethod:
    """Zero-shot CLIP: query embedding vs cached image embeddings of the searchable products.

    `image_key` picks the image model when the text encoder is a separate model (mclip)."""

    def __init__(self, name: str, pool_ids: np.ndarray, data_path: Path, split: str,
                 image_key: str | None = None, text_encoder: Any = None):
        image_key = image_key or name
        emb, ids = load_or_embed(image_key, data_path, split)
        assert np.array_equal(ids, pool_ids), "embedding rows must follow the evaluation pool order"
        self.name, self.ids, self.index = name, ids, build_index(emb)
        self.enc = Encoder.load(image_key)
        self.text_enc = text_encoder or self.enc

    def encode(self, query: str) -> np.ndarray:
        return self.text_enc.encode_texts([query])[0]

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return self.enc.encode_images([image])[0]

    def search(self, q: np.ndarray, k: int, exclude_id: int | None = None) -> np.ndarray:
        return top_k(self.index, self.ids, q, k, exclude_id)[0]

    def index_bytes(self) -> int:
        return self.index.ntotal * self.index.d * 4  # flat float32 vectors


class TranslateMethod:
    """Translate the given (Indonesian) queries to English, then search with a CLIP method.

    Latency includes translation. Which queries to translate comes from their `lang` label,
    i.e. an oracle language detector."""

    def __init__(self, name: str, base: ClipMethod, to_translate: set[str]):
        self.name, self.base, self.to_translate = name, base, to_translate
        self.translator = Translator()
        self.translator(["halo"])  # warm-up, keeps model init out of latency
        self.translations: dict[str, str] = {}

    def encode(self, query: str) -> np.ndarray:
        if query in self.to_translate:
            self.translations[query] = self.translator([query])[0]
            query = self.translations[query]
        return self.base.encode(query)

    def search(self, q: np.ndarray, k: int) -> np.ndarray:
        return self.base.search(q, k)

    def index_bytes(self) -> int:
        return self.base.index_bytes()


TRANSLATED = {"clip_b32_translate": "clip_b32", "clip_b32_ft_translate": "clip_b32_ft"}  # method -> CLIP model used after translation


def build_method(name: str, pool: pd.DataFrame, data_path: Path, split: str, id_queries: set[str]) -> Method:
    pool_ids = pool["id"].to_numpy()
    if name == "tfidf":
        return TfidfSearcher(pool)
    if name in MODELS:
        return ClipMethod(name, pool_ids, data_path, split)
    if name in TEXT_ENCODERS:
        return ClipMethod(name, pool_ids, data_path, split, TEXT_ENCODERS[name][1], MultilingualTextEncoder(name))
    if name in TRANSLATED:
        return TranslateMethod(name, ClipMethod(TRANSLATED[name], pool_ids, data_path, split), id_queries)
    raise ValueError(f"unknown method {name!r}")


def method_info(name: str) -> dict[str, str]:
    if name == "tfidf":
        return {"impl": "sklearn TfidfVectorizer on productDisplayName", "version": sklearn.__version__}
    if name in TEXT_ENCODERS:
        text_model, image_key = TEXT_ENCODERS[name]
        return {"text_model": text_model, "image_model": method_info(image_key)}
    if name in TRANSLATED:
        return {"translator": TRANSLATOR, "then": method_info(TRANSLATED[name])}
    arch, pretrained = MODELS[name]
    info = {"arch": arch, "pretrained": pretrained, "weights": weights_tag(name),
            "open_clip_version": open_clip.__version__}
    if (train_info := Path(pretrained).with_suffix(".json")).is_file():  # fine-tuned: record its hyperparameters
        info["finetune"] = json.loads(train_info.read_text())
    return info


def query_metrics(ranked: np.ndarray, relevant: set[int]) -> dict[str, float]:
    """Binary-relevance metrics for one ranked list. recall@k = 1 if any relevant item is in the top k."""
    rel = np.zeros(DEPTH)
    hits = [i in relevant for i in ranked[:DEPTH]]
    rel[:len(hits)] = hits
    ideal = min(len(relevant), DEPTH)
    disc = 1 / np.log2(np.arange(2, DEPTH + 2))
    out = {f"recall@{k}": float(rel[:k].any()) for k in RECALL_K}
    out |= {f"precision@{k}": rel[:k].sum() / k for k in PRECISION_K}
    out["map@10"] = float((np.cumsum(rel) / np.arange(1, DEPTH + 1) * rel).sum() / ideal)
    out["ndcg@10"] = float((rel * disc).sum() / disc[:ideal].sum())
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Mean of (a - b) over queries and its 95% percentile CI from resampling queries with replacement."""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def _groups(per_query: pd.DataFrame, cols: list[str]) -> dict[str, pd.Series]:
    """Row masks for the overall set and for each value of each grouping column."""
    g = {"all": pd.Series(True, index=per_query.index)}
    for c in cols:
        g |= {f"{c}={v}": per_query[c] == v for v in sorted(per_query[c].unique())}
    return g


def summarize(per_query: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for gname, mask in _groups(per_query, cols).items():
        for method, df in per_query[mask].groupby("method", sort=False):
            rows.append({"method": method, "group": gname, "n_queries": len(df), **df[METRICS].mean().to_dict()})
    return pd.DataFrame(rows)


def compare(per_query: pd.DataFrame, pairs: list[list[str]], n: int, seed: int, cols: list[str]) -> pd.DataFrame:
    """Paired bootstrap of (method - reference) per comparison, metric and group."""
    rows = []
    for method, ref in pairs:
        for gname, mask in _groups(per_query, cols).items():
            a = per_query[mask & (per_query["method"] == method)].set_index("id")
            b = per_query[mask & (per_query["method"] == ref)].set_index("id").loc[a.index]
            for m in METRICS:
                diff, lo, hi = paired_bootstrap(a[m].to_numpy(), b[m].to_numpy(), n, seed)
                rows.append({"method": method, "reference": ref, "group": gname, "metric": m, "n_queries": len(a),
                             "diff": diff, "ci_low": lo, "ci_high": hi, "ci_excludes_0": lo > 0 or hi < 0})
    return pd.DataFrame(rows)


def latency(per_query: pd.DataFrame, index_bytes: dict[str, int]) -> pd.DataFrame:
    rows = []
    for method, df in per_query.groupby("method", sort=False):
        row = {"method": method}
        for col in ("encode_ms", "search_ms", "total_ms"):
            row[f"{col}_median"] = df[col].median()
            row[f"{col}_p95"] = df[col].quantile(0.95)
        rows.append(row | {"index_mb": index_bytes[method] / 1e6})
    return pd.DataFrame(rows)


def run_queries(name: str, items: list[tuple[Any, Any, dict]], encode: Callable, search: Callable,
                relevant: Callable[[Any], dict[str, set[int]]]) -> tuple[list[dict], list[dict]]:
    """Time encode + search for each (query id, query, info) and score it under each relevance definition."""
    rows, rankings = [], []
    for qid, query, info in items:
        t0 = time.perf_counter()
        enc = encode(query)
        t1 = time.perf_counter()
        ranked = search(enc, qid)
        t2 = time.perf_counter()
        timing = {"encode_ms": (t1 - t0) * 1e3, "search_ms": (t2 - t1) * 1e3, "total_ms": (t2 - t0) * 1e3}
        for rel_name, rel in relevant(qid).items():
            rows.append({"method": name, "id": qid, **info, "relevance": rel_name, "n_relevant": len(rel),
                         **query_metrics(ranked, rel), **timing})
        rankings.append({"method": name, "id": qid if isinstance(qid, str) else int(qid),
                         "ranked": [int(i) for i in ranked]})
    return rows, rankings


def sample_image_queries(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Random products that have at least one other product with the same type and colour (strict relevance)."""
    group_size = pool.groupby(IMAGE_RELEVANCE["strict"])["id"].transform("size")
    eligible = pool[group_size >= 2]
    return eligible.sample(min(n, len(eligible)), random_state=seed).sort_values("id")


def image_relevance(pool: pd.DataFrame) -> Callable[[int], dict[str, set[int]]]:
    """Map a query product id to its strict and loose relevant sets (the query product itself excluded)."""
    keyed = pool.set_index("id")
    groups = {name: pool.groupby(cols)["id"].apply(set) for name, cols in IMAGE_RELEVANCE.items()}

    def relevant(pid: int) -> dict[str, set[int]]:
        row = keyed.loc[pid]
        return {name: groups[name][tuple(row[c] for c in cols) if len(cols) > 1 else row[cols[0]]] - {pid}
                for name, cols in IMAGE_RELEVANCE.items()}
    return relevant


def _write(out: Path, prefix: str, per_query: pd.DataFrame, summary: pd.DataFrame, comparisons: pd.DataFrame,
           lat: pd.DataFrame, rankings: list[dict]) -> None:
    per_query.to_csv(out / f"{prefix}per_query.csv", index=False)
    summary.to_csv(out / f"{prefix}summary.csv", index=False)
    comparisons.to_csv(out / f"{prefix}comparisons.csv", index=False)
    lat.to_csv(out / f"{prefix}latency.csv", index=False)
    with open(out / f"{prefix}rankings.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rankings)


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text())
    data_path = Path(cfg["data"])
    products = pd.read_parquet(data_path)
    mask = (products["split"] == cfg["split"]).to_numpy()
    pool = products[mask].reset_index(drop=True)
    bs = cfg.get("bootstrap", {})
    n_boot, seed = bs.get("n_resamples", 1000), bs.get("seed", 42)
    methods: dict[str, Method] = {}

    def method(name: str) -> Method:
        if name not in methods:
            methods[name] = build_method(name, pool, data_path, cfg["split"], id_queries)
            methods[name].search(methods[name].encode("warm up"), DEPTH)  # keep one-off init out of latency
        return methods[name]

    out = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    shutil.copy(config_path, out / "config.yaml")
    meta: dict[str, Any] = {"date": datetime.now().isoformat(timespec="seconds"), "git_commit": _git_commit(),
                            "data": str(data_path), "split": cfg["split"], "n_products": len(pool)}

    # Text -> image
    queries = load_queries(Path(cfg["queries"]))
    id_queries = {q["query"] for q in queries if q["lang"] == "id"}
    _, issues = validate(queries, {"pool": pool}, primary="pool")
    if errors := [i for i in issues if i[0] == "error"]:
        raise SystemExit(f"Fix query errors first (python -m src.validate_queries): {errors[:5]}")
    text_rel = {q["id"]: {"metadata": set(pool.loc[relevant_mask(pool, q["relevant_if"]), "id"])} for q in queries}
    items = [(q["id"], q["query"], {"lang": q["lang"], "type": q["type"]}) for q in queries]
    rows, rankings = [], []
    for name in cfg["methods"]:
        print(f"[text] {name}: {len(queries)} queries over {len(pool)} products")
        m = method(name)
        r, rk = run_queries(name, items, m.encode, lambda q, _: m.search(q, DEPTH), text_rel.__getitem__)
        rows += r
        rankings += rk
    per_query = pd.DataFrame(rows).drop(columns="relevance")
    text = (per_query, summarize(per_query, ["lang", "type"]),
            compare(per_query, cfg.get("comparisons", []), n_boot, seed, ["lang"]),  # type groups too small for CIs
            latency(per_query, {n: method(n).index_bytes() for n in cfg["methods"]}), rankings)
    _write(out, "", *text)
    translations = {n: m.translations for n, m in methods.items() if isinstance(m, TranslateMethod)}
    if translations:
        (out / "translations.json").write_text(json.dumps(translations, indent=2, ensure_ascii=False), encoding="utf-8")
    meta |= {"n_queries": len(queries)}

    # Image -> image
    img_cfg = cfg.get("image_queries")
    if img_cfg:
        q_products = sample_image_queries(pool, img_cfg.get("n", 500), img_cfg.get("seed", 42))
        items = [(int(r.id), r.image_path, {"masterCategory": r.masterCategory}) for r in q_products.itertuples()]
        relevant = image_relevance(pool)
        rows, rankings = [], []
        for name in img_cfg["methods"]:
            print(f"[image] {name}: {len(items)} queries over {len(pool)} products")
            m = method(name)
            # Images are loaded before timing: latency covers encoding + search, not disk reads.
            images = {path: Image.open(IMAGES_DIR / path).convert("RGB") for _, path, _ in items}
            r, rk = run_queries(name, items, lambda p: m.encode_image(images[p]),
                                lambda q, qid: m.search(q, DEPTH, exclude_id=qid), relevant)
            rows += r
            rankings += rk
        img_pq = pd.DataFrame(rows)
        img_summary = pd.concat([summarize(df, ["masterCategory"]).assign(relevance=rel)
                                 for rel, df in img_pq.groupby("relevance", sort=False)])
        img_comp = pd.concat([compare(df, img_cfg.get("comparisons", []), n_boot, seed, []).assign(relevance=rel)
                              for rel, df in img_pq.groupby("relevance", sort=False)])
        img_lat = latency(img_pq[img_pq["relevance"] == "strict"], {n: method(n).index_bytes() for n in img_cfg["methods"]})
        _write(out, "image_", img_pq, img_summary, img_comp, img_lat, rankings)
        meta |= {"n_image_queries": len(items), "image_relevance": IMAGE_RELEVANCE}
        _print_report("Image -> image", img_summary, img_comp, img_lat)

    meta["methods"] = {n: method_info(n) for n in methods}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    _print_report("Text -> image", *text[1:4])
    print(f"\nSaved run to {out}")
    return out


def _print_report(title: str, summary: pd.DataFrame, comparisons: pd.DataFrame, lat: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_rows", None, "display.float_format", "{:.3f}".format):
        print(f"\n# {title}\n## Metrics (mean over queries)\n", summary.to_string(index=False))
        if not comparisons.empty:
            print("\n## Paired bootstrap: method - reference, 95% CI\n", comparisons.to_string(index=False))
        print("\n## Latency (ms) and index size\n", lat.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    run(p.parse_args().config)


if __name__ == "__main__":
    main()
