"""Evaluate text -> image retrieval for every method in a config and save the run to eval/results/<run_id>/.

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
from typing import Any, Protocol

import numpy as np
import open_clip
import pandas as pd
import sklearn
import yaml

from src.baselines import TfidfSearcher
from src.embed import MODELS, Encoder, load_or_embed
from src.index import build_index
from src.search import top_k
from src.validate_queries import load_queries, relevant_mask, validate

DEPTH = 10  # ranking depth used for every metric
RECALL_K, PRECISION_K = (1, 5, 10), (5, 10)
METRICS = [f"recall@{k}" for k in RECALL_K] + [f"precision@{k}" for k in PRECISION_K] + ["map@10", "ndcg@10"]
RESULTS = Path("eval/results")


class Method(Protocol):
    name: str
    def encode(self, query: str) -> Any: ...
    def search(self, q: Any, k: int) -> np.ndarray: ...
    def index_bytes(self) -> int: ...


class ClipMethod:
    """Zero-shot CLIP: text embedding vs cached image embeddings of the searchable products."""

    def __init__(self, name: str, data_path: Path, mask: np.ndarray):
        emb, ids = load_or_embed(name, data_path)
        self.name, self.ids, self.index = name, ids[mask], build_index(emb[mask])
        self.enc = Encoder.load(name)

    def encode(self, query: str) -> np.ndarray:
        return self.enc.encode_texts([query])[0]

    def search(self, q: np.ndarray, k: int) -> np.ndarray:
        return top_k(self.index, self.ids, q, k)[0]

    def index_bytes(self) -> int:
        return self.index.ntotal * self.index.d * 4  # flat float32 vectors


def build_method(name: str, pool: pd.DataFrame, data_path: Path, mask: np.ndarray) -> Method:
    if name == "tfidf":
        return TfidfSearcher(pool)
    if name in MODELS:
        return ClipMethod(name, data_path, mask)
    raise ValueError(f"unknown method {name!r}")


def method_info(name: str) -> dict[str, str]:
    if name == "tfidf":
        return {"impl": "sklearn TfidfVectorizer on productDisplayName", "version": sklearn.__version__}
    arch, pretrained = MODELS[name]
    return {"arch": arch, "pretrained": pretrained, "open_clip_version": open_clip.__version__}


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


def _groups(per_query: pd.DataFrame) -> dict[str, pd.Series]:
    """Row masks for the overall set, each language and each query type."""
    g = {"all": pd.Series(True, index=per_query.index)}
    g |= {f"lang={v}": per_query["lang"] == v for v in sorted(per_query["lang"].unique())}
    g |= {f"type={v}": per_query["type"] == v for v in sorted(per_query["type"].unique())}
    return g


def summarize(per_query: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gname, mask in _groups(per_query).items():
        for method, df in per_query[mask].groupby("method", sort=False):
            rows.append({"method": method, "group": gname, "n_queries": len(df), **df[METRICS].mean().to_dict()})
    return pd.DataFrame(rows)


def compare(per_query: pd.DataFrame, pairs: list[list[str]], n: int, seed: int) -> pd.DataFrame:
    """Paired bootstrap per comparison, metric and group (overall and per language)."""
    rows = []
    groups = {k: v for k, v in _groups(per_query).items() if not k.startswith("type=")}  # type groups too small for CIs
    for method, ref in pairs:
        for gname, mask in groups.items():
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


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        return sha.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text())
    data_path = Path(cfg["data"])
    products = pd.read_parquet(data_path)
    mask = (products["split"] == cfg["split"]).to_numpy()
    pool = products[mask].reset_index(drop=True)

    queries = load_queries(Path(cfg["queries"]))
    _, issues = validate(queries, {"pool": pool}, primary="pool")
    if errors := [i for i in issues if i[0] == "error"]:
        raise SystemExit(f"Fix query errors first (python -m src.validate_queries): {errors[:5]}")
    relevant = {q["id"]: set(pool.loc[relevant_mask(pool, q["relevant_if"]), "id"]) for q in queries}

    rows, rankings, index_bytes = [], [], {}
    for name in cfg["methods"]:
        print(f"Evaluating {name} on {len(pool)} products, {len(queries)} queries")
        m = build_method(name, pool, data_path, mask)
        m.search(m.encode("warm up"), DEPTH)  # exclude one-off initialisation from latency
        for q in queries:
            t0 = time.perf_counter()
            enc = m.encode(q["query"])
            t1 = time.perf_counter()
            ranked = m.search(enc, DEPTH)
            t2 = time.perf_counter()
            rows.append({"method": name, "id": q["id"], "lang": q["lang"], "type": q["type"],
                         "n_relevant": len(relevant[q["id"]]), **query_metrics(ranked, relevant[q["id"]]),
                         "encode_ms": (t1 - t0) * 1e3, "search_ms": (t2 - t1) * 1e3, "total_ms": (t2 - t0) * 1e3})
            rankings.append({"method": name, "id": q["id"], "ranked": [int(i) for i in ranked]})
        index_bytes[name] = m.index_bytes()

    per_query = pd.DataFrame(rows)
    bs = cfg.get("bootstrap", {})
    summary = summarize(per_query)
    comparisons = compare(per_query, cfg.get("comparisons", []), bs.get("n_resamples", 1000), bs.get("seed", 42))
    lat = latency(per_query, index_bytes)

    out = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    shutil.copy(config_path, out / "config.yaml")
    meta = {"date": datetime.now().isoformat(timespec="seconds"), "git_commit": _git_commit(),
            "data": str(data_path), "split": cfg["split"], "n_products": len(pool), "n_queries": len(queries),
            "methods": {n: method_info(n) for n in cfg["methods"]}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    per_query.to_csv(out / "per_query.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    lat.to_csv(out / "latency.csv", index=False)
    with open(out / "rankings.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rankings)
    _print_report(summary, comparisons, lat)
    print(f"\nSaved run to {out}")
    return out


def _print_report(summary: pd.DataFrame, comparisons: pd.DataFrame, lat: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n## Metrics (mean over queries)\n", summary.to_string(index=False))
        if not comparisons.empty:
            print("\n## Paired bootstrap: method - reference, 95% CI\n", comparisons.to_string(index=False))
        print("\n## Latency (ms) and index size\n", lat.to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    run(p.parse_args().config)


if __name__ == "__main__":
    main()
