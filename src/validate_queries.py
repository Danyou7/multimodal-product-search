"""Validate eval/text_queries.jsonl against product metadata, or summarize metadata to help write queries.

Usage:
    python -m src.validate_queries                # check every query; exit code 1 on errors
    python -m src.validate_queries --stats        # write eval/metadata_summary.md
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

import pandas as pd

QUERIES = Path("eval/text_queries.jsonl")
# Product pools a query is checked against: the 10k-sample test split (current experiments) and the full test split.
EVAL_SETS = {
    "sample_test": Path("data/processed/sample_10k.parquet"),
    "full_test": Path("data/processed/products.parquet"),
}
LANGS = {"en", "id"}
KNOWN_TYPES = {"category", "category+color", "category+gender", "category+color+gender", "usage", "descriptive"}
REQUIRED_FIELDS = {"id", "query", "lang", "relevant_if", "type"}
MIN_RELEVANT = 5


def load_eval_sets() -> dict[str, pd.DataFrame]:
    return {name: (df := pd.read_parquet(p))[df["split"] == "test"] for name, p in EVAL_SETS.items()}


def load_queries(path: Path) -> list[dict]:
    """Parse a JSONL file, skipping blank lines; errors name the bad line."""
    queries = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                queries.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from e
    return queries


def relevant_mask(products: pd.DataFrame, rule: dict[str, str | list[str]]) -> pd.Series:
    """Products matching every field of the rule; a list value means 'any of these'."""
    mask = pd.Series(True, index=products.index)
    for col, val in rule.items():
        mask &= products[col].isin([val] if isinstance(val, str) else val)
    return mask


def check_rule(rule: object, products: pd.DataFrame) -> list[str]:
    """Problems with the rule itself: wrong shape, unknown columns, values absent from the catalog."""
    if not isinstance(rule, dict) or not rule:
        return ["relevant_if must be a non-empty object"]
    errors = []
    for col, val in rule.items():
        if col not in products.columns:
            errors.append(f"unknown column {col!r}")
            continue
        known = set(products[col].dropna().astype(str))
        for v in [val] if isinstance(val, str) else val:
            if v not in known:
                hint = difflib.get_close_matches(str(v), known, n=3)
                errors.append(f"{col}={v!r} not in catalog" + (f" (did you mean {hint}?)" if hint else ""))
    return errors


def validate(queries: list[dict], eval_sets: dict[str, pd.DataFrame],
             primary: str = "sample_test") -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """Return a per-query report and a list of (level, query id, message); level is 'error' or 'warn'."""
    issues: list[tuple[str, str, str]] = []
    by_id: dict[str, dict] = {}
    for i, q in enumerate(queries):
        qid = str(q.get("id", f"<line {i + 1}>"))
        if missing := REQUIRED_FIELDS - q.keys():
            issues.append(("error", qid, f"missing fields {sorted(missing)}"))
        if qid in by_id:
            issues.append(("error", qid, "duplicate id"))
        by_id[qid] = q

    rows = []
    catalog = next(iter(eval_sets.values()))
    for qid, q in by_id.items():
        rule = q.get("relevant_if")
        if not str(q.get("query") or "").strip():
            issues.append(("error", qid, "query is empty"))
        if q.get("lang") not in LANGS:
            issues.append(("error", qid, f"lang must be one of {sorted(LANGS)}"))
        if q.get("type") not in KNOWN_TYPES:
            issues.append(("warn", qid, f"type {q.get('type')!r} is not one of {sorted(KNOWN_TYPES)}"))
        if isinstance(rule, dict) and "productDisplayName" in rule:
            issues.append(("warn", qid, "relevance uses productDisplayName, which favours the TF-IDF baseline"))
        rule_errors = check_rule(rule, catalog)
        issues += [("error", qid, e) for e in rule_errors]

        counts = {name: (int(relevant_mask(df, rule).sum()) if not rule_errors else None)
                  for name, df in eval_sets.items()}
        if not rule_errors and counts[primary] < MIN_RELEVANT:
            issues.append(("error", qid, f"only {counts[primary]} relevant products in {primary} (< {MIN_RELEVANT})"))
        rows.append({"id": qid, "lang": q.get("lang"), "type": q.get("type"), "query": q.get("query"),
                     **{f"n_{k}": v for k, v in counts.items()}})

    issues += _check_pairs(by_id)
    report = pd.DataFrame(rows)
    if not report.empty:
        for name in eval_sets:
            report[f"n_{name}"] = report[f"n_{name}"].astype("Int64")
        worst = {qid: lvl for lvl in ("warn", "error") for lvl_, qid, _ in issues if lvl_ == lvl}
        report["status"] = report["id"].map(worst).fillna("ok")
    return report, issues


def _check_pairs(by_id: dict[str, dict]) -> list[tuple[str, str, str]]:
    """Every 'id' query must pair with an 'en' query that has the same relevance rule."""
    issues, partner_of_en = [], {}
    for qid, q in by_id.items():
        if q.get("lang") != "id":
            continue
        pid = q.get("paired_with")
        en = by_id.get(str(pid)) if pid is not None else None
        if en is None:
            issues.append(("error", qid, f"paired_with {pid!r} does not point to an existing query"))
            continue
        if en.get("lang") != "en":
            issues.append(("error", qid, f"paired query {pid} is not lang 'en'"))
        if en.get("relevant_if") != q.get("relevant_if"):
            issues.append(("error", qid, f"relevant_if differs from paired query {pid}"))
        if en.get("type") != q.get("type"):
            issues.append(("warn", qid, f"type differs from paired query {pid}"))
        if en.get("paired_with") not in (None, qid):
            issues.append(("warn", qid, f"{pid} points back to {en.get('paired_with')!r}, not {qid}"))
        if str(pid) in partner_of_en:
            issues.append(("error", qid, f"{pid} is already paired with {partner_of_en[str(pid)]}"))
        partner_of_en[str(pid)] = qid
    return issues


def metadata_summary(eval_sets: dict[str, pd.DataFrame], top: int = 40) -> str:
    """Markdown tables of label counts in each evaluation pool."""
    s, f = eval_sets["sample_test"], eval_sets["full_test"]

    def counts(cols: list[str], n: int | None = top) -> str:
        t = pd.DataFrame({"sample_test": s.groupby(cols).size(), "full_test": f.groupby(cols).size()})
        t = t.fillna(0).astype(int).sort_values("sample_test", ascending=False)
        return (t.head(n) if n else t).reset_index().to_markdown(index=False)

    rich = s.groupby(["articleType", "baseColour", "gender"]).size()
    parts = [
        "# Metadata summary for writing text queries",
        f"Generated by `python -m src.validate_queries --stats`. Pools: **sample_test** = test split of the 10k "
        f"sample ({len(s)} products, used now), **full_test** = test split of the full catalog ({len(f)} products, "
        f"used for the final run). A query needs at least {MIN_RELEVANT} relevant products in sample_test.",
        "Note: `usage` contains the literal string `NA` for some products; it is a value, not a missing label.",
        "## gender", counts(["gender"], None),
        "## usage", counts(["usage"], None),
        "## season", counts(["season"], None),
        "## articleType (all)", counts(["articleType"], None),
        "## baseColour (all)", counts(["baseColour"], None),
        f"## articleType × baseColour (top {top})", counts(["articleType", "baseColour"]),
        f"## articleType × baseColour × gender (top {top})", counts(["articleType", "baseColour", "gender"]),
        f"## articleType × usage (top {top})", counts(["articleType", "usage"]),
        "## How many category+colour+gender combinations clear the threshold",
        f"{(rich >= MIN_RELEVANT).sum()} of {len(rich)} combinations in sample_test have ≥ {MIN_RELEVANT} products.",
    ]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queries", type=Path, default=QUERIES)
    p.add_argument("--stats", action="store_true", help="write eval/metadata_summary.md instead of validating")
    args = p.parse_args()
    eval_sets = load_eval_sets()

    if args.stats:
        out = Path("eval/metadata_summary.md")
        out.parent.mkdir(exist_ok=True)
        out.write_text(metadata_summary(eval_sets), encoding="utf-8")
        print(f"Wrote {out}")
        return
    if not args.queries.exists():
        sys.exit(f"{args.queries} not found - write the queries first (format: see CLAUDE.md)")

    report, issues = validate(load_queries(args.queries), eval_sets)
    with pd.option_context("display.width", 200, "display.max_colwidth", 40, "display.max_rows", None):
        print(report.to_string(index=False))
    print(f"\n{len(report)} queries - by lang: {report['lang'].value_counts().to_dict()}, "
          f"by type: {report['type'].value_counts().to_dict()}")
    for level, qid, msg in issues:
        print(f"[{level.upper()}] {qid}: {msg}")
    n_err = sum(lvl == "error" for lvl, _, _ in issues)
    print(f"\n{n_err} error(s), {len(issues) - n_err} warning(s)")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
