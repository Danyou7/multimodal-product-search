import pandas as pd

from src.validate_queries import relevant_mask, validate

# Synthetic catalog and queries for testing the checker only — not evaluation queries.
CATALOG = pd.DataFrame({
    "articleType": ["Shirts"] * 6 + ["Jeans"] * 2,
    "baseColour": ["Red"] * 6 + ["Blue"] * 2,
    "gender": ["Men"] * 8,
})
SETS = {"sample_test": CATALOG, "full_test": CATALOG}
RULE = {"articleType": "Shirts", "baseColour": "Red"}


def _q(qid: str, lang: str = "en", rule: dict = RULE, **kw) -> dict:
    return {"id": qid, "query": "q", "lang": lang, "relevant_if": rule, "type": "category+color", **kw}


def _errors(queries: list[dict]) -> list[str]:
    _, issues = validate(queries, SETS)
    return [msg for lvl, _, msg in issues if lvl == "error"]


def test_relevant_mask_supports_any_of_list() -> None:
    assert relevant_mask(CATALOG, {"articleType": ["Shirts", "Jeans"]}).sum() == 8
    assert relevant_mask(CATALOG, RULE).sum() == 6


def test_valid_pair_has_no_errors() -> None:
    report, issues = validate([_q("t1", paired_with="t2"), _q("t2", "id", paired_with="t1")], SETS)
    assert issues == []
    assert report["n_sample_test"].tolist() == [6, 6]
    assert set(report["status"]) == {"ok"}


def test_flags_too_few_relevant_and_typos() -> None:
    errs = _errors([_q("t1", rule={"articleType": "Jeans"}), _q("t2", rule={"baseColour": "Redd"})])
    assert any("only 2 relevant" in e for e in errs)
    assert any("'Redd' not in catalog" in e and "Red" in e for e in errs)


def test_flags_bad_pairs() -> None:
    errs = _errors([
        _q("t1"), _q("t2", "id", paired_with="t9"),                                 # missing partner
        _q("t3", "id", rule={"articleType": "Shirts"}, paired_with="t1"),           # rule differs
        _q("t4", "id", paired_with="t1"),                                           # t1 paired twice
    ])
    assert any("does not point" in e for e in errs)
    assert any("relevant_if differs" in e for e in errs)
    assert any("already paired" in e for e in errs)


def test_flags_unfilled_template_slot() -> None:
    errs = _errors([_q("t1", rule={}, query="")])
    assert "query is empty" in errs
    assert any("non-empty object" in e for e in errs)


def test_report_status_takes_worst_level() -> None:
    report, _ = validate([_q("t1", rule={"articleType": "Jeans"}, type="weird")], SETS)
    assert report.loc[0, "status"] == "error"
