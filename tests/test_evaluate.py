import numpy as np
import pandas as pd
import pytest

from src.baselines import TfidfSearcher
from src.evaluate import image_relevance, paired_bootstrap, query_metrics, sample_image_queries

POOL = pd.DataFrame({
    "id": [1, 2, 3, 4, 5],
    "articleType": ["Shirts", "Shirts", "Shirts", "Jeans", "Watches"],
    "baseColour": ["Red", "Red", "Blue", "Blue", "Black"],
})


def test_image_queries_need_a_strict_match() -> None:
    q = sample_image_queries(POOL, n=10, seed=0)
    assert q["id"].tolist() == [1, 2]  # 3, 4, 5 have no other product with the same type and colour


def test_image_relevance_excludes_query_itself() -> None:
    rel = image_relevance(POOL)
    assert rel(1) == {"strict": {2}, "loose": {2, 3}}
    assert rel(5) == {"strict": set(), "loose": set()}


def test_query_metrics_hand_computed() -> None:
    # relevant items at ranks 2 and 4; 3 relevant products exist in total
    m = query_metrics(np.array([9, 1, 8, 2, 7, 6, 5, 4, 3, 0]), {1, 2, 99})
    assert m["recall@1"] == 0 and m["recall@5"] == 1
    assert m["precision@5"] == pytest.approx(2 / 5)
    assert m["precision@10"] == pytest.approx(2 / 10)
    assert m["map@10"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)


def test_query_metrics_short_or_perfect_ranking() -> None:
    assert query_metrics(np.array([], dtype=int), {1})["ndcg@10"] == 0
    perfect = query_metrics(np.array([1, 2]), {1, 2})
    assert perfect["map@10"] == 1 and perfect["ndcg@10"] == pytest.approx(1)
    assert perfect["precision@10"] == pytest.approx(0.2)  # only 2 relevant exist: P@10 is capped


def test_paired_bootstrap_ci() -> None:
    diff, lo, hi = paired_bootstrap(np.full(30, 0.7), np.full(30, 0.5))
    assert diff == pytest.approx(0.2) and lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    rng = np.random.default_rng(1)
    a, b = rng.random(200), rng.random(200)
    diff, lo, hi = paired_bootstrap(a, b)
    assert lo < diff < hi and lo < 0 < hi  # no real difference -> CI covers 0


def test_tfidf_returns_only_matching_names() -> None:
    products = pd.DataFrame({"id": [10, 11, 12], "productDisplayName": ["Red Check Shirt", "Blue Jeans", "Red Kurta"]})
    t = TfidfSearcher(products)
    assert t.search(t.encode("red shirt"), 10).tolist() == [10, 12]
    assert t.search(t.encode("kemeja merah"), 10).tolist() == []
