import numpy as np

from src.index import build_index
from src.search import top_k


def _emb() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(50, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb, np.arange(1000, 1050)


def test_top_k_matches_brute_force_cosine() -> None:
    emb, ids = _emb()
    q = emb[7] + 0.1 * emb[3]
    q /= np.linalg.norm(q)
    hit_ids, scores = top_k(build_index(emb), ids, q, k=5)
    expected = np.argsort(-(emb @ q))[:5]
    assert hit_ids.tolist() == ids[expected].tolist()
    assert np.allclose(scores, (emb @ q)[expected], atol=1e-5)
    assert hit_ids[0] == 1007


def test_top_k_excludes_query_product() -> None:
    emb, ids = _emb()
    hit_ids, _ = top_k(build_index(emb), ids, emb[7], k=5, exclude_id=1007)
    assert 1007 not in hit_ids
    assert len(hit_ids) == 5
