"""Keyword baseline: TF-IDF over productDisplayName (text -> image only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfSearcher:
    """Rank products by cosine similarity between the query and product names."""

    name = "tfidf"

    def __init__(self, products: pd.DataFrame):
        self.ids = products["id"].to_numpy()
        self.vectorizer = TfidfVectorizer(lowercase=True)
        self.matrix: csr_matrix = self.vectorizer.fit_transform(products["productDisplayName"])  # rows L2-normalized

    def encode(self, query: str) -> csr_matrix:
        return self.vectorizer.transform([query])

    def search(self, q: csr_matrix, k: int) -> np.ndarray:
        """Product ids of the top-k names sharing at least one term with the query (may be fewer than k)."""
        scores = (self.matrix @ q.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:k]  # stable: ties keep catalog order
        return self.ids[order[scores[order] > 0]]

    def index_bytes(self) -> int:
        m = self.matrix
        return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
