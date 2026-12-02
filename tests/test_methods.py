import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.embed as embed
import src.evaluate as evaluate


class FakeTranslator:
    def __call__(self, texts: list[str]) -> list[str]:
        return [f"EN({t})" for t in texts]


class FakeBase:
    def encode(self, query: str) -> str:
        return query


def test_translate_method_only_translates_listed_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluate, "Translator", FakeTranslator)
    m = evaluate.TranslateMethod("t", FakeBase(), {"kemeja putih"})
    assert m.encode("kemeja putih") == "EN(kemeja putih)"
    assert m.encode("white shirt") == "white shirt"
    assert m.translations == {"kemeja putih": "EN(kemeja putih)"}


def test_split_is_sliced_from_full_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embed, "ARTIFACTS", tmp_path)
    data = tmp_path / "toy.parquet"
    pd.DataFrame({"id": [1, 2, 3], "split": ["train", "test", "test"], "image_path": ["a", "b", "c"]}).to_parquet(data)
    emb_path, ids_path = embed.cache_paths("clip_b32", "toy")
    emb_path.parent.mkdir(parents=True)
    np.save(emb_path, np.eye(3, dtype=np.float32))
    np.save(ids_path, np.array([1, 2, 3]))
    arch, pretrained = embed.MODELS["clip_b32"]
    emb_path.with_suffix(".json").write_text(json.dumps({"arch": arch, "pretrained": pretrained}))

    emb, ids = embed.load_or_embed("clip_b32", data, split="test")  # would try to load a model if the cache missed
    assert ids.tolist() == [2, 3]
    assert np.array_equal(emb, np.eye(3, dtype=np.float32)[1:])
