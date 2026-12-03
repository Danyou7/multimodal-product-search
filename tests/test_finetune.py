import os

import open_clip
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src import embed
from src.finetune import caption, clip_loss, set_trainable


def row(**kw):
    base = dict(productDisplayName="Titan Women Silver Watch", baseColour="Silver", articleType="Watches",
                gender="Women", usage="Casual")
    return pd.Series({**base, **kw})


def test_caption_includes_metadata_and_skips_missing_usage():
    assert caption(row()) == "Titan Women Silver Watch. A silver watches for women, casual wear."
    assert caption(row(usage="NA")).endswith("for women.")


def test_clip_loss_prefers_matching_pairs():
    torch.manual_seed(0)
    img = F.normalize(torch.randn(8, 16), dim=-1)
    matched = clip_loss(img, img, torch.tensor(100.0))
    shuffled = clip_loss(img, img[torch.randperm(8)], torch.tensor(100.0))
    assert matched < 0.01 < shuffled


@pytest.fixture(scope="module")
def model():
    return open_clip.create_model("ViT-B-32-quickgelu", pretrained=None)


def test_partial_mode_trains_only_last_blocks_and_projections(model):
    n_full = set_trainable(model, "full")
    n_partial = set_trainable(model, "partial")
    assert 0 < n_partial < n_full / 5
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert {"visual.proj", "text_projection", "logit_scale"} <= trainable
    assert not any(n.startswith("visual.transformer.resblocks.0.") for n in trainable)
    with pytest.raises(ValueError):
        set_trainable(model, "half")


def test_weights_tag_changes_when_checkpoint_is_rewritten(tmp_path, monkeypatch):
    ckpt = tmp_path / "ft.pt"
    monkeypatch.setitem(embed.MODELS, "tmp_ft", ("ViT-B-32-quickgelu", str(ckpt)))
    ckpt.write_bytes(b"a")
    first = embed.weights_tag("tmp_ft")
    ckpt.write_bytes(b"bb")
    os.utime(ckpt, (1, 1))
    assert embed.weights_tag("tmp_ft") != first
    assert embed.weights_tag("clip_b32") == "openai"


def test_param_groups_exclude_temperature_and_biases_from_decay(model):
    from src.finetune import param_groups

    set_trainable(model, "full")
    decay, no_decay = param_groups(model, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert any(p is model.logit_scale for p in no_decay["params"])
    assert all(p.ndim >= 2 for p in decay["params"])
