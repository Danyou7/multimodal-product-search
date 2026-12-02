import importlib.util
from pathlib import Path

import gradio as gr
import pandas as pd
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).parents[1] / "app" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_validate_query_strips_and_rejects_bad_input():
    assert app.validate_query("  red shirt ") == "red shirt"
    for bad in (None, "", "   ", "x" * (app.MAX_QUERY_CHARS + 1)):
        with pytest.raises(gr.Error):
            app.validate_query(bad)


def test_validate_upload_accepts_jpeg_and_returns_rgb(tmp_path):
    p = tmp_path / "ok.jpg"
    Image.new("L", (60, 80)).save(p)
    im = app.validate_upload(str(p))
    assert im.mode == "RGB" and im.size == (60, 80)


@pytest.mark.parametrize("case", ["missing", "not_image", "gif", "too_large_px", "too_many_mb"])
def test_validate_upload_rejects(tmp_path, monkeypatch, case):
    p = tmp_path / "f"
    if case == "not_image":
        p.write_text("hello")
    elif case == "gif":
        Image.new("RGB", (10, 10)).save(p, format="GIF")
    elif case == "too_large_px":
        Image.new("RGB", (app.MAX_SIDE_PX + 1, 2)).save(p, format="PNG")
    elif case == "too_many_mb":
        Image.new("RGB", (10, 10)).save(p, format="PNG")
        monkeypatch.setattr(app, "MAX_UPLOAD_MB", 0)
    with pytest.raises(gr.Error):
        app.validate_upload(None if case == "missing" else str(p))


def test_caption_shows_score_and_metadata():
    row = pd.Series({"articleType": "Belts", "baseColour": "Brown", "gender": "Men",
                     "productDisplayName": "Leather belt"})
    assert app.caption(row, 0.31234) == "0.312 · Belts · Brown · Men\nLeather belt"
