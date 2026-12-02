import importlib.util
import io
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).parents[1] / "app" / "app.py")
app = sys.modules["demo_app"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def encode(im: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_query_strips_and_rejects_bad_input():
    assert app.validate_query("  red shirt ") == "red shirt"
    for bad in (None, "", "   ", "x" * (app.MAX_QUERY_CHARS + 1)):
        with pytest.raises(ValueError):
            app.validate_query(bad)


def test_validate_upload_accepts_jpeg_and_returns_rgb():
    im = app.validate_upload(encode(Image.new("L", (60, 80)), "JPEG"))
    assert im.mode == "RGB" and im.size == (60, 80)


@pytest.mark.parametrize("case", ["missing", "not_image", "gif", "too_large_px", "too_many_mb"])
def test_validate_upload_rejects(monkeypatch, case):
    data = {
        "missing": None,
        "not_image": b"hello",
        "gif": encode(Image.new("RGB", (10, 10)), "GIF"),
        "too_large_px": encode(Image.new("RGB", (app.MAX_SIDE_PX + 1, 2)), "PNG"),
        "too_many_mb": encode(Image.new("RGB", (10, 10)), "PNG"),
    }[case]
    if case == "too_many_mb":
        monkeypatch.setattr(app, "MAX_UPLOAD_MB", 0)
    with pytest.raises(ValueError):
        app.validate_upload(data)


def test_caption_shows_score_and_metadata():
    row = pd.Series({"articleType": "Belts", "baseColour": "Brown", "gender": "Men",
                     "productDisplayName": "Leather belt"})
    assert app.caption(row, 0.31234) == "0.312 · Belts · Brown · Men  \nLeather belt"
