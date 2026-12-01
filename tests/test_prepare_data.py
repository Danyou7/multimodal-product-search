from pathlib import Path

import pandas as pd
from PIL import Image

from src.prepare_data import clean, load_styles, split, stratified_sample

HEADER = "id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName\n"


def test_load_styles_rejoins_commas_in_name(tmp_path: Path) -> None:
    f = tmp_path / "styles.csv"
    f.write_text(HEADER + "1,Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,Nike Men, Blue Tee\n")
    df = load_styles(f)
    assert df.loc[0, "productDisplayName"] == "Nike Men, Blue Tee"


def test_clean_drops_bad_rows(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for i in (1, 3):
        Image.new("RGB", (4, 4)).save(images / f"{i}.jpg")
    (images / "4.jpg").write_bytes(b"not an image")
    f = tmp_path / "styles.csv"
    f.write_text(
        HEADER
        + "1,Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,Good\n"
        + "2,Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,No image\n"
        + "3,Men,Apparel,Topwear,Tshirts,,Summer,2012,Casual,No colour\n"
        + "4,Men,Apparel,Topwear,Tshirts,Blue,Summer,2012,Casual,Corrupt\n"
    )
    df, report = clean(load_styles(f), images)
    assert df["id"].tolist() == [1]
    assert report == {
        "raw_rows": 4, "dropped_duplicate_id": 0, "dropped_missing_label": 1,
        "dropped_missing_image": 1, "dropped_corrupt_image": 1, "clean_rows": 1,
    }


def _toy(n: int = 200) -> pd.DataFrame:
    types = ["Tshirts"] * (n - 3) + ["Rare1", "Rare2", "Rare2"]
    return pd.DataFrame({"id": range(n), "articleType": types})


def test_split_is_disjoint_and_deterministic() -> None:
    df = _toy()
    s1, s2 = split(df), split(df)
    assert s1.equals(s2)
    assert set(s1) == {"train", "val", "test"}
    assert s1.value_counts()["train"] == 140


def test_stratified_sample_keeps_rare_types() -> None:
    sample = stratified_sample(_toy(), 50)
    assert set(sample["articleType"]) == {"Tshirts", "Rare1", "Rare2"}
    assert sample["id"].is_unique
