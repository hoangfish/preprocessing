"""Tải và chuẩn bị dữ liệu thô cho đồ án.

Hai bộ dữ liệu:
  * Chuỗi thời gian : Jena Climate 2009-2016 (Max Planck Institute for Biogeochemistry)
                      - Kaggle: mnassrib/jena-climate
  * Văn bản         : IMDB Dataset of 50K Movie Reviews
                      - Hugging Face: stanfordnlp/imdb (hoặc Kaggle: lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Thứ tự ưu tiên: file cache trong data/raw  ->  Kaggle (kagglehub)  ->  Hugging Face / URL gốc.
Dữ liệu thô KHÔNG được push lên repository (đã nằm trong .gitignore).
"""
from __future__ import annotations

import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED

JENA_CSV = DATA_RAW / "jena_climate_2009_2016.csv"
JENA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
IMDB_PARQUET = DATA_RAW / "imdb_50k.parquet"


# --------------------------------------------------------------------------- #
# Jena Climate
# --------------------------------------------------------------------------- #
def _download_jena() -> Path:
    """Tải file CSV Jena Climate về data/raw (Kaggle -> URL gốc)."""
    if JENA_CSV.exists():
        return JENA_CSV
    try:
        import kagglehub

        folder = Path(kagglehub.dataset_download("mnassrib/jena-climate"))
        src = next(folder.rglob("jena_climate_2009_2016.csv"))
        JENA_CSV.write_bytes(src.read_bytes())
        print(f"[data] Đã tải Jena Climate từ Kaggle -> {JENA_CSV}")
        return JENA_CSV
    except Exception as exc:  # noqa: BLE001
        print(f"[data] kagglehub không dùng được ({type(exc).__name__}); thử URL gốc ...")
    zip_path = DATA_RAW / "jena_climate_2009_2016.csv.zip"
    urllib.request.urlretrieve(JENA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract("jena_climate_2009_2016.csv", DATA_RAW)
    zip_path.unlink(missing_ok=True)
    print(f"[data] Đã tải Jena Climate từ URL gốc -> {JENA_CSV}")
    return JENA_CSV


def _clean_col(name: str) -> str:
    name = re.sub(r"\s*\(.*\)$", "", name.strip())
    return name.replace("max. wv", "max_wv")


def load_jena_raw() -> pd.DataFrame:
    """Dữ liệu gốc 10 phút/lần, index = thời gian, tên cột đã rút gọn."""
    path = _download_jena()
    df = pd.read_csv(path)
    df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
    df = df.set_index("Date Time").sort_index()
    df.columns = [_clean_col(c) for c in df.columns]
    return df


def load_jena_daily() -> pd.DataFrame:
    """Dữ liệu Jena Climate gộp theo NGÀY (trung bình trong ngày).

    - Giá trị lỗi cảm biến -9999 của wv / max_wv được đổi thành NaN trước khi gộp.
    - Chỉ giữ các ngày đủ dữ liệu (loại ngày cuối 2016-12-31 chỉ có 1 bản ghi).
    """
    df = load_jena_raw()
    for col in ("wv", "max_wv"):
        df.loc[df[col] < -100, col] = np.nan
    counts = df["T"].resample("D").count()
    daily = df.resample("D").mean()
    daily = daily[counts >= 100]          # ngày đầy đủ có 144 bản ghi
    daily = daily.asfreq("D")
    daily.index.name = "date"
    return daily


# --------------------------------------------------------------------------- #
# IMDB 50K
# --------------------------------------------------------------------------- #
def load_imdb() -> pd.DataFrame:
    """Trả về DataFrame [text, label, split] gồm 50 000 review (25k train / 25k test).

    label: 1 = positive, 0 = negative.
    """
    if IMDB_PARQUET.exists():
        return pd.read_parquet(IMDB_PARQUET)

    try:
        from datasets import load_dataset

        ds = load_dataset("stanfordnlp/imdb")
        frames = []
        for split in ("train", "test"):
            part = ds[split].to_pandas()[["text", "label"]]
            part["split"] = split
            frames.append(part)
        df = pd.concat(frames, ignore_index=True)
        print("[data] Đã tải IMDB từ Hugging Face (stanfordnlp/imdb)")
    except Exception as exc:  # noqa: BLE001
        print(f"[data] Hugging Face không dùng được ({type(exc).__name__}); thử Kaggle ...")
        import kagglehub

        folder = Path(kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"))
        raw = pd.read_csv(next(folder.rglob("IMDB Dataset.csv")))
        df = pd.DataFrame({"text": raw["review"], "label": (raw["sentiment"] == "positive").astype(int)})
        # Bản Kaggle không có sẵn train/test -> chia 50/50 phân tầng, cố định seed
        rng = np.random.RandomState(42)
        split = np.where(rng.rand(len(df)) < 0.5, "train", "test")
        df["split"] = split
        print("[data] Đã tải IMDB từ Kaggle")

    df.to_parquet(IMDB_PARQUET, index=False)
    return df


def stratified_sample(df: pd.DataFrame, n_total: int, label_col: str = "label", seed: int = 42) -> pd.DataFrame:
    """Lấy mẫu phân tầng theo nhãn (n_total chia đều cho các lớp)."""
    per_class = n_total // df[label_col].nunique()
    parts = [g.sample(min(per_class, len(g)), random_state=seed) for _, g in df.groupby(label_col)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
