"""Cấu hình chung cho toàn bộ cuốn book (đường dẫn, seed, chế độ chạy nhanh)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

SEED = 42

# Chế độ chạy nhanh (dùng để kiểm thử / CI): export PP_FAST=1
FAST = os.environ.get("PP_FAST", "0") == "1"

# Số mẫu văn bản dùng cho các thí nghiệm nặng (CV, Word2Vec, t-SNE...)
TEXT_N_SAMPLE = 4000 if FAST else 20000   # mỗi lớp = N/2
TSNE_N = 1000 if FAST else 3000
SBERT_N = 600 if FAST else 3000
