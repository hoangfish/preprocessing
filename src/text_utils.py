"""Hàm tiện ích cho phần văn bản (IMDB 50K)."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# NLTK resources
# --------------------------------------------------------------------------- #


def _ensure_nltk(resource_path: str, download_name: str) -> None:
    import nltk

    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


def get_stopwords() -> set[str]:
    """Danh sách stop words tiếng Anh của NLTK (bản NLTK hiện hành, 198 từ)."""
    from nltk.corpus import stopwords

    _ensure_nltk("corpora/stopwords", "stopwords")
    return set(stopwords.words("english"))


def get_lemmatizer():
    """WordNet Lemmatizer của NLTK (cần corpus wordnet)."""
    from nltk.stem import WordNetLemmatizer

    _ensure_nltk("corpora/wordnet", "wordnet")
    _ensure_nltk("corpora/omw-1.4", "omw-1.4")
    return WordNetLemmatizer()


# --------------------------------------------------------------------------- #
# Chuẩn hóa văn bản
# --------------------------------------------------------------------------- #
RE_HTML = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"(https?://\S+|www\.\S+)")
RE_MENTION = re.compile(r"@\w+")
RE_HASHTAG = re.compile(r"#\w+")
RE_DIGITS = re.compile(r"\d+")
# Giữ chữ cái và dấu nháy đơn nằm GIỮA chữ cái (don't, it's); mọi ký tự khác -> khoảng trắng
RE_SPECIAL = re.compile(r"[^a-z\s']|(?<![a-z])'|'(?![a-z])")
RE_SPACES = re.compile(r"\s+")

CLEAN_STEPS = [
    ("1. lowercase", lambda s: s.lower()),
    ("2. bỏ HTML", lambda s: RE_HTML.sub(" ", s)),
    ("3. bỏ URL", lambda s: RE_URL.sub(" ", s)),
    ("4. bỏ @mention, #hashtag", lambda s: RE_HASHTAG.sub(" ", RE_MENTION.sub(" ", s))),
    ("5. bỏ số", lambda s: RE_DIGITS.sub(" ", s)),
    ("6. bỏ ký tự đặc biệt (giữ ' trong từ)", lambda s: RE_SPECIAL.sub(" ", s)),
    ("7. chuẩn hóa khoảng trắng", lambda s: RE_SPACES.sub(" ", s).strip()),
]


def clean_text(s: str) -> str:
    for _, fn in CLEAN_STEPS:
        s = fn(s)
    return s


def vocab_of(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(t.split())
    return c


def type_token_ratio(tokens) -> float:
    return len(set(tokens)) / max(len(tokens), 1)


def load_imdb_clean() -> pd.DataFrame:
    """IMDB đã qua pipeline `clean_text` (cache vào data/processed)."""
    from .config import DATA_PROCESSED
    from .data_utils import load_imdb

    path = DATA_PROCESSED / "imdb_clean.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = load_imdb()
    df["clean"] = df["text"].map(clean_text)
    df.to_parquet(path, index=False)
    return df


def split_samples(df: pd.DataFrame, n_per_split: int, seed: int = 42):
    """Lấy mẫu phân tầng theo nhãn từ tập train và test có sẵn của IMDB."""
    from .data_utils import stratified_sample

    tr = stratified_sample(df[df["split"] == "train"], n_per_split, seed=seed)
    te = stratified_sample(df[df["split"] == "test"], n_per_split, seed=seed)
    return tr, te


def encode_sentences(texts, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64, max_seq_length: int = 256):
    """Sentence embeddings (L2-normalized) bằng sentence-transformers.
    """
    texts = list(texts)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    model.max_seq_length = max_seq_length
    return model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
