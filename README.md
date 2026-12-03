# Đồ án Tiền xử lý dữ liệu

- **Sinh viên:** Pham Hoang Phuc -24127502
- **Book (GitHub Pages):** https://hoangfish.github.io/preprocessing/
- **Repository:** https://github.com/hoangfish/preprocessing

## Phạm vi đã chọn
| Phần | Dạng dữ liệu | Bộ dữ liệu |
|---|---|---|
| (a) | **Chuỗi thời gian** | Jena Climate 2009–2016 – 14 biến khí tượng/10 phút, gộp theo **ngày** (~2 900 ngày) |
| (b) | **Văn bản** | IMDB Dataset of 50K Movie Reviews – 50 000 mẫu, 2 nhãn |

## Mô tả tập dữ liệu
- **Jena Climate** (Max Planck Institute for Biogeochemistry): nhiệt độ, áp suất, độ ẩm, gió, … ghi mỗi 10 phút từ 01/2009 đến 12/2016 (420 551 dòng). Biến mục tiêu: `T` (°C). Giá trị lỗi cảm biến `-9999` ở `wv`, `max. wv` được xử lý thành NaN.
  - Nguồn: Kaggle – https://www.kaggle.com/datasets/mnassrib/jena-climate (dự phòng: https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip)
- **IMDB 50K**: review phim tiếng Anh, nhãn positive/negative (cân bằng 25k/25k), chia sẵn train/test.
  - Nguồn: Hugging Face – https://huggingface.co/datasets/stanfordnlp/imdb (dự phòng: Kaggle `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`)

Dữ liệu **không** nằm trong repository; code tải dữ liệu nằm trong `src/data_utils.py` và được gọi từ các notebook (tự tải về `data/raw/` ở lần chạy đầu).

## Cấu trúc
```
├── README.md
├── requirements.txt
├── book/                       # nguồn Jupyter Book
│   ├── _config.yml, _toc.yml, index.md, report.md
│   ├── 03_ts_eda.ipynb                 # TS 1: time plot, ACF/PACF, rolling stats
│   ├── 03_ts_preprocessing.ipynb       # TS 2: nội suy 5% MCAR, ADF/KPSS/PP, Additive/Multiplicative/STL
│   ├── 03_ts_features_forecast.ipynb   # TS 3: đặc trưng thời gian, dị thường, RF t+1, Granger
│   ├── 06_text_eda.ipynb               # Text 1: độ dài + Mann-Whitney, word cloud, TTR, Zipf
│   ├── 06_text_preprocessing.ipynb     # Text 2: pipeline, tokenization (OOV), stop words, stem/lemma
│   └── 06_text_vectorization.ipynb     # Text 3: BoW/TF-IDF/Word2Vec, silhouette, Sentence Transformer
├── src/                        # mã phụ trợ (tải dữ liệu, PP test, text utils)
└── data/{raw,processed}/       # tự sinh khi chạy, không commit
```

## Cài đặt và build
```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install -r requirements.txt
python -m ipykernel install --user --name python3

jupyter-book build book            # chạy lại toàn bộ notebook rồi dựng HTML -> book/_build/html
```
- Thời gian chạy đầy đủ (CPU): khoảng 20–40 phút (phần Sentence Transformer và t-SNE/Word2Vec nặng nhất). Đặt `PP_FAST=1` để chạy bản rút gọn khi gỡ lỗi.
- Lần đầu notebook văn bản sẽ tự `nltk.download` stopwords/wordnet, và tải model `all-MiniLM-L6-v2` từ Hugging Face.
- Triển khai: workflow `.github/workflows/deploy.yml` build và đẩy lên GitHub Pages (Settings → Pages → Source: GitHub Actions).

## Ghi chú kỹ thuật
- Toàn bộ bằng Python. Thư viện: numpy, pandas, matplotlib, seaborn, scikit-learn, scipy, statsmodels, nltk, tokenizers (HuggingFace), gensim, holidays, wordcloud, sentence-transformers.
- Phillips–Perron test không có sẵn trong statsmodels nên được cài đặt thủ công trong `src/ts_utils.py` (công thức Phillips–Perron 1988, p-value theo bảng MacKinnon); đã đối chiếu thống kê kiểm định với thư viện `arch` trên dữ liệu mô phỏng.
- Chống rò rỉ dữ liệu: chia train/test theo thời gian (chuỗi thời gian) và vectorizer/Word2Vec chỉ fit trên train (văn bản).
