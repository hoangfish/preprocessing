# Báo cáo: phân tích so sánh và thảo luận

Chương này tổng hợp và so sánh kết quả của sáu notebook. Mọi con số lấy từ output trong notebook tương ứng; code và công thức chi tiết nằm ở các chương trước.

- **Phần (a) – Chuỗi thời gian:** Jena Climate 2009–2016 gộp theo ngày (2 922 ngày), biến mục tiêu là nhiệt độ `T` (°C).
- **Phần (b) – Văn bản:** IMDB 50K Movie Reviews (25 000 train / 25 000 test, nhãn cân bằng).

**Các phát hiện chính**

1. Nhiệt độ ngày có mùa vụ năm chiếm ≈ 76–78% phương sai, trend chỉ ≈ 1%; STL phân rã tốt nhất.
2. Với khoảng trống ngắn, nội suy hai phía (linear, poly) tốt hơn forward fill ≈ 45%; không có bằng chứng poly tốt hơn linear.
3. Random Forest trực tiếp **chưa** thắng persistence; chỉ khi dự báo *mức thay đổi* mới thắng nhẹ (≈ 2–3%).
4. Văn bản: bước chuẩn hóa giảm từ vựng 75%, trong đó riêng bước xử lý ký tự đặc biệt chiếm phần lớn.
5. TF-IDF n-gram + Linear SVM (F1 ≈ 0.90) vượt rõ Word2Vec trung bình và SBERT trên bài toán cảm xúc IMDB.

---

## 1. Chuỗi thời gian – Jena Climate

### 1.1 Cấu trúc của chuỗi (EDA)

ACF giảm rất chậm (lag 1 = 0.952, lag 5 = 0.811). PACF có lag 1 áp đảo (0.952), lag 2 âm nhẹ (−0.113), các lag sau nhỏ nhưng vẫn vượt ngưỡng ±0.036. Cấu trúc này giống AR(1) mạnh cộng thêm "bộ nhớ" ngắn hạn của thời tiết, và là cơ sở chọn p = 11 lag cho ma trận đặc trưng. Trung bình trượt 30 và 90 ngày dao động tới 28 và 22 °C theo mùa nên chuỗi chưa dừng theo nghĩa chặt. Xu hướng tuyến tính là +0.40 °C/năm, nhưng độ dốc này bị phóng đại bởi năm 2010 lạnh bất thường (7.46 °C) và rất nhỏ so với biên độ mùa vụ.

### 1.2 Điền khuyết (5% MCAR, 146 điểm, 20 lần lặp)

| Phương pháp | MAE | RMSE | Ljung–Box bác bỏ H0 |
|---|---|---|---|
| Forward fill | 1.887 | 2.422 | 10% |
| Linear | 1.282 | 1.662 | 5% |
| Polynomial bậc 2 | 1.255 | 1.655 | 5% |
| Polynomial bậc 3 | 1.276 | 1.684 | 5% |
| Cubic spline | 1.451 | 1.862 | 5% |

- Forward fill kém nhất rõ rệt (RMSE cao hơn linear ≈ 45%) vì chỉ dùng quá khứ; sai số còn tự tương quan (bác bỏ H0 ở 10% số lần lặp).
- Linear, poly 2 và poly 3 chênh nhau ≤ 0.03 trong khi độ lệch chuẩn giữa các lần lặp ≈ 0.10, nên **không có bằng chứng thống kê** rằng poly 2 tốt hơn dù nó có RMSE trung bình thấp nhất. Chọn linear vì đơn giản và ổn định.
- Cubic spline kém hơn linear: với chuỗi nhiễu, đường cong bậc cao khớp quá sát các điểm lân cận rồi dao động.
- Hạn chế: 5% MCAR cho các khoảng trống chủ yếu dài 1 ngày. Với khoảng trống dài, kết quả có thể khác.

### 1.3 Kiểm định tính dừng

| Chuỗi | ADF (p) | KPSS (thống kê) | PP (p) | Kết luận |
|---|---|---|---|---|
| Gốc (°C) | −3.62 (0.0054) | 0.203 (p ≥ 0.1) | −7.62 (≈ 0) | Dừng |
| Sai phân bậc 1 | −18.35 (≈ 0) | 0.071 | −60.1 (≈ 0) | Dừng |
| Sai phân bậc 2 | −20.26 (≈ 0) | 0.052 | −241.5 (≈ 0) | Dừng |
| Seasonal diff (365) | −13.66 (≈ 0) | 0.097 | −15.08 (≈ 0) | Dừng |

Cả ba kiểm định đồng thuận "dừng" ngay trên chuỗi gốc, nên log (Kelvin) và Box–Cox (λ = 4.36) không cần thiết (chúng chỉ ổn định phương sai và không đổi kết luận). Cần đọc kết quả này thận trọng: ADF/PP chỉ loại trừ **nghiệm đơn vị**, không chứng minh trung bình hằng. Chuỗi dừng *quanh một hàm mùa vụ tất định*, khớp với quan sát ở EDA. Sai phân bậc 2 là sai phân quá mức, còn seasonal diff làm mất 365 điểm đầu. Vì vậy mình giữ chuỗi gốc và xử lý mùa vụ bằng STL.

### 1.4 Phân rã chuỗi

| Mô hình | Residual variance ratio | Trend | Mùa vụ |
|---|---|---|---|
| Additive | 0.2300 | 0.013 | 0.756 |
| Multiplicative (Kelvin) | 0.2303 | 0.013 | (không so sánh được) |
| **STL (robust)** | **0.1948** | 0.009 | 0.782 |

Additive và Multiplicative gần như bằng nhau (chênh 0.0003), tức biên độ mùa vụ không tỉ lệ với mức nhiệt độ nên mô hình cộng là phù hợp. STL cho phần dư nhỏ nhất, giải thích ≈ 80.5% phương sai nhờ trend LOESS thích nghi và chế độ `robust`. Cột mùa vụ của Multiplicative xấp xỉ 0 chỉ vì thành phần nhân dao động quanh 1, không phải vì không có mùa vụ. Phần dư STL dừng (ADF −16.4) nhưng Ljung–Box p ≈ 0, nghĩa là còn tự tương quan ngắn hạn (các đợt nóng/lạnh kéo dài vài ngày). Đây chính là thông tin mà lag features khai thác ở bước dự báo.

### 1.5 Phát hiện dị thường

| Phương pháp | Số điểm | Tỉ lệ | Jaccard với Z-score | Jaccard với STL |
|---|---|---|---|---|
| Z-score (deseasonalized, \|z\| > 3) | 60 | 2.05% | 1.00 | 0.303 |
| Isolation Forest (cửa sổ 7 ngày) | 30 | 1.03% | 0.200 | 0.096 |
| STL residual (ngưỡng MAD) | 198 | 6.78% | 0.303 | 1.00 |

Ba phương pháp định nghĩa "bất thường" khác nhau nên chồng lấn thấp (Jaccard 0.10–0.30); có 65 điểm được ≥ 2 phương pháp đồng thuận. Ngưỡng MAD của STL residual nhạy nhất (6.78%) vì nó đo độ lệch khỏi đường cong mùa kỳ vọng. Z-score trên chuỗi đã bỏ mùa vẫn còn trend nên chỉ bắt các giai đoạn lệch xa mức trung bình. Isolation Forest bị khống chế bởi tham số `contamination = 0.01`, nên số điểm của nó phản ánh tham số hơn là dữ liệu. Cụm dị thường rõ nhất nằm ở đầu tháng 02/2012 (T tới −16.5 °C, phần dư −19.8 °C), trùng với đợt rét lớn ở Trung Âu thời điểm đó. Một số điểm cuối chuỗi (11–12/2016) có phần dư lớn nhưng cần thận trọng vì STL kém ổn định ở biên chuỗi.

### 1.6 Ma trận đặc trưng và dự báo t + 1 (Random Forest)

Ma trận gồm 11 lag (p theo PACF), 20 đặc trưng rolling, 9 đặc trưng thời gian (sin/cos, ngày lễ) và 14 đặc trưng từ chuỗi phân rã. Dữ liệu chia theo thời gian: train 2 337 ngày (đến 26/05/2015), test 585 ngày. STL chỉ được khớp trên train để tránh rò rỉ.

| Mô hình | MAE | RMSE |
|---|---|---|
| Persistence (y[t−1]) | 1.850 | 2.387 |
| Trung bình mùa vụ theo ngày | 3.391 | 4.284 |
| RF – chỉ lag | 1.932 | 2.413 |
| RF – lag + rolling | 1.907 | 2.402 |
| RF – lag + rolling + thời gian | 1.896 | 2.378 |
| RF – đầy đủ (A+B+C+D) | 1.906 | 2.379 |
| **RF – đầy đủ, dự báo y_t − y_{t−1}** | **1.813** | **2.310** |

- Mọi cấu hình RF thắng mạnh baseline mùa vụ, nhưng RF dự báo trực tiếp **chưa thắng persistence** về MAE và chỉ ngang về RMSE. Lý do: `lag_1` chiếm ≈ 44% importance, cộng với `T_mean_3`, `T_min_3`, `T_max_3` thì ≈ 85%; cây quyết định xấp xỉ hằng số từng đoạn nên khó tinh chỉnh quanh giá trị hôm qua (biểu đồ cho thấy RF làm phẳng các đỉnh nóng).
- Ablation: thêm rolling, rồi đặc trưng thời gian, cải thiện nhẹ (MAE 1.932 → 1.896); chuỗi phân rã không đóng góp thêm. Các chênh lệch ≈ 0.01–0.03 °C là nhỏ so với sai số tổng thể, và mới chạy một seed nên chưa đủ kết luận chắc.
- Dự báo *mức thay đổi* rồi cộng lại `lag_1` thắng persistence 2.0% (MAE) và 3.3% (RMSE). Như vậy bộ đặc trưng có mang thông tin, nhưng cải thiện bị giới hạn bởi tính khó dự báo của thời tiết sau một ngày. Ngày lễ không xuất hiện trong top-12 importance, đúng như kỳ vọng vật lý.

### 1.7 `[Nâng cao]` Granger causality

Kiểm định trên 6 biến (T, p, rh, wv, rho, sh) sau khi khử mùa và lấy sai phân bậc 1, lag = 10 (chọn theo AIC), ngưỡng Bonferroni α = 0.0017, thu được 11 cạnh. Quan hệ hai chiều: T ↔ rho và p ↔ rh. Quan hệ một chiều gồm T, rho, rh → sh, p → T, p → rho, sh → p và rho → wv. Tốc độ gió `wv` gần như độc lập. Đáng chú ý là có `p → T` (p ≈ 0) nhưng không có `T → p` (p = 0.85): áp suất đi trước nhiệt độ, hợp lý vì thay đổi áp suất báo hiệu khối khí mới. Đây là nhân quả **dự báo**; các biến T, rho, sh, rh liên hệ nhau qua công thức vật lý nên cạnh hai chiều là điều dễ hiểu, và kết quả phụ thuộc vào lag, phép khử mùa và hiệu chỉnh Bonferroni.

---

## 2. Văn bản – IMDB 50K

### 2.1 Text EDA

- **Độ dài:** trung vị 172 từ (positive) so với 174 từ (negative). Mann–Whitney trên số từ cho p = 0.029 nhưng effect size 0.494 ≈ 0.5, tức khác biệt có ý nghĩa thống kê nhưng **không đáng kể trên thực tế**; trên số ký tự p = 0.173. Phân phối lệch phải mạnh (Shapiro–Wilk p ≈ 10⁻⁶³), nên dùng phi tham số là hợp lý.
- **Từ vựng:** TTR corpus 0.0151 (positive) so với 0.0145 (negative); Herdan's C 0.731 so với 0.728. Hai lớp có độ phong phú tương đương. Top-50 từ của hai lớp trùng nhau phần lớn; log-odds bị chi phối bởi tên phim hiếm (`uwe`, `boll`, `manos` so với `ponyo`, `gundam`), nên cần cắt từ hiếm để mô hình không học tên phim.
- **Zipf:** s = 1.143, R² = 0.9965; 41% số types là hapax; top-100 từ phủ 50.6% token, top-1000 phủ 76.3%. Hệ quả: ma trận BoW/TF-IDF rất thưa và OOV khi dùng từ vựng cố định là không tránh được.

### 2.2 Pipeline chuẩn hóa

| Bước | Số types | Thay đổi |
|---|---|---|
| Gốc | 438 729 | – |
| Lowercase | 390 931 | −10.9% |
| Bỏ HTML | 365 396 | −6.5% |
| Bỏ URL, mention, hashtag | 365 103 | −0.08% |
| Bỏ số | 356 438 | −2.4% |
| **Bỏ ký tự đặc biệt (giữ ' trong từ)** | **109 432** | **−69.3%** |

Tổng từ vựng giảm 75.1%. Bước bỏ ký tự đặc biệt chiếm phần lớn vì dấu câu dính vào từ (`great.`, `great,`) tạo rất nhiều biến thể của cùng một từ. Bước bỏ URL/mention/hashtag gần như không tác động vì IMDB không phải dữ liệu mạng xã hội. Bỏ số làm mất thông tin điểm như `10/10`. Độ dài trung bình gần như không đổi (231.2 → 229.7 từ) và không có review rỗng.

### 2.3 So sánh chiến lược tokenization

| Chiến lược | Từ vựng | OOV (token) | Độ dài TB |
|---|---|---|---|
| Word (NLTK Treebank) | 51 062 | 1.35% | 234 token |
| Sentence (Punkt) | 122 884 | 97.5% | 12.3 câu |
| Character | 28 | 0% | 1 248 ký tự |
| **Subword BPE (8 000)** | 8 000 | 0% | 268 token |

Đơn vị token nhỏ hơn thì từ vựng nhỏ hơn và OOV thấp hơn, đổi lại chuỗi dài hơn. Word-level còn 1.35% OOV theo token (35.7% theo types) đúng như dự đoán từ phân phối Zipf. Sentence-level gần như không dùng được làm đặc trưng vì gần như mỗi câu là duy nhất. BPE là điểm cân bằng: từ vựng nhỏ, OOV bằng 0 và chuỗi chỉ dài hơn word-level ≈ 15%.

### 2.4 Loại bỏ stop words

| Phương án | Từ vựng | Độ dài TB | NB test F1 |
|---|---|---|---|
| (a) Giữ stop words | 24 919 | 231.9 | 0.8119 |
| (b) Bỏ toàn bộ | 24 733 | 119.8 | 0.8271 |
| (c) Bỏ nhưng giữ phủ định | 24 745 | 121.6 | 0.8266 |

Từ vựng gần như không đổi (−186) nhưng độ dài giảm gần một nửa, hệ quả của Zipf. MI trung bình giảm nhẹ (0.00015 → 0.00014) vì chính stop words có MI cao hơn: 0.00089 so với 0.00014 của các từ còn lại, đứng đầu là `no` (0.0111) và `don't` (0.0070). Naive Bayes vẫn cải thiện +1.5 điểm F1 khi bỏ stop words, và giữ lại phủ định (c) không tạo khác biệt ở mức unigram. Như vậy bỏ stop words không phải lúc nào cũng làm mất thông tin, nhưng kết quả này gắn với Naive Bayes đếm từ và không nên suy rộng sang mô hình dùng n-gram hay Transformer.

### 2.5 Stemming và lemmatization

| Phương pháp | Types | Collision rate | Số đặc trưng | LR CV F1 (5-fold) |
|---|---|---|---|---|
| Không | 99 862 | 0% | 33 543 | 0.8931 ± 0.0045 |
| Porter | 71 828 | 42.5% | 21 922 | 0.8905 ± 0.0029 |
| Snowball | 62 628 | 56.5% | 21 254 | 0.8901 ± 0.0029 |
| WordNet lemma | 90 941 | 17.8% | 29 970 | 0.8908 ± 0.0041 |

Stemmer gộp mạnh hơn lemmatizer nhưng gây over-stemming: Porter gom `general` với `generalization`, `informal` với `information`, `communal` với `communicate`. Gốc hóa không cải thiện F1: các phương pháp thấp hơn baseline ≤ 0.003, nhỏ hơn độ lệch chuẩn giữa các fold nên chưa có bằng chứng thống kê rằng chúng giúp hay hại. Lợi ích thực tế là **nén chiều** (giảm tới 37% đặc trưng mà F1 gần như giữ nguyên). WordNet với POS mặc định (danh từ) chỉ gộp chủ yếu dạng số nhiều.

### 2.6 Vector hóa và không gian đặc trưng

| Biểu diễn | Số chiều | Độ thưa | Linear SVM F1 | Silhouette (cosine) | Δ cosine tương đối |
|---|---|---|---|---|---|
| BoW | 24 919 | 99.47% | 0.843 | 0.0059 | 1.0% |
| TF-IDF (1,1) | 24 919 | 99.47% | 0.882 | 0.0024 | 3.5% |
| TF-IDF (1,2) | 130 163 | 99.79% | 0.903 | 0.0012 | 4.5% |
| TF-IDF (1,3) | 213 192 | 99.85% | 0.905 | 0.0010 | 4.8% |
| Word2Vec (trung bình) | 100 | 0% | 0.855 | 0.0420 | 0.2% |

- Cosine cùng lớp luôn lớn hơn khác lớp (Mann–Whitney p < 0.05 cho cả 5 biểu diễn) nhưng chênh lệch tuyệt đối rất nhỏ (≤ 0.005). Vector trung bình của Word2Vec bị "co" về một hướng chung (cosine ≈ 0.96 cho mọi cặp).
- Silhouette theo nhãn thật gần 0 ở mọi biểu diễn và t-SNE cho thấy hai lớp trộn lẫn, vì cảm xúc là tín hiệu thưa giữa rất nhiều từ chung về chủ đề phim. Tuy nhiên Linear SVM vẫn đạt F1 tới 0.905, nghĩa là hai lớp tách được bằng siêu phẳng dù không tách thành cụm. Silhouette đo cấu trúc cụm chứ không đo khả năng phân loại.
- Thêm n-gram tăng ≈ 2.3 điểm nhưng số chiều tăng 8.6 lần; bigram đem lại phần lớn lợi ích (+2.1 điểm), trigram chỉ thêm +0.2 điểm, nên (1,2)-gram là lựa chọn thực dụng.
- Word2Vec chỉ 100 chiều vượt BoW 25 000 chiều nhưng kém TF-IDF vì trung bình làm mất thứ tự và phủ định. Embedding phân phối còn đặt `bad` làm láng giềng của `good`, vì hai từ có ngữ cảnh giống nhau.

### 2.7 `[Nâng cao]` Sentence Transformer (all-MiniLM-L6-v2)

| Chỉ số (3 000 review mỗi tập) | TF-IDF (1,2) | SBERT |
|---|---|---|
| Silhouette của cụm K-Means (k = 2) | 0.0041 | **0.0566** |
| ARI so với nhãn thật | **0.0462** | 0.0293 |
| Linear SVM accuracy / F1 | **0.8647** | 0.7973 |

SBERT cho cấu trúc cụm rõ hơn nhưng các cụm **không trùng với nhãn cảm xúc** (ARI thấp hơn TF-IDF), nhiều khả năng phản ánh chủ đề hoặc thể loại. Về phân loại, TF-IDF hơn SBERT 6.7 điểm vì review IMDB dài và chứa nhiều từ cảm xúc rõ ràng; SBERT bị cắt ở 256 token và được huấn luyện cho tương đồng ngữ nghĩa chung. Trên các câu ngắn, SBERT nhận ra paraphrase (`The film was great` ↔ `That movie was wonderful`: 0.836 so với 0.136 của TF-IDF), nhưng `The film was great` ↔ `The film was not good` vẫn có cosine 0.692, tức nó chưa tách được phân cực. Lưu ý TF-IDF (1,2) giảm từ 0.903 (20 000 mẫu) xuống 0.865 khi chỉ dùng 3 000 mẫu, nên so sánh SBERT chỉ công bằng trên cùng cỡ mẫu.

---

## 3. Hạn chế và hướng phát triển

- **Một bộ dữ liệu cho mỗi loại, một lần chia train/test, một seed.** Chênh lệch nhỏ (ví dụ giữa các cấu hình RF, hoặc giữa các phương pháp gốc hóa) chưa đủ để kết luận; cần lặp nhiều seed và dùng walk-forward validation cho chuỗi thời gian.
- **Chuỗi thời gian:** thí nghiệm điền khuyết chỉ có khoảng trống ngắn; STL kém ổn định ở biên chuỗi; Granger chỉ là nhân quả dự báo và nhạy với lag cùng phép khử mùa.
- **Văn bản:** do giới hạn CPU, các thí nghiệm dùng mẫu con (20 000 review mỗi tập; 10 000 cho tokenization; 3 000 cho SBERT) với siêu tham số cố định, không tinh chỉnh. 418 review trùng lặp chưa được loại. Lemmatizer chưa dùng POS tagging, danh sách từ phủ định được chọn thủ công.
- **Hướng phát triển:** lemmatization theo từ loại; fine-tune SBERT hoặc dùng mô hình chuyên biệt cho cảm xúc; thử mô hình chuỗi thời gian có cấu trúc (SARIMA, gradient boosting) và so với persistence trên nhiều đoạn thời gian.
