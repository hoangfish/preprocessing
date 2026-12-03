# Đồ án tiền xử lý dữ liệu

**Sinh viên:** Pham Hoang Phuc -24127502

Cuốn book trình bày pipeline tiền xử lý, phân tích thống kê và đánh giá tác động trên hai loại dữ liệu:

| Phần | Loại dữ liệu | Bộ dữ liệu | Chương |
|---|---|---|---|
| (a) | Chuỗi thời gian | Jena Climate 2009–2016 (gộp theo ngày) | 03_ts_* |
| (b) | Văn bản | IMDB 50K Movie Reviews | 06_text_* |

## Quy trình tổng quát
1. **EDA** trước khi tiền xử lý (kiểm định thống kê, trực quan hóa).
2. **Tiền xử lý** từng kỹ thuật: lý thuyết → cài đặt → phân tích kết quả.
3. **Đánh giá tác động** định lượng (MAE/RMSE, F1, silhouette, …).
4. **Báo cáo** so sánh và thảo luận (chương cuối).

Mọi con số (score, p-value) đều được lưu trong biến Python và in ra trong notebook. Dữ liệu thô tự động tải về `data/raw/` khi chạy notebook lần đầu.
