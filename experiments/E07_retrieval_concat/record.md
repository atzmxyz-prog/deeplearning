# Thí nghiệm — E07_retrieval_concat

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E07_retrieval_concat |
| Tên thí nghiệm | Retrieval + concatenation |
| Nhóm | Hợp nhất |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | RQ1, RQ2, RQ3 |
| Giả thuyết | H1: truy xuất tin tức cải thiện dự báo so với chỉ dùng giá; H2: truy xuất Hybrid tốt hơn BM25/Dense; H3: Cross-Attention + Gated Fusion tốt hơn Feature Concatenation (kiểm chứng qua E08). |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E07_retrieval_concat/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-13 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E06_attention_bilstm, E08_ra_dt_lstm |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đo đóng góp của tin tức truy xuất khi hợp nhất bằng phép nối đặc trưng (concat), không dùng cross-attention hay gating; so sánh ba phương thức truy xuất BM25, Dense và Hybrid với baseline chỉ dùng giá E06 trên cùng mẫu kiểm thử.

## 3. Thiết kế thí nghiệm

**Loại thí nghiệm:**

- [x] So sánh với đường cơ sở
- [x] So sánh nguồn dữ liệu
- [x] So sánh truy xuất
- [x] So sánh hợp nhất
- [ ] Nghiên cứu loại bỏ thành phần
- [ ] Độ nhạy siêu tham số
- [x] Kiểm tra độ bền vững (5 seed)
- [ ] Khác

**Chính sách seed:**

- Cùng dataset, split và test sample.
- Chỉ khác khởi tạo và shuffle.
- Không chọn seed tốt nhất trên test.
- Seed lỗi được giữ lại.

**Biến kiểm soát:**

| Biến | Cấu hình |
|---|---|
| Không gian cổ phiếu | 30 mã |
| Chân trời dự báo | T+1 |
| Độ dài chuỗi | 60 |
| Train / Val / Test | 2010-2018 / 2019-2020 / 2021-2023 |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Dataset | features_30 |

## 4. Thông tin bộ dữ liệu

| Trường | Giá trị |
|---|---|
| Phiên bản bộ dữ liệu | features_30 |
| Số lượng cổ phiếu | 30 |
| Số mẫu huấn luyện | 66.977 |
| Số mẫu kiểm định | 15.120 |
| Số mẫu kiểm thử | 22.469 |
| Dữ liệu giá | `data/features_30/price_windows.npz` |
| Dữ liệu tin tức | `data/features_30/e07_{bm25,dense,hybrid}_news.npz` |
| Kho tài liệu | `data/index_30/docs.pkl`, chỉ mục BM25 + Dense |
| Manifest | `data/processed/dataset_30_manifest.json` |

Tỷ lệ mẫu có tài liệu hợp lệ đạt 97,35% ở tập huấn luyện và 100% ở validation/kiểm thử; test dùng chung common-news sample 22.469 mẫu với E06/E08. Kiểm tra cutoff 16:00 ET trên 100 phiên NVDA cho 3 phương thức không có vi phạm.

## 5. Cấu hình mô hình và nguồn thực thi

| Thành phần | Cấu hình |
|---|---|
| Bộ mã hóa giá | Attention-BiLSTM (60 × 8) |
| Biểu diễn tin tức | Mean-pool top-K=5 FinBERT document embeddings (768 chiều) |
| Fusion | `concat([h_price, h_news])` |
| Heads | Regression (lợi suất) + Classification (hướng) |
| hidden / layers / dropout | 64 / 2 / 0.2 |
| Optimizer | AdamW, lr 1e-3, weight_decay 1e-4 |
| Batch size / max epochs / patience | 256 / 25 / 5 |
| Gradient clipping / Loss | 1.0 / Huber + BCE, loss_weight = 1.0 |

Nguồn thực thi:

- `src/notebooks/fusion/01_build_e07_data.ipynb`
- `src/notebooks/fusion/07_retrieval_concat.ipynb`
- `src/notebooks/colab/07_retrieval_concat_colab.ipynb`
- `src/models/fusion.py`

Ghi chú: `e07_hybrid_news.npz` được suy ra từ `e08_hybrid_docs.npz` bằng mean-pool trên các document hợp lệ; cùng top-K và cùng test mask.

## 6. Triển khai và thực thi

```text
experiments/E07_retrieval_concat/
  record.md
  bm25/
    experiment.yaml
    seed_metrics.csv
    summary.csv
    summary.json
    seeds/seed_<seed>/ (config.yaml, metrics.json, predictions.csv, checkpoint.pt, tensorboard/)
  dense/  (cùng cấu trúc)
  hybrid/ (cùng cấu trúc)
```

**Trạng thái từng seed:** tất cả 15 run (3 variant × 5 seed) đều **Hoàn thành**, không có seed thất bại. Mỗi run lưu đủ `config.yaml`, `metrics.json`, `predictions.csv` (22.469 dòng), `checkpoint.pt` và `tensorboard/`; `Best val` xem ở bảng kết quả theo seed bên dưới.

## 7. Kết quả thí nghiệm

### Tổng hợp theo biến thể (mean ± std qua 5 seed)

| Variant | RMSE | MAE | DirAcc | MCC | ROC-AUC | IC | Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 + Concat | 0.020685 ± 0.000002 | 0.014483 ± 0.000001 | 0.5141 ± 0.0004 | -0.0006 ± 0.0023 | 0.5092 ± 0.0027 | 0.0033 ± 0.0012 | 0.376 ± 0.394 |
| Dense + Concat | 0.020685 ± 0.000001 | 0.014483 ± 0.000001 | 0.5143 ± 0.0004 | 0.0005 ± 0.0055 | 0.5093 ± 0.0026 | 0.0031 ± 0.0014 | 0.316 ± 0.304 |
| Hybrid + Concat | 0.020684 ± 0.000001 | 0.014483 ± 0.000001 | 0.5137 ± 0.0003 | 0.0014 ± 0.0089 | 0.5106 ± 0.0014 | 0.0041 ± 0.0014 | 0.520 ± 0.291 |

Chi tiết mean/std/CI của từng variant nằm trong `<variant>/summary.csv`; RMSE CI lấy từ block bootstrap, các chỉ số khác là CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp dự đoán.

### Kết quả theo seed

| Variant | Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bm25 | 7 | 0.020684 | 0.014484 | 0.5141 | 0.5138 | 0.6788 | 0.0000 | 0.5119 | 0.0048 | 0.8989 | 1.297283 | Hoàn thành |
| bm25 | 13 | 0.020686 | 0.014485 | 0.5147 | 0.5138 | 0.6788 | 0.0000 | 0.5054 | 0.0019 | -0.1281 | 1.297643 | Hoàn thành |
| bm25 | 21 | 0.020684 | 0.014483 | 0.5136 | 0.5135 | 0.6748 | 0.0013 | 0.5089 | 0.0024 | 0.5236 | 1.297965 | Hoàn thành |
| bm25 | 42 | 0.020687 | 0.014485 | 0.5138 | 0.5136 | 0.6785 | -0.0045 | 0.5083 | 0.0041 | 0.4631 | 1.297254 | Hoàn thành |
| bm25 | 99 | 0.020683 | 0.014482 | 0.5140 | 0.5138 | 0.6788 | 0.0000 | 0.5115 | 0.0030 | 0.1232 | 1.297545 | Hoàn thành |
| dense | 7 | 0.020684 | 0.014483 | 0.5145 | 0.5138 | 0.6788 | 0.0000 | 0.5121 | 0.0049 | 0.6772 | 1.297255 | Hoàn thành |
| dense | 13 | 0.020686 | 0.014485 | 0.5148 | 0.5138 | 0.6788 | 0.0000 | 0.5059 | 0.0010 | -0.1029 | 1.297672 | Hoàn thành |
| dense | 21 | 0.020683 | 0.014483 | 0.5141 | 0.5137 | 0.6742 | 0.0034 | 0.5094 | 0.0029 | 0.5178 | 1.297982 | Hoàn thành |
| dense | 42 | 0.020686 | 0.014484 | 0.5138 | 0.5136 | 0.6785 | -0.0079 | 0.5078 | 0.0035 | 0.3190 | 1.297198 | Hoàn thành |
| dense | 99 | 0.020684 | 0.014482 | 0.5141 | 0.5140 | 0.6788 | 0.0071 | 0.5116 | 0.0033 | 0.1678 | 1.297490 | Hoàn thành |
| hybrid | 7 | 0.020684 | 0.014484 | 0.5137 | 0.5138 | 0.6788 | 0.0000 | 0.5118 | 0.0047 | 0.9459 | 1.297254 | Hoàn thành |
| hybrid | 13 | 0.020684 | 0.014482 | 0.5131 | 0.5149 | 0.6728 | 0.0114 | 0.5108 | 0.0057 | 0.5990 | 1.297643 | Hoàn thành |
| hybrid | 21 | 0.020684 | 0.014483 | 0.5138 | 0.5143 | 0.6781 | 0.0084 | 0.5101 | 0.0018 | 0.3830 | 1.297779 | Hoàn thành |
| hybrid | 42 | 0.020686 | 0.014484 | 0.5139 | 0.5135 | 0.6784 | -0.0111 | 0.5085 | 0.0043 | 0.5166 | 1.297322 | Hoàn thành |
| hybrid | 99 | 0.020684 | 0.014482 | 0.5137 | 0.5138 | 0.6787 | -0.0014 | 0.5117 | 0.0043 | 0.1560 | 1.297439 | Hoàn thành |

### So sánh với E06 trên cùng test sample

| Mô hình | RMSE | MAE | DirAcc | MCC | ROC-AUC | Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| E06 Attention-BiLSTM | 0.020685 | 0.014483 | 0.5143 | 0.0054 | 0.5106 | 0.5421 |
| E07 BM25 + Concat | 0.020685 | 0.014483 | 0.5141 | -0.0006 | 0.5092 | 0.3762 |
| E07 Dense + Concat | 0.020685 | 0.014483 | 0.5143 | 0.0005 | 0.5093 | 0.3158 |
| E07 Hybrid + Concat | 0.020684 | 0.014483 | 0.5137 | 0.0014 | 0.5106 | 0.5201 |
| E08 RA-DT-LSTM | 0.020685 | 0.014484 | 0.5119 | 0.0053 | 0.5099 | 0.4343 |

## 8. Phân tích kết quả

**RQ1 (E07 Hybrid vs E06):** chênh lệch trên các seed rất nhỏ: RMSE trung bình giảm ~1e-6 (paired t = −0,99; p = 0,377), DirAcc giảm 0,0006 (p = 0,163), MCC giảm 0,0040 (p = 0,507), LS Sharpe giảm 0,022 (p = 0,873). Không chỉ số nào đạt ý nghĩa thống kê ở mức 5%; giả thuyết H1 **không được ủng hộ**.

**RQ2 (BM25 vs Dense vs Hybrid):** Hybrid có RMSE thấp hơn rất nhẹ so với BM25/Dense nhưng khác biệt không có ý nghĩa (paired t = −0,76 và −0,91; p > 0,4); DirAcc của Hybrid thấp hơn Dense 0,0006 (p = 0,108). LS Sharpe trung bình của Hybrid cao hơn (0,520 so với 0,316–0,376) nhưng độ biến động giữa seed lớn (std 0,291) và chưa đạt ý nghĩa thống kê. Giả thuyết H2 **không được ủng hộ** bởi dữ liệu hiện tại.

**Phân loại và ổn định:** cả 3 phương thức đều có Recall ~0,99, Precision ~0,514, F1 ~0,68, nhưng MCC gần 0 (từ −0,0006 đến 0,0014) và ROC-AUC ~0,51; F1 cao chủ yếu do xu hướng dự đoán lớp đa số. Lưu ý E07 và E08 không phải cặp đối chứng chặt chẽ về hyperparameter, nên so sánh hợp nhất cần đọc cùng cảnh báo này (xem E08).

**Hạn chế:** FinBERT giữ cố định tham số, top-K = 5 cố định, 5 seed, chưa thử tổ hợp đặc trưng/top-K và mô phỏng giao dịch chưa trừ chi phí giao dịch.

## 9. Kết luận và quyết định

E07 hoàn thành đủ 3 variant × 5 seed và là baseline hợp nhất bằng phép nối cho E08. Kết quả không ủng hộ H1 và H2: thêm tin tức truy xuất qua concat không cải thiện có ý nghĩa so với E06; Hybrid không vượt trội có ý nghĩa so với BM25/Dense. Giữ E07 Hybrid làm đối chứng hợp nhất khi đánh giá E08 và ghi nhận trung thực các kết quả không ủng hộ giả thuyết. Không chọn seed tốt nhất trên test.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán.
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
