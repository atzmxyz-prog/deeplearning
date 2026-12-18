# Thí nghiệm — E08_ra_dt_lstm

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E08_ra_dt_lstm |
| Tên thí nghiệm | RA-DT-LSTM |
| Nhóm | Hợp nhất / Cuối |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | RQ1–RQ4 |
| Giả thuyết | H1–H4 |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E08_ra_dt_lstm/` |
| Phiên bản bộ dữ liệu | `features_30` |
| Ngày bắt đầu | 2026-12-14 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E06_attention_bilstm, E07_retrieval_concat |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đánh giá kiến trúc đầy đủ RA-DT-LSTM gồm hybrid retrieval + cross-attention + gated fusion + dual-task (regression lợi suất và classification hướng) trên cùng tập kiểm thử 2021–2023 với 5 seed.

## 3. Thiết kế thí nghiệm

**Loại thí nghiệm:**

- [x] So sánh với đường cơ sở
- [x] So sánh nguồn dữ liệu
- [ ] So sánh truy xuất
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
| Phiên bản bộ dữ liệu | `features_30` |
| Số lượng cổ phiếu | 30 |
| Số mẫu huấn luyện | 66.977 |
| Số mẫu kiểm định | 15.120 |
| Số mẫu kiểm thử | 22.469 |
| Dữ liệu giá | `data/features_30/price_windows.npz` |
| Dữ liệu tin tức | `data/features_30/e08_hybrid_docs.npz` (N, 5, 768) + mask |
| Kho tài liệu | `data/index_30/docs.pkl` + BM25 + Dense |
| Manifest | `data/processed/dataset_30_manifest.json` |

Cutoff 16:00 ET được áp dụng trước khi xếp hạng tài liệu; kiểm tra trên 100 phiên NVDA cho 3 phương thức không có vi phạm. Tỷ lệ mẫu có tài liệu hợp lệ: 97,35% ở train, 100% ở validation/test.

## 5. Nguồn thực thi

- `src/notebooks/fusion/02_build_e08_data.ipynb`
- `src/notebooks/fusion/08_ra_dt_lstm.ipynb`
- `src/notebooks/fusion/08_hyperparameter_search.ipynb`
- `src/notebooks/colab/08_ra_dt_lstm_colab.ipynb`
- `src/models/ra_dt_lstm.py`

## 6. Cấu hình mô hình và huấn luyện

**Cấu hình mặc định ban đầu** (trong `experiment.yaml`):

| Tham số | Giá trị |
|---|---|
| hidden / layers / dropout | 64 / 2 / 0.2 |
| cross_heads | 4 |
| top_k | 5 |
| optimizer | AdamW |
| learning_rate / weight_decay | 0.001 / 0.0001 |
| batch_size / max_epochs / patience | 256 / 25 / 5 |
| grad_clip | 1.0 |
| loss | Huber + BCE, loss_weight = 1.0 |

**Cấu hình cuối được chọn từ 30 trial tìm kiếm siêu tham số trên validation** (áp dụng cho kết quả báo cáo, ghi trong `hybrid/experiment.yaml` và `hybrid/seeds/*/config.yaml`):

| Tham số | Giá trị |
|---|---|
| hidden / layers / dropout | 96 / 1 / 0.2 |
| cross_heads | 8 |
| top_k | 5 |
| learning_rate / weight_decay | 0.0011362932 / 0.0057167149 |
| batch_size / max_epochs / patience | 128 / 25 / 5 |
| grad_clip | 1.0 |
| loss | Huber + BCE, loss_weight = 1.0 |
| Fusion | Cross-Attention (query = trạng thái thị trường, key/value = 5 embedding tin tức + mask) + Gated Fusion |
| Heads | Regression (lợi suất) + Classification (hướng) |
| Brief | Attention-BiLSTM (60 × 8) + FinBERT document embeddings (768, đóng băng) |

Thiết kế chi tiết: Price 60 × 8 → Attention-BiLSTM; News top-K=5 FinBERT document embeddings kèm mask; Cross-Attention từ price state sang news tokens; Gated Fusion; hai đầu ra hồi quy và phân loại; hybrid retrieval BM25 + Dense; test 2021–2023 chỉ chạm một lần. Không dùng nguồn SEC; bài báo cũ chỉ có tiêu đề vẫn được giữ trong corpus.

## 7. Triển khai và thực thi

```text
experiments/E08_ra_dt_lstm/
  experiment.yaml
  record.md
  hybrid/
    experiment.yaml
    seed_metrics.csv
    summary.csv
    summary.json
    seeds/
      seed_<seed>/
        config.yaml
        metrics.json
        predictions.csv
        checkpoint.pt
        tensorboard/
```

**Trạng thái từng seed:**

| Seed | Trạng thái | Best val | Số epoch | Thư mục |
|---:|---|---:|---:|---|
| 13 | Hoàn thành | 1.295634 | 22 | `hybrid/seeds/seed_13` |
| 42 | Hoàn thành | 1.296824 | 6 | `hybrid/seeds/seed_42` |
| 7 | Hoàn thành | 1.297745 | 8 | `hybrid/seeds/seed_7` |
| 21 | Hoàn thành | 1.297493 | 11 | `hybrid/seeds/seed_21` |
| 99 | Hoàn thành | 1.297260 | 8 | `hybrid/seeds/seed_99` |

Không có seed thất bại; mỗi seed lưu đủ checkpoint, metrics, predictions (22.469 dòng), config và tensorboard. `experiment.yaml` cấp thư mục gốc còn phản ánh cấu hình mặc định ban đầu; cấu hình cuối của kết quả nằm trong `hybrid/experiment.yaml` và `hybrid/seeds/seed_*/config.yaml`.

## 8. Kết quả thí nghiệm

### Kết quả theo seed (variant hybrid)

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020689 | 0.014487 | 0.5139 | 0.5144 | 0.6757 | 0.0078 | 0.5123 | 0.0048 | 0.2770 | 1.297745 | Hoàn thành |
| 13 | 0.020680 | 0.014481 | 0.5051 | 0.5073 | 0.5534 | 0.0098 | 0.5059 | 0.0017 | -0.2738 | 1.295634 | Hoàn thành |
| 21 | 0.020687 | 0.014486 | 0.5137 | 0.5147 | 0.6754 | 0.0101 | 0.5108 | 0.0049 | 0.6378 | 1.297493 | Hoàn thành |
| 42 | 0.020687 | 0.014485 | 0.5138 | 0.5138 | 0.6788 | 0.0000 | 0.5103 | 0.0082 | 0.7314 | 1.296824 | Hoàn thành |
| 99 | 0.020684 | 0.014483 | 0.5132 | 0.5136 | 0.6778 | -0.0010 | 0.5099 | 0.0049 | 0.7993 | 1.297260 | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020685 | 0.000004 | [0.020181, 0.021220] | 5 |
| MAE | 0.014484 | 0.000002 | [0.014481, 0.014488] | 5 |
| DirAcc | 0.511923 | 0.003827 | [0.507171, 0.516675] | 5 |
| MCC | 0.005323 | 0.005408 | [-0.001391, 0.012037] | 5 |
| ROC-AUC | 0.509875 | 0.002377 | [0.506923, 0.512826] | 5 |
| IC | 0.004891 | 0.002324 | [0.002006, 0.007777] | 5 |
| Sharpe | 0.434338 | 0.444147 | [-0.117143, 0.985819] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap; các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

### So sánh với các mô hình liên quan

| Mô hình | RMSE | MAE | DirAcc | MCC | ROC-AUC | IC | Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|
| E06 Attention-BiLSTM | 0.020685 | 0.014483 | 0.5143 | 0.0054 | 0.5106 | 0.0044 | 0.5421 |
| E07 Hybrid + Concat | 0.020684 | 0.014483 | 0.5137 | 0.0014 | 0.5106 | 0.0041 | 0.5201 |
| E08 RA-DT-LSTM | 0.020685 | 0.014484 | 0.5119 | 0.0053 | 0.5099 | 0.0049 | 0.4343 |

## 9. Phân tích kết quả

**Kết quả chính:** E08 đạt RMSE 0,020685 ± 4e-6, MAE 0,014484, DirAcc 0,5119, MCC 0,0053, ROC-AUC 0,5099, IC 0,0049 và LS Sharpe 0,434. Lợi suất giao dịch mô phỏng trung bình 10,10%/năm, lợi nhuận tích lũy 29,80%, MaxDD −30,92% (chưa trừ chi phí giao dịch).

**So với E07 Hybrid:** E08 có RMSE cao hơn ~1e-6 (paired t = 0,76; p = 0,492), MAE cao hơn ~1e-6 (p = 0,182), DirAcc thấp hơn 0,0017 (p = 0,335); MCC cao hơn 0,0039 (p = 0,180), IC cao hơn 0,0007 (p = 0,621), Sharpe thấp hơn 0,086 (p = 0,783). Không có chỉ số nào đạt ý nghĩa thống kê ở mức 5%; H3 (Cross-Attention + Gated Fusion tốt hơn Feature Concatenation) **không được ủng hộ**.

**Đối chiếu RQ:** RQ1–RQ3 không được ủng hộ bởi dữ liệu hiện tại; RQ4 chỉ được ủng hộ một phần khi phân tích theo chế độ thị trường (RMSE phụ thuộc mạnh vào biến động; hiệu quả tương đối E06/E08 đảo chiều giữa Bear/Bull, bằng chứng yếu và không nhất quán). E08 không phải cặp đối chứng chặt chẽ với E07 vì cấu hình được chọn từ tìm kiếm siêu tham số (hidden 96, 1 tầng, 8 head, lr/wd/batch khác), nên chênh lệch phản ánh cả cơ chế hợp nhất và cấu hình.

**Độ ổn định và hạn chế:** RMSE ổn định qua seed (std 4e-6) nhưng các chỉ số phân loại/giao dịch biến động mạnh (Recall std 0,178, F1 std 0,055, Sharpe std 0,444; seed 13 có Sharpe −0,274). Phân loại lệch lớp đa số (Recall ~0,911, Precision ~0,515). Đã thực hiện feature ablation E05 nhưng chưa có ablation thành phần E08 (bỏ cross-attention/gating/dual-task) và chưa thử top-K khác 5, tinh chỉnh FinBERT. Không dùng nguồn SEC.

## 10. Kết luận và quyết định

E08 hoàn thành đầy đủ 5 seed, lưu checkpoint/metrics/predictions và là kiến trúc đề xuất được đánh giá trên cùng tập kiểm thử với E01–E07. Kết quả cho thấy kiến trúc đầy đủ được hiện thực đúng và tái lập được, nhưng chưa tạo ra cải thiện có ý nghĩa thống kê so với E06/E07 trên tín hiệu lợi suất ngày tiếp theo; đóng góp chính là quy trình đánh giá kiểm soát thời gian và bằng chứng thực nghiệm thận trọng. Giữ E08 làm mô hình cuối theo thiết kế; không chọn seed tốt nhất trên test.

## 11. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán.
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
