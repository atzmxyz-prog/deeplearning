# Thí nghiệm — E06_attention_bilstm

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E06_attention_bilstm |
| Tên thí nghiệm | Attention-BiLSTM |
| Nhóm | Đường cơ sở |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | Đánh giá attention pooling trên chuỗi giá. |
| Giả thuyết | Attention pooling trên trạng thái ẩn BiLSTM tổng hợp chuỗi tốt hơn và cải thiện nhẹ RMSE/DirAcc/Sharpe so với LSTM/BiLSTM. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E06_attention_bilstm/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-13 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E01_random_walk, E04_lstm, E05_bilstm, E07_retrieval_concat, E08_ra_dt_lstm |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đánh giá Attention-BiLSTM chỉ dùng 8 đặc trưng giá trên 30 mã; kiểm tra lợi thế của attention pooling so với LSTM/BiLSTM và cung cấp mã hóa thị trường cho các mô hình hợp nhất E07/E08.

## 3. Thiết kế thí nghiệm

**Loại thí nghiệm:**

- [x] So sánh với đường cơ sở
- [ ] So sánh nguồn dữ liệu
- [ ] So sánh truy xuất
- [ ] So sánh hợp nhất
- [ ] Nghiên cứu loại bỏ thành phần
- [ ] Độ nhạy siêu tham số
- [ ] Kiểm tra độ bền vững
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

## 5. Cấu hình mô hình

| Thành phần | Cấu hình |
|---|---|
| Mô hình | Attention-BiLSTM (2 nhánh đầu ra) |
| hidden / layers / dropout | 64 / 2 / 0.2 |
| Attention | Attention pooling tuyến tính trên trục thời gian |
| Optimizer | AdamW, lr 1e-3, weight_decay 1e-4 |
| Batch size / max epochs / patience | 256 / 25 / 5 |
| Gradient clipping | 1.0 |
| Loss | Huber + BCE, loss_weight = 1.0 |
| Early stopping | Khôi phục trọng số có validation loss tốt nhất |

## 6. Triển khai và thực thi

```text
experiments/E06_attention_bilstm/
  experiment.yaml
  record.md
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

| Seed | Trạng thái | Best val | Thư mục |
|---:|---|---:|---|
| 13 | Hoàn thành | 1.297752 | `seeds/seed_13` |
| 42 | Hoàn thành | 1.297139 | `seeds/seed_42` |
| 7 | Hoàn thành | 1.297170 | `seeds/seed_7` |
| 21 | Hoàn thành | 1.297605 | `seeds/seed_21` |
| 99 | Hoàn thành | 1.297848 | `seeds/seed_99` |

Số epoch huấn luyện: 9, 8, 10, 6, 11 tương ứng. Không có seed thất bại; mỗi seed lưu đủ checkpoint, metrics, predictions (22.469 dòng), config và tensorboard.

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020687 | 0.014485 | 0.5138 | 0.5140 | 0.6787 | 0.0064 | 0.5108 | 0.0064 | 0.4752 | 1.297170 | Hoàn thành |
| 13 | 0.020686 | 0.014483 | 0.5143 | 0.5133 | 0.6750 | -0.0006 | 0.5105 | 0.0036 | 0.6380 | 1.297752 | Hoàn thành |
| 21 | 0.020683 | 0.014483 | 0.5138 | 0.5139 | 0.6788 | 0.0052 | 0.5096 | 0.0035 | 0.6549 | 1.297605 | Hoàn thành |
| 42 | 0.020686 | 0.014484 | 0.5139 | 0.5140 | 0.6789 | 0.0094 | 0.5101 | 0.0052 | 0.6290 | 1.297139 | Hoàn thành |
| 99 | 0.020683 | 0.014481 | 0.5155 | 0.5142 | 0.6770 | 0.0068 | 0.5121 | 0.0035 | 0.3134 | 1.297848 | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020685 | 0.000002 | [0.020180, 0.021220] | 5 |
| MAE | 0.014483 | 0.000001 | [0.014481, 0.014485] | 5 |
| DirAcc | 0.514264 | 0.000702 | [0.513393, 0.515135] | 5 |
| MCC | 0.005430 | 0.003715 | [0.000817, 0.010043] | 5 |
| ROC-AUC | 0.510626 | 0.000924 | [0.509479, 0.511773] | 5 |
| IC | 0.004441 | 0.001323 | [0.002798, 0.006084] | 5 |
| Sharpe | 0.542091 | 0.146815 | [0.359795, 0.724386] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap; các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

Attention-BiLSTM đạt kết quả tốt nhất trong nhóm chỉ dùng giá: RMSE 0,020685 ± 0,000002, MAE 0,014483, DirAcc 0,5143, MCC 0,0054, ROC-AUC 0,5106, IC 0,0044 và Sharpe 0,542. So với LSTM/BiLSTM, mức cải thiện RMSE/MAE/DirAcc/Sharpe là nhỏ nhưng nhất quán qua 5 seed (std RMSE ~2e-6). Tuy nhiên, classification vẫn lệch về lớp đa số: Recall 0,995, Precision ~0,514, F1 ~0,678, MCC ~0,005 và ROC-AUC ~0,51, nên F1 cao không phản ánh khả năng phân biệt thực chất.

Kỳ vọng attention pooling cải thiện nhẹ so với baseline được ủng hộ ở RMSE/MAE/DirAcc/Sharpe, nhưng mức cải thiện tuyệt đối so với Random Walk chỉ ~7e-6 RMSE và chưa chắc có ý nghĩa thống kê. Hạn chế: chỉ dùng dữ liệu giá, chưa có tin tức; mất cân bằng lớp chưa xử lý; cửa sổ 120 phiên (E06_w120) cho kết quả kém hơn.

## 9. Kết luận và quyết định

Attention-BiLSTM hoàn thành đủ 5 seed, lưu đầy đủ checkpoint/dự đoán, là mô hình cơ sở tốt nhất trong nhóm chỉ dùng giá và được chọn làm bộ mã hóa thị trường cho E07/E08. Không chọn seed tốt nhất trên test; mô hình chỉ là nền so sánh cho các thí nghiệm truy xuất/hợp nhất.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán.
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
