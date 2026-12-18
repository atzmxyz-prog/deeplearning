# Thí nghiệm — E05_bilstm

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E05_bilstm |
| Tên thí nghiệm | BiLSTM |
| Nhóm | Đường cơ sở |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | Đánh giá BiLSTM so với LSTM một chiều. |
| Giả thuyết | BiLSTM tận dụng ngữ cảnh hai chiều trong cửa sổ quá khứ và cải thiện nhẹ so với LSTM một chiều. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E05_bilstm/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-16 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E01_random_walk, E04_lstm, E06_attention_bilstm, E05_feature_ablation |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đánh giá BiLSTM chỉ dùng 8 đặc trưng giá trên 30 mã, so sánh trực tiếp với LSTM một chiều (E04) và làm cơ sở cho Attention-BiLSTM (E06) và feature ablation (E05_feature_ablation).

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
| Mô hình | BiLSTM (2 nhánh đầu ra) |
| hidden / layers / dropout | 64 / 2 / 0.2 |
| Optimizer | AdamW, lr 1e-3, weight_decay 1e-4 |
| Batch size / max epochs / patience | 256 / 25 / 5 |
| Gradient clipping | 1.0 |
| Loss | Huber + BCE, loss_weight = 1.0 |
| Early stopping | Khôi phục trọng số có validation loss tốt nhất |

## 6. Triển khai và thực thi

```text
experiments/E05_bilstm/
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
| 13 | Hoàn thành | 1.282278 | `seeds/seed_13` |
| 42 | Hoàn thành | 1.288310 | `seeds/seed_42` |
| 7 | Hoàn thành | 1.285405 | `seeds/seed_7` |
| 21 | Hoàn thành | 1.288827 | `seeds/seed_21` |
| 99 | Hoàn thành | 1.285640 | `seeds/seed_99` |

Best val đọc từ scalar `loss/best_val` trong `tensorboard/` (không có trong `config.yaml`). Số epoch huấn luyện: 15, 15, 13, 12, 14 tương ứng. Không có seed thất bại; mỗi seed lưu đủ checkpoint, metrics, predictions (22.469 dòng), config và tensorboard.

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020711 | 0.014509 | 0.5076 | 0.5066 | 0.6040 | 0.0003 | 0.4997 | 0.0109 | 0.5330 | 1.285405 | Hoàn thành |
| 13 | 0.020739 | 0.014529 | 0.5068 | 0.5086 | 0.6230 | 0.0014 | 0.4981 | 0.0105 | 0.2824 | 1.282278 | Hoàn thành |
| 21 | 0.020731 | 0.014525 | 0.5074 | 0.5074 | 0.6138 | 0.0004 | 0.4989 | 0.0070 | 0.3129 | 1.288827 | Hoàn thành |
| 42 | 0.020806 | 0.014570 | 0.5061 | 0.5047 | 0.5868 | -0.0008 | 0.4994 | 0.0082 | 0.4540 | 1.288310 | Hoàn thành |
| 99 | 0.020733 | 0.014525 | 0.5095 | 0.5061 | 0.5976 | 0.0004 | 0.5026 | 0.0122 | 0.3214 | 1.285640 | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020744 | 0.000036 | [0.020238, 0.021280] | 5 |
| MAE | 0.014532 | 0.000023 | [0.014503, 0.014560] | 5 |
| DirAcc | 0.507490 | 0.001299 | [0.505877, 0.509104] | 5 |
| MCC | 0.000343 | 0.000769 | [-0.000612, 0.001298] | 5 |
| ROC-AUC | 0.499730 | 0.001697 | [0.497623, 0.501837] | 5 |
| IC | 0.009768 | 0.002111 | [0.007147, 0.012390] | 5 |
| Sharpe | 0.380727 | 0.107659 | [0.247050, 0.514403] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap; các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

BiLSTM đạt RMSE 0,020744 ± 0,000036 (thấp hơn LSTM 0,020752 nhưng vẫn cao hơn Random Walk 0,020692), MAE 0,014532, DirAcc 0,5075, MCC 0,0003, ROC-AUC 0,4997, IC 0,00977 và Sharpe 0,381. So với LSTM (E04), BiLSTM nhỉnh hơn ở RMSE, MAE, DirAcc (+0,003), IC và Sharpe (0,381 so với 0,297) và ổn định hơn qua seed (std RMSE 3,6e-5 so với 6,2e-5; std DirAcc 0,0013 so với 0,0056). Tuy nhiên mức cải thiện tuyệt đối rất nhỏ, khoảng tin cậy chồng lấn và phân loại vẫn ở mức ngẫu nhiên (MCC ~0, ROC-AUC ~0,5).

Kỳ vọng BiLSTM cải thiện nhẹ so với LSTM được ủng hộ một phần ở trung bình, nhưng chưa đủ bằng chứng thống kê. Hạn chế: chỉ lấy trạng thái ẩn cuối của hai chiều, chưa có attention pooling; chưa xử lý mất cân bằng lớp.

## 9. Kết luận và quyết định

BiLSTM hoàn thành đủ 5 seed, lưu đầy đủ checkpoint và dự đoán, là baseline tốt hơn LSTM trong nhóm chỉ dùng giá (Bảng 6.1, 6.2, 6.5). Mô hình được dùng làm nền cho Attention-BiLSTM (E06) và feature ablation (E05_feature_ablation). Không chọn seed tốt nhất trên test.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán.
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
