# Thí nghiệm — E04_lstm

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E04_lstm |
| Tên thí nghiệm | LSTM |
| Nhóm | Đường cơ sở |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | Đánh giá LSTM chỉ dùng giá trên 30 mã. |
| Giả thuyết | LSTM một chiều học được phụ thuộc chuỗi trong cửa sổ 60 phiên và cải thiện nhẹ so với các đường cơ sở. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E04_lstm/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-15 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E01_random_walk, E05_bilstm, E06_attention_bilstm |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đánh giá mô hình LSTM một chiều chỉ dùng 8 đặc trưng giá trên 30 mã, với hai nhánh dự báo lợi suất và hướng biến động.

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
| Mô hình | LSTM một chiều (2 nhánh đầu ra) |
| hidden / layers / dropout | 64 / 2 / 0.2 |
| Optimizer | AdamW, lr 1e-3, weight_decay 1e-4 |
| Batch size / max epochs / patience | 256 / 25 / 5 |
| Gradient clipping | 1.0 |
| Loss | Huber + BCE, loss_weight = 1.0 |
| Early stopping | Khôi phục trọng số có validation loss tốt nhất |

## 6. Triển khai và thực thi

```text
experiments/E04_lstm/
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
| 13 | Hoàn thành | 1.288216 | `seeds/seed_13` |
| 42 | Hoàn thành | 1.288458 | `seeds/seed_42` |
| 7 | Hoàn thành | 1.289073 | `seeds/seed_7` |
| 21 | Hoàn thành | 1.288728 | `seeds/seed_21` |
| 99 | Hoàn thành | 1.289779 | `seeds/seed_99` |

Best val đọc từ scalar `loss/best_val` trong `tensorboard/` (không có trong `config.yaml`). Số epoch huấn luyện: 12, 15, 10, 17, 17 tương ứng. Không có seed thất bại; mỗi seed lưu đủ checkpoint, metrics, predictions (22.469 dòng), config và tensorboard.

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020693 | 0.014492 | 0.5145 | 0.5108 | 0.6342 | 0.0049 | 0.5035 | 0.0126 | 0.5699 | 1.289073 | Hoàn thành |
| 13 | 0.020704 | 0.014499 | 0.5019 | 0.5059 | 0.5901 | 0.0014 | 0.4990 | 0.0058 | 0.3153 | 1.288216 | Hoàn thành |
| 21 | 0.020816 | 0.014573 | 0.5018 | 0.5017 | 0.5953 | -0.0095 | 0.4983 | 0.0097 | 0.4378 | 1.288728 | Hoàn thành |
| 42 | 0.020725 | 0.014517 | 0.5033 | 0.5034 | 0.5738 | -0.0016 | 0.5015 | 0.0113 | 0.1980 | 1.288458 | Hoàn thành |
| 99 | 0.020820 | 0.014578 | 0.5012 | 0.5026 | 0.5724 | -0.0032 | 0.4982 | 0.0029 | -0.0341 | 1.289779 | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020752 | 0.000062 | [0.020246, 0.021288] | 5 |
| MAE | 0.014532 | 0.000041 | [0.014481, 0.014583] | 5 |
| DirAcc | 0.504526 | 0.005620 | [0.497548, 0.511505] | 5 |
| MCC | -0.001623 | 0.005390 | [-0.008315, 0.005069] | 5 |
| ROC-AUC | 0.500095 | 0.002329 | [0.497203, 0.502987] | 5 |
| IC | 0.008455 | 0.004017 | [0.003467, 0.013442] | 5 |
| Sharpe | 0.297386 | 0.231344 | [0.010134, 0.584638] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap; các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

LSTM đạt RMSE 0,020752 ± 0,000062, MAE 0,014532, DirAcc 0,5045, MCC −0,0016, ROC-AUC 0,5001, IC 0,00845 và Sharpe 0,297. So với Random Walk, RMSE cao hơn và chưa cải thiện rõ rệt; mức cải thiện DirAcc chỉ ~+0,018 nhưng độ lệch chuẩn giữa seed (0,0056) và CI rộng khiến kết luận không vững. Phân loại gần ngẫu nhiên: F1 ~0,59 chủ yếu nhờ Recall 0,65–0,83 trong khi MCC −0,0095 đến +0,0049; ROC-AUC ~0,50. IC dương nhỏ ở cả 5 seed nhưng Sharpe giao dịch biến động mạnh (−0,034 đến 0,570).

Kỳ vọng cải thiện nhẹ so với baseline chỉ được ủng hộ yếu ở IC/Sharpe trung bình; chưa có ý nghĩa thống kê mạnh với 5 seed. Hạn chế: LSTM một chiều chỉ tổng hợp bằng trạng thái cuối, bỏ qua ngữ cảnh hai chiều và hiện tượng mất thông tin ở đầu chuỗi; chưa xử lý mất cân bằng lớp.

## 9. Kết luận và quyết định

LSTM hoàn thành đủ 5 seed, lưu đầy đủ checkpoint và dự đoán, và là baseline mạng hồi quy đầu tiên trong Chương 6 (Bảng 6.1, 6.2, 6.5). Hiệu quả thấp hơn hoặc tương đương Random Walk ở hồi quy; giữ lại làm mốc so sánh cho BiLSTM và Attention-BiLSTM. Không chọn seed tốt nhất trên test.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán.
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
