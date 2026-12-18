# Thí nghiệm — E01_random_walk

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E01_random_walk |
| Tên thí nghiệm | Random Walk |
| Nhóm | Đường cơ sở |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | So sánh mốc dự báo 0 với mô hình học máy/học sâu. |
| Giả thuyết | Dự báo lợi suất 0 và xác suất tăng 0,5 là mốc tối thiểu; mô hình cần vượt mốc này để chứng minh có tín hiệu dự báo. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E01_random_walk/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-15 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E02_arima, E03_xgboost, E04_lstm, E05_bilstm, E06_attention_bilstm |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Thiết lập mốc tham chiếu Random Walk (dự báo lợi suất 0, xác suất tăng 0,5) trên cùng tập kiểm thử 2021–2023 để đánh giá liệu các mô hình thống kê, học máy và học sâu có vượt qua giả định bước đi ngẫu nhiên hay không.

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
| Mô hình | Random Walk |
| Dự báo lợi suất | 0 cho mọi mẫu |
| Xác suất tăng | 0,5 cho mọi mẫu |
| Huấn luyện | Không có (baseline tất định) |
| Kiểm định | 5 seed lặp lại trên cùng tập test để thống nhất cấu trúc lưu kết quả |

## 6. Triển khai và thực thi

```text
experiments/E01_random_walk/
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
```

**Trạng thái từng seed:**

| Seed | Trạng thái | Best val | Thư mục |
|---:|---|---:|---|
| 13 | Hoàn thành | — (N/A) | `seeds/seed_13` |
| 42 | Hoàn thành | — (N/A) | `seeds/seed_42` |
| 7 | Hoàn thành | — (N/A) | `seeds/seed_7` |
| 21 | Hoàn thành | — (N/A) | `seeds/seed_21` |
| 99 | Hoàn thành | — (N/A) | `seeds/seed_99` |

Không có seed thất bại. Baseline tất định nên không có `checkpoint.pt`/`tensorboard`; mỗi seed lưu `config.yaml`, `metrics.json` và `predictions.csv` (22.469 dòng).

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020692 | 0.014493 | 0.4862 | 0.4862 | 0.0000 | 0.0000 | 0.5000 | — | 0.0950 | — | Hoàn thành |
| 13 | 0.020692 | 0.014493 | 0.4862 | 0.4862 | 0.0000 | 0.0000 | 0.5000 | — | 0.0950 | — | Hoàn thành |
| 21 | 0.020692 | 0.014493 | 0.4862 | 0.4862 | 0.0000 | 0.0000 | 0.5000 | — | 0.0950 | — | Hoàn thành |
| 42 | 0.020692 | 0.014493 | 0.4862 | 0.4862 | 0.0000 | 0.0000 | 0.5000 | — | 0.0950 | — | Hoàn thành |
| 99 | 0.020692 | 0.014493 | 0.4862 | 0.4862 | 0.0000 | 0.0000 | 0.5000 | — | 0.0950 | — | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020692 | 0.000000 | [0.020186, 0.021226] | 5 |
| MAE | 0.014493 | 0.000000 | [0.014493, 0.014493] | 5 |
| DirAcc | 0.486181 | 0.000000 | [0.486181, 0.486181] | 5 |
| MCC | 0.000000 | 0.000000 | [0.000000, 0.000000] | 5 |
| ROC-AUC | 0.500000 | 0.000000 | [0.500000, 0.500000] | 5 |
| Sharpe | 0.094960 | 0.000000 | [0.094960, 0.094960] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap (khối 5 phiên, 2.000 lần lặp) của từng seed; các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). IC để trống vì dự báo hằng số nên không có tương quan xếp hạng. Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

Mọi seed cho kết quả giống hệt nhau vì mô hình tất định: RMSE 0,020692, MAE 0,014493, Accuracy 0,4862, ROC-AUC 0,5, F1 và MCC bằng 0. Đây là mốc tham chiếu thấp nhất về thông tin dự báo: không có khả năng xếp hạng hay phân biệt chiều tăng/giảm. Sharpe giao dịch mô phỏng 0,095 và lợi nhuận tích lũy −2,16% (Bảng 6.5 của báo cáo), không vượt trội và không có ý nghĩa thống kê.

Kỳ vọng: các mô hình học máy/học sâu cần cải thiện RMSE/MAE/DirAcc và MCC so với mốc này. Hạn chế: baseline không sử dụng đặc trưng nên chỉ dùng để kiểm tra xem mô hình có thực sự học được tín hiệu hay không; không đánh giá được độ ổn định khởi tạo do không có huấn luyện.

## 9. Kết luận và quyết định

Random Walk hoàn thành đầy đủ 5 seed và là mốc so sánh cố định trong Chương 6 (Bảng 6.1, 6.2, 6.5). Các mô hình E02–E08 chỉ được coi là có giá trị nếu vượt mốc này; tuy nhiên kết quả tổng hợp cho thấy mức cải thiện của các mô hình khác rất nhỏ so với Random Walk. Không chọn seed tốt nhất trên test vì các seed giống nhau.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán. (N/A checkpoint/log — baseline tất định; đã lưu `config.yaml`, `metrics.json`, `predictions.csv`.)
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
