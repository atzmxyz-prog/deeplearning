# Thí nghiệm — E02_arima

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E02_arima |
| Tên thí nghiệm | ARIMA |
| Nhóm | Đường cơ sở |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | So sánh mô hình thống kê cổ điển với mô hình học máy/học sâu. |
| Giả thuyết | ARIMA(1,1,0) trên log giá nắm bắt được phụ thuộc tuyến tính ngắn hạn và có thể vượt Random Walk nhẹ về RMSE/DirAcc. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E02_arima/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-15 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E01_random_walk, E03_xgboost, E04_lstm, E05_bilstm, E06_attention_bilstm |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đánh giá mô hình ARIMA(1,1,0) cập nhật one-step trên log giá đóng cửa của từng mã, làm đường cơ sở thống kê cổ điển trên cùng tập kiểm thử 2021–2023.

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
| Mô hình | ARIMA(1,1,0) |
| Chuỗi đầu vào | log(Close) theo từng mã cổ phiếu |
| Dự báo | One-step-ahead, cập nhật theo từng bước thời gian |
| Huấn luyện | Ước lượng tham số trên từng chuỗi giá; không mạng nơ-ron |
| Kiểm định | 5 seed lặp lại trên cùng tập test để thống nhất lưu kết quả |

## 6. Triển khai và thực thi

```text
experiments/E02_arima/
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

Không có seed thất bại. ARIMA là baseline thống kê tất định nên không có `checkpoint.pt`/`tensorboard`; mỗi seed lưu `config.yaml`, `metrics.json`, `predictions.csv` (22.469 dòng).

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020737 | 0.014547 | 0.4987 | 0.4987 | 0.4971 | -0.0017 | 0.4992 | 0.0112 | 0.4692 | — | Hoàn thành |
| 13 | 0.020737 | 0.014547 | 0.4987 | 0.4987 | 0.4971 | -0.0017 | 0.4992 | 0.0112 | 0.4692 | — | Hoàn thành |
| 21 | 0.020737 | 0.014547 | 0.4987 | 0.4987 | 0.4971 | -0.0017 | 0.4992 | 0.0112 | 0.4692 | — | Hoàn thành |
| 42 | 0.020737 | 0.014547 | 0.4987 | 0.4987 | 0.4971 | -0.0017 | 0.4992 | 0.0112 | 0.4692 | — | Hoàn thành |
| 99 | 0.020737 | 0.014547 | 0.4987 | 0.4987 | 0.4971 | -0.0017 | 0.4992 | 0.0112 | 0.4692 | — | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020737 | 0.000000 | [0.020233, 0.021275] | 5 |
| MAE | 0.014547 | 0.000000 | [0.014547, 0.014547] | 5 |
| DirAcc | 0.498687 | 0.000000 | [0.498687, 0.498687] | 5 |
| MCC | -0.001694 | 0.000000 | [-0.001694, -0.001694] | 5 |
| ROC-AUC | 0.499153 | 0.000000 | [0.499153, 0.499153] | 5 |
| IC | 0.011161 | 0.000000 | [0.011161, 0.011161] | 5 |
| Sharpe | 0.469169 | 0.000000 | [0.469169, 0.469169] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap (khối 5 phiên, 2.000 lần lặp); các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

ARIMA(1,1,0) cho kết quả giống nhau qua 5 seed: RMSE 0,020737 (cao hơn Random Walk 0,020692), MAE 0,014547, DirAcc 0,4987 (~ngẫu nhiên), MCC −0,0017, ROC-AUC 0,4992. Về tương quan xếp hạng, IC dương nhỏ 0,0112 (IC t-stat ~1,11) và mô phỏng giao dịch có Sharpe 0,469, lợi nhuận tích lũy 23,23% (Bảng 6.5), tốt hơn Random Walk nhưng chưa có ý nghĩa thống kê mạnh và chưa trừ chi phí giao dịch.

Kỳ vọng ban đầu (vượt Random Walk về RMSE/DirAcc) không được ủng hộ trên RMSE/MAE; ARIMA chỉ nhỉnh hơn về IC/Sharpe mô phỏng. Hạn chế: mô hình tuyến tính một bước, không khai thác đặc trưng kỹ thuật hay tin tức; kết quả tất định và không có checkpoint.

## 9. Kết luận và quyết định

ARIMA hoàn thành đầy đủ 5 seed và được giữ làm đường cơ sở thống kê cổ điển trong Chương 6 (Bảng 6.1, 6.2, 6.5). Kết quả không cho thấy lợi thế rõ rệt so với Random Walk về sai số dự báo; các chỉ số phân loại ở mức ngẫu nhiên. Không chọn seed tốt nhất trên test.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán. (N/A checkpoint/log — baseline tất định; đã lưu `config.yaml`, `metrics.json`, `predictions.csv`.)
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
