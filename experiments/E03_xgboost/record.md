# Thí nghiệm — E03_xgboost

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E03_xgboost |
| Tên thí nghiệm | XGBoost |
| Nhóm | Đường cơ sở |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | So sánh mô hình ML truyền thống với mô hình học sâu. |
| Giả thuyết | XGBoost với đặc trưng tóm tắt cửa sổ có thể học quan hệ phi tuyến và cạnh tranh với mô hình học sâu. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E03_xgboost/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-15 |
| Ngày hoàn thành | 2026-12-16 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E01_random_walk, E02_arima, E04_lstm, E05_bilstm, E06_attention_bilstm |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đánh giá XGBoost trên đặc trưng tóm tắt của cửa sổ 60 phiên, làm đường cơ sở học máy truyền thống cho bài toán dự báo lợi suất và hướng biến động.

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
| Mô hình | XGBoost Regressor/Classifier |
| Đặc trưng đầu vào | Giá trị cuối, trung bình, độ lệch chuẩn của 8 đặc trưng trong cửa sổ 60 phiên (24 đặc trưng) |
| n_estimators / max_depth | 300 / 4 |
| learning_rate / subsample / colsample_bytree | 0,05 / 0,8 / 0,8 |
| random_state / n_jobs | 42 / -1 |
| Dự báo hướng | Suy ra từ dấu của lợi suất dự báo |

## 6. Triển khai và thực thi

```text
experiments/E03_xgboost/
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

Không có seed thất bại. Mỗi seed lưu `config.yaml`, `metrics.json`, `predictions.csv` (22.469 dòng); baseline XGBoost không lưu file checkpoint riêng.

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.020866 | 0.014593 | 0.5080 | 0.5080 | 0.5737 | 0.0086 | 0.5041 | 0.0071 | -0.1107 | — | Hoàn thành |
| 13 | 0.020837 | 0.014576 | 0.5056 | 0.5056 | 0.5730 | 0.0035 | 0.5017 | 0.0076 | 0.3567 | — | Hoàn thành |
| 21 | 0.020858 | 0.014593 | 0.5038 | 0.5038 | 0.5719 | -0.0005 | 0.4997 | 0.0026 | -0.3863 | — | Hoàn thành |
| 42 | 0.020861 | 0.014594 | 0.5081 | 0.5081 | 0.5766 | 0.0084 | 0.5040 | 0.0046 | -0.2415 | — | Hoàn thành |
| 99 | 0.020860 | 0.014595 | 0.5069 | 0.5069 | 0.5765 | 0.0057 | 0.5027 | 0.0030 | -0.1743 | — | Hoàn thành |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
|---|---:|---:|---:|---:|
| RMSE | 0.020857 | 0.000011 | [0.020344, 0.021399] | 5 |
| MAE | 0.014590 | 0.000008 | [0.014580, 0.014600] | 5 |
| DirAcc | 0.506476 | 0.001820 | [0.504216, 0.508735] | 5 |
| MCC | 0.005122 | 0.003812 | [0.000388, 0.009856] | 5 |
| ROC-AUC | 0.502451 | 0.001825 | [0.500184, 0.504717] | 5 |
| IC | 0.004976 | 0.002299 | [0.002121, 0.007830] | 5 |
| Sharpe | -0.111203 | 0.280893 | [-0.459978, 0.237573] | 5 |

Ghi chú: RMSE CI lấy từ block bootstrap; các chỉ số còn lại báo cáo CI 95% của mean qua 5 seed (t, df=4). Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

XGBoost có RMSE trung bình 0,020857 — cao nhất trong nhóm mô hình cơ sở, kém Random Walk; MAE 0,014590; DirAcc 0,5065; MCC 0,0051 (dao động −0,0005 đến 0,0086); ROC-AUC 0,5025; IC 0,0050. F1 ~0,574 do Recall ~0,648 nhưng Precision chỉ ~0,516, phản ánh xu hướng dự báo lớp đa số hơn là khả năng phân biệt thực sự. Giao dịch mô phỏng có Sharpe trung bình −0,111 và lợi nhuận tích lũy −8,99%, biến động mạnh qua seed (Sharpe −0,386 đến 0,357).

Kỳ vọng XGBoost cạnh tranh với học sâu không được ủng hộ về RMSE; chỉ số phân loại chỉ nhỉnh hơn ngẫu nhiên rất nhẹ. Hạn chế: đặc trưng tóm tắt làm mất thứ tự thời gian của chuỗi; không lưu checkpoint riêng cho mô hình.

## 9. Kết luận và quyết định

XGBoost hoàn thành đủ 5 seed và được dùng làm baseline ML truyền thống trong Chương 6. Mô hình không vượt Random Walk về sai số hồi quy và có kết quả giao dịch mô phỏng trung bình âm; giữ lại để so sánh, không chọn làm mô hình đề xuất.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái. (Không có seed thất bại.)
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán. (Baseline XGBoost không lưu checkpoint/log riêng; đã lưu `config.yaml`, `metrics.json`, `predictions.csv`.)
- [x] Các so sánh dùng cùng test sample (22.469 mẫu).
