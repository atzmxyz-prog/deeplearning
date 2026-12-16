# Thí nghiệm — E02_arima

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường                  | Giá trị                                                          |
| ------------------------- | ------------------------------------------------------------------ |
| Mã thí nghiệm          | E02_arima                                                          |
| Tên thí nghiệm         | ARIMA                                                              |
| Nhóm                     | Đường cơ sở                                                   |
| Trạng thái              | Chưa chạy                                                        |
| Câu hỏi nghiên cứu    | So sánh mô hình thống kê cổ điển với mô hình học sâu. |
| Giả thuyết              | [Điền sau khi xác định kỳ vọng]                             |
| Danh sách seed           | 13, 42, 7, 21, 99                                                  |
| Thư mục experiment      | `experiments/E02_arima/`                                         |
| Phiên bản bộ dữ liệu | features_30                                                        |
| Ngày bắt đầu          |                                                                    |
| Ngày hoàn thành        |                                                                    |
| Người nghiên cứu      |                                                                    |
| Thí nghiệm liên quan   |                                                                    |
| Mục báo cáo            | Chương 6                                                         |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** So sánh mô hình thống kê cổ điển với mô hình học sâu.

## 3. Thiết kế thí nghiệm

**Loại thí nghiệm:**

- [ ] So sánh với đường cơ sở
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

| Biến                  | Cấu hình                        |
| ---------------------- | --------------------------------- |
| Không gian cổ phiếu | 30 mã                            |
| Chân trời dự báo   | T+1                               |
| Độ dài chuỗi       | 60                                |
| Train / Val / Test     | 2010-2018 / 2019-2020 / 2021-2023 |
| Danh sách seed        | 13, 42, 7, 21, 99                 |
| Dataset                | features_30                       |

## 4. Thông tin bộ dữ liệu

| Trường                  | Giá trị   |
| ------------------------- | ----------- |
| Phiên bản bộ dữ liệu | features_30 |
| Số lượng cổ phiếu    | 30          |
| Số mẫu huấn luyện     | 66.977      |
| Số mẫu kiểm định     | 15.120      |
| Số mẫu kiểm thử       | 22.469      |

## 5. Cấu hình mô hình

[Điền cấu hình mô hình và huấn luyện]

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
      checkpoint.pt
      tensorboard/
```

**Trạng thái từng seed:**

| Seed | Trạng thái | Best val | Thư mục         |
| ---: | ------------ | -------: | ----------------- |
|   13 | Chưa chạy  |          | `seeds/seed_13` |
|   42 | Chưa chạy  |          | `seeds/seed_42` |
|    7 | Chưa chạy  |          | `seeds/seed_7`  |
|   21 | Chưa chạy  |          | `seeds/seed_21` |
|   99 | Chưa chạy  |          | `seeds/seed_99` |

## 7. Kết quả thí nghiệm

### Kết quả theo seed

| Seed | RMSE | MAE | DirAcc | Accuracy | F1 | MCC | ROC-AUC | IC | Sharpe | Best val | Trạng thái |
| ---: | ---: | --: | -----: | -------: | -: | --: | ------: | -: | -----: | -------: | ------------ |
|   13 |      |     |        |          |    |     |         |    |        |          |              |
|   42 |      |     |        |          |    |     |         |    |        |          |              |
|    7 |      |     |        |          |    |     |         |    |        |          |              |
|   21 |      |     |        |          |    |     |         |    |        |          |              |
|   99 |      |     |        |          |    |     |         |    |        |          |              |

### Tổng hợp qua các seed

| Chỉ số | Mean | Std | 95% CI | n |
| -------- | ---: | --: | -----: | -: |
| RMSE     |      |     |        |   |
| MAE      |      |     |        |   |
| DirAcc   |      |     |        |   |
| MCC      |      |     |        |   |
| ROC-AUC  |      |     |        |   |
| IC       |      |     |        |   |
| Sharpe   |      |     |        |   |

Tính mean/std từ chỉ số của từng seed, không gộp tất cả dự đoán thành một mẫu.

## 8. Phân tích kết quả

[Quan sát chính, độ ổn định qua seed, so sánh với kỳ vọng, hạn chế]

## 9. Kết luận và quyết định

[Kết luận và quyết định dựa trên mean/std, không chọn seed tốt nhất trên test]

## 10. Danh mục kiểm tra tái lập

- [ ] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [ ] Đã lưu `metrics.json` cho từng seed.
- [ ] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [ ] Seed thất bại được giữ lại và ghi trạng thái.
- [ ] Không chọn seed tốt nhất trên test.
- [ ] Báo cáo mean ± std/CI.
- [ ] Đã lưu checkpoint, log, dự đoán.
- [ ] Các so sánh dùng cùng test sample.
