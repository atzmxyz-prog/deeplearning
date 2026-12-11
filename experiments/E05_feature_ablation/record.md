# Thí nghiệm — E05_feature_ablation

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E05_feature_ablation |
| Tên thí nghiệm | Feature ablation |
| Nhóm | Loại bỏ thành phần |
| Trạng thái | Chưa chạy |
| Câu hỏi nghiên cứu | Đo đóng góp của từng đặc trưng giá. |
| Giả thuyết | [Điền sau khi xác định kỳ vọng] |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E05_feature_ablation/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | |
| Ngày hoàn thành | |
| Người nghiên cứu | |
| Thí nghiệm liên quan | |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu và động lực nghiên cứu

**Mục tiêu:** Đo đóng góp của từng đặc trưng giá.


**Biến thể:**

| Variant | Đặc trưng bị bỏ |
|---|---|
| full | Không bỏ |
| no_logret | logret |
| no_rsi | rsi |
| no_macd | macd |
| no_sma10_ratio | sma10_ratio |
| no_sma20_ratio | sma20_ratio |
| no_vol20 | vol20 |
| no_vol_change | vol_change |
| no_volume_z20 | volume_z20 |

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

[Điền cấu hình mô hình và huấn luyện]

## 6. Triển khai và thực thi

```text
experiments/E05_feature_ablation/
  record.md
  seed_metrics.csv
  full/
    experiment.yaml
    summary.csv
    summary.json
    seeds/
      seed_<seed>/
        config.yaml
        metrics.json
        predictions.csv
        checkpoint.pt
        tensorboard/
  no_logret/
  no_rsi/
  no_macd/
  no_sma10_ratio/
  no_sma20_ratio/
  no_vol20/
  no_vol_change/
  no_volume_z20/
```

**Trạng thái từng seed:**

| Seed | Trạng thái | Best val | Thư mục |
|---:|---|---:|---|
| 13 | Chưa chạy | | `<variant>/seeds/seed_13` |
| 42 | Chưa chạy | | `<variant>/seeds/seed_42` |
| 7 | Chưa chạy | | `<variant>/seeds/seed_7` |
| 21 | Chưa chạy | | `<variant>/seeds/seed_21` |
| 99 | Chưa chạy | | `<variant>/seeds/seed_99` |

## 7. Kết quả thí nghiệm

### Tổng hợp theo biến thể (mean across seeds)

| Variant | RMSE mean | dRMSE | MAE mean | DirAcc mean | MCC mean | dMCC | ROC-AUC mean | IC mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | | Reference | | | | Reference | | |
| no_logret | | | | | | | | |
| no_rsi | | | | | | | | |
| no_macd | | | | | | | | |
| no_sma10_ratio | | | | | | | | |
| no_sma20_ratio | | | | | | | | |
| no_vol20 | | | | | | | | |
| no_vol_change | | | | | | | | |
| no_volume_z20 | | | | | | | | |

Chi tiết từng seed nằm trong `<variant>/seed_metrics.csv`; mean/std trong
`<variant>/summary.csv`. Tính mean/std từ chỉ số của từng seed, không gộp dự đoán.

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
