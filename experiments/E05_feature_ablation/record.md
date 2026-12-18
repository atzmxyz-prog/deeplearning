# Thí nghiệm — E05_feature_ablation

> Một record cho một experiment. Seed là một chiều chạy, không phải experiment mới.

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E05_feature_ablation |
| Tên thí nghiệm | Feature ablation |
| Nhóm | Loại bỏ thành phần |
| Trạng thái | Hoàn thành |
| Câu hỏi nghiên cứu | Đo đóng góp của từng đặc trưng giá. |
| Giả thuyết | Bỏ đặc trưng quan trọng làm giảm hiệu quả dự báo; đặc trưng đóng góp yếu kỳ vọng tác động nhỏ. |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E05_feature_ablation/` |
| Phiên bản bộ dữ liệu | features_30 |
| Ngày bắt đầu | 2026-12-16 |
| Ngày hoàn thành | 2026-12-17 |
| Người nghiên cứu | Nguyễn Trần Phi Anh |
| Thí nghiệm liên quan | E05_bilstm, E06_attention_bilstm |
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
- [x] Nghiên cứu loại bỏ thành phần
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
| Mô hình | BiLSTM Forecaster |
| hidden / layers / dropout | 64 / 2 / 0.2 |
| Optimizer | AdamW, lr 1e-3, weight_decay 1e-4 |
| Batch size / max epochs / patience | 256 / 25 / 5 |
| Gradient clipping | 1.0 |
| Dataset | features_30 |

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

| Seed | Trạng thái | Best val (khoảng qua 9 variant) | Thư mục |
|---:|---|---:|---|
| 13 | Hoàn thành | 1.282278–1.292038 | `<variant>/seeds/seed_13` |
| 42 | Hoàn thành | 1.283193–1.288327 | `<variant>/seeds/seed_42` |
| 7 | Hoàn thành | 1.285405–1.294120 | `<variant>/seeds/seed_7` |
| 21 | Hoàn thành | 1.284123–1.291152 | `<variant>/seeds/seed_21` |
| 99 | Hoàn thành | 1.284621–1.289986 | `<variant>/seeds/seed_99` |

Best val đọc từ scalar `loss/best_val` trong `tensorboard/` của từng variant/seed. Tất cả 9 biến thể × 5 seed đều hoàn thành, không có seed thất bại; mỗi run lưu đủ `config.yaml`, `metrics.json`, `predictions.csv` (22.469 dòng), `checkpoint.pt` và `tensorboard/`.

## 7. Kết quả thí nghiệm

### Tổng hợp theo biến thể (mean across seeds)

| Variant | RMSE mean | dRMSE | MAE mean | DirAcc mean | MCC mean | dMCC | ROC-AUC mean | IC mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 0.020744 | Reference | 0.014532 | 0.5075 | 0.0003 | Reference | 0.4997 | 0.0098 |
| no_logret | 0.020710 | -0.000034 | 0.014506 | 0.5090 | 0.0068 | +0.0065 | 0.5026 | 0.0088 |
| no_rsi | 0.020736 | -0.000008 | 0.014524 | 0.5092 | 0.0050 | +0.0046 | 0.5018 | 0.0104 |
| no_macd | 0.020743 | -0.000001 | 0.014529 | 0.5069 | 0.0018 | +0.0015 | 0.5014 | 0.0095 |
| no_sma10_ratio | 0.020730 | -0.000014 | 0.014518 | 0.5072 | -0.0001 | -0.0004 | 0.4987 | 0.0035 |
| no_sma20_ratio | 0.020736 | -0.000008 | 0.014521 | 0.5086 | 0.0021 | +0.0018 | 0.5015 | 0.0088 |
| no_vol20 | 0.020713 | -0.000031 | 0.014505 | 0.5112 | 0.0049 | +0.0045 | 0.5015 | 0.0085 |
| no_vol_change | 0.020705 | -0.000039 | 0.014502 | 0.5113 | 0.0073 | +0.0069 | 0.5019 | 0.0127 |
| no_volume_z20 | 0.020744 | -0.000000 | 0.014530 | 0.5043 | -0.0012 | -0.0016 | 0.4985 | 0.0047 |

Chi tiết từng seed nằm trong `<variant>/seed_metrics.csv`; mean/std trong
`<variant>/summary.csv`. Tính mean/std từ chỉ số của từng seed, không gộp dự đoán.

## 8. Phân tích kết quả

Không đặc trưng nào có đóng góp rõ rệt. Chênh lệch RMSE giữa các biến thể dưới 4e-5 và không còn ý nghĩa sau hiệu chỉnh Holm; full không phải biến thể RMSE thấp nhất. Bỏ vol_change, vol20, rsi hoặc logret nhỉnh hơn nhẹ về DirAcc/MCC, trong khi bỏ sma10_ratio hoặc volume_z20 làm IC và LS Sharpe giảm mạnh hơn về trung bình nhưng độ biến động giữa các seed lớn và không ổn định sau hiệu chỉnh Holm. MCC của mọi biến thể đều sát 0; tín hiệu đặc trưng yếu và nhiễu. Hạn chế: chỉ bỏ từng đặc trưng riêng lẻ trên 5 seed, chưa xét tổ hợp nhiều đặc trưng.

## 9. Kết luận và quyết định

Báo cáo đầy đủ 9 biến thể x 5 seed trong Chương 6 (Bảng 6.6). Không kết luận đặc trưng nào là thiết yếu; giữ lại toàn bộ 8 đặc trưng cho mô hình chính để nhất quán thiết kế, đồng thời ghi nhận hạn chế chưa đánh giá tổ hợp đặc trưng.

## 10. Danh mục kiểm tra tái lập

- [x] Đã chạy đủ danh sách seed hoặc ghi rõ seed thiếu.
- [x] Đã lưu `metrics.json` cho từng seed.
- [x] Đã tổng hợp `seed_metrics.csv` và `summary.csv`.
- [x] Seed thất bại được giữ lại và ghi trạng thái.
- [x] Không chọn seed tốt nhất trên test.
- [x] Báo cáo mean ± std/CI.
- [x] Đã lưu checkpoint, log, dự đoán.
- [x] Các so sánh dùng cùng test sample.
