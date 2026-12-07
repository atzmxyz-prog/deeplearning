# Hướng dẫn thư mục `src/models`

Chỉ chứa **định nghĩa kiến trúc mô hình** (`torch.nn.Module`). Không đọc dữ liệu, không huấn luyện, không đọc config, không có CLI.

## Quy ước chung

- Input giá: `float32 [B, T, F]`, mặc định `T = 60`.
- Input tin tức: embedding `[B, K, D]` (`K` = top-k, `D = 768` với FinBERT); cảm xúc ngày `[B, S]`.
- Output: dict `{"yret": [B], "logit": [B]}`; mô hình chỉ hồi quy trả `logit = None`.
- Mặc định theo demo hiện tại: LSTM 2 lớp, hidden 64, dropout 0.2.
- FinBERT không đặt ở đây: trọng số đóng băng ở `models/finbert`.

## File theo thí nghiệm

| File | Thí nghiệm | Nội dung |
|---|---|---|
| `random_walk.py` | E01 | Dự báo return = 0, xác suất tăng = 0.5 |
| `arima.py` | E02 | ARIMA trên log close theo từng mã, dự báo one-step return |
| `lstm.py` | E04 | LSTM hai đầu ra, lấy hidden cuối |
| `bilstm.py` | E05 | BiLSTM (dùng lại `LSTMForecaster` với `bidirectional=True`) |
| `attention.py` | E06, E09 | Self-attention trên chuỗi giá; cross-attention news → price |
| `fusion.py` | E07, E08, E09 | Nối đặc trưng; gated fusion `sigmoid(W [h_price; h_news])` |
| `ra_dt_lstm.py` | E09 | Lắp ghép encoder giá + encoder tin + fusion + hai head |
| `heads.py` | E04–E09 | Head hồi quy (linear) và phân loại (linear → logit) dùng chung dropout |
| `xgboost.py` | E03 | Baseline XGBoost trên đặc trưng cửa sổ tóm tắt (`last`, `mean`, `std`) |

E01–E02 không phải `nn.Module` nhưng vẫn nằm ở đây để notebook dùng chung interface `fit`/`predict`.

## Không thuộc thư mục này

| Việc | Nơi đúng |
|---|---|
| Vòng train/val, early stopping, seed | `src/training` |
| Loader, cửa sổ, scaler | `src/data` |
| BM25, dense, hybrid | `src/retrieval` |
| Chạy thí nghiệm, ghi prediction/metric | notebook (`src/notebooks/`) |
| Trọng số, tokenizer, checkpoint | `models/` |

## Checkpoint

Lưu theo evaluation plan: `models/checkpoints/E0x/seed_<seed>/model.pt` kèm `config.yaml` và `metrics.json`.
