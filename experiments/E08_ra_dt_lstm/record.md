# Thí nghiệm — E08

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E08 |
| Tên thí nghiệm | RA-DT-LSTM |
| Nhóm | Hợp nhất / Cuối |
| Trạng thái | Chưa chạy |
| Câu hỏi nghiên cứu | RQ1–RQ5 |
| Giả thuyết | H1–H5 |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E08_ra_dt_lstm/` |
| Phiên bản bộ dữ liệu | `features_30` |
| Thí nghiệm liên quan | E06, E07 |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu

Đánh giá kiến trúc đầy đủ: hybrid retrieval + cross-attention + gated fusion + dual task.

## 3. Thiết kế

- Price: 60 × 8.
- News: top-k = 5 FinBERT document embeddings, kèm mask.
- Retrieval: hybrid BM25 + dense, cutoff 16:00 ET.
- Fusion: cross-attention từ price state sang news tokens, sau đó gated fusion.
- Heads: regression lợi suất và classification hướng.
- Seeds: 13, 42, 7, 21, 99.
- Test: 2021–2023, chỉ chạm một lần.

## 4. Dữ liệu

- Giá: `data/features_30/price_windows.npz`
- Docs: `data/features_30/e08_hybrid_docs.npz`
- Nguồn: `data/index_30/docs.pkl` + BM25 + dense
- Manifest: `data/processed/dataset_30_manifest.json`

## 5. Nguồn thực thi

- `src/notebooks/fusion/02_build_e08_data.ipynb`
- `src/notebooks/fusion/08_ra_dt_lstm.ipynb`
- `src/notebooks/fusion/08_hyperparameter_search.ipynb`
- `src/models/ra_dt_lstm.py`

## 5.1. Hyperparameters mặc định

| Tham số | Giá trị |
|---|---|
| hidden | 64 |
| layers | 2 |
| dropout | 0.2 |
| cross_heads | 4 |
| top_k | 5 |
| optimizer | AdamW |
| learning_rate | 0.001 |
| weight_decay | 0.0001 |
| batch_size | 256 |
| max_epochs | 25 |
| patience | 5 |
| grad_clip | 1.0 |
| loss | Huber + BCE |
| loss_weight | 1.0 |

## 6. Kết quả

Chưa chạy.

## 7. Ghi chú

Không dùng nguồn SEC. Bài báo cũ chỉ có tiêu đề vẫn được giữ trong corpus.
