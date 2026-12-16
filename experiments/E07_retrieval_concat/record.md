# Thí nghiệm — E07_retrieval_concat

## 1. Nhận diện thí nghiệm

| Trường | Giá trị |
|---|---|
| Mã thí nghiệm | E07_retrieval_concat |
| Tên thí nghiệm | Retrieval + concatenation |
| Nhóm | Hợp nhất |
| Trạng thái | Chưa chạy |
| Câu hỏi nghiên cứu | RQ1, RQ3 |
| Danh sách seed | 13, 42, 7, 21, 99 |
| Thư mục experiment | `experiments/E07_retrieval_concat/` |
| Phiên bản bộ dữ liệu | features_30 |
| Thí nghiệm liên quan | E06, E08 |
| Mục báo cáo | Chương 6 |

## 2. Mục tiêu

Đo đóng góp của tin tức truy xuất khi hợp nhất bằng nối đặc trưng, không dùng cross-attention hay gating.

## 3. Thiết kế

- Price: 60 × 8, Attention-BiLSTM.
- News: mean của top-k FinBERT document embeddings.
- Retrieval: hybrid BM25 + dense, k = 5, cutoff 16:00 ET.
- Fusion: concat([h_price, h_news]).
- Heads: regression + classification.
- Seeds: 13, 42, 7, 21, 99.
- So sánh: E06 trên cùng common-news test sample.

## 4. Dữ liệu

- Giá: `data/features_30/price_windows.npz`
- News: `data/features_30/e07_hybrid_news.npz`
- Docs: `data/index_30/docs.pkl`
- Manifest: `data/processed/dataset_30_manifest.json`

## 5. Nguồn thực thi

- `src/notebooks/fusion/01_build_e07_data.ipynb`
- `src/notebooks/fusion/07_retrieval_concat.ipynb`
- `src/notebooks/colab/07_retrieval_concat_colab.ipynb`
- `src/models/fusion.py`

## 6. Hyperparameters mặc định

| Tham số | Giá trị |
|---|---|
| hidden | 64 |
| layers | 2 |
| dropout | 0.2 |
| top_k | 5 |
| fusion | concat |
| optimizer | AdamW |
| learning_rate | 0.001 |
| weight_decay | 0.0001 |
| batch_size | 256 |
| max_epochs | 25 |
| patience | 5 |
| grad_clip | 1.0 |
| loss | Huber + BCE |
| loss_weight | 1.0 |

## 7. Kết quả

Chưa chạy.

## 8. Ghi chú

`e07_hybrid_news.npz` được suy ra từ `e08_hybrid_docs.npz` bằng mean-pool trên các document hợp lệ; cùng top-k và cùng test mask.
