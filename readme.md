## Dataset

FNSPID (Financial News and Stock Price Integration Dataset) is hosted on Hugging Face:

- **Hugging Face dataset:** https://huggingface.co/datasets/Zihan1004/FNSPID/
- **GitHub repository:** https://github.com/Zdong104/FNSPID_Financial_News_Dataset
- **Paper:** https://arxiv.org/abs/2402.06698

Direct downloads:

```bash
wget https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_price/full_history.zip
wget https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv
```


## Universe 30 (2026-12-08)

Dự án dùng 30 mã từ FNSPID gốc (không dùng dataset ngoài), chọn theo tiêu chí có giá đến
2023-12-28 và có tin tức trong giai đoạn 2009-2023. Danh sách nằm trong `setting/config.yaml`.

Artifact:

- `data/processed/prices_checked_30/` — giá 30 mã trích từ `full_history.zip`
- `data/processed/news_filtered_30.csv` — 195.216 tin, 30 mã; bài cũ chỉ có tiêu đề vẫn được giữ
- `data/features_30/` — đặc trưng/cửa sổ (104.566 cửa sổ)
- `data/processed/news_daily_30.csv`, `news_daily_et_30.csv` — sentiment FinBERT
- `data/index_30/` — docs + BM25 + dense

Rebuild:

```bash
python -m src.data.universe
python -m src.data.pipeline
python -m src.data.sentiment

python -m jupyter nbconvert --to notebook --execute src/notebooks/dataset/04_build_retrieval.ipynb
```


## Experiment storage

Mỗi experiment dùng một ID cố định; seed là thư mục con, không phải experiment mới:

```text
experiments/
  E04_lstm/
    experiment.yaml
    record.md
    seed_metrics.csv
    summary.csv
    seeds/
      seed_13/
        config.yaml
        metrics.json
        predictions.csv      # ignored by git
        checkpoint.pt         # ignored by git
      seed_42/
```

Notebook model chạy vòng lặp `DEFAULT_SEEDS` và ghi vào layout trên. Các file nhỏ
(`experiment.yaml`, `metrics.json`, `summary.csv`) được track; checkpoint/prediction bị ignore.


## Dataset notebooks

Pipeline dữ liệu theo `stock_universe` nằm trong `src/notebooks/dataset/`.
Hiện tại `project.dataset_id = "30"` và universe có 30 mã. Đổi `dataset_id` cùng danh sách
`stock_universe` để sinh bộ artifact với hậu tố khác.

- `00_build_universe.ipynb` — trích giá + lọc tin FNSPID theo config
- `01_audit_prices.ipynb` — kiểm tra coverage, gap, extreme, basis
- `02_build_price_features.ipynb` — tạo feature/window theo `data.output_dir`
- `03_finbert_daily.ipynb` — sentiment ngày UTC + ET
- `04_build_retrieval.ipynb` — docs + BM25 + dense
- `05_dataset_manifest.ipynb` — khóa phiên bản, ghi hash

RQ2:

- `src/notebooks/rag/rq2_retrieval.ipynb` — chạy BM25/dense/hybrid và tổng hợp kết quả

Các notebook data prep cũ đã được đánh dấu superseded; `checkdata.ipynb` được chuyển vào
`src/notebooks/_legacy_15/`.


## 500-ticker universe

Tạo universe 500 mã:

```bash
python -m src.data.select_universe --config setting/config.yaml --n 500 --min-coverage 0.8
```

Kết quả:

- `setting/config_500.yaml`
- `setting/company_symbols.csv` (S&P 500 / 400 / 600)
- `data/processed/universe_500_selection.csv`
- `data/processed/universe_500_selection.json`

Quy tắc chọn: giữ 30 mã hiện tại, ưu tiên công ty trong S&P 1500 theo thanh khoản
với coverage timeline >= 0.8; nếu chưa đủ 500 thì bổ sung theo coverage cao nhất.

Chạy pipeline 500 mã bằng biến môi trường:

```bash
export RA_DT_CONFIG=setting/config_500.yaml
python -m src.data.universe
python -m src.data.pipeline
python -m src.data.sentiment
python -m src.data.select_universe # không cần chạy lại nếu đã có config_500
```

Dữ liệu 500 mã được build bằng notebook `src/notebooks/dataset_500/00_build_500_dataset.ipynb`; các artifact nằm ở `data/..._500`.


# Dữ liệu processed

sẽ được upload lên github.

## Cấu trúc nghiên cứu

| Nhánh | Nội dung |
| --- | --- |
| `research/data-collection` | Thu thập FNSPID và kiểm tra dữ liệu giá |
| `research/news-preprocessing` | Tiền xử lý tin tức và tổng hợp theo ngày |
| `research/feature-engineering` | Xây dựng và phân tích đặc trưng giá |
| `research/baselines` | Mô hình baseline và dự báo horizon-5 |
| `research/lstm` | Huấn luyện mô hình LSTM |
| `research/finbert-sentiment` | Trích xuất sentiment bằng FinBERT |
| `research/fusion` | Hợp nhất đặc trưng giá và sentiment |
| `research/literature` | Tài liệu tham khảo và ghi chú đọc |
| `research/report` | Báo cáo, slide và hình ảnh |

Luồng thực nghiệm: thu thập dữ liệu → tiền xử lý tin tức → xây dựng đặc trưng → baseline → LSTM/FinBERT → fusion → báo cáo.

## Streamlit demo

Demo chạy inference thật từ `checkpoint.pt` (không chỉ đọc lại `predictions.csv`), gồm 2 chế độ:

- **Local dataset (fresh inference)**: chọn model, seed, mã và ngày trong test split 2021-2023; app dựng cửa sổ đặc trưng từ giá local, chạy forward pass từ checkpoint và đối chiếu với dự đoán đã lưu.
- **Live via Alpha Vantage**: nhập API key Alpha Vantage để lấy bar daily mới nhất và dự báo ngày tới cho các model neural (E04–E08). Free key có 100 bar gần nhất và 25 request/ngày, đủ cho model window=60. Với model tin tức (E07/E08), app lấy headline mới từ Yahoo Finance RSS, encode bằng FinBERT (`models/finbert`) và retrieval theo đúng method của model (có tùy chọn chỉ dùng tin Yahoo hoặc gộp với index FNSPID lịch sử). Có thể chọn ngày dự báo / news cutoff trong sidebar; danh sách ngày gồm cả ngày của tin Yahoo để chọn được ngày có tin trước cutoff 16:00 ET.

```bash
.venv/bin/pip install streamlit
.venv/bin/streamlit run app.py
```
