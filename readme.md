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



# Dữ liệu processed

sẽ được upload lên github.

## Cấu trúc nghiên cứu

| Nhánh | Nội dung |
| --- | --- |
| `research/data-collection` | Thu thập FNSPID, SEC EDGAR và kiểm tra dữ liệu giá |
| `research/news-preprocessing` | Tiền xử lý tin tức và tổng hợp theo ngày |
| `research/feature-engineering` | Xây dựng và phân tích đặc trưng giá |
| `research/baselines` | Mô hình baseline và dự báo horizon-5 |
| `research/lstm` | Huấn luyện mô hình LSTM |
| `research/finbert-sentiment` | Trích xuất sentiment bằng FinBERT |
| `research/fusion` | Hợp nhất đặc trưng giá và sentiment |
| `research/literature` | Tài liệu tham khảo và ghi chú đọc |
| `research/report` | Báo cáo, slide và hình ảnh |

Luồng thực nghiệm: thu thập dữ liệu → tiền xử lý tin tức → xây dựng đặc trưng → baseline → LSTM/FinBERT → fusion → báo cáo.
