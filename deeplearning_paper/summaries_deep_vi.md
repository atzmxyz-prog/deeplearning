# Tóm tắt chi tiết 14 công trình (Deep Summary, Tiếng Việt)

---

## [1] Kumbure, Lohrmann, Luukka & Porras (2022) — Machine learning techniques and data for stock market forecasting

**Trích dẫn:** M. M. Kumbure, C. Lohrmann, P. Luukka, and J. Porras, "Machine learning techniques and data for stock market forecasting: A literature review," *Expert Systems with Applications*, vol. 197, Art. no. 116659, 2022.

**1. Bài toán & động lực.** Nghiên cứu ML cho dự báo chứng khoán phân mảnh: mỗi bài dùng thị trường, biến đầu vào, thước đo và kỹ thuật khác nhau, khiến người mới khó biết đâu là lựa chọn hợp lý. Bài đặt ba câu hỏi: thị trường/chỉ số nào được nghiên cứu, loại biến nào được dùng, và kỹ thuật ML nào được triển khai.

**2. Phương pháp.** Tổng quan hệ thống theo quy trình Kitchenham: tìm thủ công tập pilot, snowballing, rồi tìm tự động trên các cơ sở dữ liệu học thuật; áp tiêu chí inclusion/exclusion; trích xuất dữ liệu theo một khung thống nhất; cuối cùng làm phân tích thư mục (bibliometric) theo từ khóa, số trích dẫn và tạp chí. Tập cuối gồm 138 bài tạp chí giai đoạn 2000–2019.

**3. Dữ liệu & kết quả chính.** Nhóm tác giả ghi nhận 2.173 biến duy nhất; loại lớn nhất là chỉ báo kỹ thuật với 1.348 biến. Với các nghiên cứu dùng dưới 20 biến, chỉ báo kỹ thuật chiếm khoảng 80%; khi số biến tăng, tỷ trọng biến vĩ mô và cơ bản tăng. Các nghiên cứu trên 500 biến chủ yếu dùng bag-of-words từ tin tức/tweet. Về mô hình, ANN, SVM/SVR và fuzzy theory là phổ biến nhất; deep learning tăng nhanh trong ba năm cuối giai đoạn khảo sát, và các bài deep learning mới chủ yếu dùng LSTM cải tiến. PCA và wavelet là phương pháp trích đặc trưng phổ biến; giải thuật di truyền thường dùng để tối ưu tham số.

**4. Hạn chế.** Không có benchmark chung hay metric thống nhất; dữ liệu, horizon và cách chia train/test rất khác nhau; nguy cơ publication bias; nhiều nghiên cứu chỉ một thị trường; thiếu đánh giá chi phí giao dịch và kiểm soát rò rỉ; tổng quan dừng ở 2019 dù có cập nhật một phần 2020–2021.

---

## [2] Sezer, Gudelek & Ozbayoglu (2020) — Financial time series forecasting with deep learning: A systematic literature review 2005–2019

**Trích dẫn:** O. B. Sezer, M. U. Gudelek, and A. M. Ozbayoglu, "Financial time series forecasting with deep learning: A systematic literature review: 2005–2019," *Applied Soft Computing*, vol. 90, Art. no. 106181, 2020.

**1. Bài toán & động lực.** Đã có nhiều survey về ML trong tài chính, nhưng thiếu một survey chỉ tập trung vào deep learning (DL) cho chuỗi thời gian tài chính. Bài nhằm hệ thống hóa các nghiên cứu DL, phân loại theo lĩnh vực dự báo và theo kiến trúc.

**2. Phương pháp.** Tổng quan hệ thống các bài 2005–2019, có tiêu chí inclusion/exclusion (ưu tiên bài tạp chí, nhưng nhận cả luận văn, chương sách, arXiv và tài liệu kỹ thuật đáng chú ý). Các bài được nhóm theo lĩnh vực: giá cổ phiếu, xu hướng, chỉ số, forex, hàng hóa, volatility, crypto; và theo mô hình: CNN, DBN, LSTM, RNN, DMLP. Mỗi nhóm được lập bảng theo dữ liệu, tiền xử lý, kiến trúc và metric.

**3. Kết quả chính.** Trong tập khảo sát có 46 bài dự báo giá cổ phiếu, 38 bài dự báo xu hướng, 33 bài chỉ số, 19 bài forex và 7 bài volatility. Về kiến trúc, RNN dẫn đầu với 65 bài, sau đó DMLP 23 và CNN 20. Trong họ RNN, LSTM được dùng nhiều nhất (58 bài), vanilla RNN 27, GRU 10. Tác giả kết luận LSTM là mô hình DL phổ biến nhất cho dự báo chuỗi thời gian tài chính; DL thường vượt ML truyền thống, nhưng cũng có nhiều trường hợp tương đương và vài trường hợp ML tốt hơn. Tiền xử lý và chọn đặc trưng ảnh hưởng mạnh; mô hình hybrid ngày càng phổ biến.

**4. Hạn chế.** Lĩnh vực thay đổi nhanh nên tổng quan nhanh lỗi thời; thiếu benchmark chung; metric và horizon không đồng nhất; nhiều bài không báo cáo đủ để tái lập; chưa xét chi phí giao dịch và rò rỉ thời gian; dừng ở 2019.

---

## [3] Tetlock (2007) — Giving content to investor sentiment

**Trích dẫn:** P. C. Tetlock, "Giving Content to Investor Sentiment: The Role of Media in the Stock Market," *The Journal of Finance*, vol. 62, no. 3, pp. 1139–1168, 2007.

**1. Bài toán & động lực.** Truyền thông tài chính có thể phản ánh thông tin cơ bản, hoặc tác động lên tâm lý nhà đầu tư và giá. Bài kiểm tra xem nội dung truyền thông có dự báo được lợi suất và khối lượng giao dịch hay không.

**2. Phương pháp.** Tác giả phân tích cột "Abreast of the Market" của Wall Street Journal trong 16 năm (1984–1999). Mỗi ngày, văn bản được đếm theo 77 nhóm từ vựng tâm lý (Harvard psychosocial dictionary); phân tích nhân tố rút ra một nhân tố "bi quan" (pessimism). Sau đó ước lượng VAR giữa lợi suất, khối lượng, volatility và nhân tố bi quan, kèm kiểm định độ bền.

**3. Kết quả chính.** Bi quan truyền thông cao dự báo áp lực giảm giá trong ngắn hạn, sau đó giá hồi quy về yếu tố cơ bản. Mức bi quan cao hoặc thấp bất thường dự báo khối lượng giao dịch cao. Lợi suất thấp dẫn đến bi quan truyền thông cao hơn. Các kết quả nhất quán với mô hình noise/liquidity trader, và không nhất quán với quan điểm nội dung truyền thông chỉ là proxy cho thông tin cơ bản, cho volatility, hoặc là "sideshow".

**4. Hạn chế.** Chỉ một chuyên mục, một thị trường, giai đoạn 1984–1999; đo lường bằng từ điển nên bỏ qua ngữ cảnh và phủ định; VAR chỉ là tương quan có kiểm soát, không chứng minh nhân quả; không có kiểm định ngoài mẫu, không có chiến lược giao dịch, không có chi phí.

---

## [4] Hochreiter & Schmidhuber (1997) — Long Short-Term Memory

**Trích dẫn:** S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

**1. Bài toán & động lực.** RNN huấn luyện bằng backpropagation-through-time gặp khó khi phụ thuộc dài vì gradient tiêu biến/bùng nổ. Bài đặt vấn đề học các độ trễ lớn (hàng trăm đến hàng nghìn bước) mà RNN thường thất bại.

**2. Phương pháp.** LSTM bổ sung cell state và các cổng nhân. Phiên bản 1997 gồm input gate và output gate; cell state được bảo vệ bởi "constant error carousel" để dòng lỗi không suy giảm. Các phương trình tiêu biểu (dạng hiện đại):

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\quad o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

$$
C_t=f_t\odot C_{t-1}+i_t\odot\tanh(W_C[h_{t-1},x_t]+b_C),\quad h_t=o_t\odot\tanh(C_t)
$$

Cổng quên $f_t$ được Gers, Schmidhuber & Cummins (2000) thêm sau; bài 1997 không có cổng này. Chi phí tính toán mỗi bước và mỗi trọng số là $O(1)$.

**3. Dữ liệu & thực nghiệm.** Các bài toán nhân tạo về độ trễ dài: embedded Reber grammar, adding problem, multiplication problem, các tác vụ có nhiễu và biểu diễn phân tán. So sánh với real-time recurrent learning, BPTT, recurrent cascade correlation, Elman nets và neural sequence chunking.

**4. Kết quả chính.** LSTM học được độ trễ vượt 1.000 bước, có nhiều lần chạy thành công hơn và học nhanh hơn các phương pháp RNN trước đó; giải được các bài toán độ trễ dài mà các thuật toán cũ chưa giải được.

**5. Hạn chế.** Phiên bản 1997 thiếu forget gate; không có các kỹ thuật regularization hiện đại (dropout, layer norm); thí nghiệm chủ yếu trên dữ liệu nhân tạo nhỏ; chưa chứng minh trên chuỗi tài chính thực.

---

## [5] Fischer & Krauss (2018) — Deep learning with LSTM networks for financial market predictions

**Trích dẫn:** T. Fischer and C. Krauss, "Deep learning with long short-term memory networks for financial market predictions," *European Journal of Operational Research*, vol. 270, no. 2, pp. 654–669, 2018.

**1. Bài toán & động lực.** Kiểm tra liệu LSTM có dự báo hướng biến động ngoài mẫu tốt hơn các mô hình không có bộ nhớ, và liệu lợi thế có tồn tại sau chi phí giao dịch.

**2. Phương pháp.** Dữ liệu S&P 500, 1992–2015. Mỗi cổ phiếu được biểu diễn bằng chuỗi 240 ngày lợi suất ngày đã chuẩn hóa; LSTM học ánh xạ chuỗi → xác suất tăng/giảm. Baseline: random forest (RAF), deep neural net (DNN), logistic regression (LOG). Đánh giá ngoài mẫu, có xét transaction costs; phân tích độ bền và các yếu tố rủi ro hệ thống.

**3. Kết quả chính.** LSTM đạt 0,46%/ngày và Sharpe 5,8 trước phí, vượt baseline tốt nhất (0,43%/ngày). Vượt trội rõ 1992–2009, nhưng từ 2010 lợi thế bị arbitrage, lợi nhuận dao động quanh 0 sau phí. Các cổ phiếu được chọn có volatility cao và hồ sơ reversal ngắn hạn; chiến lược reversal dựa trên luật đạt 0,23%/ngày trước phí. Phân tích hồi quy cho thấy alpha khoảng 0,42% trước phí và phơi nhiễm thấp với rủi ro hệ thống.

**4. Hạn chế.** Kết quả mạnh chỉ trước phí; turnover hằng ngày; chỉ một thị trường; không dùng tin tức; nguy cơ data snooping; hiệu quả biến mất sau 2010; không mô hình hóa chi phí thực tế theo từng cổ phiếu.

---

## [6] Thakkar & Chaudhari (2021) — A comprehensive survey on deep neural networks for stock market

**Trích dẫn:** A. Thakkar and K. Chaudhari, "A comprehensive survey on deep neural networks for stock market: The need, challenges, and future directions," *Expert Systems with Applications*, vol. 177, Art. no. 114800, 2021.

**1. Bài toán & động lực.** DNN được dùng rộng rãi nhưng thiếu so sánh thực nghiệm công bằng giữa các kiến trúc và thiếu tổng quan cập nhật 2017–2020.

**2. Phương pháp.** Tổng quan có hệ thống theo từ khóa (CNN, DQN, RNN, LSTM, GRU, ESN, RBM, DBN, hybrid, metaheuristic). Ngoài phần survey, tác giả chạy thực nghiệm với 9 mô hình deep learning, thay đổi số thành phần ICA và số đặc trưng; đánh giá bằng MAE, MAPE, accuracy, directional accuracy, precision, recall, F1.

**3. Kết quả chính.** Việc chọn kiến trúc và hyperparameter ảnh hưởng lớn; số lượng đặc trưng cũng ảnh hưởng (ví dụ 48 đặc trưng so với nhiều hơn); không có mô hình nào trội ở mọi cấu hình. Hybrid và metaheuristic có tiềm năng; LSTM/GRU được dùng phổ biến; CNN mạnh cho bài toán phân loại xu hướng khi tiền xử lý phù hợp.

**4. Hạn chế.** Cửa sổ khảo sát ngắn (2017–2020); dữ liệu và metric không đồng nhất; thực nghiệm 9 mô hình trên một thiết lập nên không tổng quát; không xét chi phí giao dịch hay rò rỉ thời gian; không có benchmark chung.

---

## [7] Lewis et al. (2020) — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

**Trích dẫn:** P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Advances in Neural Information Processing Systems*, vol. 33, 2020.

**1. Bài toán & động lực.** Mô hình ngôn ngữ tham số lưu tri thức nhưng khó cập nhật, khó truy vết nguồn và yếu trên tác vụ đòi hỏi tri thức. RAG kết hợp bộ nhớ tham số với bộ nhớ phi tham số bên ngoài.

**2. Phương pháp.** RAG gồm retriever (DPR) và generator (BART). Với truy vấn $x$, retriever trả top-K tài liệu $z$; generator sinh $y$ có điều kiện trên $x,z$. Hai biến thể:

$$
p_{\text{RAG-Sequence}}(y|x)\approx\sum_{z\in top\text{-}K}p_\eta(z|x)p_\theta(y|x,z)
$$

RAG-Token cho phép mỗi token dùng một tài liệu khác nhau. Retriever và generator được fine-tune end-to-end; tài liệu được truy xuất bằng MIPS trên chỉ mục Wikipedia.

**3. Dữ liệu & kết quả.** Đánh giá trên Natural Questions, TriviaQA, WebQuestions, CuratedTrec, FEVER và các tác vụ sinh. RAG đạt SOTA trên ba tác vụ QA mở, vượt seq2seq tham số và các kiến trúc retrieve-and-extract; trên FEVER đạt trong 4,3% SOTA. Văn bản sinh ra cụ thể, đa dạng và đúng sự thật hơn BART.

**4. Hạn chế.** Chất lượng phụ thuộc retriever và chỉ mục; độ trễ cao; chỉ Wikipedia; top-K cố định; không nhận biết thời gian; không phù hợp trực tiếp cho dự báo số.

---

## [8] Araci (2019) — FinBERT: Financial Sentiment Analysis with Pre-trained Language Models

**Trích dẫn:** D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," arXiv preprint arXiv:1908.10063, 2019.

**1. Bài toán & động lực.** Phân tích cảm xúc tài chính khó vì ngôn ngữ chuyên ngành và thiếu dữ liệu gán nhãn; mô hình đa dụng không đủ hiệu quả.

**2. Phương pháp.** FinBERT = BERT được tiền huấn luyện thêm trên ngữ liệu tài chính, sau đó fine-tune. Với phân loại, thêm một lớp dense sau hidden state của token `[CLS]`:

$$
P(c|x)=\text{Softmax}(W h_{CLS}+b)
$$

Bài thử hai cách tiền huấn luyện thêm: trên ngữ liệu tài chính lớn và trên chính câu của tập huấn luyện. Đánh giá bằng accuracy, cross-entropy và macro F1.

**3. Dữ liệu & kết quả.** Financial PhraseBank (4.845 câu, có subset 100% agreement) và FiQA sentiment. Trên PhraseBank toàn bộ, FinBERT đạt accuracy 0,86 và F1 0,84; trên subset 100% agreement đạt 0,97 và 0,95. FinBERT vượt ULMFit (0,83/0,79 và 0,93/0,91) và các baseline LSTM/ELMo/LPS/HSC/FinSSLX. Trên FiQA, FinBERT đạt SOTA.

**4. Hạn chế.** Dữ liệu nhỏ và mất cân bằng nhãn; chỉ tiếng Anh; chỉ cảm xúc, không truy xuất; không đánh giá ngoài miền; license CC BY-NC-SA 4.0 (phi thương mại) — phù hợp nghiên cứu nhưng không dùng thương mại.

---

## [9] Lin et al. (2022) — STACN: Spatial-temporal attention-based convolutional network

**Trích dẫn:** C.-T. Lin, Y.-K. Wang, P.-L. Huang, Y. Shi, and Y.-C. Chang, "Spatial-temporal attention-based convolutional network with text and numerical information for stock price prediction," *Neural Computing and Applications*, vol. 34, pp. 14387–14395, 2022.

**1. Bài toán & động lực.** Ít công trình kết hợp văn bản và dữ liệu số; các công trình thường dùng đặc trưng văn bản đã tiền xử lý nên mất quan hệ giữa văn bản và giá.

**2. Phương pháp.** STACN gồm: (i) seq2seq autoencoder mã hóa mỗi tiêu đề tin thành vector 300 chiều (71 từ, 4 lớp LSTM); (ii) CNN trên tensor 3D (25 tiêu đề × 300 × 4) để trích đặc trưng; (iii) attention không gian-thời gian; (iv) LSTM cho phụ thuộc thời gian; (v) hồi quy close/1000 bằng MSE.

**3. Dữ liệu & kết quả.** DJIA 2008-08-08→2016-07-01, tin từ Reddit WorldNews; 1.980 mẫu (1.200 train, 780 test), 25 headline/ngày. STACN đạt MSE 0,0304, so với CNN chỉ giá 28,3935, CNN chỉ headline 0,1814 và LSTM 0,0763. Bài báo gọi các giá trị này là "accuracy" dù thực chất là MSE — cần cẩn thận khi trích.

**4. Hạn chế.** Chỉ một chỉ số; dùng tin cùng ngày dự báo (nguy cơ look-ahead); mẫu nhỏ; không có retrieval; không có chi phí giao dịch; không kiểm soát thời gian công bố tin.

---

## [10] Vaswani et al. (2017) — Attention Is All You Need

**Trích dẫn:** A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.

**1. Bài toán & động lực.** Các mô hình sequence transduction dựa trên RNN/CNN xử lý tuần tự, khó song song hóa và tốn thời gian huấn luyện. Bài đề xuất Transformer chỉ dùng attention.

**2. Phương pháp.** Scaled dot-product attention:

$$
\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Multi-head attention chạy nhiều head song song rồi nối; positional encoding bổ sung thông tin thứ tự; encoder-decoder gồm residual connection, layer norm và feed-forward. Không có recurrence/convolution.

**3. Dữ liệu & kết quả.** WMT 2014 EN–DE và EN–FR. Transformer đạt 28,4 BLEU EN–DE (hơn ensemble tốt nhất hơn 2 BLEU) và 41,0 BLEU EN–FR, huấn luyện 3,5 ngày trên 8 GPU; song song hóa tốt hơn và chi phí huấn luyện thấp hơn.

**4. Hạn chế.** Độ phức tạp bậc hai theo độ dài chuỗi; cần nhiều dữ liệu; positional encoding cố định; không thiết kế riêng cho chuỗi thời gian; không có cơ chế thời gian.

---

## [11] Yang et al. (2024) — TimeRAG: Boosting LLM Time Series Forecasting via Retrieval-Augmented Generation

**Trích dẫn:** S. Yang, D. Wang, H. Zheng, and R. Jin, "TimeRAG: Boosting LLM Time Series Forecasting via Retrieval-Augmented Generation," arXiv:2412.16643, 2024; ICASSP 2025.

**1. Bài toán & động lực.** Các LLM dự báo chuỗi thời gian cần huấn luyện nhiều và khó chuyển miền. TimeRAG dùng RAG để bổ sung ngữ cảnh lịch sử mà không huấn luyện lại LLM.

**2. Phương pháp.** Xây cơ sở tri thức từ tập train bằng K-means: mỗi cụm lấy các chuỗi đại diện. Với truy vấn, dùng DTW tìm top-5 chuỗi tương tự; chuỗi truy vấn và chuỗi truy xuất được viết thành prompt văn bản, đưa qua lớp reprogramming (theo Time-LLM) vào Llama3 đóng băng. Không cập nhật tham số LLM.

**3. Dữ liệu & kết quả.** M4 (6 tần suất: yearly, quarterly, monthly, weekly, daily, hourly); metric SMAPE, MASE, OWA. TimeRAG cải thiện trung bình 2,97% và tối đa 13,12% so với mô hình gốc; vượt nhiều baseline (iTransformer, FEDformer, Autoformer, Informer, Time-LLM, DLinear, TSMixer...).

**4. Hạn chế.** Chất lượng phụ thuộc K-means/DTW và top-K; prompt dài; chi phí inference LLM; M4 chủ yếu univariate; không dùng tin tức; chưa chứng minh trên dữ liệu tài chính tần suất cao.

---

## [12] Xiao et al. (2025) — FinSrag: Retrieval-augmented LLMs for financial time series

**Trích dẫn:** M. Xiao et al., "Retrieval-augmented Large Language Models for Financial Time Series Forecasting," arXiv:2502.05878, 2025.

**1. Bài toán & động lực.** Retriever đa dụng (embedding, distance) không nắm được phụ thuộc thời gian và tín hiệu tài chính; không có ground truth cho retrieval. Cần retriever chuyên ngành, huấn luyện theo tín hiệu có ích cho dự báo.

**2. Phương pháp.** FinSrag gồm FinSeer (retriever) và StockLLM-1B-Instruct. Với mỗi query, lấy candidate pool từ lịch sử; StockLLM chấm điểm các candidate; dùng phản hồi này để chọn positive/negative; huấn luyện FinSeer bằng knowledge distillation (KL) và mục tiêu tương đồng:

$$
L_{KD}=KL\left(p_{\text{teacher}}\,\|\,p_{\text{student}}\right)
$$

Dữ liệu được làm giàu với 28 chỉ báo tài chính (34 tổng cộng), có temporal buffer để tránh rò rỉ.

**3. Dữ liệu & kết quả.** Nhiều bộ dữ liệu chứng khoán (high-volume stocks 2022–2023 và các bộ mở rộng); candidate pool từ đầu dataset đến ngày trước query. FinSeer vượt 5 retriever SOTA trên MTEB và các phương pháp distance-based; là phương pháp duy nhất cải thiện nhất quán accuracy của StockLLM; kết quả tốt trên cả 1B và 8B.

**4. Hạn chế.** Phụ thuộc phản hồi LLM; mô hình 1B/8B tốn tài nguyên; xây dựng dataset phức tạp; không có chi phí giao dịch; dự báo movement, không phải return; chưa chứng minh trên thị trường Việt Nam/nhỏ.

---

## [13] Dong, Fan & Peng (2024) — FNSPID: A Comprehensive Financial News Dataset in Time Series

**Trích dẫn:** Z. Dong, X. Fan, and Z. Peng, "FNSPID: A Comprehensive Financial News Dataset in Time Series," arXiv:2402.06698, 2024.

**1. Bài toán & động lực.** Thiếu bộ dữ liệu lớn kết hợp giá cổ phiếu, tin tức và cảm xúc; các bộ cũ nhỏ hoặc không căn chỉnh thời gian.

**2. Phương pháp.** Thu thập 29,7 triệu bản ghi giá và 15,7 triệu bản ghi tin cho 4.775 doanh nghiệp S&P 500 (1999–2023) từ 4 trang tin; căn chỉnh theo ticker/ngày; gắn điểm cảm xúc bằng ChatGPT; công bố quy trình cập nhật tái lập.

**3. Kết quả chính.** Quy mô và chất lượng dữ liệu cải thiện đáng kể độ chính xác dự báo; thêm điểm cảm xúc cải thiện khiêm tốn trên mô hình transformer; bộ dữ liệu công khai (GitHub) và có quy trình cập nhật.

**4. Hạn chế.** Phủ tin không đều giữa các mã; trùng lặp/syndication; căn chỉnh timestamp có thể lệch; cảm xúc do ChatGPT sinh, cần kiểm định; license/điều khoản sử dụng; survivorship (4.775 doanh nghiệp từng thuộc S&P 500, không phải 500 hiện tại); coverage thực tế khác 1999–2023.

---

## [14] Li (2025) — Retrieval-Augmented Forecasting with Tabular Time Series Data (RAF)

**Trích dẫn:** Z. Li, "Retrieval-Augmented Forecasting with Tabular Time Series Data," in *Proc. 4th Table Representation Language Workshop (ACL 2025)*, pp. 192–199, 2025.

**1. Bài toán & động lực.** Dự báo chuỗi thời gian dạng bảng thiếu cơ chế truy xuất lát bảng lịch sử tương tự; ba hạn chế: schema cứng, "temporal myopia" (chỉ nhìn cửa sổ gần), và pipeline retriever–forecaster tối ưu rời rạc.

**2. Phương pháp.** RAF gồm:

- **Schema-aware encoder**: mã hóa tên/kiểu/thống kê cột, có dynamic hashing để khớp cột đổi tên.
- **Retriever**: điểm relevance

$$
Score(X_t,X_{t'})=sim(E_\phi(X_t),E_\phi(X_{t'}))+\lambda\exp\left(-\frac{|t-t'|}{\tau}\right)
$$

với top-K=5, $\tau=12$ tháng, $\lambda=0.7$.

- **Forecaster**: Transformer với intra-table self-attention và cross-table attention trên bảng truy xuất, có temporal decay trong attention.
- **End-to-end**: huấn luyện retriever bằng Gumbel-Softmax với loss dự báo + retrieval + schema.

**3. Dữ liệu & kết quả.** FRED-MD (107 chỉ báo vĩ mô tháng, 1959–2023), Yahoo Finance volatility (S&P 500, 2010–2023, kèm 10-K), WorldBank (50+ năm, schema đổi). sMAPE 7,2/11,4/15,3 (1/6/12 tháng) so với TFT 9,8/14,2/19,5; directional accuracy 65,4/63,1/62,8% (tech/energy/healthcare); schema shift chỉ +3,2% sMAPE; crisis DA 61,7% vs TFT 55,1%; ablation bỏ retrieval 14,6, bỏ decay 12,9, bỏ hashing 13,1 (full 11,4); 1,8 vs 1,2 giờ/epoch.

**4. Hạn chế.** Bài workshop 8 trang, một tác giả; không có text encoder dù Yahoo có 10-K; không kiểm soát point-in-time/rò rỉ; không có chi phí giao dịch; số liệu nội bộ có lỗi (Bảng 1 và 3 trùng; 19,1% vs 26,5% cho cùng so sánh); directional accuracy 65,4% không so trực tiếp được với dự báo return ngày.

---
