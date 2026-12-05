---
created_at: 2026-11-21T20:31:32+07:00
modified_at: 2026-12-04T15:00:21+07:00
---
# CHƯƠNG 1. GIỚI THIỆU

## 1.1. Bối cảnh nghiên cứu

### 1.1.1. Vai trò của dự báo thị trường chứng khoán

Thị trường chứng khoán là một thành phần quan trọng của hệ thống tài chính, đóng vai trò kết nối các chủ thể có nhu cầu huy động vốn với những nhà đầu tư có nguồn vốn nhàn rỗi. Thông qua hoạt động giao dịch, thị trường phản ánh kỳ vọng của nhà đầu tư đối với triển vọng kinh doanh, tình hình kinh tế và các sự kiện có khả năng ảnh hưởng đến giá trị doanh nghiệp.

Trong bối cảnh thị trường tài chính hiện đại, dữ liệu giao dịch được tạo ra liên tục với khối lượng lớn và chứa nhiều loại thông tin khác nhau, bao gồm giá mở cửa (Open), giá cao nhất (High), giá thấp nhất (Low), giá đóng cửa (Close) và khối lượng giao dịch (Volume). Những dữ liệu này hình thành các chuỗi thời gian tài chính (Financial Time Series), có thể được khai thác để phân tích xu hướng và xây dựng các mô hình dự báo.

Dự báo giá cổ phiếu là bài toán ước lượng giá trị hoặc mức biến động của một tài sản tài chính tại một thời điểm trong tương lai dựa trên những thông tin có sẵn ở thời điểm hiện tại. Kết quả dự báo có thể hỗ trợ nhà đầu tư trong việc đánh giá rủi ro, xây dựng chiến lược giao dịch và phân bổ danh mục đầu tư.

Tuy nhiên, dự báo thị trường chứng khoán là một bài toán phức tạp do đặc điểm phi tuyến (Non-linearity), tính biến động cao (Volatility), sự thay đổi theo thời gian của các mối quan hệ thống kê (Non-stationarity) và mức độ nhạy cảm của thị trường trước những thông tin mới.

Đặc biệt, giá cổ phiếu không chỉ chịu ảnh hưởng từ lịch sử giao dịch mà còn phản ánh kỳ vọng của nhà đầu tư đối với các sự kiện kinh tế, chính sách tiền tệ, kết quả kinh doanh và thông tin liên quan đến doanh nghiệp.

Do đó, việc phát triển các phương pháp dự báo có khả năng khai thác đồng thời dữ liệu giao dịch và thông tin tài chính bên ngoài là một hướng nghiên cứu có ý nghĩa.

### 1.1.2. Phương pháp học máy và học sâu trong dự báo chứng khoán

Các phương pháp dự báo chứng khoán đã phát triển từ những mô hình thống kê truyền thống sang các phương pháp học máy và học sâu

Những phương pháp thống kê như Autoregressive Integrated Moving Average (ARIMA) được sử dụng để mô hình hóa các mối quan hệ tuyến tính và cấu trúc phụ thuộc theo thời gian trong dữ liệu. Tuy nhiên, khả năng biểu diễn các quan hệ phi tuyến phức tạp của những phương pháp này còn hạn chế.

Các thuật toán học máy như Support Vector Regression (SVR), Random Forest và Extreme Gradient Boosting (XGBoost) mở rộng khả năng mô hình hóa thông qua việc học các quan hệ phi tuyến giữa những đặc trưng đầu vào và biến mục tiêu Trong khi đó, các mô hình học sâu có khả năng tự động học biểu diễn đặc trưng từ dữ liệu và khai thác những mối quan hệ phức tạp hơn.

Một trong những kiến trúc được nghiên cứu rộng rãi trong lĩnh vực dự báo chuỗi thời gian là Long Short-Term Memory (LSTM), được giới thiệu bởi Hochreiter và Schmidhuber [4].

LSTM là một biến thể của Recurrent Neural Network (RNN), được thiết kế để xử lý vấn đề suy giảm gradient trong quá trình huấn luyện các mạng hồi quy có chuỗi đầu vào dài. Thông qua cơ chế cổng (Gating Mechanism) và trạng thái bộ nhớ (Cell State), LSTM có khả năng duy trì và cập nhật thông tin theo thời gian.

Trong nghiên cứu của Fischer và Krauss [5], kiến trúc LSTM được ứng dụng vào việc dự báo biến động giá cổ phiếu thuộc chỉ số S&P 500. Nghiên cứu này cung cấp một cơ sở thực nghiệm quan trọng cho việc sử dụng mạng LSTM trong các bài toán phân tích và dự báo thị trường chứng khoán.

Tuy nhiên, các mô hình LSTM truyền thống chủ yếu khai thác những đặc trưng được biểu diễn dưới dạng số. Những thông tin có giá trị được trình bày trong tin tức tài chính, báo cáo kết quả kinh doanh và các hồ sơ công bố của doanh nghiệp thường không được tích hợp trực tiếp vào biểu diễn đầu vào của mô hình Đây là một hạn chế đáng quan tâm khi thông tin tài chính bên ngoài có thể cung cấp ngữ cảnh giúp giải thích những biến động của thị trường.

### 1.1.3. Vai trò của thông tin tài chính trong dự báo chứng khoán

Ngoài dữ liệu giao dịch, thị trường chứng khoán còn chịu ảnh hưởng từ các nguồn thông tin phi cấu trúc (Unstructured Data), đặc biệt là tin tức tài chính. Trong phạm vi nghiên cứu này, tin tức tài chính là nguồn thông tin bên ngoài chính được khai thác.

**Tin tức tài chính (Financial News)**

Tin tức tài chính phản ánh những sự kiện có khả năng ảnh hưởng đến kỳ vọng của nhà đầu tư và diễn biến thị trường, chẳng hạn:

- Thông tin về tình hình kinh doanh của doanh nghiệp.
- Thông báo về sản phẩm và dịch vụ mới.
- Hoạt động mua bán và sáp nhập.
- Thay đổi trong chính sách kinh tế.
- Các sự kiện địa chính trị.
- Thông tin liên quan đến ngành và đối thủ cạnh tranh.

Tetlock [3] đã nghiên cứu mối quan hệ giữa nội dung truyền thông tài chính và hoạt động thị trường chứng khoán, qua đó cho thấy thông tin và sắc thái ngôn ngữ trong tin tức có thể mang giá trị thông tin đối với diễn biến thị trường. Tin tức tài chính không chỉ cung cấp thông tin về sự kiện mà còn thể hiện sắc thái cảm xúc hoặc quan điểm của nguồn thông tin. Vì vậy, các kỹ thuật xử lý ngôn ngữ tự nhiên (Natural Language Processing – NLP) có thể được sử dụng để trích xuất đặc trưng ngữ nghĩa và cảm xúc từ các văn bản này.

### 1.1.4. Tiềm năng của Retrieval-Augmented Generation trong phân tích tài chính

Retrieval-Augmented Generation (RAG) là một phương pháp kết hợp giữa hệ thống truy xuất thông tin (Information Retrieval) và mô hình sinh ngôn ngữ (Language Generation). Phương pháp RAG được Lewis và cộng sự [7] giới thiệu nhằm kết hợp kiến thức được lưu trữ trong một nguồn dữ liệu bên ngoài với khả năng xử lý ngôn ngữ của mô hình ngôn ngữ.

Một hệ thống RAG cơ bản gồm hai thành phần chính:

1. **Retriever:** Tìm kiếm và truy xuất các tài liệu liên quan đến truy vấn từ cơ sở tri thức bên ngoài.
2. **Generator:** Sử dụng thông tin truy xuất được kết hợp với truy vấn để tạo ra kết quả đầu ra.

Trong bối cảnh phân tích tài chính, RAG có tiềm năng hỗ trợ việc khai thác một lượng lớn tin tức và tài liệu tài chính lịch sử. Thay vì đưa toàn bộ tài liệu vào mô hình, hệ thống có thể truy xuất một tập hợp tài liệu liên quan đến doanh nghiệp và thời điểm dự báo cụ thể. Ví dụ, khi dự báo cổ phiếu Apple cho ngày giao dịch tiếp theo, hệ thống có thể truy xuất những bài báo liên quan đến Apple được công khai trước thời điểm dự báo.

Tuy nhiên, cần phân biệt hai cách ứng dụng RAG:

- **Generative RAG:** Sử dụng tài liệu truy xuất được để hỗ trợ mô hình sinh ngôn ngữ tạo câu trả lời hoặc dự báo.
- **Representation-based RAG:** Sử dụng tài liệu truy xuất được để tạo biểu diễn đặc trưng, sau đó kết hợp với mô hình dự báo.

Nghiên cứu này định hướng theo cách tiếp cận thứ hai. Thông tin được truy xuất không nhất thiết phải được chuyển thành một câu trả lời bằng ngôn ngữ tự nhiên. Thay vào đó, các tài liệu tài chính được mã hóa thành vector biểu diễn để tích hợp vào kiến trúc LSTM. Cách tiếp cận này nhằm khai thác giá trị ngữ cảnh của RAG mà vẫn duy trì một mô hình dự báo định lượng có thể đánh giá bằng các chỉ số hồi quy và phân loại.

### 1.1.5. Định hướng kết hợp LSTM và RAG

Từ những phân tích trên, có thể nhận thấy dữ liệu thị trường và thông tin tài chính bên ngoài thể hiện hai khía cạnh khác nhau của hoạt động chứng khoán. Dữ liệu giao dịch lịch sử phản ánh diễn biến định lượng của thị trường, trong khi tin tức tài chính cung cấp thông tin ngữ nghĩa về những sự kiện có khả năng ảnh hưởng đến giá cổ phiếu. LSTM có khả năng học các quan hệ phụ thuộc theo thời gian từ dữ liệu số. Trong khi đó, RAG cho phép truy xuất những tài liệu tài chính có liên quan tại thời điểm dự báo. Việc kết hợp hai phương pháp này tạo ra một hướng tiếp cận đa phương thức (Multimodal Learning), trong đó thông tin thị trường và thông tin văn bản được xử lý bằng những nhánh riêng biệt trước khi hợp nhất.

Trên cơ sở đó, nghiên cứu đề xuất mô hình **Retrieval-Augmented Dual-Task LSTM (RA-DT-LSTM)**. Mô hình dự kiến gồm các thành phần:

1. Numerical Market Encoder sử dụng BiLSTM để học biểu diễn từ dữ liệu giao dịch lịch sử.
2. Financial Retrieval Module để truy xuất tin tức tài chính từ nguồn dữ liệu bên ngoài.
3. Financial Text Encoder sử dụng FinBERT [8] để mã hóa thông tin văn bản.
4. Cross-Attention [10] and Gated Fusion để tích hợp biểu diễn số và văn bản.
5. Dual-Task Prediction Head để thực hiện đồng thời dự báo lợi suất và xu hướng biến động giá.

Điểm định hướng của nghiên cứu là đưa thông tin tài chính được truy xuất vào quá trình hình thành dự báo, thay vì chỉ sử dụng RAG để giải thích kết quả sau khi mô hình đã dự báo giá cổ phiếu.

## 1.2. Phát biểu bài toán

Mặc dù các phương pháp học sâu đã đạt được những tiến bộ đáng kể trong dự báo chuỗi thời gian tài chính, việc xây dựng mô hình có khả năng khai thác đồng thời dữ liệu giao dịch và thông tin tài chính phi cấu trúc vẫn đặt ra nhiều thách thức. Trong phạm vi nghiên cứu này, vấn đề được phân tích từ ba khía cạnh chính.

### 1.2.1. Hạn chế của mô hình dự báo chỉ sử dụng dữ liệu số

Các mô hình dự báo chuỗi thời gian truyền thống thường sử dụng dữ liệu lịch sử như giá mở cửa, giá đóng cửa, giá cao nhất, giá thấp nhất và khối lượng giao dịch để xây dựng biểu diễn đầu vào. Đối với mô hình LSTM, dữ liệu được tổ chức thành các chuỗi thời gian liên tiếp để mô hình học những mối quan hệ phụ thuộc giữa các thời điểm. Tuy nhiên, cách tiếp cận này có một hạn chế: thông tin đầu vào chủ yếu phản ánh những gì đã thể hiện trong dữ liệu giao dịch. Ví dụ, giả sử một công ty công bố kết quả kinh doanh vượt kỳ vọng sau giờ đóng cửa của thị trường. Thông tin này có thể ảnh hưởng đến kỳ vọng của nhà đầu tư và giá cổ phiếu trong phiên giao dịch tiếp theo. Tuy nhiên, nếu mô hình chỉ sử dụng dữ liệu giá lịch sử trước thời điểm công bố, nó không thể trực tiếp khai thác nội dung của báo cáo kinh doanh đó. Điều này không có nghĩa là dữ liệu giá không phản ánh thông tin thị trường. Thay vào đó, vấn đề nằm ở khả năng khai thác thông tin mới trước khi tác động của chúng được thể hiện đầy đủ trong dữ liệu giao dịch. Do đó, cần nghiên cứu phương pháp bổ sung thông tin tài chính bên ngoài vào quá trình xây dựng biểu diễn đầu vào của mô hình dự báo.

### 1.2.2. Khó khăn trong khai thác thông tin tài chính phi cấu trúc

Tin tức tài chính chứa nhiều thông tin có giá trị đối với việc phân tích thị trường. Tuy nhiên, các nguồn thông tin này tồn tại dưới dạng văn bản với độ dài, cấu trúc và mức độ liên quan khác nhau. Một số vấn đề cần giải quyết bao gồm:

- **Khối lượng dữ liệu lớn:** Một doanh nghiệp có thể xuất hiện trong hàng nghìn bài báo và tài liệu công bố.
- **Tính không đồng nhất:** Các nguồn tin tức có cấu trúc, ngôn ngữ và mục đích khác nhau.
- **Mức độ liên quan:** Không phải tài liệu nào đề cập đến một doanh nghiệp cũng có ảnh hưởng đến giá cổ phiếu.
- **Tính thời gian:** Một tài liệu chỉ có thể được sử dụng nếu nó đã được công khai tại thời điểm dự báo.
- **Thông tin trùng lặp:** Nhiều nguồn tin có thể đăng lại cùng một sự kiện.
- **Tính ngữ nghĩa:** Một sự kiện tài chính có thể được diễn đạt bằng nhiều cách khác nhau, khiến việc tìm kiếm bằng từ khóa đơn thuần chưa chắc đạt hiệu quả cao.

Nếu đưa toàn bộ văn bản vào mô hình mà không có cơ chế lựa chọn, hệ thống có thể phải xử lý nhiều thông tin không cần thiết.

Vì vậy, nghiên cứu cần một cơ chế truy xuất có khả năng lựa chọn những tài liệu liên quan đến doanh nghiệp và thời điểm dự báo cụ thể.

### 1.2.3. Thách thức trong tích hợp dữ liệu số và dữ liệu văn bản

Một vấn đề quan trọng khác là sự khác biệt về bản chất giữa dữ liệu thị trường và dữ liệu văn bản. Dữ liệu thị trường được biểu diễn dưới dạng các vector số có cấu trúc thời gian:

$$
X_t \in \mathbb{R}^{L\times d}
$$

Trong đó:

- $L$: Độ dài chuỗi thời gian đầu vào.
- $d$: Số lượng đặc trưng số.
- $X_t$: Ma trận đặc trưng thị trường tại thời điểm dự báo $t$.

Ngược lại, dữ liệu văn bản được biểu diễn thông qua các tài liệu và đoạn văn bản có nội dung ngữ nghĩa. Sau quá trình mã hóa, mỗi tài liệu có thể được chuyển thành một vector đặc trưng:

$$
E_t=\{e_1,e_2,\ldots,e_K\}
$$

Trong đó:

- $K$: Số lượng tài liệu được truy xuất.
- $e_i$: Vector biểu diễn của tài liệu thứ $i$.

Hai loại dữ liệu này có không gian biểu diễn khác nhau. Vì vậy, việc kết hợp chúng không đơn giản chỉ là nối các dữ liệu đầu vào với nhau. Cần nghiên cứu một cơ chế hợp nhất đặc trưng có khả năng khai thác mối quan hệ giữa trạng thái thị trường và nội dung của những tài liệu tài chính được truy xuất.

### 1.2.4. Giải pháp đề xuất

Từ ba vấn đề trên, nghiên cứu đề xuất xây dựng một mô hình dự báo chứng khoán kết hợp giữa:

1. Mô hình LSTM để học các đặc trưng thời gian từ dữ liệu giao dịch lịch sử.
2. Hệ thống truy xuất tài chính để lựa chọn tin tức có liên quan.
3. Mô hình FinBERT [8] để mã hóa thông tin văn bản thành các vector ngữ nghĩa.
4. Cơ chế Cross-Attention [10] và Gated Fusion để hợp nhất thông tin số và văn bản.
5. Hai nhánh dự báo nhằm ước lượng lợi suất và phân loại xu hướng biến động giá cổ phiếu.

Bài toán được định nghĩa như sau:

Cho một tập dữ liệu lịch sử của cổ phiếu và tập hợp tài liệu tài chính được công bố trước thời điểm dự báo $t$, mô hình cần học một hàm dự báo:

$$
f_\theta(X_t,D_t)= (\hat r_{t+1},\hat y_{t+1})
$$

Trong đó:

- $X_t$: Dữ liệu giao dịch lịch sử.
- $D_t$: Tập tài liệu tài chính được truy xuất.
- $\theta$: Các tham số của mô hình.
- $\hat r_{t+1}$: Lợi suất dự báo cho ngày giao dịch tiếp theo.
- $\hat y_{t+1}$: Xác suất dự báo giá tăng trong ngày giao dịch tiếp theo.

Lợi suất thực tế được xác định bằng log return:

$$
r_{t+1}= \ln\left(\frac{P_{t+1}}{P_t}\right)
$$

Trong đó $P_t$ là giá đóng cửa tại ngày $t$. Giá đóng cửa dự báo được khôi phục từ lợi suất dự báo:

$$
\hat P_{t+1}=P_t\exp(\hat r_{t+1})
$$

Nhãn phân loại xu hướng được xác định:

$$
y_{t+1}= \begin{cases} 1 & \text{nếu } r_{t+1}>0\\ 0 & \text{nếu } r_{t+1}\leq 0 \end{cases}
$$

Như vậy, nghiên cứu không chỉ tập trung vào việc dự báo một giá trị số mà còn đánh giá khả năng xác định hướng biến động của cổ phiếu.

## 1.3. Mục tiêu nghiên cứu

### 1.3.1. Mục tiêu tổng quát

Mục tiêu tổng quát của nghiên cứu là đề xuất và đánh giá một kiến trúc học sâu kết hợp giữa LSTM và cơ chế truy xuất thông tin tài chính nhằm nâng cao khả năng dự báo chứng khoán Mỹ trong ngắn hạn. Mô hình hướng đến việc khai thác đồng thời dữ liệu giao dịch lịch sử và tin tức tài chính để xây dựng biểu diễn đầu vào đa phương thức. Trên cơ sở đó, nghiên cứu xây dựng mô hình RA-DT-LSTM thực hiện đồng thời hai nhiệm vụ: dự báo lợi suất cổ phiếu ngày giao dịch tiếp theo và phân loại xu hướng tăng hoặc giảm.

### 1.3.2. Các mục tiêu cụ thể

**Mục tiêu 1 – Xây dựng tập dữ liệu đa nguồn**

Thu thập và tích hợp các nguồn dữ liệu phục vụ dự báo chứng khoán Mỹ, bao gồm:

- Dữ liệu giá và khối lượng giao dịch.
- Tin tức tài chính liên quan đến các doanh nghiệp.

Thực hiện tiền xử lý, đồng bộ thời gian và xây dựng tập dữ liệu phù hợp cho bài toán dự báo.

**Mục tiêu 2 – Xây dựng mô hình LSTM dự báo**

Nghiên cứu và triển khai kiến trúc LSTM/BiLSTM để học các đặc trưng thời gian từ dữ liệu giao dịch. Khảo sát ảnh hưởng của độ dài chuỗi đầu vào, số tầng mạng, số đơn vị ẩn và các tham số huấn luyện đến kết quả dự báo.

**Mục tiêu 3 – Phát triển hệ thống truy xuất thông tin tài chính**

Xây dựng cơ sở tri thức từ tin tức tài chính. Nghiên cứu kết hợp truy xuất từ khóa và truy xuất ngữ nghĩa để lựa chọn các tài liệu phù hợp với từng thời điểm dự báo.

**Mục tiêu 4 – Tích hợp thông tin tài chính vào mô hình dự báo**

Sử dụng FinBERT [8] để mã hóa văn bản tài chính. Nghiên cứu cơ chế Cross-Attention [10] và Gated Fusion nhằm kết hợp biểu diễn từ nhánh LSTM và nhánh truy xuất tài liệu.

**Mục tiêu 5 – Phát triển cơ chế dự báo đa nhiệm**

Xây dựng hai nhánh đầu ra:

- Regression Head: Dự báo lợi suất ngày tiếp theo.
- Classification Head: Dự báo xu hướng tăng hoặc giảm.

Sử dụng hàm mất mát kết hợp để huấn luyện mô hình.

**Mục tiêu 6 – Đánh giá và phân tích hiệu quả**

So sánh mô hình đề xuất với các mô hình cơ sở, thực hiện thí nghiệm loại bỏ thành phần (Ablation Study) và phân tích độ nhạy của hệ thống truy xuất. Đánh giá mô hình bằng các chỉ số hồi quy, phân loại và hiệu quả giao dịch mô phỏng.

## 1.4. Câu hỏi nghiên cứu

Nghiên cứu được định hướng bởi năm câu hỏi chính.

| Mã | Câu hỏi nghiên cứu                                                                                                                      | Nội dung cần kiểm chứng                                 |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| RQ1 | Việc tích hợp RAG có cải thiện hiệu quả dự báo của LSTM so với mô hình chỉ sử dụng dữ liệu số không?                   | Đóng góp của thông tin truy xuất                      |
| RQ2 | Việc Truy xuất hỗn hợp (BM25 + Dense) có mang lại hiệu quả tốt hơn so với chỉ sử dụng một phương pháp truy xuất không?  | Giá trị của Truy xuất hỗn hợp                         |
| RQ3 | Cross-Attention kết hợp Gated Fusion có hiệu quả hơn Feature Concatenation trong việc hợp nhất dữ liệu số và văn bản không? | Hiệu quả của cơ chế hợp nhất                         |
| RQ4 | Mô hình đa nhiệm có thể cải thiện khả năng dự báo đồng thời lợi suất và xu hướng biến động giá không?              | Đóng góp của Multi-Task Learning                        |
| RQ5 | Hiệu quả của thông tin truy xuất có thay đổi theo điều kiện thị trường và mức độ biến động không?                     | Khả năng thích ứng với các trạng thái thị trường |

Các câu hỏi trên sẽ được chuyển thành những thí nghiệm cụ thể trong Chương 6. Đặc biệt, RQ1–RQ3 là những câu hỏi quan trọng nhất để chứng minh giá trị của kiến trúc đề xuất, trong khi RQ4–RQ5 giúp mở rộng đánh giá về khả năng ứng dụng của mô hình.

### 1.4.1. Giả thuyết nghiên cứu

Từ các câu hỏi nghiên cứu, có thể xây dựng những giả thuyết ban đầu:

| Giả thuyết | Nội dung                                                                                                                          |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| H1           | Mô hình LSTM kết hợp thông tin truy xuất đạt kết quả dự báo tốt hơn LSTM chỉ sử dụng dữ liệu số.               |
| H2           | Truy xuất hỗn hợp mang lại hiệu quả tốt hơn so với chỉ sử dụng một phương pháp truy xuất.                         |
| H3           | Cross-Attention và Gated Fusion cải thiện khả năng tích hợp thông tin so với Feature Concatenation.                       |
| H4           | Học đa nhiệm cải thiện khả năng phân loại xu hướng mà không làm suy giảm đáng kể hiệu quả dự báo lợi suất. |
| H5           | Giá trị của thông tin truy xuất khác nhau giữa các trạng thái thị trường.                                             |

Các giả thuyết này là những nhận định cần kiểm chứng bằng thực nghiệm. Không được trình bày chúng như những kết luận đã được chứng minh.

## 1.5. Phạm vi nghiên cứu

Để đảm bảo tính khả thi và tập trung vào mục tiêu nghiên cứu, phạm vi của đề tài được giới hạn theo các khía cạnh về thị trường, dữ liệu, thời gian dự báo, phương pháp và đánh giá.

### 1.5.1. Phạm vi thị trường

Nghiên cứu tập trung vào thị trường chứng khoán Hoa Kỳ (US Stock Market). Đây là thị trường có nhiều nguồn dữ liệu tài chính và tin tức có thể khai thác. Các doanh nghiệp được lựa chọn từ những công ty niêm yết tại Hoa Kỳ. Tập hợp cổ phiếu cụ thể sẽ được xác định dựa trên khả năng thu thập dữ liệu, tính đầy đủ của lịch sử giao dịch và mức độ sẵn có của thông tin tài chính.

### 1.5.2. Phạm vi dữ liệu

Nghiên cứu sử dụng hai nhóm dữ liệu chính.

**a. Dữ liệu định lượng**

Dữ liệu giao dịch lịch sử bao gồm:

| Đặc trưng | Ký hiệu | Mô tả                  |
| ------------ | --------- | ------------------------ |
| Open         | $O_t$   | Giá mở cửa            |
| High         | $H_t$   | Giá cao nhất           |
| Low          | $L_t$   | Giá thấp nhất         |
| Close        | $C_t$   | Giá đóng cửa         |
| Volume       | $V_t$   | Khối lượng giao dịch |

Ngoài các cột giá và khối lượng thô, nghiên cứu sử dụng 8 đặc trưng được tính toán từ dữ liệu lịch sử:

- Lợi suất logarit hằng ngày (logret).
- Relative Strength Index 14 phiên (RSI).
- Moving Average Convergence Divergence chuẩn hóa theo giá (MACD).
- Tỷ lệ giá so với SMA10 (sma10_ratio).
- Tỷ lệ giá so với SMA20 (sma20_ratio).
- Độ biến động lịch sử 20 phiên (vol20).
- Thay đổi khối lượng giao dịch theo logarit (vol_change).
- Z-score khối lượng giao dịch 20 phiên (volume_z20).

Các cột OHLCV là dữ liệu thô dùng để tính các đặc trưng trên.

**b. Dữ liệu tài chính phi cấu trúc**

Bao gồm tin tức tài chính từ bộ dữ liệu FNSPID [13]:

| Nguồn         | Dữ liệu                                                 | Mục đích                                       |
| -------------- | --------------------------------------------------------- | ------------------------------------------------- |
| Financial News | Tin tức liên quan đến doanh nghiệp và thị trường | Khai thác sự kiện và thông tin thị trường |

### 1.5.3. Phạm vi thời gian dự báo

Nghiên cứu tập trung vào dự báo ngắn hạn với khoảng dự báo:

$$
H=1
$$

Trong đó $H$ là số phiên giao dịch tương lai cần dự báo. Cụ thể, tại thời điểm $t$, mô hình sử dụng dữ liệu lịch sử và thông tin tài chính đã có sẵn để dự báo giá đóng cửa của phiên giao dịch tiếp theo $t+1$.

$$
\hat C_{t+1}=f_\theta(X_t,D_t)
$$

Mô hình đồng thời dự báo:

- Giá đóng cửa ngày tiếp theo (thông qua dự báo lợi suất).
- Hướng biến động giá ngày tiếp theo (tăng hoặc giảm).

Nghiên cứu không tập trung vào dự báo giá trong ngày (Intraday Forecasting), dự báo dài hạn hoặc xây dựng chiến lược giao dịch tần suất cao.

### 1.5.4. Phạm vi phương pháp

Nghiên cứu tập trung vào các phương pháp sau:

| Thành phần          | Phương pháp                      |
| --------------------- | ----------------------------------- |
| Numerical forecasting | LSTM / BiLSTM                       |
| Financial retrieval   | BM25 + Dense Retrieval              |
| Text representation   | FinBERT [8]                         |
| Feature fusion        | Cross-Attention [10] + Gated Fusion |
| Prediction            | Regression + Classification         |
| Optimization          | Joint Multi-Task Learning           |

Các phương pháp thống kê và học máy truyền thống như ARIMA và XGBoost được sử dụng làm mô hình đối chứng. Các kiến trúc nâng cao khác có thể được xem xét trong phần mở rộng nhưng không thuộc trọng tâm của kiến trúc đề xuất ban đầu.

### 1.5.5. Phạm vi đánh giá

Hiệu quả của mô hình được đánh giá trên hai khía cạnh:

**1. Đánh giá dự báo hồi quy**

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Mean Absolute Percentage Error (MAPE).

**2. Đánh giá dự báo phân loại**

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Matthews Correlation Coefficient (MCC).

### 1.5.6. Các vấn đề nằm ngoài phạm vi nghiên cứu

Để tránh mở rộng đề tài quá mức, nghiên cứu không tập trung vào:

- Khai thác hồ sơ công bố doanh nghiệp từ SEC EDGAR (10-K, 10-Q, 8-K); nghiên cứu chỉ sử dụng tin tức tài chính làm nguồn thông tin bên ngoài.
- Dự báo biến động giá theo từng giây hoặc từng phút.
- Xây dựng mô hình ngôn ngữ lớn từ đầu.
- Huấn luyện lại toàn bộ FinBERT [8] từ dữ liệu thô.
- Phân tích toàn diện các yếu tố kinh tế vĩ mô và chính sách tiền tệ.
- Dự báo đồng thời tất cả các loại tài sản tài chính.

## 1.6. Đóng góp dự kiến của nghiên cứu

Nghiên cứu hướng đến ba nhóm đóng góp chính: kiến trúc mô hình, phương pháp tích hợp dữ liệu và đánh giá thực nghiệm.

### 1.6.1. Tích hợp cơ chế truy xuất tài chính vào mô hình dự báo LSTM

Đóng góp đầu tiên là đề xuất một kiến trúc kết hợp giữa mô hình học chuỗi thời gian và hệ thống truy xuất thông tin tài chính. Trong các mô hình LSTM truyền thống, biểu diễn đầu vào chủ yếu được xây dựng từ dữ liệu giao dịch lịch sử. Trong kiến trúc đề xuất, hệ thống truy xuất được sử dụng để tìm kiếm các tài liệu tài chính liên quan đến doanh nghiệp tại thời điểm dự báo. Các tài liệu sau đó được mã hóa thành những biểu diễn ngữ nghĩa và đưa vào quá trình hợp nhất đặc trưng. Điểm quan trọng của phương pháp là thông tin được truy xuất tham gia trực tiếp vào quá trình xây dựng biểu diễn dự báo, thay vì chỉ được sử dụng để tạo phần giải thích bằng văn bản sau khi mô hình đã đưa ra kết quả.

### 1.6.2. Khai thác tin tức tài chính qua truy xuất theo thời điểm

Đóng góp thứ hai là xây dựng hệ thống truy xuất tin tức tài chính theo thời điểm dự báo. Tin tức tài chính cung cấp thông tin về những sự kiện và diễn biến bên ngoài có thể ảnh hưởng đến doanh nghiệp. Nghiên cứu đề xuất xây dựng pipeline truy xuất nhận biết thời gian, sau đó tích hợp các biểu diễn văn bản vào mô hình dự báo. Đặc biệt, nghiên cứu sẽ kiểm chứng giá trị của truy xuất tin tức thông qua các thí nghiệm:

- Chỉ sử dụng dữ liệu thị trường.
- Dữ liệu thị trường kết hợp tin tức.
- So sánh các phương pháp truy xuất (BM25, Dense, Hybrid).
- Đánh giá ảnh hưởng của số lượng tài liệu top-k.

Thiết kế này cho phép phân tích đóng góp của truy xuất tin tức đối với dự báo.

### 1.6.3. Đề xuất cơ chế hợp nhất đặc trưng và dự báo đa nhiệm

Đóng góp thứ ba là nghiên cứu cơ chế tích hợp dữ liệu số và văn bản thông qua Cross-Attention [10] kết hợp Gated Fusion. Thay vì kết hợp hai nguồn dữ liệu bằng phép nối vector đơn giản, cơ chế đề xuất hướng đến việc học mối quan hệ giữa biểu diễn thị trường và biểu diễn thông tin tài chính được truy xuất. Ngoài ra, mô hình được thiết kế theo hướng Multi-Task Learning, với hai nhiệm vụ dự báo:

1. Regression: Ước lượng lợi suất cổ phiếu trong ngày giao dịch tiếp theo.
2. Classification: Ước lượng xác suất cổ phiếu tăng giá trong ngày giao dịch tiếp theo.

Việc sử dụng hai nhánh đầu ra chung một biểu diễn hợp nhất cho phép nghiên cứu mối quan hệ giữa dự báo giá trị liên tục và dự báo hướng biến động.

### 1.6.4. Đánh giá thực nghiệm

Bên cạnh kiến trúc đề xuất, nghiên cứu hướng đến xây dựng một quy trình đánh giá có khả năng xác định đóng góp của từng thành phần. Các nội dung đánh giá bao gồm:

- So sánh với những mô hình dự báo cơ sở.
- Phân tích đóng góp của RAG.
- Phân tích đóng góp của từng nguồn dữ liệu.
- So sánh các phương pháp hợp nhất đặc trưng.
- Đánh giá ảnh hưởng của số lượng tài liệu được truy xuất.

Các thí nghiệm được thiết kế theo nguyên tắc phân chia dữ liệu theo thời gian và kiểm soát rò rỉ thông tin tương lai.

## 1.7. Cấu trúc của báo cáo

Báo cáo được tổ chức thành bảy chương, mỗi chương đảm nhận một nội dung riêng trong quá trình nghiên cứu và phát triển mô hình.

| Chương | Nội dung                   | Mục đích                                                                             |
| -------- | --------------------------- | --------------------------------------------------------------------------------------- |
| 1        | Introduction                | Giới thiệu bối cảnh, vấn đề, mục tiêu, phạm vi và đóng góp                |
| 2        | Literature Review           | Trình bày nền tảng lý thuyết và các nghiên cứu liên quan                     |
| 3        | Research Methodology        | Mô tả dữ liệu, tiền xử lý, phương pháp truy xuất và thiết kế nghiên cứu |
| 4        | Proposed Model Architecture | Trình bày chi tiết kiến trúc RA-DT-LSTM                                            |
| 5        | System Implementation       | Mô tả môi trường và quá trình triển khai                                      |
| 6        | Experiments and Results     | Trình bày kết quả, so sánh, phân tích và thảo luận                            |
| 7        | Conclusion and Future Work  | Tổng kết nghiên cứu, hạn chế và hướng phát triển                             |

Cụ thể:

- **Chương 1 – Giới thiệu:** Xác định vấn đề nghiên cứu và định hướng giải quyết thông qua mô hình RA-DT-LSTM.
- **Chương 2 – Tổng quan nghiên cứu:** Trình bày các kiến thức về dự báo chuỗi thời gian, LSTM, RAG, FinBERT, cơ chế Attention và những nghiên cứu liên quan.
- **Chương 3 – Phương pháp nghiên cứu:** Giải thích quá trình thu thập dữ liệu, xử lý dữ liệu, truy xuất tài liệu và thiết kế thực nghiệm.
- **Chương 4 – Kiến trúc mô hình đề xuất:** Trình bày chi tiết các thành phần của RA-DT-LSTM, bao gồm nhánh LSTM, nhánh RAG, cơ chế hợp nhất và hai nhánh dự báo.
- **Chương 5 – Triển khai hệ thống:** Mô tả quá trình hiện thực hóa mô hình bằng các công nghệ và thư viện được lựa chọn.
- **Chương 6 – Thực nghiệm và kết quả:** Đánh giá mô hình thông qua các thí nghiệm so sánh, loại bỏ thành phần và phân tích độ nhạy.
- **Chương 7 – Kết luận và hướng phát triển:** Tổng kết kết quả nghiên cứu và đề xuất các hướng cải tiến tiếp theo.

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ TỔNG QUAN NGHIÊN CỨU

## 2.1. Tổng quan về dự báo thị trường chứng khoán

### 2.1.1. Khái niệm dự báo thị trường chứng khoán

Dự báo thị trường chứng khoán là quá trình ước lượng xu hướng hoặc giá trị của thị trường trong tương lai dựa trên dữ liệu lịch sử và các nguồn thông tin có liên quan. Đây là một lĩnh vực nghiên cứu quan trọng trong kinh tế tài chính, bởi giá cổ phiếu chịu ảnh hưởng đồng thời từ nhiều yếu tố như kết quả hoạt động kinh doanh của doanh nghiệp, tâm lý nhà đầu tư, điều kiện kinh tế vĩ mô, thanh khoản thị trường và các sự kiện bất thường. Các phương pháp dự báo tài chính truyền thống chủ yếu dựa trên những mô hình thống kê nhằm mô tả sự phụ thuộc theo thời gian của dữ liệu. Một số phương pháp tiêu biểu bao gồm Autoregressive Integrated Moving Average (ARIMA), Exponential Smoothing và các mô hình kinh tế lượng khác. Những phương pháp này cung cấp nền tảng thống kê quan trọng nhưng có thể gặp hạn chế khi xử lý chuỗi thời gian tài chính có quan hệ phi tuyến, biến động phương sai và các đặc điểm thị trường thay đổi theo thời gian.

Sự phát triển của Machine Learning đã tạo ra những hướng tiếp cận mới cho bài toán dự báo tài chính. Các thuật toán như Support Vector Machine (SVM), Random Forest và Gradient Boosting có khả năng học các mối quan hệ giữa những chỉ báo tài chính và kết quả thị trường trong tương lai. Gần đây, các kiến trúc Deep Learning, đặc biệt là Recurrent Neural Network (RNN), Long Short-Term Memory (LSTM) và Transformer, được nghiên cứu rộng rãi trong lĩnh vực dự báo chuỗi thời gian tài chính.

Kumbure và cộng sự [1] đã thực hiện một nghiên cứu tổng quan về các kỹ thuật Machine Learning và tập dữ liệu được sử dụng trong dự báo thị trường chứng khoán. Nghiên cứu chỉ ra rằng các chỉ báo kỹ thuật như lợi suất (returns) và Relative Strength Index (RSI) là những biến đầu vào phổ biến. Đồng thời, các mô hình mạng nơ-ron và Support Vector Machine cũng được sử dụng rộng rãi trong lĩnh vực này. Tương tự, Sezer và cộng sự [2] đã thực hiện một nghiên cứu tổng quan có hệ thống về các phương pháp Deep Learning trong dự báo chuỗi thời gian tài chính, tập trung vào các công trình được công bố từ năm 2005 đến năm 2019. Kết quả cho thấy các kiến trúc mạng nơ-ron hồi quy, đặc biệt là LSTM và GRU, là những hướng tiếp cận quan trọng.

Tuy nhiên, dự báo thị trường chứng khoán vẫn là một bài toán phức tạp vì dữ liệu giá trong quá khứ không nhất thiết chứa đầy đủ thông tin liên quan đến biến động giá trong tương lai. Tin tức tài chính, thông báo doanh nghiệp, báo cáo công bố thông tin và các sự kiện kinh tế vĩ mô có thể cung cấp những thông tin chưa được phản ánh đầy đủ trong các chỉ báo thị trường truyền thống. Do đó, việc kết hợp dữ liệu thị trường có cấu trúc với thông tin tài chính bên ngoài là một hướng nghiên cứu đáng chú ý nhằm xây dựng các hệ thống dự báo toàn diện hơn.

### 2.1.2. Đặc điểm của chuỗi thời gian tài chính

Chuỗi thời gian tài chính có một số đặc điểm khác biệt so với nhiều loại dữ liệu chuỗi thời gian thông thường. Những đặc điểm này cần được xem xét khi thiết kế mô hình dự báo cổ phiếu.

**1. Tính không dừng**

Một chuỗi thời gian được xem là không dừng khi các đặc tính thống kê của nó, chẳng hạn như giá trị trung bình, phương sai hoặc hiệp phương sai, thay đổi theo thời gian. Ví dụ, giá cổ phiếu của một doanh nghiệp có thể tương đối ổn định trong một giai đoạn nhưng biến động mạnh trong giai đoạn khác. Giá cổ phiếu thường có tính không dừng, khiến việc mô hình hóa trực tiếp giá trị tuyệt đối trở nên khó khăn. Vì vậy, nhiều nghiên cứu sử dụng lợi suất hoặc các phép biến đổi dữ liệu thay thế. Lợi suất logarit giữa hai phiên giao dịch liên tiếp được xác định như sau:

$$
r_t=\ln\left(\frac{P_t}{P_{t-1}}\right)
$$

Trong đó:

- $r_t$: Lợi suất logarit tại thời điểm $t$.
- $P_t$: Giá đóng cửa tại thời điểm $t$.
- $P_{t-1}$: Giá đóng cửa của phiên trước đó.

Lợi suất logarit biểu diễn sự thay đổi giá theo tỷ lệ, thay vì giá trị tuyệt đối, và có những đặc tính thuận lợi khi phân tích chuỗi thời gian tài chính. Trong nghiên cứu này, lợi suất logarit ngày tiếp theo được lựa chọn làm biến mục tiêu chính cho bài toán hồi quy.

**2. Hiện tượng Volatility Clustering**

Thị trường tài chính thường xuất hiện những giai đoạn biến động mạnh liên tiếp, xen kẽ với những giai đoạn có mức biến động thấp. Hiện tượng này được gọi là Volatility Clustering. Một phương pháp phổ biến để đo lường biến động lịch sử là Rolling Volatility:

$$
\sigma_t = 
\sqrt{  
\frac{1}{W-1}  
\sum_{i=t-W+1}^{t}  
(r_i-\bar r_t)^2  
}
$$

Trong đó:

- $W$: Độ dài cửa sổ quan sát.
- $r_i$: Lợi suất tại thời điểm $i$.
- $\bar r_t$: Lợi suất trung bình trong cửa sổ.
- $\sigma_t$: Độ biến động lịch sử ước lượng.

Độ biến động là một yếu tố quan trọng vì mức độ hữu ích của thông tin tài chính có thể khác nhau giữa các trạng thái thị trường.

**3. Mối quan hệ phi tuyến**

Biến động giá cổ phiếu chịu ảnh hưởng từ nhiều yếu tố tương tác với nhau, thay vì chỉ phụ thuộc vào một mối quan hệ tuyến tính đơn giản. Ví dụ, tác động của một thông báo kết quả kinh doanh tiêu cực có thể phụ thuộc vào kỳ vọng của thị trường, kết quả kinh doanh trước đó, tình hình kinh tế và tâm lý nhà đầu tư. Các mô hình tuyến tính truyền thống có thể gặp khó khăn khi biểu diễn những mối quan hệ phức tạp này. Ngược lại, các kiến trúc Deep Learning có khả năng học những biểu diễn phi tuyến từ dữ liệu lịch sử.

**4. Sự nhạy cảm với thông tin bên ngoài**

Giá cổ phiếu có thể phản ứng với những thông tin không được thể hiện trực tiếp trong dữ liệu giá và khối lượng giao dịch lịch sử. Một số ví dụ bao gồm:

- Công bố kết quả kinh doanh.
- Thay đổi ban lãnh đạo doanh nghiệp.
- Quyết định từ cơ quan quản lý.
- Sáp nhập và mua lại doanh nghiệp.
- Công bố sản phẩm mới.
- Thông báo kinh tế vĩ mô.
- Sự kiện địa chính trị.

Tetlock [3] đã nghiên cứu mối quan hệ giữa tâm lý truyền thông và hành vi thị trường chứng khoán. Nghiên cứu cho thấy mức độ bi quan trong truyền thông có liên hệ với áp lực giảm giá cổ phiếu và hiện tượng đảo chiều giá sau đó. Kết quả này cung cấp cơ sở thực nghiệm cho việc nghiên cứu tin tức tài chính như một nguồn thông tin bổ sung trong dự báo chứng khoán.

### 2.1.3. Dự báo giá cổ phiếu và dự báo xu hướng

Bài toán dự báo chứng khoán có thể được xây dựng dưới dạng bài toán hồi quy hoặc phân loại.

**A. Hồi quy giá cổ phiếu (Stock Price Regression)**

Hồi quy nhằm ước lượng giá trị số của cổ phiếu trong tương lai. Mục tiêu dự báo có thể biểu diễn như sau:

$$
\hat P_{t+1}=f(X_t)
$$

Trong đó:

- $X_t$: Dữ liệu lịch sử có sẵn tại thời điểm $t$.
- $f$: Hàm dự báo của mô hình.
- $\hat P_{t+1}$: Giá đóng cửa dự đoán của phiên tiếp theo.

Tuy nhiên, dự báo giá tuyệt đối có thể gây khó khăn khi so sánh giữa các cổ phiếu vì mỗi cổ phiếu có thang giá khác nhau.

**B. Hồi quy lợi suất cổ phiếu (Stock Return Regression)**

Một phương pháp thay thế là dự báo lợi suất logarit của phiên tiếp theo:

$$
\hat r_{t+1}=f(X_t)
$$

Giá cổ phiếu dự đoán có thể được khôi phục bằng:

$$
\hat P_{t+1}=P_t\exp(\hat r_{t+1})
$$

Cách tiếp cận này được lựa chọn trong nghiên cứu đề xuất vì tập trung vào mức thay đổi tương đối của giá cổ phiếu thay vì giá trị tuyệt đối.

**C. Phân loại xu hướng cổ phiếu (Stock Movement Classification)**

Bài toán phân loại nhằm dự đoán cổ phiếu sẽ tăng hay giảm trong phiên tiếp theo.

Biến mục tiêu nhị phân được xác định:

$$
y_{t+1}=  
\begin{cases}  
1 & \text{nếu } r_{t+1}>0\\
0 & \text{nếu } r_{t+1}\leq 0  
\end{cases}
$$

Mô hình phân loại ước lượng:

$$
P(y_{t+1}=1\mid X_t)
$$

Trong đó, $\hat p_{t+1}$ biểu diễn xác suất ước lượng cổ phiếu tăng giá.

**D. Động lực xây dựng mô hình dự báo hai nhiệm vụ (Dual-Task Forecasting)**

Hồi quy và phân loại cung cấp hai góc nhìn khác nhau về biến động cổ phiếu trong tương lai. Hồi quy ước lượng mức độ thay đổi của lợi suất, trong khi phân loại ước lượng hướng biến động. Ví dụ, hai mô hình có thể đạt độ chính xác dự báo xu hướng tương đương nhưng có sai số ước lượng lợi suất rất khác nhau. Vì vậy, kiến trúc RA-DT-LSTM được đề xuất nhằm giải quyết đồng thời hai nhiệm vụ thông qua một biểu diễn đặc trưng dùng chung và hai đầu ra dự báo riêng biệt. Cách tiếp cận này được xây dựng dưới dạng Multi-task Learning và sẽ được đánh giá bằng thực nghiệm để xác định liệu việc học đồng thời hai nhiệm vụ có cải thiện hiệu quả dự báo hay không.

---

## 2.2. Deep Learning trong dự báo chuỗi thời gian tài chính

### 2.2.1. Mạng neural hồi quy (Recurrent Neural Networks)

Recurrent Neural Network (RNN) là kiến trúc mạng nơ-ron được thiết kế để xử lý dữ liệu tuần tự. Khác với mạng nơ-ron truyền thẳng (Feedforward Neural Network), vốn xử lý các quan sát đầu vào một cách độc lập, RNN duy trì một trạng thái ẩn để lưu giữ thông tin từ những thời điểm trước đó. Với đầu vào tuần tự $x_t$, trạng thái ẩn được tính như sau:

$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b_h)
$$

Trong đó:

- $x_t$: Đầu vào tại thời điểm $t$.
- $h_t$: Trạng thái ẩn tại thời điểm $t$.
- $h_{t-1}$: Trạng thái ẩn trước đó.
- $W_x,W_h$: Các ma trận trọng số có thể học.
- $b_h$: Vector hệ số chệch.

Trạng thái ẩn cung cấp biểu diễn của thông tin được tích lũy từ các quan sát trước đó. Trong dự báo cổ phiếu, RNN có thể xử lý chuỗi dữ liệu tài chính hằng ngày như giá đóng cửa, khối lượng giao dịch và các đặc trưng khác. Tuy nhiên, RNN truyền thống gặp khó khăn khi học các phụ thuộc dài hạn do hiện tượng tiêu biến gradient (Vanishing Gradient) và bùng nổ gradient (Exploding Gradient) trong quá trình lan truyền ngược qua thời gian. Những hạn chế này đặc biệt đáng chú ý khi xử lý các chuỗi tài chính có độ dài lớn.

### 2.2.2. Long Short-Term Memory

Long Short-Term Memory (LSTM) được Hochreiter và Schmidhuber [4] giới thiệu vào năm 1997 nhằm khắc phục những hạn chế của RNN trong việc học các phụ thuộc dài hạn. LSTM bổ sung một bộ nhớ trạng thái (Cell State) cùng với các cơ chế cổng (Gating Mechanisms) để điều khiển luồng thông tin trong mạng.

Ba cổng chính bao gồm:

1. Forget Gate – Cổng quên.
2. Input Gate – Cổng đầu vào.
3. Output Gate – Cổng đầu ra.

Những cổng này cho phép mạng quyết định thông tin nào cần được giữ lại, cập nhật hoặc đưa ra làm biểu diễn trạng thái hiện tại.

**A. Forget Gate – Cổng quên**

Forget Gate quyết định lượng thông tin từ trạng thái bộ nhớ trước đó cần được giữ lại.

$$
f_t=  
\sigma(W_f[h_{t-1},x_t]+b_f)
$$

Trong đó:

- $f_t$: Đầu ra của cổng quên.
- $\sigma$: Hàm kích hoạt Sigmoid.
- $W_f$: Ma trận trọng số của cổng quên.
- $b_f$: Hệ số chệch.

Giá trị đầu ra nằm trong khoảng từ 0 đến 1. Giá trị gần 0 thể hiện thông tin tương ứng nên được loại bỏ, trong khi giá trị gần 1 thể hiện thông tin nên được giữ lại.

**B. Input Gate – Cổng đầu vào**

Input Gate quyết định thông tin mới nào sẽ được bổ sung vào trạng thái bộ nhớ.

$$
i_t=  
\sigma(W_i[h_{t-1},x_t]+b_i)
$$

Trạng thái bộ nhớ ứng viên được tính:

$$
\tilde C_t=  
\tanh(W_C[h_{t-1},x_t]+b_C)
$$

Trong đó:

- $i_t$: Đầu ra của cổng đầu vào.
- $\tilde C_t$: Trạng thái bộ nhớ ứng viên.

**C. Cập nhật Cell State**

Trạng thái bộ nhớ được cập nhật dựa trên cổng quên và cổng đầu vào:

$$
C_t=  
f_t\odot C_{t-1}  
+  
i_t\odot\tilde C_t
$$

Trong đó:

- $C_t$: Trạng thái bộ nhớ mới.
- $C_{t-1}$: Trạng thái bộ nhớ trước đó.
- $\odot$: Phép nhân từng phần tử tương ứng.

Phép toán này cho phép LSTM duy trì những thông tin lịch sử quan trọng đồng thời bổ sung các quan sát mới.

**D. Output Gate – Cổng đầu ra**

Output Gate xác định thông tin nào từ Cell State sẽ được sử dụng để tạo biểu diễn ẩn hiện tại.

$$
o_t=  
\sigma(W_o[h_{t-1},x_t]+b_o)
$$

Trạng thái ẩn được tính:

$$
h_t=o_t\odot\tanh(C_t)
$$

Trạng thái ẩn sau đó được truyền đến các lớp tiếp theo hoặc thành phần dự báo.

**kiến trúc LSTM**

#temp

![gate_of_lstm](https://media.geeksforgeeks.org/wp-content/uploads/20250404172141987003/gate_of_lstm.webp "Click to enlarge")

**Ứng dụng trong dự báo cổ phiếu**

Trong nghiên cứu đề xuất, LSTM nhận đầu vào là chuỗi các quan sát tài chính lịch sử. Một chuỗi gồm $L$ phiên giao dịch được biểu diễn:

$$
X_t\in\mathbb{R}^{L\times d}
$$

Trong đó $L$ là độ dài cửa sổ quan sát và $d$ là số lượng đặc trưng số. Các đặc trưng có thể bao gồm giá, khối lượng, lợi suất và các đặc chưng như RSI, MACD, SMA. Việc lựa chọn, tính toán và chuẩn hóa bộ đặc trưng cụ thể được trình bày trong Chương 3.

Fischer và Krauss [5] đã nghiên cứu việc sử dụng LSTM để dự đoán xu hướng biến động của các cổ phiếu thuộc chỉ số S&P 500 dựa trên dữ liệu tài chính lịch sử. Nghiên cứu này cung cấp một ứng dụng thực tế quan trọng của học chuỗi tuần tự bằng LSTM trong thị trường cổ phiếu Mỹ. Tuy nhiên, khả năng sinh lợi từ chiến lược giao dịch trong nghiên cứu phụ thuộc vào giai đoạn đánh giá. Điều này cho thấy kết quả dự báo tốt trong quá khứ không đồng nghĩa với khả năng duy trì hiệu quả trong tương lai.

### 2.2.3. Bidirectional LSTM

Bidirectional Long Short-Term Memory (BiLSTM) mở rộng kiến trúc LSTM truyền thống bằng cách xử lý chuỗi đầu vào theo hai hướng. LSTM thông thường xử lý dữ liệu từ quan sát sớm nhất đến quan sát mới nhất. BiLSTM bổ sung hai nhánh xử lý:

- Forward LSTM: LSTM theo chiều thuận.
- Backward LSTM: LSTM theo chiều ngược.

Biểu diễn theo chiều thuận:

$$
\overrightarrow h_t=  
LSTM_f(x_t,\overrightarrow h_{t-1})
$$

Biểu diễn theo chiều ngược:

$$
\overleftarrow h_t=  
LSTM_b(x_t,\overleftarrow h_{t+1})
$$

Biểu diễn cuối cùng được tạo bằng cách nối hai trạng thái ẩn:

$$
\overrightarrow h_t;\overleftarrow h_t
$$

Trong đó dấu chấm phẩy biểu diễn phép nối vector (Concatenation).

**Ưu điểm của BiLSTM**

- Học được ngữ cảnh từ cả hai chiều trong chuỗi đầu vào.
- Khai thác các mẫu dữ liệu trong cửa sổ lịch sử.
- Có thể tạo ra biểu diễn phong phú hơn so với LSTM một chiều trong một số bài toán.

**Hạn chế**

BiLSTM yêu cầu tài nguyên tính toán lớn hơn so với LSTM một chiều có cấu hình tương đương và không đảm bảo luôn đạt hiệu quả dự báo tốt hơn.

Một vấn đề quan trọng trong dự báo tài chính là tính sẵn có của thông tin theo thời gian. BiLSTM vẫn có thể được sử dụng mà không gây rò rỉ dữ liệu tương lai nếu cả hai chiều chỉ xử lý những quan sát đã có tại thời điểm dự báo. Ví dụ, khi mô hình dự báo lợi suất của phiên giao dịch tiếp theo bằng 60 phiên lịch sử đã hoàn tất, Backward LSTM chỉ xử lý ngược lại cùng cửa sổ lịch sử đó. Nó không truy cập giá trị thực tế của phiên tiếp theo.

**Ứng dụng trong nghiên cứu đề xuất**

Kiến trúc RA-DT-LSTM xem xét BiLSTM làm bộ mã hóa dữ liệu thị trường. Mục tiêu là trích xuất biểu diễn thời gian từ các quan sát cổ phiếu lịch sử trước khi tích hợp chúng với thông tin tài chính được truy xuất. Hiệu quả của BiLSTM so với LSTM truyền thống sẽ được đánh giá thông qua các thí nghiệm so sánh mô hình.

### 2.2.4. Các nghiên cứu hiện có về LSTM trong dự báo cổ phiếu

Một số nghiên cứu đã xem xét việc ứng dụng mạng nơ-ron hồi quy và Deep Learning trong dự báo tài chính.

Fischer và Krauss [5] áp dụng LSTM để dự đoán hướng biến động của các cổ phiếu thuộc chỉ số S&P 500. Đây là tài liệu tham khảo quan trọng vì nghiên cứu được thực hiện trên thị trường cổ phiếu Mỹ và so sánh hiệu quả LSTM với các phương pháp Machine Learning khác.

Thakkar và Chaudhari [6] thực hiện một nghiên cứu tổng quan toàn diện về các mạng nơ-ron sâu trong dự báo thị trường chứng khoán, bao gồm CNN, RNN, LSTM, GRU và các kiến trúc Deep Learning khác.

Sezer và cộng sự [2] cũng tổng quan các phương pháp Deep Learning trong dự báo chuỗi thời gian tài chính và xác định các kiến trúc hồi quy là những phương pháp quan trọng trong lĩnh vực này.

Những nghiên cứu trên tạo cơ sở cho việc lựa chọn LSTM làm mô hình cơ sở trong nghiên cứu đề xuất. Tuy nhiên, các mô hình LSTM chỉ sử dụng dữ liệu số chủ yếu học từ những quan sát thị trường lịch sử. Chúng không tự động truy xuất tài liệu tài chính bên ngoài hoặc khai thác trực tiếp thông tin trong tin tức và báo cáo công bố của doanh nghiệp. Hạn chế này tạo động lực nghiên cứu việc tích hợp LSTM với cơ chế truy xuất thông tin tài chính.

---

## 2.3. Retrieval-Augmented Generation trong dự báo tài chính

### 2.3.1. Tổng quan về Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) là phương pháp kết hợp hệ thống truy xuất thông tin với mô hình ngôn ngữ nhằm cung cấp khả năng tiếp cận tri thức bên ngoài trong quá trình tạo đầu ra. Các mô hình ngôn ngữ truyền thống chủ yếu dựa vào thông tin được mã hóa trong tham số của mô hình trong quá trình huấn luyện. Mặc dù có thể học được lượng kiến thức lớn, những mô hình này vẫn có thể thiếu thông tin mới hoặc không chứa đủ chi tiết cần thiết cho các tác vụ chuyên ngành.

Lewis và cộng sự [7] giới thiệu kiến trúc RAG tổng quát vào năm 2020, kết hợp mô hình Sequence-to-Sequence được tiền huấn luyện với một nguồn tri thức phi tham số bên ngoài.

Kiến trúc gồm hai thành phần chính:

1. **Retriever – Bộ truy xuất:** Tìm kiếm các tài liệu liên quan trong tập dữ liệu tri thức bên ngoài.
2. **Generator – Bộ sinh:** Sử dụng thông tin được truy xuất để tạo đầu ra.

Kiến trúc RAG tổng quát có thể biểu diễn:

$$
P(y|x)=  
\sum_{z\in TopK(x)}  
P_\eta(z|x)P_\theta(y|x,z)
$$

Trong đó:

- $x$: Truy vấn đầu vào.
- $y$: Đầu ra được tạo.
- $z$: Tài liệu được truy xuất.
- $P_\eta(z|x)$: Xác suất truy xuất tài liệu $z$ dựa trên truy vấn.
- $P_\theta(y|x,z)$: Xác suất tạo đầu ra $y$ dựa trên truy vấn và tài liệu được truy xuất.

Thành phần Retriever xác định thông tin bên ngoài có liên quan, trong khi Generator sử dụng thông tin đó để tạo ra câu trả lời phù hợp với ngữ cảnh.

**Quy trình RAG truyền thống**

#temp

![1796457041001](image/Untitled36/1796457041001.png)

Ưu điểm chính của RAG là mô hình có thể tiếp cận tri thức bên ngoài mà không cần mã hóa toàn bộ thông tin được truy xuất trực tiếp vào tham số của mô hình.

### 2.3.2. Điều chỉnh RAG cho bài toán dự báo tài chính

RAG truyền thống chủ yếu được thiết kế cho các tác vụ xử lý ngôn ngữ tự nhiên yêu cầu kiến thức bên ngoài. Tuy nhiên, nghiên cứu đề xuất có mục tiêu khác biệt: dự đoán các kết quả tài chính dưới dạng số. Vì vậy, kiến trúc cần được điều chỉnh so với RAG truyền thống. Thay vì chỉ sử dụng tài liệu được truy xuất làm ngữ cảnh cho mô hình ngôn ngữ, hệ thống đề xuất sử dụng thông tin tài chính được truy xuất để xây dựng các biểu diễn số và tích hợp chúng vào mô hình dự báo.

Cách tiếp cận này có thể được gọi là **Retrieval-Augmented Forecasting – Dự báo tăng cường bằng truy xuất thông tin**. Quy trình tổng quát:

1. Nhận dữ liệu thị trường lịch sử.
2. Xây dựng truy vấn dựa trên thông tin có sẵn tại thời điểm dự báo.
3. Truy xuất các tài liệu tài chính lịch sử có liên quan.
4. Mã hóa tài liệu thành các biểu diễn số.
5. Tích hợp các biểu diễn này với biểu diễn thị trường từ LSTM.
6. Tạo dự báo về giá trị lợi suất và hướng biến động.

Cách tiếp cận này khác với RAG truyền thống vì đầu ra cuối cùng là kết quả dự báo được tạo bởi các lớp mạng nơ-ron thay vì câu trả lời được sinh bởi mô hình ngôn ngữ. Trong báo cáo này, RAG được sử dụng để chỉ quá trình truy xuất và tích hợp thông tin tài chính bên ngoài. Kiến trúc RA-DT-LSTM là một mô hình dự báo tăng cường bằng truy xuất thông tin, không bắt buộc sử dụng LLM để sinh dự báo cổ phiếu.

### 2.3.3. Tiền xử lý và chia đoạn tài liệu

Các tài liệu tài chính có thể chứa lượng thông tin lớn, bao gồm mô tả doanh nghiệp, kết quả kinh doanh, các yếu tố rủi ro, phân tích của ban quản lý và báo cáo tài chính. Việc sử dụng toàn bộ tài liệu như một đơn vị embedding có thể tạo ra biểu diễn quá tổng quát, không thể hiện rõ các sự kiện tài chính cụ thể. Document Chunking là quá trình chia tài liệu thành các đoạn văn bản nhỏ hơn. Một tài liệu được biểu diễn:

$$
D={w_1,w_2,\ldots,w_n}
$$

Trong đó $w_i$ biểu diễn một token hoặc từ.

Tài liệu được chia thành $m$ đoạn:

$$
D={C_1,C_2,\ldots,C_m}
$$

Mỗi đoạn chứa một phần nội dung của tài liệu gốc.

Đối với tin tức tài chính, các đoạn văn bản có thể được tạo từ tiêu đề và nội dung bài báo, đồng thời giữ lại những siêu dữ liệu như:

- Mã cổ phiếu.
- Thời gian công bố.
- Nguồn tin.
- Mã định danh bài báo.
- Tên doanh nghiệp.

Siêu dữ liệu đóng vai trò quan trọng vì hệ thống truy xuất cần xem xét cả mức độ liên quan về ngữ nghĩa lẫn tính hợp lệ về thời gian.

### 2.3.4. Document Embeddings – Biểu diễn vector tài liệu

Document Embeddings là quá trình chuyển đổi thông tin văn bản thành các vector số. Với một đoạn văn bản $C_i$, mô hình embedding tạo ra:

$$
e_i=E(C_i)
$$

Trong đó:

- $E$: Hàm embedding.
- $C_i$: Đoạn văn bản tài chính.
- $e_i\in\mathbb{R}^d$: Vector biểu diễn của đoạn văn bản.

Các vector này cho phép hệ thống so sánh mức độ tương đồng ngữ nghĩa giữa truy vấn và tài liệu được lưu trữ. Độ tương đồng Cosine thường được sử dụng:

$$
Sim(q,d)=  
\frac{q\cdot d}  
{|q||d|}
$$

Trong đó:

- $q$: Vector truy vấn.
- $d$: Vector tài liệu.
- $\cdot$: Phép nhân vô hướng.

Giá trị Cosine Similarity càng cao thể hiện mức độ tương đồng về hướng giữa hai vector càng lớn. Tuy nhiên, độ tương đồng ngữ nghĩa không đảm bảo tài liệu có liên quan về mặt tài chính hoặc hợp lệ về mặt thời gian. Vì vậy, hệ thống truy xuất đề xuất cần xem xét thêm siêu dữ liệu và các tiêu chí liên quan.

### 2.3.5. Sparse Retrieval và BM25

Sparse Retrieval là phương pháp truy xuất thông tin dựa trên sự xuất hiện của từ khóa và trọng số thống kê của các thuật ngữ trong tài liệu. BM25 là một hàm xếp hạng được sử dụng rộng rãi trong lĩnh vực Information Retrieval. Công thức BM25:

$$
BM25(q,d)=  
\sum_{t\in q}  
IDF(t)  
\frac{  
f(t,d)(k_1+1)  
}{  
f(t,d)+k_1  
\left(  
1-b+b\frac{|d|}{avgdl}  
\right)  
}
$$

Trong đó:

- $q$: Truy vấn.
- $d$: Tài liệu.
- $f(t,d)$: Tần suất xuất hiện của thuật ngữ $t$ trong tài liệu $d$.
- $|d|$: Độ dài tài liệu.
- $avgdl$: Độ dài tài liệu trung bình.
- $k_1,b$: Các tham số của hàm xếp hạng.
- $IDF(t)$: Trọng số nghịch đảo tần suất tài liệu.

BM25 hữu ích trong truy xuất tài liệu tài chính vì thông tin tài chính thường chứa những thuật ngữ cụ thể như:

- Tên doanh nghiệp.
- Mã cổ phiếu.
- Tỷ số tài chính.
- Tên sản phẩm.
- Thuật ngữ pháp lý và quản lý.
- Từ khóa liên quan đến kết quả kinh doanh.

Ví dụ, một truy vấn về doanh thu quý của Apple có thể truy xuất những tài liệu chứa tên doanh nghiệp và các thuật ngữ như revenue, earnings và guidance. Tuy nhiên, truy xuất dựa trên từ khóa có thể bỏ sót các tài liệu có ý nghĩa tương tự nhưng sử dụng cách diễn đạt khác.

### 2.3.6. Dense Retrieval

Dense Retrieval sử dụng các biểu diễn embedding để truy xuất những tài liệu có ngữ nghĩa tương đồng. Với vector truy vấn $q$ và vector tài liệu $d_i$, độ tương đồng được tính:

$$
S_{dense}(q,d_i)=  
\frac{q\cdot d_i}  
{|q||d_i|}
$$

Dense Retrieval có thể xác định tài liệu liên quan ngay cả khi các từ khóa trong truy vấn không xuất hiện trực tiếp trong tài liệu. Ví dụ, một truy vấn về sự suy giảm lợi nhuận có thể truy xuất các tài liệu thảo luận về:

- Chi phí hoạt động tăng.
- Biên lợi nhuận gộp giảm.
- Thu nhập ròng suy giảm.
- Hiệu quả tài chính yếu đi.

Điều này giúp Dense Retrieval bổ sung cho khả năng tìm kiếm dựa trên từ khóa.

### 2.3.7. Hybrid Retrieval

Hybrid Retrieval kết hợp Sparse Retrieval và Dense Retrieval. Mục tiêu là tận dụng khả năng khớp từ khóa chính xác của BM25 và khả năng tìm kiếm theo ngữ nghĩa của Dense Embeddings.

Một hàm tính điểm kết hợp đơn giản:

$$
S_{hybrid}(q,d)=  
\alpha S_{BM25}(q,d)  
+  
(1-\alpha)S_{dense}(q,d)
$$

Trong đó:

- $S_{BM25}$: Điểm truy xuất Sparse.
- $S_{dense}$: Điểm truy xuất Dense.
- $\alpha$: Hệ số điều chỉnh đóng góp tương đối của hai phương pháp.

Một cấu hình thực nghiệm ban đầu có thể sử dụng:

$$
\alpha=0.5
$$

Tuy nhiên, điểm BM25 và Cosine Similarity có thể khác nhau về thang đo. Vì vậy, cần chuẩn hóa điểm số hoặc sử dụng phương pháp kết hợp thứ hạng phù hợp trước khi tính tổng có trọng số. Một phương pháp thay thế là Reciprocal Rank Fusion (RRF):

$$
RRF(d)=  
\sum_{j=1}^{M}  
\frac{1}{k_0+rank_j(d)}
$$

Trong đó:

- $M$: Số lượng hệ thống truy xuất.
- $rank_j(d)$: Thứ hạng của tài liệu $d$ từ hệ thống thứ $j$.
- $k_0$: Tham số làm trơn.

RRF kết hợp các danh sách thứ hạng mà không yêu cầu điểm số gốc của các hệ thống phải có cùng thang đo.

**Ứng dụng trong RA-DT-LSTM**

Pipeline truy xuất của RA-DT-LSTM sẽ xem xét ba phương pháp: BM25, Dense Retrieval và Hybrid Retrieval nhằm xác định phương pháp nào cung cấp ngữ cảnh tài chính hữu ích nhất cho dự báo.

### 2.3.8. Reranking và Top-K Retrieval

Các hệ thống truy xuất ban đầu có thể trả về những tài liệu có liên quan về mặt ngữ nghĩa nhưng không nhất thiết hữu ích nhất đối với một nhiệm vụ dự báo cụ thể. Reranking là quá trình xếp hạng lại các tài liệu nhằm cải thiện chất lượng kết quả truy xuất. Quy trình có thể chia thành:

1. Truy xuất tập tài liệu ứng viên.
2. Lọc các tài liệu không phù hợp.
3. Tính điểm mức độ liên quan.
4. Lựa chọn Top-K tài liệu cuối cùng.

Có thể biểu diễn:

$$
D_{candidate}=Retrieve(q,K')
$$

$$
D_{final}=Rerank(q,D_{candidate},K)
$$

Trong đó:

- $K'$: Số lượng tài liệu ứng viên ban đầu.
- $K$: Số lượng tài liệu cuối cùng được lựa chọn.

Điều kiện cần thiết là:

$$
K'>K
$$

Nghiên cứu đề xuất khảo sát:

$$
K\in{1,3,5,10}
$$

Thí nghiệm này giúp đánh giá liệu việc tăng số lượng tài liệu truy xuất có cung cấp thêm thông tin hữu ích hay làm tăng lượng thông tin không liên quan.

### 2.3.9. Point-in-Time Retrieval và rò rỉ dữ liệu theo thời gian

Một trong những vấn đề quan trọng nhất khi áp dụng RAG vào dự báo tài chính là ngăn chặn hiện tượng rò rỉ thông tin tương lai.

Hệ thống truy xuất có thể tìm thấy những tài liệu rất liên quan đến biến động cổ phiếu trong quá khứ nhưng được công bố sau thời điểm dự báo.Nếu sử dụng những tài liệu này, kết quả đánh giá sẽ không phản ánh đúng tình huống thực tế vì thông tin chưa tồn tại tại thời điểm đưa ra dự báo. Ví dụ, giả sử một dự báo được thực hiện lúc 16:00 theo múi giờ miền Đông Hoa Kỳ vào ngày 10 tháng 6. Một bài báo tài chính được công bố lúc 17:30 cùng ngày không được phép sử dụng trong dự báo đó, ngay cả khi bài báo thảo luận về biến động giá trong cùng phiên giao dịch. Vì vậy, hệ thống truy xuất phải đảm bảo:

$$
t_{available}(d)\leq t_{prediction}
$$

Trong đó:

- $t_{available}(d)$: Thời điểm tài liệu thực sự được công bố và có thể tiếp cận.
- $t_{prediction}$: Thời điểm thực hiện dự báo.

Đối với tin tức, cần phân biệt thời điểm xuất bản ban đầu và thời điểm cập nhật bài báo khi các thông tin này có sẵn.

**Ứng dụng trong nghiên cứu đề xuất**

RA-DT-LSTM sẽ sử dụng các tài liệu tài chính lịch sử thỏa mãn điều kiện về thời gian tại thời điểm dự báo. Các tài liệu được công bố sau thời điểm dự báo sẽ bị loại khỏi tập ứng viên truy xuất. Quy tắc lọc thời gian được áp dụng trước bước xếp hạng tài liệu cuối cùng.

---

## 2.4. Phân tích cảm xúc tài chính và học đa phương thức

### 2.4.1. Tin tức tài chính và tâm lý nhà đầu tư

Tin tức tài chính là một nguồn thông tin quan trọng vì chúng phản ánh các sự kiện có thể ảnh hưởng đến hoạt động doanh nghiệp, kỳ vọng của nhà đầu tư và diễn biến thị trường. Khác với dữ liệu thị trường dạng số, tin tức chứa thông tin phi cấu trúc dưới dạng văn bản. Ví dụ:

- Doanh nghiệp vượt kỳ vọng lợi nhuận.
- Doanh thu quý suy giảm.
- Doanh nghiệp bị điều tra bởi cơ quan quản lý.
- Công bố sáp nhập.
- Thay đổi ban lãnh đạo.
- Ra mắt sản phẩm mới.
- Xuất hiện những diễn biến kinh tế bất thường.

Những sự kiện này có thể ảnh hưởng đến giá cổ phiếu thông qua việc thay đổi kỳ vọng và tâm lý của nhà đầu tư. Tetlock [3] đã nghiên cứu mối quan hệ giữa nội dung truyền thông và hành vi thị trường chứng khoán bằng dữ liệu từ một chuyên mục của Wall Street Journal. Nghiên cứu cho thấy mức độ bi quan của truyền thông có liên hệ với áp lực giảm giá cổ phiếu và khối lượng giao dịch tăng. Công trình này cung cấp nền tảng thực nghiệm quan trọng cho việc khai thác thông tin văn bản trong dự báo tài chính.

Tuy nhiên, cảm xúc không nên được xem là chỉ báo trực tiếp hoặc mang tính quyết định đối với biến động giá trong tương lai. Ví dụ, tin tức tích cực không nhất thiết khiến giá cổ phiếu tăng. Phản ứng của thị trường còn phụ thuộc vào việc thông tin đã được dự đoán trước hay chưa, mức định giá doanh nghiệp, điều kiện thị trường và kỳ vọng của nhà đầu tư. Vì vậy, tin tức tài chính nên được xem là nguồn thông tin bổ sung thay vì thay thế dữ liệu thị trường lịch sử.

### 2.4.2. FinBERT

BERT (Bidirectional Encoder Representations from Transformers) là mô hình ngôn ngữ dựa trên kiến trúc Transformer, được giới thiệu nhằm học các biểu diễn văn bản có tính ngữ cảnh. FinBERT là mô hình BERT được điều chỉnh cho lĩnh vực tài chính và xử lý ngôn ngữ tự nhiên trong tài chính. Araci [8] giới thiệu FinBERT cho bài toán phân tích cảm xúc tài chính, nhằm khắc phục những hạn chế của các mô hình ngôn ngữ tổng quát khi xử lý thuật ngữ chuyên ngành. Ngôn ngữ tài chính chứa nhiều biểu thức mà ý nghĩa phụ thuộc đáng kể vào ngữ cảnh.

Ví dụ:

- "The company reported a significant loss."
- "The company reported a significant loss reduction."

Cả hai câu đều chứa từ "loss", nhưng ý nghĩa tài chính khác nhau. Một mô hình ngôn ngữ được huấn luyện trong lĩnh vực tài chính có thể tạo ra biểu diễn theo ngữ cảnh tốt hơn so với các phương pháp phân tích dựa trên từ khóa đơn giản. FinBERT có thể được sử dụng để tạo Contextual Embeddings hoặc xác suất cảm xúc. Đối với phân loại cảm xúc, mô hình ước lượng:

$$
P(c|x)=Softmax(W h_{CLS}+b)
$$

Trong đó:

- $x$: Văn bản tài chính đầu vào.
- $h_{CLS}$: Biểu diễn ngữ cảnh của token phân loại.
- $W$: Ma trận trọng số có thể học.
- $b$: Hệ số chệch.
- $c$: Nhãn cảm xúc.

Các nhóm cảm xúc phổ biến:

- Positive – Tích cực.
- Negative – Tiêu cực.
- Neutral – Trung tính.

Đầu ra có thể được biểu diễn:

$$
S(x)=  
[p_{positive},p_{negative},p_{neutral}]
$$

Các xác suất này có thể được sử dụng như những đặc trưng văn bản bổ sung.

**Ứng dụng trong nghiên cứu đề xuất**
FinBERT được xem xét làm bộ mã hóa văn bản tài chính cho nhánh tin tức. Có hai phương án triển khai:

**Phương án A – Contextual Embeddings**
Sử dụng FinBERT để tạo biểu diễn ngữ cảnh của tài liệu:

$$
e_i=FinBERT(C_i)
$$

**Phương án B – Sentiment Features**
Trích xuất xác suất cảm xúc từ tài liệu tài chính:

$$
s_i=  
[p_{positive},p_{negative},p_{neutral}]
$$

Những đặc trưng này có thể được tổng hợp và kết hợp với dữ liệu thị trường số.

Đối với kiến trúc RA-DT-LSTM, Contextual Embeddings là phương án chính được xem xét vì chúng lưu giữ nhiều thông tin văn bản hơn so với vector chỉ gồm ba xác suất cảm xúc. Các đặc trưng Sentiment cũng có thể được nghiên cứu trong các thí nghiệm Ablation hoặc như một phương án biểu diễn thay thế.

### 2.4.3. Tích hợp đặc trưng số và đặc trưng văn bản

Dự báo tài chính có thể được cải thiện thông qua việc kết hợp nhiều dạng thông tin khác nhau. Ví dụ, dữ liệu tài chính số cung cấp thông tin có thể đo lường về diễn biến thị trường lịch sử, trong khi tài liệu văn bản cung cấp ngữ cảnh về sự kiện và tình hình tài chính của doanh nghiệp. Hai loại dữ liệu có những đặc điểm khác nhau:

| Tiêu chí              | Dữ liệu số            | Dữ liệu văn bản                  |
| ----------------------- | ------------------------ | ------------------------------------ |
| Định dạng            | Có cấu trúc           | Phi cấu trúc                       |
| Ví dụ                 | Giá, khối lượng, RSI | Tin tức, báo cáo                  |
| Đặc điểm thời gian | Quan sát tuần tự      | Sự kiện và thời điểm công bố |
| Biểu diễn             | Vector số               | Text Embeddings                      |
| Thách thức chính     | Phụ thuộc thời gian   | Diễn giải ngữ nghĩa              |

Mô hình dự báo đa phương thức hướng đến việc học các biểu diễn hữu ích từ cả hai nguồn dữ liệu. Lin và cộng sự [9] đề xuất mạng STACN (Spatial-Temporal Attention-Based Convolutional Network) cho dự báo giá cổ phiếu bằng cách kết hợp thông tin văn bản và dữ liệu số. Phương pháp của họ sử dụng Attention, Convolutional Operations và xử lý tuần tự bằng LSTM để học mối quan hệ giữa văn bản tài chính và dữ liệu thị trường. Nghiên cứu này có liên quan trực tiếp đến đề tài vì minh họa cách tích hợp thông tin số và văn bản trong một kiến trúc dự báo cổ phiếu. Tuy nhiên, STACN và RA-DT-LSTM khác nhau về cơ chế tích hợp thông tin. STACN tập trung vào việc trích xuất và kết hợp thông tin từ dữ liệu số và văn bản, trong khi RA-DT-LSTM bổ sung cơ chế truy xuất tài liệu tài chính bên ngoài theo thời điểm dự báo lịch sử.

### 2.4.4. Feature-Level Fusion

Feature-Level Fusion là phương pháp kết hợp các biểu diễn từ nhiều phương thức dữ liệu trước khi đưa vào lớp dự báo.

Giả sử:

$$
H^M\in\mathbb{R}^{d_m}
$$

là biểu diễn dữ liệu thị trường và:

$$
H^R\in\mathbb{R}^{d_r}
$$

là biểu diễn ngữ cảnh tài chính được truy xuất.

Phép nối hai biểu diễn được thực hiện:

$$
H^{Fusion}=[H^M;H^R]
$$

Biểu diễn kết hợp được truyền đến lớp dự báo:

$$
\hat y=f(W H^{Fusion}+b)
$$

**Ưu điểm**

- Dễ triển khai.
- Cho phép mô hình học mối quan hệ giữa các phương thức dữ liệu.
- Phù hợp làm phương pháp cơ sở để so sánh với các cơ chế Fusion phức tạp hơn.

**Hạn chế**

- Không mô hình hóa rõ ràng tương tác giữa từng đặc trưng số và văn bản.
- Có thể đưa vào các thông tin dư thừa hoặc không liên quan.
- Cần xử lý phù hợp sự khác biệt về kích thước biểu diễn.

Vì vậy, Concatenation được xem là phương pháp Fusion cơ sở trong các thí nghiệm đề xuất.

### 2.4.5. Attention Mechanisms

Attention là cơ chế cho phép mạng nơ-ron gán các trọng số quan trọng khác nhau cho từng thành phần thông tin. Vaswani và cộng sự [10] giới thiệu kiến trúc Transformer, sử dụng Attention để mô hình hóa mối quan hệ giữa các phần tử trong chuỗi.

Công thức Scaled Dot-Product Attention:

$$
Attention(Q,K,V)=  
Softmax\left(  
\frac{QK^T}{\sqrt{d_k}}  
\right)V
$$

Trong đó:

- $Q$: Query.
- $K$: Key.
- $V$: Value.
- $d_k$: Kích thước vector Key.

Attention tính độ tương đồng giữa Query và Key, chuyển các giá trị này thành trọng số chuẩn hóa, sau đó sử dụng chúng để tổng hợp các biểu diễn Value. Trong dự báo tài chính đa phương thức, Attention có thể được sử dụng để xác định mối quan hệ giữa biểu diễn thị trường và biểu diễn văn bản tài chính được truy xuất. Ví dụ, một thông báo về kết quả kinh doanh có thể liên quan đến biến động cổ phiếu trong ngày tiếp theo nhiều hơn một bài viết mô tả lịch sử doanh nghiệp. Attention cung cấp một phương pháp để mô hình học cách phân bổ trọng số cho các nguồn thông tin khác nhau.

### 2.4.6. Cross-Attention Fusion

Cross-Attention mở rộng cơ chế Attention bằng cách cho phép một phương thức dữ liệu chú ý đến thông tin được biểu diễn từ một phương thức khác. Trong kiến trúc đề xuất, biểu diễn thị trường đóng vai trò Query, trong khi biểu diễn tài chính được truy xuất cung cấp Key và Value.

Cụ thể:

$$
Q=H^M W_Q
$$

$$
K=H^R W_K
$$

$$
V=H^R W_V
$$

Đầu ra Cross-Attention:

$$
H^{Cross}=  
Softmax\left(  
\frac{QK^T}{\sqrt{d_k}}  
\right)V
$$

Trong đó:

- $H^M$: Biểu diễn thị trường.
- $H^R$: Biểu diễn tài chính được truy xuất.
- $W_Q,W_K,W_V$: Các ma trận chiếu có thể học.

Mục tiêu là cho phép biểu diễn thị trường chọn lọc thông tin từ các tài liệu tài chính được truy xuất.

**Ví dụ minh họa**

Giả sử một cổ phiếu đã giảm giá trong năm phiên giao dịch gần nhất.
Hệ thống truy xuất tìm được:

1. Một bài báo mô tả kết quả kinh doanh suy giảm bất ngờ.
2. Một báo cáo đề cập đến rủi ro kinh doanh đã được công bố trước đó.
3. Một bài báo không liên quan trực tiếp, chỉ mô tả lịch sử doanh nghiệp.

Cross-Attention được thiết kế để học thông tin ngữ cảnh nào có liên quan hơn đối với biểu diễn thị trường.

### 2.4.7. Gated Fusion

Gated Fusion cung cấp một cơ chế khác để kết hợp các biểu diễn.
Thay vì xem tất cả các phương thức dữ liệu có mức độ đóng góp ngang nhau, mô hình học một cổng để xác định tỷ lệ đóng góp tương đối của chúng.
Cổng được tính:

$$
g=  
\sigma(W_g[H^M;H^{Cross}]+b_g)
$$

Biểu diễn cuối cùng:

$$
H^{Fusion}=  
g\odot H^M+  
(1-g)\odot H^{Cross}
$$

Trong đó:

- $g$: Cổng được học.
- $\sigma$: Hàm kích hoạt Sigmoid.
- $H^M$: Biểu diễn thị trường.
- $H^{Cross}$: Biểu diễn Cross-Attention.

Giá trị của cổng nằm trong khoảng từ 0 đến 1.
Khi giá trị cổng tiến gần 1, biểu diễn tương ứng phụ thuộc nhiều hơn vào thông tin thị trường số.
Khi giá trị cổng tiến gần 0, biểu diễn phụ thuộc nhiều hơn vào thông tin tài chính được truy xuất.
Cơ chế này cho phép mô hình điều chỉnh mức độ sử dụng từng nguồn thông tin theo đầu vào.

**Ứng dụng trong RA-DT-LSTM**

Kiến trúc đề xuất nghiên cứu sự kết hợp giữa Cross-Attention và Gated Fusion.
Mục tiêu:

1. Thiết lập tương tác giữa dữ liệu thị trường và dữ liệu văn bản.
2. Cho phép mô hình chọn lọc thông tin ngữ cảnh hữu ích.
3. Điều chỉnh mức đóng góp tương đối giữa dữ liệu thị trường và thông tin được truy xuất.
4. Tạo biểu diễn kết hợp phục vụ dự báo.

Hiệu quả của phương pháp này so với Concatenation sẽ được đánh giá trong chương thực nghiệm.

---

## 2.5. Các nghiên cứu liên quan

### 2.5.1. Dự báo tài chính dựa trên LSTM

Fischer và Krauss [5] nghiên cứu việc sử dụng LSTM để dự đoán hướng biến động của các cổ phiếu thuộc chỉ số S&P 500. Nghiên cứu đặc biệt phù hợp với đề tài vì đánh giá LSTM trong bối cảnh thị trường cổ phiếu Mỹ và so sánh hiệu quả với những phương pháp Machine Learning khác.

Sezer và cộng sự [2] tổng quan các phương pháp Deep Learning trong dự báo chuỗi thời gian tài chính và xác định RNN là một hướng tiếp cận quan trọng.

Thakkar và Chaudhari [6] tổng hợp các kiến trúc Deep Learning khác nhau được áp dụng trong dự báo giá và xu hướng cổ phiếu, bao gồm LSTM, GRU, CNN và những phương pháp khác.

Những nghiên cứu này tạo nền tảng phương pháp luận cho việc sử dụng LSTM làm thành phần xử lý dữ liệu thị trường. Tuy nhiên, các mô hình này chưa trực tiếp giải quyết bài toán truy xuất động các tài liệu tài chính theo từng thời điểm dự báo.

### 2.5.2. Kết hợp tin tức tài chính và dữ liệu số

Lin và cộng sự [9] đề xuất STACN, một mạng tích chập kết hợp Attention không gian-thời gian nhằm dự báo giá cổ phiếu bằng thông tin văn bản và dữ liệu số. Phương pháp nghiên cứu sự tích hợp giữa biểu diễn văn bản và biểu diễn số thông qua Attention và xử lý tuần tự. Đây là tài liệu tham khảo quan trọng đối với thành phần Multimodal trong RA-DT-LSTM. Điểm khác biệt chính là nghiên cứu đề xuất nhấn mạnh việc truy xuất động các tài liệu tài chính phù hợp với thời điểm dự báo lịch sử, thay vì chỉ sử dụng những đặc trưng văn bản đã được chuẩn bị trước.

### 2.5.3. Biểu diễn cảm xúc tài chính

Araci [8] giới thiệu FinBERT, một mô hình ngôn ngữ chuyên ngành tài chính dành cho phân tích cảm xúc. Nghiên cứu cho thấy tầm quan trọng của việc điều chỉnh mô hình ngôn ngữ tiền huấn luyện cho thuật ngữ chuyên ngành tài chính. FinBERT có liên quan đến đề tài vì cung cấp một bộ mã hóa tiềm năng cho tin tức và báo cáo tài chính. Tuy nhiên, phân loại cảm xúc và truy xuất tài liệu là hai thao tác khác nhau. FinBERT tạo ra biểu diễn văn bản hoặc dự đoán cảm xúc; nó không tự xác định những tài liệu lịch sử nào cần được truy xuất cho một thời điểm dự báo cụ thể. Do đó, phương pháp đề xuất tách biệt thành phần truy xuất tài liệu và thành phần mã hóa văn bản.

### 2.5.4. Retrieval-Augmented Time-Series Forecasting

Lewis và cộng sự [7] giới thiệu kiến trúc RAG tổng quát cho các tác vụ NLP yêu cầu kiến thức bên ngoài. Nghiên cứu này tạo nền tảng cho việc kết hợp truy xuất tài liệu bên ngoài với mô hình mạng nơ-ron. Gần đây, Yang và cộng sự giới thiệu TimeRAG [11], một khuôn khổ dự báo chuỗi thời gian tăng cường bằng truy xuất thông tin. TimeRAG xây dựng cơ sở tri thức từ các chuỗi thời gian lịch sử và truy xuất những mẫu tương tự bằng Dynamic Time Warping (DTW). Các chuỗi được truy xuất sau đó được đưa vào Prompt dạng văn bản cho một mô hình ngôn ngữ dự báo chuỗi thời gian.

Các tác giả báo cáo mức cải thiện trung bình 2,97% về độ chính xác dự báo trên các tập dữ liệu được đánh giá. Nghiên cứu này có liên quan vì chứng minh khả năng sử dụng thông tin lịch sử được truy xuất để bổ sung ngữ cảnh cho bài toán dự báo chuỗi thời gian. Tuy nhiên, TimeRAG khác với nghiên cứu đề xuất ở hai điểm quan trọng:

1. TimeRAG truy xuất các chuỗi thời gian số có mẫu tương tự, trong khi RA-DT-LSTM chủ yếu nghiên cứu tin tức tài chính.
2. TimeRAG sử dụng mô hình dự báo dựa trên LLM, trong khi RA-DT-LSTM nghiên cứu dự báo số dựa trên LSTM và các biểu diễn văn bản được truy xuất.

Một nghiên cứu liên quan khác là công trình của Xiao và cộng sự [12], đề xuất khuôn khổ tài chính tăng cường bằng truy xuất sử dụng StockLLM và FinSeer. Khuôn khổ này tập trung vào việc truy xuất các chuỗi tài chính có ý nghĩa lịch sử và cải thiện chất lượng truy xuất thông qua cơ chế lựa chọn ứng viên dựa trên LLM. Các tác giả báo cáo những cải thiện so với StockLLM cơ sở và phương pháp truy xuất ngẫu nhiên trên các bộ dữ liệu đánh giá. Nghiên cứu đặc biệt có liên quan vì trực tiếp khảo sát cơ chế truy xuất trong lĩnh vực dự báo chuỗi thời gian tài chính.

Tuy nhiên, kiến trúc dự báo của nghiên cứu khác với LSTM được đề xuất trong RA-DT-LSTM. Do đó, TimeRAG và FinSeer cung cấp tài liệu tham khảo về thiết kế cơ chế truy xuất, trong khi RA-DT-LSTM nghiên cứu một phương pháp tích hợp khác dựa trên mã hóa dữ liệu thị trường bằng mạng hồi quy và truy xuất tài liệu tài chính bên ngoài.

### 2.5.5. Bộ dữ liệu tin tức tài chính và giá cổ phiếu

Sự sẵn có của những bộ dữ liệu chứa đồng thời tin tức tài chính và quan sát giá cổ phiếu lịch sử có vai trò quan trọng trong việc đánh giá các mô hình dự báo đa phương thức. Dong và cộng sự [13] giới thiệu FNSPID (Financial News and Stock Price Integration Dataset), một bộ dữ liệu quy mô lớn được thiết kế để hỗ trợ nghiên cứu kết hợp tin tức tài chính và thông tin thị trường định lượng.

FNSPID bao gồm:

- Khoảng 29,7 triệu bản ghi giá cổ phiếu.
- Khoảng 15,7 triệu bản ghi tin tức tài chính.
- Thông tin của 4.775 doanh nghiệp thuộc S&P 500.
- Dữ liệu lịch sử từ năm 1999 đến năm 2023.
- Thông tin tin tức và giá cổ phiếu được căn chỉnh theo thời gian.

Bộ dữ liệu này cung cấp nền tảng quan trọng để nghiên cứu mối quan hệ giữa tin tức tài chính và biến động thị trường chứng khoán. FNSPID đặc biệt phù hợp với nghiên cứu đề xuất vì cung cấp đồng thời dữ liệu thị trường số và thông tin tin tức tài chính. Vì vậy FNSPID sẽ được xem xét làm nguồn dữ liệu chính cho thành phần giá cổ phiếu lịch sử và tin tức tài chính. Việc xây dựng pipeline truy xuất đòi hỏi sự nhất quán về mã định danh doanh nghiệp, chuẩn hóa dấu thời gian và lọc dữ liệu theo nguyên tắc Point-in-Time.

---

## 2.6. So sánh và phân tích các nghiên cứu liên quan

### 2.6.1. So sánh các công trình nghiên cứu hiện có

Phần này so sánh những nghiên cứu có liên quan trực tiếp nhất và xác định mối liên hệ giữa phương pháp của chúng với kiến trúc RA-DT-LSTM đề xuất.

| Nghiên cứu            | Kiến trúc        | Nguồn thông tin              | Phương pháp truy xuất    | Mức độ liên quan                    |
| ----------------------- | ------------------ | ------------------------------ | ---------------------------- | --------------------------------------- |
| Fischer và Krauss [5]  | LSTM               | Dữ liệu cổ phiếu lịch sử | Không có                   | Baseline LSTM                           |
| Araci [8]               | FinBERT            | Văn bản tài chính          | Không có                   | Mã hóa văn bản tài chính          |
| Lin và cộng sự [9]   | STACN              | Tin tức + dữ liệu số       | Không sử dụng RAG         | Fusion đa phương thức               |
| Lewis và cộng sự [7] | RAG                | Tài liệu bên ngoài         | Dense Retrieval              | Nền tảng RAG                          |
| Yang và cộng sự [11] | TimeRAG            | Chuỗi thời gian lịch sử    | Truy xuất dựa trên DTW    | Dự báo tăng cường bằng truy xuất |
| Xiao và cộng sự [12] | StockLLM + FinSeer | Chuỗi tài chính lịch sử   | Truy xuất có tối ưu hóa | Phương pháp RAG tài chính          |

Các nghiên cứu cho thấy một số hướng tiếp cận có thể bổ sung cho nhau:

Thứ nhất, LSTM đã được nghiên cứu trong học chuỗi tài chính và dự đoán biến động cổ phiếu.
Thứ hai, các mô hình ngôn ngữ tài chính cung cấp khả năng biểu diễn chuyên biệt cho tin tức và báo cáo tài chính.
Thứ ba, những kiến trúc đa phương thức cho thấy cách kết hợp dữ liệu số và văn bản trong mô hình dự báo.
Cuối cùng, các nghiên cứu dự báo tăng cường bằng truy xuất gần đây chứng minh tiềm năng của việc khai thác thông tin lịch sử hoặc thông tin bên ngoài

### 2.6.2. Khoảng trống nghiên cứu

Dựa trên các nghiên cứu đã tổng quan, có thể xác định một số hướng nghiên cứu cần tiếp tục khảo sát.

**Khoảng trống 1 – Sự khác biệt giữa truy xuất chuỗi lịch sử và truy xuất tài liệu tài chính**

Các nghiên cứu dự báo tăng cường bằng truy xuất gần đây, bao gồm TimeRAG và FinSeer, khảo sát việc sử dụng các mẫu dữ liệu số hoặc dữ liệu tài chính lịch sử. Tuy nhiên, việc truy xuất những chuỗi số có mẫu tương tự và truy xuất tin tức tài chính hoặc báo cáo doanh nghiệp là hai nhiệm vụ khác nhau. Phương pháp thứ nhất tìm kiếm các ví dụ về hành vi thị trường trong quá khứ, trong khi phương pháp thứ hai tìm kiếm thông tin văn bản mô tả sự kiện tài chính và tình hình hoạt động doanh nghiệp. Nghiên cứu đề xuất khảo sát truy xuất tài liệu văn bản như một nguồn thông tin bổ sung cho dự báo cổ phiếu ngày tiếp theo.

**Khoảng trống 2 – Ảnh hưởng của phương pháp truy xuất và số lượng tài liệu**

Chất lượng của ngữ cảnh truy xuất phụ thuộc vào phương pháp truy xuất và số lượng tài liệu được lựa chọn. Truy xuất từ khóa, truy xuất ngữ nghĩa và Truy xuất hỗn hợp có điểm mạnh khác nhau, trong khi việc tăng số lượng tài liệu có thể bổ sung thông tin hữu ích nhưng cũng làm tăng nhiễu. Nghiên cứu đề xuất khảo sát các phương pháp truy xuất và các giá trị top-k khác nhau để xác định cấu hình phù hợp cho dự báo.

**Khoảng trống 3 – Tích hợp có khả năng học giữa biểu diễn thị trường và biểu diễn tài chính được truy xuất**

Phương pháp nối đặc trưng đơn giản kết hợp biểu diễn số và văn bản nhưng không cung cấp cơ chế rõ ràng để điều chỉnh tương tác giữa chúng. Cross-Attention và Gated Fusion là những phương pháp thay thế cho phép mô hình học mối quan hệ giữa các phương thức dữ liệu. Nghiên cứu đề xuất đánh giá liệu những cơ chế này có cải thiện hiệu quả dự báo so với Concatenation hay không.

**Khoảng trống 4 – Dự báo đồng thời lợi suất và hướng biến động**

Các nghiên cứu dự báo tài chính thường tập trung vào một trong hai nhiệm vụ: dự báo giá trị hoặc lợi suất bằng hồi quy, hay phân loại hướng biến động thị trường. Kiến trúc đề xuất khảo sát cả hai nhiệm vụ thông qua một biểu diễn dùng chung và hai đầu ra riêng biệt. Mục tiêu là đánh giá liệu việc học chung có cải thiện khả năng biểu diễn của mô hình cho cả hai nhiệm vụ hay không.

**Khoảng trống 5 – Đánh giá truy xuất tài chính theo nguyên tắc Point-in-Time**

Hệ thống truy xuất có thể vô tình sử dụng những thông tin được công bố sau ngày dự báo lịch sử. Điều này tạo ra hiện tượng rò rỉ dữ liệu tương lai và có thể khiến kết quả đánh giá thiếu tính thực tế. Nghiên cứu đề xuất tích hợp bộ lọc thời gian công bố tài liệu vào pipeline truy xuất và đánh giá mô hình bằng phương pháp chia dữ liệu theo trình tự thời gian.

Các nghiên cứu hiện có đã xem xét riêng biệt mạng nơ-ron hồi quy trong dự báo chuỗi thời gian tài chính, mô hình ngôn ngữ tài chính trong biểu diễn văn bản, kiến trúc đa phương thức trong tích hợp thông tin số và văn bản, cũng như các phương pháp truy xuất tăng cường cho dự báo. Tuy nhiên, những hướng nghiên cứu này tạo động lực cho việc khảo sát một kiến trúc thống nhất có khả năng truy xuất tin tức tài chính theo nguyên tắc Point-in-Time, mã hóa thông tin được truy xuất và tích hợp chúng với biểu diễn thị trường lịch sử thông qua các cơ chế Fusion có khả năng học.

Do đó, nghiên cứu đề xuất RA-DT-LSTM, một kiến trúc dự báo hai nhiệm vụ tăng cường bằng truy xuất thông tin cho bài toán hồi quy lợi suất và phân loại hướng biến động cổ phiếu Mỹ trong ngày giao dịch tiếp theo. Hiệu quả của mô hình sẽ được đánh giá thông qua so sánh với các mô hình cơ sở, thí nghiệm loại bỏ thành phần (Ablation Study), so sánh cơ chế Fusion và đánh giá ngoài mẫu theo nguyên tắc Point-in-Time.

---

## 2.7. Tổng kết chương

Chương này đã trình bày cơ sở lý thuyết và tổng quan các nghiên cứu liên quan đến kiến trúc RA-DT-LSTM được đề xuất.

Thứ nhất, chương đã giới thiệu bài toán dự báo thị trường chứng khoán, bao gồm những đặc điểm của chuỗi thời gian tài chính, tính không dừng, hiện tượng cụm biến động và vai trò của thông tin tài chính bên ngoài.

Thứ hai, chương đã phân tích kiến trúc RNN và LSTM. LSTM cung cấp nền tảng để học các phụ thuộc theo thời gian từ dữ liệu thị trường lịch sử, trong khi BiLSTM là phương án biểu diễn thay thế có khả năng xử lý chuỗi đầu vào lịch sử theo hai chiều.

Thứ ba, chương đã trình bày Retrieval-Augmented Generation và phương pháp điều chỉnh RAG cho dự báo tài chính. Những thành phần như tiền xử lý tài liệu, Embeddings, Sparse Retrieval, Dense Retrieval, Hybrid Retrieval, Reranking và Point-in-Time Filtering đã được phân tích.

Thứ tư, chương đã xem xét phân tích cảm xúc tài chính và học đa phương thức. FinBERT cung cấp bộ mã hóa văn bản chuyên ngành tài chính, trong khi Attention và Gated Fusion cung cấp những cơ chế tích hợp biểu diễn số và văn bản.

Cuối cùng, các nghiên cứu liên quan đã được so sánh nhằm xác định những cơ hội phương pháp luận mà nghiên cứu đề xuất hướng đến.

Dựa trên tổng quan lý thuyết, kiến trúc RA-DT-LSTM được đề xuất sẽ nghiên cứu sự kết hợp của:

1. Các quan sát thị trường số lịch sử thông qua BiLSTM.
2. Tin tức tài chính thông qua truy xuất theo thời điểm.
3. Biểu diễn tài liệu tài chính thông qua FinBERT.
4. Tích hợp dữ liệu số và văn bản thông qua Cross-Attention và Gated Fusion.
5. Hồi quy lợi suất và phân loại hướng biến động thông qua hai đầu dự báo riêng biệt.

Chương tiếp theo sẽ trình bày phương pháp nghiên cứu, tập dữ liệu, quy trình tiền xử lý, chiến lược truy xuất và thiết kế thực nghiệm được sử dụng để khảo sát kiến trúc đề xuất.

---

# CHƯƠNG 3. PHƯƠNG PHÁP NGHIÊN CỨU

## 3.1. Tổng quan phương pháp nghiên cứu

Nghiên cứu xây dựng mô hình **RA-DT-LSTM (Retrieval-Augmented Dual-Task LSTM)** nhằm dự báo biến động giá cổ phiếu trong ngắn hạn thông qua việc kết hợp dữ liệu thị trường lịch sử và thông tin từ các bản tin tài chính. Phương pháp nghiên cứu được xây dựng dựa trên ba thành phần chính: mô hình hóa chuỗi thời gian bằng mạng LSTM, khai thác thông tin ngữ nghĩa từ tài liệu tài chính thông qua cơ chế Retrieval-Augmented Generation (RAG), và học đa nhiệm nhằm đồng thời giải quyết bài toán dự báo giá trị lợi suất và phân loại xu hướng thị trường.

Dữ liệu thị trường phản ánh diễn biến định lượng của cổ phiếu thông qua các thuộc tính như giá mở cửa, giá cao nhất, giá thấp nhất, giá đóng cửa và khối lượng giao dịch. Trong khi đó, các bản tin tài chính cung cấp thông tin định tính liên quan đến doanh nghiệp, ngành kinh tế và những sự kiện có khả năng ảnh hưởng đến giá cổ phiếu. Việc kết hợp hai nguồn dữ liệu này cho phép mô hình khai thác đồng thời đặc điểm biến động trong quá khứ và bối cảnh thông tin tại thời điểm dự báo.

Kiến trúc RA-DT-LSTM được tổ chức thành năm giai đoạn chính:

1. Thu thập và tiền xử lý dữ liệu thị trường cùng dữ liệu tin tức tài chính.
2. Xây dựng biểu diễn chuỗi thời gian bằng bộ mã hóa LSTM.
3. Xây dựng cơ sở tri thức tin tức và thực hiện truy xuất tài liệu theo cơ chế kết hợp BM25 và tìm kiếm ngữ nghĩa.
4. Kết hợp biểu diễn thị trường với biểu diễn tin tức thông qua Cross-Attention và Gated Fusion.
5. Sử dụng hai nhánh đầu ra để thực hiện dự báo lợi suất và phân loại xu hướng giá cổ phiếu.

Mục tiêu của kiến trúc là tận dụng khả năng học phụ thuộc theo thời gian của LSTM, khả năng khai thác thông tin ngữ nghĩa của mô hình ngôn ngữ tài chính và khả năng học đồng thời nhiều nhiệm vụ của kiến trúc đa nhiệm.

## 3.2. Thu thập dữ liệu

### 3.2.1. Nguồn dữ liệu thị trường và tin tức tài chính

Nghiên cứu sử dụng bộ dữ liệu FNSPID (Financial News and Stock Price Integration Dataset) làm nguồn dữ liệu chính cho quá trình xây dựng hệ thống dự báo. Bộ dữ liệu này cung cấp thông tin về giá cổ phiếu và các bản tin tài chính, tạo điều kiện thuận lợi cho việc nghiên cứu mối quan hệ giữa thông tin thị trường và diễn biến giá cổ phiếu [13].

Dữ liệu thị trường được sử dụng dưới dạng chuỗi thời gian theo ngày giao dịch. Các thuộc tính cơ bản bao gồm:

| Thuộc tính | Ký hiệu | Ý nghĩa                                 |
| ------------ | --------- | ----------------------------------------- |
| Open         | $O_t$   | Giá mở cửa tại ngày $t$            |
| High         | $H_t$   | Giá cao nhất tại ngày $t$           |
| Low          | $L_t$   | Giá thấp nhất tại ngày $t$         |
| Close        | $C_t$   | Giá đóng cửa tại ngày $t$         |
| Volume       | $V_t$   | Khối lượng giao dịch tại ngày $t$ |

Trong đó, $t$ biểu thị ngày giao dịch. Các thuộc tính giá và khối lượng giao dịch là cơ sở để tính toán những đặc trưng khác và xây dựng đặc trưng đầu vào cho mô hình LSTM. Dữ liệu được liên kết theo mã cổ phiếu và thời gian. Việc đồng bộ giữa các bản ghi thị trường và bản tin tài chính được thực hiện dựa trên thông tin định danh doanh nghiệp, mã cổ phiếu và thời điểm tương ứng. Đối với dữ liệu giá, nghiên cứu sử dụng giá đóng cửa (Close) đã được điều chỉnh cho chia tách để tính lợi suất. Không sử dụng Adjusted Close do cơ sở tính của cột này thay đổi vào ngày 2020-07-06, có thể tạo ra bước nhảy không phản ánh biến động thị trường.

Dữ liệu tin tức tài chính được sử dụng nhằm bổ sung thông tin ngữ nghĩa cho quá trình dự báo. Mỗi bản tin có thể bao gồm tiêu đề, nội dung, thời gian xuất bản, nguồn tin và thông tin liên quan đến doanh nghiệp hoặc mã cổ phiếu. Khác với dữ liệu thị trường có cấu trúc dạng số, dữ liệu tin tức tồn tại dưới dạng văn bản tự nhiên. Do đó, quá trình xử lý cần chuyển đổi nội dung văn bản thành biểu diễn số để mô hình có thể khai thác. Các bản tin được tổ chức thành tài liệu độc lập và liên kết với thực thể doanh nghiệp tương ứng. Thông tin về thời gian xuất bản đóng vai trò quan trọng trong việc xác định tính hợp lệ của tài liệu tại thời điểm dự báo.

### 3.2.2. Liên kết hai nguồn dữ liệu

Hai nguồn dữ liệu được liên kết thông qua mã cổ phiếu và thời gian. Với mỗi ngày giao dịch $t$, hệ thống xác định chuỗi dữ liệu thị trường lịch sử và tập hợp tin tức có liên quan đến cổ phiếu đang được dự báo.

Quá trình liên kết được biểu diễn như sau:

$$
D_t = \left(X_t, N_t\right)
$$

Trong đó:

- $X_t$ là dữ liệu thị trường tại thời điểm $t$.
- $N_t$ là tập hợp bản tin tài chính liên quan đến cổ phiếu tại thời điểm $t$.
- $D_t$ là tập dữ liệu kết hợp được sử dụng trong quá trình xây dựng mẫu huấn luyện.

Việc liên kết dữ liệu được thực hiện theo nguyên tắc thời gian nhằm bảo đảm thông tin được sử dụng trong dự báo thực sự có thể quan sát được tại thời điểm đó.

## 3.3. Tiền xử lý dữ liệu

### 3.3.1. Kiểm tra và đánh giá chất lượng dữ liệu

Trước khi xây dựng mô hình, dữ liệu được tiến hành kiểm tra nhằm xác định các vấn đề về chất lượng và tính nhất quán. Quá trình này tập trung vào các khía cạnh:

- Giá trị bị thiếu trong các thuộc tính dữ liệu.
- Bản ghi trùng lặp.
- Giá trị không hợp lệ hoặc bất thường.
- Sự không đồng nhất về định dạng ngày tháng.
- Sự thiếu liên tục trong chuỗi thời gian giao dịch.
- Sự không nhất quán giữa mã cổ phiếu và thông tin doanh nghiệp.
- Sự thiếu hoặc sai lệch thông tin thời gian của các bản tin tài chính.

Đối với dữ liệu tài chính, giá trị bị thiếu không đồng nghĩa với việc dữ liệu bị lỗi trong mọi trường hợp. Chẳng hạn, một ngày không có giao dịch có thể xuất phát từ ngày nghỉ lễ hoặc lịch giao dịch của sở giao dịch. Ngược lại, sự thiếu hụt dữ liệu trong một ngày giao dịch hợp lệ có thể làm gián đoạn chuỗi thời gian và ảnh hưởng đến quá trình xây dựng mẫu đầu vào.

Do đó, việc xử lý dữ liệu thiếu được thực hiện dựa trên bản chất của từng thuộc tính và nguyên nhân phát sinh giá trị thiếu, thay vì áp dụng một phương pháp thay thế thống nhất cho toàn bộ dữ liệu. Đối với những khoảng trống dữ liệu kéo dài, mức độ thiếu hụt được đánh giá trên cả số lượng bản ghi và độ dài khoảng thời gian bị gián đoạn. Việc xử lý được xem xét theo từng mã cổ phiếu để hạn chế làm sai lệch đặc điểm biến động riêng của từng chuỗi thời gian. Các bản ghi không đáp ứng điều kiện dữ liệu đầu vào hợp lệ được loại khỏi quá trình huấn luyện. Giá trị mục tiêu không được nội suy hoặc thay thế bằng các giá trị ước lượng, nhằm tránh tạo ra nhãn dự báo không có cơ sở từ dữ liệu quan sát thực tế.

### 3.3.2. Xây dựng đặc trưng

Từ dữ liệu giá và khối lượng giao dịch, nghiên cứu xây dựng các đặc trưng nhằm biểu diễn những khía cạnh khác nhau của diễn biến thị trường. Các đặc trưng được sử dụng gồm:

| Đặc trưng      | Công thức                                  | Ý nghĩa                                             |
| ----------------- | -------------------------------------------- | ----------------------------------------------------- |
| Daily Log Return  | $\ln(C_t/C_{t-1})$                         | Lợi suất logarit hằng ngày                        |
| RSI14             | Chỉ số RSI với chu kỳ 14 phiên          | Đo lường động lượng giá                       |
| Normalized MACD   | MACD được chuẩn hóa                     | Phản ánh xu hướng và động lượng              |
| Price-to-SMA10    | $C_t/SMA_{10,t}-1$                         | Vị trí giá so với trung bình 10 phiên           |
| Price-to-SMA20    | $C_t/SMA_{20,t}-1$                         | Vị trí giá so với trung bình 20 phiên           |
| Volatility20      | Độ lệch chuẩn lợi suất trong 20 phiên | Đo lường mức độ biến động                    |
| Log Volume Change | $\ln(V_t/V_{t-1})$                         | Biến động tương đối của khối lượng         |
| Volume Z-score20  | Z-score khối lượng trong 20 phiên        | Mức độ bất thường của khối lượng giao dịch |

**Lợi suất logarit hằng ngày** được xác định theo công thức:

$$
r_t = \ln\left(\frac{C_t}{C_{t-1}}\right)
$$

Trong đó $C_t$ và $C_{t-1}$ lần lượt là giá đóng cửa tại ngày $t$ và ngày giao dịch liền trước. **Đường trung bình động đơn giản (SMA)** với chu kỳ $k$ được tính như sau:

$$
SMA_{k,t} = \frac{1}{k}\sum_{i=0}^{k-1} C_{t-i}
$$

Các đặc trưng Price-to-SMA được tính bằng tỷ lệ giữa giá đóng cửa và đường trung bình động tương ứng:

$$
P\text{-}SMA_{k,t} = \frac{C_t}{SMA_{k,t}} - 1
$$

Giá trị lớn hơn 0 thể hiện giá đóng cửa cao hơn mức trung bình trong chu kỳ tương ứng; ngược lại, giá trị nhỏ hơn 0 thể hiện giá đóng cửa thấp hơn mức trung bình. **Chỉ số RSI** được tính từ mức tăng và mức giảm giá trong một khoảng thời gian xác định:

$$
RSI_t = 100 - \frac{100}{1+RS_t}
$$

Trong đó:

$$
RS_t = \frac{AverageGain_t}{AverageLoss_t}
$$

Nghiên cứu sử dụng chu kỳ 14 phiên để xây dựng đặc trưng RSI14. **Chỉ báo MACD** được xác định thông qua chênh lệch giữa hai đường trung bình động hàm mũ:

$$
MACD_t = \frac{EMA_{12,t}-EMA_{26,t}}{C_t}
$$

Giá trị MACD được chuẩn hóa nhằm giảm sự khác biệt về thang đo giữa các cổ phiếu và các giai đoạn giá khác nhau. **Độ biến động trong 20 phiên** được xác định thông qua độ lệch chuẩn của lợi suất:

$$
Volatility_{20,t} =
\sqrt{\frac{1}{20}\sum_{i=0}^{19}
(r_{t-i}-\bar r_t)^2}
$$

Trong đó $\bar r_t$ là lợi suất trung bình trong cửa sổ 20 phiên tương ứng. **Thay đổi logarit khối lượng giao dịch** được tính bằng:

$$
VolumeChange_t =
\ln\left(\frac{V_t}{V_{t-1}}\right)
$$

Đối với Volume Z-score20:

$$
VolumeZ_{20,t} =
\frac{V_t-\mu_{V,t}}{\sigma_{V,t}}
$$

Trong đó $\mu_{V,t}$ và $\sigma_{V,t}$ lần lượt là giá trị trung bình và độ lệch chuẩn của khối lượng giao dịch trong cửa sổ 20 phiên. Toàn bộ các đặc trưng được tính toán dựa trên dữ liệu tại thời điểm hiện tại và các thời điểm trong quá khứ. Không sử dụng dữ liệu thuộc các phiên giao dịch tương lai trong quá trình tính toán đặc trưng.

### 3.3.3. Chuẩn hóa dữ liệu

Các đặc trưng có miền giá trị và đơn vị đo khác nhau. Do đó, dữ liệu được chuẩn hóa trước khi đưa vào mô hình LSTM nhằm hạn chế ảnh hưởng của sự chênh lệch thang đo. Nghiên cứu sử dụng chuẩn hóa z-score, giá trị sau chuẩn hóa được tính như sau:

$$
x' = \frac{x-\mu}{\sigma}
$$

Trong đó $\mu$ và $\sigma$ là trung bình và độ lệch chuẩn của đặc trưng trên tập dữ liệu huấn luyện. Các tham số chuẩn hóa được xác định từ tập huấn luyện và sử dụng thống nhất cho tập validation và test. Việc không tính toán lại các tham số chuẩn hóa trên toàn bộ dữ liệu giúp hạn chế rò rỉ thông tin từ các giai đoạn tương lai vào quá trình huấn luyện.

### 3.3.4. Xây dựng chuỗi đầu vào

Dữ liệu thị trường sau khi xử lý được tổ chức thành các cửa sổ thời gian có độ dài cố định để phục vụ quá trình huấn luyện LSTM.

Giả sử:

- $T$ là thời điểm dự báo.
- $L$ là độ dài chuỗi đầu vào.
- $F$ là số lượng đặc trưng thị trường.

Đầu vào của mô hình được biểu diễn dưới dạng ma trận:

$$
X_T =
\begin{bmatrix}
x_{T-L+1} \\
x_{T-L+2} \\
\vdots \\
x_T
\end{bmatrix}
\in \mathbb{R}^{L\times F}
$$

Trong đó mỗi hàng biểu diễn vector đặc trưng của một ngày giao dịch. Mục tiêu dự báo là lợi suất của ngày giao dịch tiếp theo:

$$
y_T^{reg} = \ln\left(\frac{C_{T+1}}{C_T}\right)
$$

Nhãn phân loại xu hướng được xác định như sau:

$$
y_T^{cls} =
\begin{cases}
1, & \text{nếu } y_T^{reg}>0 \\
0, & \text{nếu } y_T^{reg}\leq 0
\end{cases}
$$

Như vậy, mỗi mẫu dữ liệu bao gồm chuỗi đặc trưng thị trường trong $L$ phiên gần nhất, thông tin tin tức tương ứng và hai nhãn mục tiêu cho nhiệm vụ hồi quy và phân loại.

## 3.4. Kiến trúc mô hình RA-DT-LSTM

### 3.4.1. Tổng quan kiến trúc

Kiến trúc RA-DT-LSTM kết hợp hai nhánh thông tin đầu vào: dữ liệu thị trường lịch sử và dữ liệu tin tức tài chính được truy xuất từ cơ sở tri thức. Nhánh thị trường sử dụng LSTM để mã hóa chuỗi đặc trưng thành biểu diễn trạng thái thị trường. Nhánh tin tức sử dụng FinBERT và hệ thống truy xuất kết hợp để tạo ra tập biểu diễn ngữ nghĩa từ những tài liệu liên quan. Hai loại biểu diễn được đưa vào tầng Cross-Attention để xác định mức độ liên quan giữa trạng thái thị trường và thông tin tin tức. Sau đó, Gated Fusion được sử dụng để kết hợp hai nguồn thông tin trước khi chuyển đến các tầng dự báo đa nhiệm.

### 3.4.2. Bộ mã hóa dữ liệu thị trường bằng LSTM

Dữ liệu thị trường được đưa vào mô hình dưới dạng chuỗi thời gian:

$$
X_T \in \mathbb{R}^{L\times F}
$$

Trong đó $L$ là độ dài chuỗi đầu vào và $F$ là số lượng đặc trưng. LSTM được sử dụng để học các mối quan hệ phụ thuộc theo thời gian trong chuỗi dữ liệu. Tại mỗi bước thời gian $t$, trạng thái của LSTM được cập nhật thông qua các cổng điều khiển.

**A. Forget Gate – Cổng quên**

$$
f_t = \sigma(W_f[h_{t-1},x_t]+b_f)
$$

**B. Input Gate – Cổng đầu vào**

$$
i_t = \sigma(W_i[h_{t-1},x_t]+b_i)
$$

**C. Candidate Cell State – Trạng thái ứng viên**

$$
\widetilde{C}_t = \tanh(W_C[h_{t-1},x_t]+b_C)
$$

**D. Cell State – Trạng thái bộ nhớ**

$$
C_t = f_t\odot C_{t-1}
+i_t\odot\widetilde{C}_t
$$

**E. Output Gate – Cổng đầu ra**

$$
o_t = \sigma(W_o[h_{t-1},x_t]+b_o)
$$

**F. Hidden State – Trạng thái ẩn**

$$
h_t = o_t\odot\tanh(C_t)
$$

Trong đó:

- $x_t$ là vector đặc trưng tại bước thời gian $t$.
- $h_t$ là trạng thái ẩn.
- $C_t$ là trạng thái bộ nhớ.
- $\sigma$ là hàm sigmoid.
- $\odot$ biểu thị phép nhân từng phần tử.
- $W$ và $b$ là các tham số có thể học của mô hình.

Sau khi xử lý toàn bộ chuỗi đầu vào, trạng thái ẩn cuối cùng được sử dụng làm biểu diễn thị trường:

$$
H_T^{market} = h_T
$$

Biểu diễn này chứa thông tin về các đặc điểm biến động giá và khối lượng giao dịch trong cửa sổ thời gian đầu vào.

## 3.5. Các chỉ số đánh giá

### 3.5.1. Đánh giá nhiệm vụ hồi quy

Nhiệm vụ hồi quy được đánh giá bằng ba chỉ số chính: MAE, MSE và RMSE.

**Mean Absolute Error (MAE):**

$$
MAE =
\frac{1}{N}\sum_{i=1}^{N}
|y_i-\widehat{y}_i|
$$

MAE đo lường sai số tuyệt đối trung bình giữa giá trị thực tế và giá trị dự báo. Giá trị MAE càng nhỏ thể hiện độ chính xác dự báo càng cao theo tiêu chí này.

**Mean Squared Error (MSE):**

$$
MSE =
\frac{1}{N}\sum_{i=1}^{N}
(y_i-\widehat{y}_i)^2
$$

MSE tính toán trung bình bình phương sai số và làm tăng mức phạt đối với những dự báo có sai số lớn.

**Root Mean Squared Error (RMSE):**

$$
RMSE =
\sqrt{
\frac{1}{N}\sum_{i=1}^{N}
(y_i-\widehat{y}_i)^2
}
$$

RMSE có cùng đơn vị với biến mục tiêu và được sử dụng để đánh giá mức độ sai lệch của giá trị dự báo.

### 3.5.2. Đánh giá nhiệm vụ phân loại

Nhiệm vụ phân loại được đánh giá bằng Accuracy, Precision, Recall, F1-score và ROC-AUC.

**Accuracy:**

$$
Accuracy =
\frac{TP+TN}{TP+TN+FP+FN}
$$

**Precision:**

$$
Precision =
\frac{TP}{TP+FP}
$$

**Recall:**

$$
Recall =
\frac{TP}{TP+FN}
$$

**F1-score:**

$$
F1 =
2\cdot
\frac{Precision\cdot Recall}
{Precision+Recall}
$$

Trong đó:

- $TP$: Số trường hợp dự báo tăng và thực tế tăng.
- $TN$: Số trường hợp dự báo giảm hoặc không tăng và thực tế giảm hoặc không tăng.
- $FP$: Số trường hợp dự báo tăng nhưng thực tế không tăng.
- $FN$: Số trường hợp dự báo không tăng nhưng thực tế tăng.

ROC-AUC được sử dụng để đánh giá khả năng phân biệt giữa hai lớp của mô hình trên nhiều ngưỡng phân loại khác nhau. Giá trị ROC-AUC càng cao thể hiện khả năng phân biệt hai lớp càng tốt. Ngoài ra, Matthews Correlation Coefficient (MCC) được sử dụng như một chỉ số bổ sung nhằm đánh giá chất lượng phân loại trong trường hợp tỷ lệ giữa hai lớp không cân bằng:

$$
MCC =
\frac{TP\cdot TN-FP\cdot FN}
{\sqrt{
(TP+FP)(TP+FN)(TN+FP)(TN+FN)
}}
$$

MCC có giá trị trong khoảng từ $-1$ đến $1$. Giá trị gần $1$ thể hiện khả năng phân loại tốt, giá trị gần $0$ thể hiện mức tương quan thấp và giá trị gần $-1$ thể hiện dự báo ngược với nhãn thực tế.

### 3.5.3. Đánh giá hiệu quả tổng thể

Hiệu quả của mô hình được đánh giá trên cả hai nhiệm vụ hồi quy và phân loại. Việc đánh giá kết hợp cho phép phân biệt giữa khả năng dự báo độ lớn biến động và khả năng xác định chính xác chiều hướng biến động của cổ phiếu. Đối với bài toán dự báo tài chính, một mô hình có sai số hồi quy thấp không nhất thiết có khả năng phân loại xu hướng tốt. Tương tự, một mô hình có độ chính xác phân loại cao không đồng nghĩa với việc dự báo chính xác độ lớn lợi suất. Do đó, kết quả thực nghiệm được trình bày riêng theo từng nhóm chỉ số, đồng thời sử dụng các kết quả ablation để phân tích đóng góp của từng thành phần kiến trúc.

## Tài liệu tham khảo

**[1]** M. M. Kumbure, C. Lohrmann, P. Luukka, and J. Porras, "Machine learning techniques and data for stock market forecasting: A literature review," _Expert Systems with Applications_, vol. 197, Art. no. 116659, 2022.

**[2]** O. B. Sezer, M. U. Gudelek, and A. M. Ozbayoglu, "Financial time series forecasting with deep learning: A systematic literature review: 2005–2019," _Applied Soft Computing_, vol. 90, Art. no. 106181, 2020.

**[3]** P. C. Tetlock, "Giving Content to Investor Sentiment: The Role of Media in the Stock Market," _The Journal of Finance_, vol. 62, no. 3, pp. 1139–1168, 2007.

**[4]** S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," _Neural Computation_, vol. 9, no. 8, pp. 1735–1780, 1997.

**[5]** T. Fischer and C. Krauss, "Deep learning with long short-term memory networks for financial market predictions," _European Journal of Operational Research_, vol. 270, no. 2, pp. 654–669, 2018.

**[6]** A. Thakkar and K. Chaudhari, "A comprehensive survey on deep neural networks for stock market: The need, challenges, and future directions," _Expert Systems with Applications_, vol. 177, Art. no. 114800, 2021.

**[7]** P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in _Advances in Neural Information Processing Systems_, vol. 33, 2020.

**[8]** D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," arXiv preprint arXiv:1908.10063, 2019.

**[9]** C.-T. Lin, Y.-K. Wang, P.-L. Huang, Y. Shi, and Y.-C. Chang, "Spatial-temporal attention-based convolutional network with text and numerical information for stock price prediction," _Neural Computing and Applications_, vol. 34, pp. 14387–14395, 2022.

**[10]** A. Vaswani et al., "Attention Is All You Need," in _Advances in Neural Information Processing Systems_, vol. 30, 2017.

**[11]** S. Yang, D. Wang, H. Zheng, and R. Jin, "TimeRAG: Boosting LLM Time Series Forecasting via Retrieval-Augmented Generation," arXiv preprint arXiv:2412.16643, 2024; published at ICASSP 2025.

**[12]** M. Xiao et al., "Enhancing Financial Time-Series Forecasting with Retrieval-Augmented Large Language Models," arXiv preprint arXiv:2502.05878, 2025.

**[13]** Z. Dong, X. Fan, and Z. Peng, "FNSPID: A Comprehensive Financial News Dataset in Time Series," arXiv preprint arXiv:2402.06698, 2024.
