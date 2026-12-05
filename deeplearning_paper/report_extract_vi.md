# Trích nguyên văn từ `deeplearning_paper/` (Tiếng Việt)

Đây là phần nguyên văn (abstract) của các bài báo, dịch sang tiếng Việt. Không phải bản tóm tắt; nội dung giữ theo bản gốc. Số tham chiếu khớp với `Untitled 36.md` §2.8. Mỗi mục ghi rõ file PDF nguồn.

## [1] Kumbure, Lohrmann, Luukka & Porras (2022)

Nguồn: `main.pdf`, Abstract.

> Trong tổng quan tài liệu này, chúng tôi khảo sát các kỹ thuật học máy được áp dụng cho dự báo thị trường chứng khoán. Trọng tâm là các thị trường chứng khoán được nghiên cứu trong tài liệu và các loại biến được dùng làm đầu vào cho các kỹ thuật học máy dự báo các thị trường này. Chúng tôi đã xem xét 138 bài báo trên tạp chí xuất bản từ 2000 đến 2019. Đóng góp chính của tổng quan là: (1) khảo sát sâu dữ liệu, đặc biệt là các thị trường và chỉ số được dự báo, cùng 2.173 biến duy nhất được dùng cho dự báo chứng khoán, gồm chỉ báo kỹ thuật, biến vĩ mô và chỉ báo cơ bản; và (2) đánh giá chuyên sâu các kỹ thuật học máy và biến thể được triển khai cho dự báo. Ngoài ra, chúng tôi cung cấp phân tích thư mục các bài báo này, làm nổi bật các công trình và bài viết có ảnh hưởng nhất.


Nguồn: `main.pdf`, §2.2 "Machine learning".

> Trong tài liệu, nhiều biến thể kỹ thuật học máy đã được phát triển để áp dụng cho dự báo thị trường chứng khoán. Trong số đó, mạng nơ-ron nhân tạo (ANN) (Nermend & Alsakaa, 2017; O'Connor & Madden, 2006), máy vector hỗ trợ (SVM) (Cao & Tay, 2001; Huang et al., 2005) và các biến thể của chúng (Ebrahimpour et al., 2011; Enke & Thawornwong, 2005; Pan et al., 2017) là những phương pháp được áp dụng thường xuyên nhất vì chúng đã cho kết quả đầy hứa hẹn trong dự báo.

Nguồn: `main.pdf`, §5.3 "Variables for stock and index prediction".

> Tiểu mục lớn nhất tính đến nay là nhóm "Return", chứa các biến như lợi suất kỳ trước (14 lần) và lợi suất 10 kỳ gần nhất (12 lần). ... Đứng thứ ba là "Relative Strength Index" (RSI) với 14 kỳ (30 lần), 6 kỳ (11 lần) và 5 kỳ (11 lần) là các cửa sổ thời gian được áp dụng phổ biến nhất.

> Không ngạc nhiên, tất cả các biến nêu trên cũng có thể được tìm thấy trong 30 biến hàng đầu. Cụ thể, RSI 14 kỳ xếp thứ nhất trong tất cả các chỉ báo kỹ thuật.

## [2] Sezer, Gudelek & Ozbayoglu (2020)

Nguồn: `Financial time series forecasting with deep learning _ A ... Sezer ... .pdf`, Abstract.

> Dự báo chuỗi thời gian tài chính chắc chắn là lựa chọn hàng đầu của trí tuệ tính toán đối với các nhà nghiên cứu tài chính trong cả học thuật và ngành tài chính, nhờ phạm vi ứng dụng rộng và tác động lớn. Các nhà nghiên cứu học máy (ML) đã tạo ra nhiều mô hình, và một lượng lớn nghiên cứu đã được công bố. Do đó, tồn tại nhiều tổng quan về các nghiên cứu ML trong dự báo chuỗi thời gian tài chính. Gần đây, các mô hình học sâu (DL) xuất hiện trong lĩnh vực này với kết quả vượt trội đáng kể so với các đối tác ML truyền thống. Dù mối quan tâm đến việc phát triển mô hình dự báo chuỗi thời gian tài chính ngày càng tăng, vẫn thiếu các bài tổng quan chỉ tập trung vào DL cho tài chính. Vì vậy, động lực của bài báo là cung cấp tổng quan tài liệu toàn diện về các nghiên cứu DL trong triển khai dự báo chuỗi thời gian tài chính. Chúng tôi không chỉ phân loại các nghiên cứu theo lĩnh vực triển khai dự báo dự kiến, như dự báo chỉ số, forex và hàng hóa, mà còn nhóm chúng theo lựa chọn mô hình DL, như Mạng nơ-ron tích chập (CNN), Mạng niềm tin sâu (DBN) và Long-Short Term Memory (LSTM). Chúng tôi cũng cố gắng hình dung tương lai của lĩnh vực bằng cách nêu bật các trở ngại và cơ hội có thể có vì lợi ích của các nhà nghiên cứu quan tâm.


Nguồn: `... Sezer ... .pdf`, tiêu đề.

> Dự báo chuỗi thời gian tài chính bằng học sâu: Tổng quan tài liệu hệ thống: 2005–2019

Nguồn: `... Sezer ... .pdf`, §5 "Current snapshot of the field".

> Phân tích kỹ Hình 11 cho thấy rõ ưu thế của các mô hình dựa trên RNN (65 bài) so với tất cả các lựa chọn mô hình DL khác, tiếp theo là DMLP (23 bài) và CNN (20 bài). ... RNN là mô hình tổng quát với nhiều phiên bản, gồm LSTM và GRU. Với RNN, các nhà nghiên cứu chủ yếu ưu tiên LSTM do giai đoạn phát triển mô hình tương đối đơn giản; tuy nhiên các loại RNN khác cũng phổ biến. ... Do đó, rõ ràng LSTM là mô hình DL phổ biến nhất cho các nghiên cứu dự báo và hồi quy chuỗi thời gian tài chính.

## [3] Tetlock (2007)

Nguồn: `Media_Sentiment_JF.pdf`, Abstract.

> Tôi đo định lượng bản chất tương tác của truyền thông với thị trường chứng khoán bằng nội dung hằng ngày từ một chuyên mục phổ biến của Wall Street Journal. Tôi nhận thấy bi quan cao trên truyền thông dự báo áp lực giảm giá thị trường, sau đó là sự hồi quy về các yếu tố cơ bản, và mức bi quan cao hoặc thấp bất thường dự báo khối lượng giao dịch lớn. Những kết quả này và các kết quả khác nhất quán với các mô hình lý thuyết về nhà giao dịch nhiễu và thanh khoản. Tuy nhiên, bằng chứng không nhất quán với các lý thuyết coi nội dung truyền thông là đại diện cho thông tin mới về giá trị tài sản cơ bản, là đại diện cho biến động thị trường, hoặc là một yếu tố phụ không liên quan đến thị trường tài sản.

## [4] Hochreiter & Schmidhuber (1997)

Nguồn: `lstm1997-2024head.pdf`, Abstract. **Lưu ý:** lớp văn bản của PDF bị lỗi mã hóa (không có ToUnicode dùng được); môi trường này không có dữ liệu OCR. Abstract chuẩn được chép lại dưới đây và được đánh dấu là không trích tự động từ file này.

> Học cách lưu giữ thông tin qua những khoảng thời gian dài bằng lan truyền ngược theo thời gian mất rất nhiều thời gian, chủ yếu do dòng lỗi suy giảm không đủ. Chúng tôi điểm lại ngắn gọn phân tích của Hochreiter (1991) về vấn đề này, rồi giải quyết bằng cách giới thiệu một phương pháp mới, hiệu quả, dựa trên gradient gọi là long short-term memory (LSTM). Cắt gradient ở nơi không gây hại, LSTM có thể học vượt qua các độ trễ thời gian tối thiểu vượt quá 1000 bước rời rạc bằng cách duy trì dòng lỗi hằng qua các băng chuyền lỗi hằng trong những đơn vị đặc biệt. Các đơn vị cổng nhân học cách mở và đóng quyền truy cập vào dòng lỗi hằng. LSTM mang tính cục bộ trong không gian và thời gian; độ phức tạp tính toán mỗi bước thời gian và mỗi trọng số là O(1). Các thí nghiệm với dữ liệu nhân tạo liên quan đến biểu diễn mẫu cục bộ, phân tán, giá trị thực và nhiễu. So với học hồi quy thời gian thực, lan truyền ngược qua thời gian, tương quan thác hồi quy, mạng Elman và chia đoạn chuỗi nơ-ron, LSTM dẫn đến nhiều lần chạy thành công hơn và học nhanh hơn nhiều. LSTM cũng giải được các bài toán độ trễ dài nhân tạo phức tạp mà các thuật toán mạng hồi quy trước đó chưa từng giải được.

Sử dụng phần thân / lưu ý trích dẫn: Báo cáo trình bày cổng quên, cổng vào và cổng ra. Phần thân bài 1997 định nghĩa cổng vào, cổng ra và cell state (băng chuyền lỗi hằng); **cổng quên được Gers, Schmidhuber & Cummins (2000) giới thiệu**, "Learning to Forget: Continual Prediction with LSTM". Lớp văn bản PDF cục bộ bị lỗi nên không thể trích nguyên văn phần thân. Hãy trích Gers et al. (2000) cho cổng quên, hoặc mô tả phiên bản ba cổng là LSTM hiện đại thay vì gán cho [4].

## [5] Fischer & Krauss (2018)

Nguồn: `Deep learning with long short-term memory networks for ... Fischer ... .pdf`, Abstract.

> Mạng long short-term memory (LSTM) là một kỹ thuật hiện đại cho học chuỗi. Chúng ít được áp dụng cho dự báo chuỗi thời gian tài chính, nhưng vốn phù hợp với lĩnh vực này. Chúng tôi triển khai mạng LSTM để dự báo hướng biến động ngoài mẫu cho các cổ phiếu cấu thành S&P 500 từ 1992 đến 2015. Với lợi suất hằng ngày 0,46 phần trăm và tỷ lệ Sharpe 5,8 trước chi phí giao dịch, chúng tôi thấy LSTM vượt các phương pháp phân loại không có bộ nhớ, gồm random forest (RAF), mạng nơ-ron sâu (DNN) và bộ phân loại hồi quy logistic (LOG). Sự vượt trội so với thị trường chung rất rõ từ 1992 đến 2009, nhưng từ 2010, lợi suất vượt trội dường như đã bị kinh doanh chênh lệch làm biến mất, với lợi nhuận LSTM dao động quanh 0 sau chi phí giao dịch. Chúng tôi tiếp tục làm rõ các nguồn lợi nhuận, qua đó soi sáng hộp đen của mạng nơ-ron nhân tạo. Cụ thể, chúng tôi thấy một mẫu chung giữa các cổ phiếu được chọn giao dịch: chúng có biến động cao và hồ sơ lợi suất đảo chiều ngắn hạn. Tận dụng các phát hiện này, chúng tôi hình thức hóa một chiến lược đảo chiều ngắn hạn dựa trên luật, đạt 0,23 phần trăm trước chi phí giao dịch. Phân tích hồi quy tiếp theo cho thấy lợi suất LSTM có mức phơi nhiễm thấp với các nguồn rủi ro hệ thống phổ biến, kể cả so với ba mô hình chuẩn.

## [6] Thakkar & Chaudhari (2021)

Nguồn: `A comprehensive survey on deep neural networks for stock ... Thakkar ... .pdf`, Abstract.

> Thị trường chứng khoán là lĩnh vực hấp dẫn với nhiều nhà tổ chức và nhà đầu tư để rút ra dự báo hữu ích. Kiến thức cơ bản về thị trường chứng khoán có thể được sử dụng với các chỉ báo kỹ thuật để khảo sát các góc nhìn khác nhau của thị trường tài chính; ngoài ra, ảnh hưởng của các sự kiện, tin tức tài chính và/hoặc ý kiến đến quyết định của nhà đầu tư và do đó đến xu hướng thị trường đã được quan sát. Thông tin đó có thể được khai thác để đưa ra dự báo đáng tin cậy và đạt lợi nhuận cao hơn. Trí tuệ tính toán đã xuất hiện với nhiều kỹ thuật mạng nơ-ron sâu (DNN) để giải quyết các bài toán thị trường chứng khoán phức tạp. Trong bài báo này, chúng tôi nhằm tổng quan tầm quan trọng và nhu cầu của DNN trong lĩnh vực dự báo giá và xu hướng cổ phiếu; chúng tôi thảo luận khả năng áp dụng các biến thể DNN cho dữ liệu thị trường chứng khoán theo thời gian và mở rộng tổng quan để bao gồm các cách tiếp cận lai cũng như metaheuristic với DNN. Chúng tôi quan sát các hạn chế tiềm ẩn khi dùng các DNN khác nhau cho dự báo thị trường chứng khoán. Để đánh giá thực nghiệm, chúng tôi cũng thực hiện một loạt thí nghiệm dự báo thị trường chứng khoán với chín mô hình học sâu; chúng tôi phân tích tác động của các mô hình này đến dự báo dữ liệu thị trường. Chúng tôi cũng đánh giá hiệu năng từng mô hình với số đặc trưng khác nhau. Chúng tôi thảo luận thách thức cũng như hướng nghiên cứu tương lai tiềm năng, và kết thúc tổng quan bằng nghiên cứu thực nghiệm. Tổng quan này có thể được tham khảo cho các góc nhìn gần đây về dự báo thị trường chứng khoán dựa trên DNN, chủ yếu bao quát nghiên cứu từ 2017 đến 2020.


Nguồn: `... Thakkar ... .pdf`, §1.2 "Survey strategy".

> Các DNN liên quan được tìm bằng các thuật ngữ "deep neural network", "convolutional neural network" (CNN), "deep Q-network" (DQN), "recurrent neural network" (RNN), "long short-term memory" (LSTM), "gated recurrent unit" (GRU), "echo state network" (ESN), "restricted Boltzmann machine" (RBM), và "deep belief network" (DBN).

## [7] Lewis và cộng sự (2020)

Nguồn: `NeurIPS-2020-retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks-Paper.pdf`, Abstract.

> Các mô hình ngôn ngữ lớn tiền huấn luyện đã được chứng minh là lưu giữ tri thức thực tế trong tham số và đạt kết quả hiện đại (state-of-the-art) khi tinh chỉnh trên các tác vụ NLP hạ nguồn. Tuy nhiên, khả năng truy cập và thao tác tri thức một cách chính xác vẫn còn hạn chế, và do đó trên các tác vụ đòi hỏi tri thức, hiệu năng của chúng thua các kiến trúc chuyên biệt cho tác vụ. Ngoài ra, việc cung cấp nguồn gốc cho quyết định và cập nhật tri thức thế giới vẫn là vấn đề mở. Các mô hình tiền huấn luyện có cơ chế truy cập khả vi vào bộ nhớ phi tham số tường minh có thể khắc phục vấn đề này, nhưng đến nay mới chỉ được khảo sát cho các tác vụ trích xuất hạ nguồn. Chúng tôi khám phá một công thức tinh chỉnh đa dụng cho retrieval-augmented generation (RAG) — các mô hình kết hợp bộ nhớ tham số và phi tham số đã tiền huấn luyện cho sinh ngôn ngữ. Chúng tôi giới thiệu các mô hình RAG trong đó bộ nhớ tham số là một mô hình seq2seq đã tiền huấn luyện và bộ nhớ phi tham số là một chỉ mục vector dày đặc của Wikipedia, được truy cập bằng một neural retriever đã tiền huấn luyện. Chúng tôi so sánh hai công thức RAG: một công thức điều kiện trên cùng các đoạn được truy xuất cho toàn bộ chuỗi sinh, và một công thức có thể dùng các đoạn khác nhau cho mỗi token. Chúng tôi tinh chỉnh và đánh giá mô hình trên nhiều tác vụ NLP đòi hỏi tri thức, đạt state-of-the-art trên ba tác vụ QA miền mở, vượt các mô hình seq2seq tham số và các kiến trúc retrieve-and-extract chuyên biệt. Với các tác vụ sinh ngôn ngữ, chúng tôi thấy các mô hình RAG sinh ngôn ngữ cụ thể hơn, đa dạng hơn và đúng sự thật hơn so với một baseline seq2seq chỉ có tham số hiện đại.


Nguồn: `... RAG ... .pdf`, §2 "Methods" / §2.1 "Models".

> Để huấn luyện retriever và generator đầu-cuối, chúng tôi coi tài liệu được truy xuất là biến tiềm ẩn. ... Mô hình RAG-Sequence dùng cùng một tài liệu được truy xuất để sinh toàn bộ chuỗi. Về mặt kỹ thuật, nó coi tài liệu được truy xuất là một biến tiềm ẩn duy nhất được lấy biên để thu được xác suất seq2seq p(y|x) qua xấp xỉ top-K. Cụ thể, top K tài liệu được truy xuất bằng retriever, và generator tạo xác suất chuỗi đầu ra cho từng tài liệu, sau đó được lấy biên,

> p_RAG-Sequence(y|x) ≈ Σ_{z∈top-k(p(·|x))} p_η(z|x) p_θ(y|x, z)

## [8] Araci (2019)

Nguồn: `1908.10063v1.pdf`, Abstract.

> Phân tích cảm xúc tài chính là một tác vụ khó do ngôn ngữ chuyên ngành và thiếu dữ liệu gán nhãn trong lĩnh vực đó. Các mô hình đa dụng không đủ hiệu quả vì ngôn ngữ chuyên ngành được dùng trong ngữ cảnh tài chính. Chúng tôi giả thuyết rằng các mô hình ngôn ngữ tiền huấn luyện có thể giúp giải quyết vấn đề này vì chúng cần ít ví dụ gán nhãn hơn và có thể được huấn luyện thêm trên ngữ liệu chuyên ngành. Chúng tôi giới thiệu FinBERT, một mô hình ngôn ngữ dựa trên BERT, để giải quyết các tác vụ NLP trong lĩnh vực tài chính. Kết quả của chúng tôi cho thấy cải thiện ở mọi chỉ số đo lường so với kết quả state-of-the-art hiện tại trên hai bộ dữ liệu phân tích cảm xúc tài chính. Chúng tôi thấy rằng ngay cả với tập huấn luyện nhỏ hơn và chỉ tinh chỉnh một phần mô hình, FinBERT vẫn vượt các phương pháp học máy state-of-the-art.


Nguồn: `1908.10063v1.pdf`, §3.2.1 "Further pre-training".

> Với tiền huấn luyện thêm, chúng tôi thử hai cách. Cách thứ nhất là tiền huấn luyện mô hình trên một ngữ liệu tương đối lớn từ miền đích. Để làm vậy, chúng tôi tiền huấn luyện thêm một mô hình ngôn ngữ BERT trên ngữ liệu tài chính ... Cách thứ hai là tiền huấn luyện mô hình chỉ trên các câu từ tập dữ liệu phân loại huấn luyện.

Nguồn: `1908.10063v1.pdf`, §3.2.2 "FinBERT for text classification".

> Phân loại cảm xúc được thực hiện bằng cách thêm một lớp dense sau trạng thái ẩn cuối của token [CLS]. Đây là thực hành được khuyến nghị khi dùng BERT cho bất kỳ tác vụ phân loại nào [3]. Sau đó, mạng phân loại được huấn luyện trên tập dữ liệu cảm xúc gán nhãn.

## [9] Lin và cộng sự (2022)

Nguồn: `s00521-022-07234-0.pdf`, Abstract.

> Trên thị trường tài chính, dự báo giá cổ phiếu là tác vụ khó vì chịu ảnh hưởng của nhiều yếu tố. Các yếu tố này gồm thay đổi kinh tế, chính trị và sự kiện toàn cầu thường được ghi dưới dạng văn bản, chẳng hạn tin tức hằng ngày. Vì vậy, chúng tôi giả định thông tin văn bản trong thế giới thực có thể được dùng để dự báo hoạt động thị trường chứng khoán. Tuy nhiên, chỉ một vài công trình xem xét đồng thời thông tin văn bản và số để dự báo hoặc phân tích xu hướng cổ phiếu. Các công trình này dùng đặc trưng văn bản đã tiền xử lý làm đầu vào mô hình; do đó thông tin tiềm ẩn trong văn bản có thể bị mất vì quan hệ giữa văn bản và giá cổ phiếu không được xét đến. Trong bài báo này, chúng tôi đề xuất một mạng hợp nhất, tức mạng tích chập dựa trên attention không-thời gian (STACN), có thể tận dụng lợi thế của cơ chế attention, mạng nơ-ron tích chập và long short-term memory để trích xuất thông tin văn bản và số cho dự báo giá cổ phiếu. Nhờ sử dụng cơ chế attention, có thể trích xuất các đặc trưng văn bản đáng tin cậy, liên quan cao đến giá trị cổ phiếu, qua đó cải thiện hiệu năng tổng thể của mô hình. Kết quả thực nghiệm trên dữ liệu chứng khoán thực cho thấy mô hình STACN và sơ đồ huấn luyện của chúng tôi xử lý được cả dữ liệu văn bản và số, đạt độ chính xác cao trên các tác vụ hồi quy giá cổ phiếu. STACN được so sánh với CNN và LSTM ở các cấu hình khác nhau, ví dụ CNN chỉ dùng dữ liệu chứng khoán, CNN chỉ dùng tiêu đề tin tức và LSTM chỉ dùng dữ liệu chứng khoán. CNN chỉ xét dữ liệu chứng khoán và tiêu đề tin tức có sai số bình phương trung bình lần lượt là 28,3935 và 0,1814. Độ chính xác của LSTM là 0,0763. STACN đạt độ chính xác 0,0304, vượt CNN và LSTM trong các tác vụ hồi quy giá cổ phiếu.

## [10] Vaswani và cộng sự (2017)

Nguồn: `NIPS-2017-attention-is-all-you-need-Paper.pdf`, Abstract.

> Các mô hình chuyển đổi chuỗi chủ đạo dựa trên mạng nơ-ron hồi quy hoặc tích chập phức tạp gồm encoder và decoder. Các mô hình hiệu năng tốt nhất cũng kết nối encoder và decoder qua cơ chế attention. Chúng tôi đề xuất một kiến trúc mạng đơn giản mới, Transformer, chỉ dựa trên cơ chế attention, loại bỏ hoàn toàn hồi quy và tích chập. Thí nghiệm trên hai tác vụ dịch máy cho thấy các mô hình này vượt trội về chất lượng, đồng thời song song hóa tốt hơn và cần ít thời gian huấn luyện hơn đáng kể. Mô hình của chúng tôi đạt 28,4 BLEU trên tác vụ dịch Anh–Đức WMT 2014, cải thiện hơn 2 BLEU so với kết quả tốt nhất hiện có, kể cả các ensemble. Trên tác vụ dịch Anh–Pháp WMT 2014, mô hình của chúng tôi thiết lập điểm BLEU state-of-the-art mới cho một mô hình đơn là 41,0 sau 3,5 ngày huấn luyện trên tám GPU, chỉ bằng một phần nhỏ chi phí huấn luyện của các mô hình tốt nhất trong tài liệu.


Nguồn: `NIPS-2017-attention-is-all-you-need-Paper.pdf`, §3.2.1 "Scaled Dot-Product Attention".

> Chúng tôi gọi attention cụ thể của mình là "Scaled Dot-Product Attention" ... Đầu vào gồm các query và key có chiều d_k, và các value có chiều d_v. Chúng tôi tính tích vô hướng của query với tất cả key, chia mỗi tích cho √d_k, và áp dụng hàm softmax để thu được trọng số trên các value.

> Chúng tôi tính ma trận đầu ra như sau: Attention(Q, K, V) = softmax(QK^T / √d_k) V. (1)

## [11] Yang và cộng sự (2024)

Nguồn: `2412.16643v1.pdf`, Abstract.

> Dù sự trỗi dậy của các mô hình ngôn ngữ lớn (LLM) mang lại cơ hội mới cho dự báo chuỗi thời gian, các giải pháp dựa trên LLM hiện có đòi hỏi huấn luyện quá nhiều và khả năng chuyển giao hạn chế. Trước những thách thức này, chúng tôi đề xuất TimeRAG, một khung tích hợp Retrieval-Augmented Generation (RAG) vào các LLM dự báo chuỗi thời gian; khung này xây dựng cơ sở tri thức chuỗi thời gian từ các chuỗi lịch sử, truy xuất các chuỗi tham chiếu từ cơ sở tri thức có mẫu tương tự chuỗi truy vấn theo Dynamic Time Warping (DTW), và kết hợp các chuỗi tham chiếu này với truy vấn dự báo thành prompt văn bản cho LLM dự báo chuỗi thời gian. Thí nghiệm trên dữ liệu từ nhiều lĩnh vực cho thấy việc tích hợp RAG cải thiện độ chính xác dự báo của mô hình gốc trung bình 2,97%.

## [12] Xiao và cộng sự (2025)

Nguồn: `2502.05878v3.pdf`, Abstract.

> Dự báo chính xác biến động giá cổ phiếu là quan trọng cho việc ra quyết định tài chính, hỗ trợ các ứng dụng từ giao dịch thuật toán đến quản lý rủi ro. Tuy nhiên, tác vụ này vẫn khó vì khó truy xuất các mẫu tinh tế nhưng tác động cao từ dữ liệu chuỗi thời gian tài chính nhiễu, nơi các phương pháp truy xuất thông thường, dù dựa trên mô hình ngôn ngữ đa dụng hay tương đồng số đơn giản, thường không nắm bắt được các phụ thuộc thời gian phức tạp và tín hiệu đặc thù ngữ cảnh cần thiết cho dự báo thị trường chính xác. Để lấp khoảng trống này, chúng tôi giới thiệu FinSrag, khung retrieval-augmented generation (RAG) đầu tiên với một retriever chuyên ngành mới FinSeer cho dự báo chuỗi thời gian tài chính. FinSeer tận dụng cơ chế chọn ứng viên được tinh chỉnh bằng phản hồi LLM và mục tiêu huấn luyện dựa trên tương đồng để căn chỉnh truy vấn với các chuỗi có ảnh hưởng trong lịch sử, đồng thời lọc nhiễu tài chính. Cách huấn luyện này cho phép FinSeer xác định các đoạn dữ liệu chuỗi thời gian liên quan nhất cho các tác vụ dự báo hạ nguồn, khác với các phương pháp truy xuất dựa trên embedding hoặc khoảng cách trong các khung RAG hiện có. Các mẫu được truy xuất sau đó được đưa vào StockLLM, một LLM 1 tỷ tham số được tinh chỉnh cho dự báo biến động cổ phiếu, đóng vai trò xương sống sinh. Ngoài phương pháp truy xuất, chúng tôi làm giàu kho truy xuất bằng cách tuyển chọn bộ dữ liệu mới tích hợp nhiều chỉ báo tài chính hơn, nắm bắt các động lực thị trường từng bị bỏ qua. Thí nghiệm chứng minh FinSeer vượt các retriever văn bản và phương pháp truy xuất dựa trên khoảng cách truyền thống trong việc nâng cao độ chính xác dự báo của StockLLM, nhấn mạnh tầm quan trọng của các khung truy xuất chuyên ngành khi xử lý độ phức tạp của dữ liệu chuỗi thời gian tài chính.


Nguồn: `2502.05878v3.pdf`, Experiment / Experimental Settings.

> Thứ nhất, so với StockLLM trần và truy xuất ngẫu nhiên, FinSeer chứng minh tầm quan trọng cốt yếu của việc truy xuất thông tin thực sự có giá trị. Khi được huấn luyện trên một ngữ liệu dự báo biến động cổ phiếu toàn diện, StockLLM trần với đầu vào hạn chế chỉ gồm giá đóng cửa điều chỉnh năm ngày gần nhất cho hiệu năng không ổn định, dao động quanh mức đoán ngẫu nhiên. Tương tự, khi các chuỗi được truy xuất ngẫu nhiên được cung cấp như ngữ cảnh được cho là liên quan, chúng gây bất ổn định bằng cách gây nhầm lẫn tùy tiện hoặc đôi khi tình cờ có lợi cho quyết định của StockLLM.

## [13] Dong, Fan & Peng (2024)

Nguồn: `2402.06698v1.pdf`, Abstract.

> Dự báo thị trường tài chính sử dụng dữ liệu lịch sử để dự đoán giá cổ phiếu và xu hướng thị trường trong tương lai. Trước đây, các dự báo này tập trung vào phân tích thống kê các yếu tố định lượng, như giá cổ phiếu, khối lượng giao dịch, lạm phát và thay đổi sản xuất công nghiệp. Những tiến bộ gần đây của các mô hình ngôn ngữ lớn thúc đẩy phân tích tài chính tích hợp cả dữ liệu cảm xúc, đặc biệt là tin tức thị trường, và các yếu tố số. Tuy nhiên, phương pháp này thường gặp hạn chế do thiếu các bộ dữ liệu lớn kết hợp cả phân tích cảm xúc định lượng và định tính. Để giải quyết thách thức này, chúng tôi giới thiệu một bộ dữ liệu tài chính quy mô lớn, cụ thể là Financial News and Stock Price Integration Dataset (FNSPID). Bộ dữ liệu gồm 29,7 triệu giá cổ phiếu và 15,7 triệu bản ghi tin tức tài chính căn chỉnh thời gian cho 4.775 doanh nghiệp S&P 500, giai đoạn 1999–2023, lấy từ 4 trang web tin tức thị trường chứng khoán. Chúng tôi chứng minh FNSPID vượt các bộ dữ liệu thị trường chứng khoán hiện có về quy mô và đa dạng, đồng thời tích hợp duy nhất thông tin cảm xúc. Qua các thí nghiệm phân tích tài chính trên FNSPID, chúng tôi đề xuất: (1) quy mô và chất lượng bộ dữ liệu cải thiện đáng kể độ chính xác dự báo thị trường; (2) thêm điểm cảm xúc cải thiện khiêm tốn hiệu năng trên mô hình dựa trên transformer; (3) một quy trình tái lập có thể cập nhật bộ dữ liệu. Công việc hoàn chỉnh, mã, tài liệu và ví dụ có tại github.com/Zdong104/FNSPID. FNSPID mở ra cơ hội chưa từng có cho cộng đồng nghiên cứu tài chính để tiến bộ mô hình dự báo và phân tích.
