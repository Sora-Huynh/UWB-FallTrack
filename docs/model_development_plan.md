# Giai đoạn 3: Xây dựng và so sánh mô hình

**Quản lý giai đoạn: Khanh An Vuong Quoc.**

**Câu hỏi trung tâm:** với dữ liệu radar hiện có, cách học nào giúp nhận ra cú ngã, giảm nhầm với sinh hoạt và chỗ nối, đồng thời xác định được thời điểm bắt đầu và kết thúc?

Nhóm xây dựng **năm loại mô hình: LightGBM, CNN, GRU, Transformer và SVM tuyến tính**, đồng thời dùng **mốc năng lượng** để so sánh. Mỗi hướng cần trả lời một câu hỏi về cách khai thác tín hiệu, có kết quả đo và phân tích lỗi riêng. Cách chia dữ liệu và chấm điểm được thống nhất cho cả nhóm.

Kế hoạch này nối tiếp [phân tích nhầm lẫn](confusion_analysis_plan.md) và [quy tắc sử dụng train](train_only_redesign.md). Những đường dẫn được ghi là **dự kiến** bên dưới là phần cần xây dựng trong giai đoạn này.

## Phân công

| Thành viên | Phần việc | Nhánh | Kết quả chính |
|---|---|---|---|
| Khanh An Vuong Quoc | 00. Quy trình chung; 05. Tổng hợp | `khanh/model-protocol` | Danh sách chia luồng, chuẩn hóa theo từng lượt, chương trình so sánh và bảng tổng hợp |
| Duy Huynh Huu | 01. LightGBM và CNN | `duy/lightgbm` | LightGBM riêng và phương án có CNN; giải thích rõ CNN hoạt động độc lập hay là tầng lọc báo động |
| Khanh An Vuong Quoc | 02. GRU | `khanh/gru` | Mô hình học diễn biến theo thời gian, trả điểm ngã cho từng frame |
| Tai Nguyen Thanh | 03. Transformer gọn | `tai/transformer` | Mô hình dùng attention để học quan hệ giữa các thời điểm |
| Tuan Ho Nguyen Anh | 04. SVM tuyến tính | `tuan/linear-svm` | Mô hình trên đặc trưng thống kê, làm mốc so sánh chạy được bằng CPU |

Tên nhánh là quy ước cho giai đoạn này. Nhánh mới phải tạo từ `origin/develop`. Nhánh đang làm cần cập nhật `origin/develop` trước khi mở PR.

**Mỗi người chịu trách nhiệm cả code, cách chạy và phần phân tích của mô hình mình.** Chạy ra một con số chưa đủ; cần giải thích mô hình học gì, hay nhầm ở đâu và có phù hợp để tiếp tục phát triển không.

Các câu hỏi trong từng phần được trả lời bằng cùng kết quả chạy chính và bảng phân tích lỗi. Nếu muốn kết luận riêng về tác dụng của thứ tự thời gian, attention hoặc một nhóm đặc trưng, cần phép đối chiếu giữ các yếu tố còn lại giống nhau. Phép đối chiếu bổ sung phải được ghi trong ngân sách thử nghiệm.

## Nội dung từng bước

### 00. Thống nhất quy trình chung — Khanh, Duy kiểm định

**Câu hỏi cần trả lời:**

1. Những điều kiện nào phải giống nhau để so sánh các phương án công bằng?
2. Làm thế nào bảo đảm luồng chấm không góp thông tin vào chuẩn hóa, chọn mô hình hoặc chọn ngưỡng?
3. Người khác có thể chạy lại và thu được cùng bảng kết quả bằng những file nào?

**Mốc năng lượng — câu hỏi cần trả lời:** chỉ dùng mức chuyển động đã phát hiện ngã được đến đâu, và báo nhầm tập trung ở những hoạt động hay chỗ nối nào? Đây là mốc để đo phần cải thiện của các phương án học.

Làm trước khi chạy các lượt so sánh đầy đủ. Các thành viên có thể đọc lý thuyết và viết mô hình song song.

- Chốt danh sách luồng dùng để **học / chọn cấu hình / chấm** cho từng lượt, lưu vào `configs/modeling/splits.json` **(dự kiến)**.
- Viết phần dùng chung trong `src/uwb_falltrack/modeling.py` **(dự kiến)**: đọc danh sách chia luồng, tính thống kê chuẩn hóa từ phần học, lưu thông tin lần chạy và kiểm tra đầu ra.
- Ghi cấu hình chung, seed, cách lấy mẫu và hậu xử lý trong `configs/modeling/protocol.yaml` **(dự kiến)**.
- Tạo `scripts/compare_models.py` **(dự kiến)** để đọc kết quả của từng mô hình và chấm bằng cùng evaluator.
- Tính điểm năng lượng theo `analysis_scores.score_stream`, chọn ngưỡng trên hai luồng chọn cấu hình và chấm luồng giữ lại. Dùng cùng danh sách chia luồng, quy tắc gộp đoạn và evaluator của giai đoạn này.
- Thống nhất bảng đặc trưng cho SVM/LightGBM; thống nhất đầu vào sáu kênh, cửa sổ và cách ghép điểm cho GRU/Transformer.

**Đầu ra của bước 00:** mọi người biết chính xác phải đọc dữ liệu nào, trả kết quả dạng gì và được chọn tham số ở đâu. Các hàm này cần được review và đưa vào `develop` sớm để tránh mỗi người viết một cách khác nhau.

### 01. LightGBM và CNN — Duy

**LightGBM — câu hỏi cần trả lời:**

1. Khi dùng cùng bảng đặc trưng với SVM tuyến tính, các cây kết hợp điều kiện có cải thiện điểm sự kiện và giảm nhầm ở nhóm nào?
2. Phương án này còn nhầm nhiều ở sinh hoạt, chỗ nối hay phần trước/sau ngã? Những đặc trưng có ảnh hưởng lớn có dễ gắn với vị trí hoặc cách ghép dữ liệu không?

**CNN — câu hỏi cần trả lời:**

1. Trên cùng các đoạn LightGBM đề xuất, thêm CNN loại được bao nhiêu báo động nhầm và loại nhầm bao nhiêu cú ngã?
2. Khi giữ nguyên bộ tạo đoạn nghi ngờ và cách chỉnh biên, thêm CNN có cải thiện điểm sự kiện không? Các cú ngã còn thiếu đã bị bỏ sót ở tầng nào?

- **LightGBM:** nhận bảng thống kê rút từ sáu kênh đã xử lý, rồi cộng điểm của nhiều cây quyết định. Các điều kiện có thể kết hợp đặc trưng theo cách phi tuyến; bảng độ quan trọng không phải hệ số nhân trực tiếp như trong SVM tuyến tính.
- **CNN:** dùng các bộ lọc trượt theo thời gian để học mẫu biến đổi. CNN 1D trong repo đọc cửa sổ 10 giây quanh đoạn nghi ngờ; đầu vào gồm các đường tóm tắt tín hiệu, năng lượng, điểm LightGBM và dấu đoạn được đề xuất. Cấu hình cơ sở có 22 kênh và 250 mốc ở 25 Hz; mạng trả một điểm cho cả đoạn.
- Với hướng **LightGBM tạo đoạn nghi ngờ → CNN kiểm tra lại → chỉnh biên**, báo cáo điểm của **toàn bộ chuỗi xử lý**, đồng thời tách các kết quả LightGBM riêng / thêm CNN / thêm chỉnh biên. Phép đo giá trị bổ sung của CNN phải giữ cùng bộ tạo đoạn nghi ngờ và cách chỉnh biên.
- Đo số cú ngã bị bỏ sót ngay ở bước tạo đoạn nghi ngờ: CNN phía sau không thể tìm lại cú ngã chưa được đưa tới nó.
- Khi huấn luyện nhiều tầng, tạo dữ liệu cho CNN bằng kiểm tra chéo bên trong 10 luồng học: đoạn nghi ngờ của một luồng phải do mô hình chưa học luồng đó tạo ra. Các lượt con cũng chuẩn hóa từ đúng phần học của mình. Không dùng kết quả OOF chung của cả 13 luồng nếu mô hình sinh chúng từng học hai luồng chọn cấu hình hoặc luồng đang giữ lại để chấm.

**Bàn giao:** cấu hình tái lập, dự đoán sự kiện, phân tích tác dụng của từng tầng và các ví dụ CNN lọc đúng hoặc lọc nhầm.

### 02. GRU — Khanh

**Câu hỏi cần trả lời:**

1. Phương án đọc chuỗi và giữ trạng thái của GRU đạt kết quả sự kiện ra sao so với mốc năng lượng và các phương án dùng bảng thống kê?
2. Nó giảm hoặc tăng báo nhầm ở sinh hoạt và chỗ nối như thế nào? Những cú ngã chuyển động yếu có bị bỏ sót không?
3. Điểm dự đoán có kéo dài sang phần người đã nằm sau ngã không, và điều đó ảnh hưởng biên sự kiện ra sao?

GRU đọc chuỗi theo thứ tự và giữ lại một phần thông tin từ các thời điểm trước. Vì vậy, nó là một hướng để thử xem **quá trình chuyển động** có hữu ích hơn việc chỉ nhìn mức tín hiệu tại một thời điểm hay không. Xem [bài giới thiệu GRU](https://aclanthology.org/D14-1179/) và [giao diện GRU trong PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html).

- Bắt đầu bằng mạng nhỏ: mỗi frame gộp `6 × 88 = 528` giá trị, qua lớp tuyến tính giảm chiều, một lớp GRU rồi lớp xuất điểm ngã cho **từng frame**.
- Cấu hình khởi đầu đề xuất: giảm chiều xuống 64, GRU có 32 hoặc 64 nút trạng thái. Đây là lựa chọn để thử, chưa phải kết luận cấu hình tốt nhất.
- Có thể dùng GRU hai chiều cho phép phân tích toàn cửa sổ; phải ghi rõ nó nhìn cả phần tín hiệu phía sau thời điểm đang dự đoán.
- Phân tích các đoạn có chuyển động mạnh nhưng không ngã và các cú ngã có chuyển động yếu.

**Rủi ro cần theo dõi:** chuỗi dài làm huấn luyện chậm; mạng có thể nhớ những mẫu lặp lại; điểm ngã có thể kéo dài sang phần người đã nằm sau ngã.

**Bàn giao:** so sánh với mốc năng lượng, hình điểm dự đoán theo thời gian và kết luận GRU có giảm nhầm không. Muốn xác định riêng vai trò của thứ tự chuyển động cần thêm phép đối chiếu giữ nguyên các yếu tố còn lại.

### 03. Transformer gọn — Tai

**Câu hỏi cần trả lời:**

1. Với cùng sáu kênh, cửa sổ và cách chấm như GRU, phương án dùng attention cho điểm sự kiện, số báo nhầm và số cú bỏ sót khác nhau thế nào?
2. Các lỗi ngã ngắn và lệch thời điểm bắt đầu/kết thúc còn xuất hiện ở đâu khi dùng khối tám frame?
3. Mức cải thiện, nếu có, có xứng với thời gian học và bộ nhớ cần dùng không?

Attention cho phép mô hình kết hợp thông tin từ nhiều vị trí trong chuỗi. Hướng này dùng để thử quan hệ giữa các phần trước, trong và sau chuyển động. Tham khảo [bài Transformer gốc](https://arxiv.org/abs/1706.03762) và [TransformerEncoder của PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoder.html). Đây là cơ sở về phương pháp, chưa phải bằng chứng Transformer sẽ tốt trên bộ radar này.

- Dùng Transformer encoder nhỏ, bổ sung thông tin thứ tự thời gian.
- Giải thích luồng tính bằng một ví dụ: mỗi khối được biến đổi thành Query/Key/Value, dùng Query–Key tính mức liên quan, rồi cộng các vector Value theo trọng số. Đầu ra attention là một vector cho mỗi khối, chưa phải một điểm ngã.
- Cửa sổ hiện có dài 1,280 frame. Đề xuất gộp mỗi 8 frame thành một khối đầu vào, còn 160 khối, để giảm bộ nhớ dùng cho attention.
- Cấu hình khởi đầu đề xuất: chiều biểu diễn 64, hai lớp encoder và bốn attention head.
- Đầu ra vẫn phải về **một điểm cho mỗi frame**. Ví dụ mỗi khối xuất 8 điểm rồi ghép lại; không gán một nhãn ngã duy nhất cho cả cửa sổ 25.6 giây.
- Kiểm tra việc gộp frame có làm lệch thời điểm bắt đầu, kết thúc hoặc bỏ sót ngã ngắn không.

**Rủi ro cần theo dõi:** tốn bộ nhớ, dễ học thuộc khi số sự kiện ngã ít, nhạy với cách gộp frame. Hình attention chỉ dùng để tham khảo, không tự chứng minh mô hình đã tìm được nguyên nhân của cú ngã.

**Bàn giao:** điểm sự kiện, sai số biên, thời gian/bộ nhớ và kết luận phần cải thiện có xứng với độ phức tạp tăng thêm không.

### 04. SVM tuyến tính — Tuan

**Câu hỏi cần trả lời:**

1. Các đặc trưng tóm tắt từ sáu kênh phân biệt ngã và không ngã được đến mức nào bằng một ranh giới tuyến tính?
2. Với cùng bảng đặc trưng như LightGBM, SVM còn nhầm hoặc bỏ sót những nhóm nào? Chênh lệch điểm và FP/giờ là bao nhiêu?
3. Với chi phí chạy CPU, phương án này có phù hợp làm mô hình tham chiếu hoặc dự phòng không?

SVM tìm ranh giới giữa hai nhóm ngã và không ngã trong không gian đặc trưng. Bắt đầu bằng [LinearSVC](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.LinearSVC.html), phù hợp hơn để thử với số mẫu lớn. [SVC dùng kernel](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html) có chi phí huấn luyện tăng nhanh theo số mẫu nên chỉ là hướng mở rộng sau khi bản tuyến tính hoàn tất.

- Dùng cùng bảng đặc trưng với LightGBM: mức chuyển động, cực đại, độ phân tán và thay đổi giữa các khoảng thời gian. SVM tuyến tính gắn hệ số cố định với từng cột; cần phân biệt cơ chế này với việc đi qua các nhánh điều kiện của cây.
- Chuẩn hóa các cột đặc trưng bằng thống kê từ **phần học**, rồi huấn luyện `LinearSVC`. Ghi rõ phạm vi thời gian dùng để tạo mỗi đặc trưng.
- Bắt đầu với hai giá trị `C` được ghi trước trong cấu hình; xem tác dụng của trọng số lớp khi số frame ngã ít hơn nhiều so với sinh hoạt.
- `decision_function` trả điểm quyết định, có thể âm, **không phải xác suất**. Cấu hình chính dùng phép đổi cố định `score = sigmoid(decision_function)` để đưa điểm về 0–1 cho hậu xử lý; gọi đây là **điểm ngã**, không diễn giải thành xác suất đã được hiệu chỉnh.
- Nếu bổ sung hiệu chỉnh xác suất, phải chia riêng dữ liệu bên trong phần học theo luồng; không hiệu chỉnh bằng luồng chấm hoặc 5 luồng val. Tham khảo [CalibratedClassifierCV](https://scikit-learn.org/1.7/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).

**Rủi ro cần theo dõi:** ranh giới tuyến tính có thể chưa đủ; các thống kê có thể làm mất thứ tự chuyển động; hiệu năng phụ thuộc cách chọn đặc trưng và lấy mẫu.

**Bàn giao:** bộ đặc trưng, mô hình và bộ chuẩn hóa đi kèm, kết quả sự kiện, chi phí chạy CPU và giới hạn so với các mô hình học chuỗi.

### 05. Tổng hợp và đề xuất hướng tiếp theo — Khanh

**Câu hỏi cần trả lời:**

1. Phương án nào cân bằng tốt nhất giữa điểm cuộc thi, báo nhầm, bỏ sót, độ ổn định giữa luồng và chi phí chạy?
2. Các phương án cùng mắc lỗi ở đâu, đặc biệt tại sinh hoạt dễ nhầm và chỗ nối? Có loại lỗi nào chỉ một hướng xử lý tốt hơn không?
3. Nên chọn hướng nào để phát triển tiếp, giữ phương án nào làm dự phòng và cần kiểm tra điều gì trước khi đánh giá cuối?

Sau khi các phần đã được review và đưa vào `develop`:

- Chạy chương trình so sánh trên đầu ra cùng quy trình, lập `docs/model_comparison.md` **(dự kiến)**.
- So sánh điểm cuộc thi, số báo động nhầm, số cú bỏ sót, độ ổn định giữa luồng và chi phí chạy.
- Chỉ ra những lỗi các mô hình cùng mắc và những lỗi chúng bổ sung được cho nhau.
- Đề xuất một hướng chính và một phương án dự phòng, kèm lý do từ kết quả. Nếu muốn kết hợp mô hình, mở thành thử nghiệm tiếp theo với cách chọn trọng số chỉ trên phần chọn cấu hình.

## Quy tắc chung về dữ liệu

### Chia luồng trước khi tạo mẫu

**Mọi huấn luyện, chọn đặc trưng, chọn cấu hình, dừng sớm và chọn ngưỡng trong giai đoạn này đều thực hiện trong 13 luồng train.** Năm luồng val để dành cho đợt đánh giá cuối, sau khi nhóm chốt phương án.

**Độ độc lập của dữ liệu:** năm luồng val đã được nhóm tham khảo, nên không được coi là tập hoàn toàn chưa từng tiếp xúc. Mọi lựa chọn của giai đoạn này phải theo danh sách chia train dưới đây. Các lệnh huấn luyện cần nhận rõ danh sách luồng học/chọn cấu hình/chấm, tránh mặc định đọc val để dừng sớm hoặc chọn ngưỡng.

Quy trình so sánh:

1. Có **13 lượt**, mỗi lượt giữ lại một luồng train để chấm. Đánh số lượt `i = 0..12`, luồng chấm là `train_i`, với tên luồng điền đủ hai chữ số.
2. Trong 12 luồng còn lại, chọn hai luồng `train_((i+1) mod 13)` và `train_((i+2) mod 13)` để chọn cấu hình, epoch và ngưỡng. **10 luồng còn lại dùng để học tham số.**
3. Ví dụ lượt 0: học trên `train_03–train_12`, chọn cấu hình trên `train_01, train_02`, chấm trên `train_00`. Lưu đầy đủ danh sách của cả 13 lượt trong file chia luồng chung.
4. Mỗi mô hình bắt đầu với seed `42`, tối đa hai cấu hình chính được ghi trước. Mỗi lượt khởi tạo lại mô hình, optimizer và trạng thái; không nối tiếp checkpoint từ lượt khác. Chọn cấu hình và ngưỡng bằng **điểm sự kiện chính thức gộp trên hai luồng chọn cấu hình**. Với mạng sâu, checkpoint/epoch cũng chỉ chọn từ phần này.
5. Giữ mô hình đã học trên 10 luồng để dự đoán luồng chấm. Không học thêm trên hai luồng chọn cấu hình trước khi chấm.
6. Gộp dự đoán của 13 luồng chấm thành kết quả **OOF**: mỗi luồng có dự đoán từ mô hình chưa học luồng đó. Không chọn lại ngưỡng trên chính kết quả OOF rồi dùng điểm đó làm kết quả chấm.

Đây là cách giữ một luồng ở lớp ngoài, có phần chọn cấu hình riêng bên trong; **không mô tả là mỗi mô hình đã học trên đủ 12 luồng**. Chạy thử một lượt trước để đo thời gian và kiểm tra chương trình; bảng so sánh đầy đủ chỉ dùng những phương án hoàn thành cùng 13 lượt.

Nếu phải thay quy trình vì tài nguyên, Khanh cập nhật file chia luồng và cả nhóm chạy theo cùng phiên bản. Không đặt cạnh nhau như kết quả tương đương khi các mô hình dùng các luồng chấm khác nhau.

**Giới hạn:** các luồng có tái sử dụng nguồn bản ghi sinh hoạt; chia theo luồng chưa bảo đảm độc lập theo người hoặc bản ghi gốc. Những kết quả được dùng để chọn thiết kế là kết quả phát triển. Các quyết định dựa trên OOF phải được ghi nhận để diễn giải đúng mức độc lập của phép chấm.

### Đầu vào, nhãn và chuẩn hóa

- **Đầu vào chính là sáu kênh đã tiền xử lý**, dạng `(6, T, 88)`, 50 frame/giây. Ba radar được biểu diễn theo hai cách: hiệu giữa các frame và phần còn lại sau trừ nền EMA; sau đó lấy độ lớn, cắt/gộp vùng khoảng cách và lấy log. Sáu kênh này không phải sáu thành phần I/Q thô.
- Lý do dùng chung đầu vào này: tận dụng phần xử lý frame lặp và nền, giảm kích thước dữ liệu, đồng thời giữ cơ sở so sánh thống nhất. Mỗi nhóm phải ghi rõ cách biến đổi từ sáu kênh thành đầu vào thực tế của mô hình.

| Phương án | Dạng đầu vào thực tế |
|---|---|
| SVM và LightGBM | Cùng bảng đặc trưng thống kê rút từ sáu kênh, cùng quy tắc lấy mẫu trong từng lượt |
| GRU | Mỗi frame thành vector 528 giá trị, qua lớp giảm chiều rồi đọc chuỗi theo thứ tự |
| Transformer | Chuỗi sáu kênh được biểu diễn thành các khối thời gian; mỗi khối có vector đầu vào |
| CNN kiểm tra đoạn | Các đường đặc trưng tóm tắt, năng lượng, điểm LightGBM và dấu đoạn nghi ngờ |
| Mốc năng lượng | Năng lượng của hiệu frame từ I/Q sau nội suy, theo `analysis_scores.py` |

- Các phương án trên được so sánh như những bộ phát hiện đầy đủ. SVM–LightGBM cần cùng bảng đặc trưng; GRU–Transformer cần cùng cửa sổ và cách ghép điểm. Chênh lệch giữa hai phương án khác cả đầu vào lẫn kiến trúc không tự chứng minh tác dụng riêng của một cơ chế.
- Khảo sát I/Q gốc là một thử nghiệm riêng sau khi hoàn thành cấu hình chính. Khi đối chiếu với sáu kênh, cần giữ cùng cách chia luồng, ngân sách và cách chấm, đồng thời ghi rõ phần biểu diễn đầu vào đã chọn.
- Cache này chưa chuẩn hóa. Mean/std và mọi bộ chuẩn hóa bổ sung phải tính **chỉ từ 10 luồng học của lượt tương ứng**, rồi áp dụng nguyên trạng cho hai luồng chọn cấu hình và một luồng chấm.
- `data/processed/norm_stats.npz` hiện được tính từ cả 13 train; không dùng thẳng nó trong các lượt trên. Đặc trưng có phụ thuộc chuẩn hóa cũng cần cache riêng theo danh sách luồng học và phiên bản thống kê.
- Nhãn frame: `1` = ngã hợp lệ, `0` = không ngã, `-1` = ngã bị gắn cờ. **Bỏ qua `-1` trong loss và số liệu theo frame; không đổi thành 0.** Dùng logic nhãn sẵn có để ngã hợp lệ được ưu tiên khi chồng nhau.
- Chia luồng **trước khi cắt cửa sổ**. Không xáo trộn frame/cửa sổ rồi chia ngẫu nhiên thành học và chấm.
- Cách lấy mẫu và trọng số lớp chỉ dựa trên phần học. Có thể lấy thêm đoạn sinh hoạt dễ nhầm và chỗ nối trong phần học, nhưng phải giữ phân bố tự nhiên khi chấm toàn luồng.
- `streams_composition.csv` và nhóm từ `analysis.py` phục vụ phân tích/lấy mẫu trên train. Không đưa nhãn hoạt động, loại chỗ nối, ID bản ghi gốc hoặc vị trí nối biết trước vào đầu vào hay luật lọc khi dự đoán.

## Đầu ra và cách chấm dùng chung

### Từ tín hiệu tới sự kiện

Mục tiêu cuối là các **khoảng thời gian ngã**, không chỉ nhãn của một cửa sổ.

- **Điểm trước sigmoid** có thể âm hoặc dương. Sigmoid đưa một điểm `s` về khoảng 0–1 bằng `1 / (1 + exp(-s))`; ví dụ 0 thành 0.5, 2 thành khoảng 0.881. Đây là phép biến đổi điểm, không phải một mô hình riêng và không tự bảo đảm đầu ra là xác suất đã được hiệu chỉnh. Nếu mô hình đã trả điểm 0–1 thì không áp sigmoid lần nữa.
- Vector biểu diễn của một frame hoặc một khối vẫn gồm nhiều thành phần. Lớp dự đoán chuyển vector này thành điểm ngã; ngưỡng chọn sự kiện được khớp trên hai luồng chọn cấu hình, không cố định mặc nhiên ở 0.5.
- GRU và Transformer dùng cửa sổ mặc định trong `windows.py`: **1,280 frame = 25.6 giây**, bước trượt 640 frame. Dùng cùng cách ghép dự đoán `stitch`, phủ đủ cả đầu và cuối luồng.
- Mô hình trả điểm theo frame lưu mảng `(T,)` ở 50 Hz. Thay đổi tốc độ hoặc gộp frame phải ánh xạ rõ về trục thời gian gốc.
- Mốc hậu xử lý theo `postprocess.py`: làm mượt 25 frame, hai ngưỡng cao/thấp, gộp đoạn cách nhau dưới 0.8 giây, giữ đoạn dài ít nhất 0.6 giây. Cùng quy trình chọn tham số, nhưng mỗi mô hình có ngưỡng riêng được chọn trên hai luồng chọn cấu hình.
- CNN kiểm tra từng đoạn nghi ngờ có thể xuất một điểm cho mỗi đoạn. Không ép kết quả này thành điểm theo frame giả; so sánh **toàn bộ bộ phát hiện có CNN** bằng đầu ra sự kiện.
- Tất cả phương án xuất `predictions_train_oof.csv` theo `submission.py`: `stream_id,t_start,t_end,score,t_alarm`; thời gian tính bằng giây, `t_start < t_end`. Kèm danh sách đủ 13 luồng đã chạy, kể cả luồng không có dự đoán.
- Ghi rõ mô hình dùng bao nhiêu tín hiệu phía sau thời điểm dự đoán. Với cửa sổ nhìn cả trước/sau, GRU hai chiều hoặc làm mượt đặt giữa, thời điểm bắt đầu đoạn không phải thời điểm hệ thống thực sự có thể phát báo động. Không dùng giá trị `t_alarm` mặc định để khẳng định khả năng cảnh báo thời gian thực.

### Số liệu phải báo cáo

Dùng [evaluator chính thức trong dataset](../data/raw/abc2027_uwb_train_v1/src/abc2027/evaluate.py), giữ cùng quy tắc bỏ qua sự kiện bị gắn cờ. Không tự viết một cách ghép TP/FP/FN khác.

| Số liệu | Dùng để trả lời |
|---|---|
| **Trung bình F1 sự kiện tại tIoU 0.1, 0.3, 0.5** | Điểm chính để so sánh theo cuộc thi |
| F1 ở từng tIoU | Mô hình chỉ phát hiện gần đúng hay xác định được biên |
| TP, FP, FN; precision, recall tại tIoU 0.3 | Phát hiện đúng bao nhiêu, báo nhầm và bỏ sót bao nhiêu |
| FP/giờ tại tIoU 0.3 | Mức gây phiền khi chạy trên toàn luồng |
| Sai số bắt đầu/kết thúc; recall theo loại ngã | Biên hay lệch ở đâu, loại ngã nào còn khó |
| Điểm và số lỗi theo từng luồng | Mô hình có phụ thuộc vào một vài luồng thuận lợi không |
| Thời gian học, thời gian dự đoán, RAM/VRAM và thiết bị | Khả năng chạy lại và sử dụng thực tế |

**Điểm tổng:** gộp dự đoán của đủ 13 luồng, cộng TP/FP/FN rồi tính F1 ở từng tIoU, sau đó lấy trung bình ba F1. Không lấy trung bình đơn giản của 13 F1 từng luồng làm điểm chính.

AUC, AP và đồ thị precision–recall có thể dùng để giải thích thêm cho đầu ra theo frame; accuracy theo frame không dùng làm tiêu chí chọn mô hình chính. Số liệu từ một cách chia khác hoặc từ val phải để riêng, không ghép vào bảng so sánh chung.

Sau khi đã có đủ dự đoán OOF, có thể chấm lại bằng:

```bash
python scripts/evaluate.py --pred experiments/modeling/<model>/predictions_train_oof.csv --split train --out experiments/modeling/<model>/official_report.json
```

Lệnh này chấm **toàn bộ train**; khi mới chạy một lượt, phải dùng danh sách luồng chấm của lượt đó trong chương trình chung. Không dùng lệnh trên để chấm CSV chỉ có một luồng rồi coi các luồng còn lại là đã bỏ sót.

### Phân tích lỗi bắt buộc

- Các hoạt động sinh hoạt dễ nhầm: đi lại, dọn dẹp và các hoạt động có nhiều chuyển động đã được chỉ ra ở giai đoạn trước.
- **Chỗ nối:** gộp các nhóm `join_*`; so tỉ lệ FP tại chỗ nối với tỉ lệ thời gian của các vùng này. Chỉ nêu số FP chưa đủ để kết luận mô hình nhạy với chỗ nối.
- Với mô hình có điểm theo frame, quy nhóm FP theo đỉnh của đúng đường điểm sau làm mượt dùng để tạo sự kiện. Với bộ kiểm tra theo đoạn, báo riêng cách quy nhóm theo tâm; không trộn hai định nghĩa trong một bảng.
- Các cú ngã bị bỏ sót, ngã ngắn, ngã yếu và các trường hợp biên dự đoán kéo sang trước/sau quá nhiều.
- Ít nhất một ví dụ đúng, một FP sinh hoạt, một FP quanh chỗ nối nếu có, và một FN nếu có. Nếu không có lỗi thuộc nhóm đó, ghi rõ số lượng bằng 0.

## File phụ trách và phần bàn giao

Các file mới dưới đây là **dự kiến**. Mỗi người tạo file riêng; phần dùng chung thay đổi qua PR riêng để cả nhóm cập nhật.

| Phần | File/thư mục phụ trách |
|---|---|
| Quy trình chung — Khanh | `modeling.py`, `configs/modeling/`, `scripts/compare_models.py`, `docs/model_comparison.md` |
| LightGBM/CNN — Duy | Giữ các module `gbm_*.py`, `layer2_cnn.py` và script mô hình liên quan đang phụ trách; phần trình bày tại `notebooks/modeling/01_lightgbm_cnn.ipynb`, `report/modeling/lightgbm_cnn.md` |
| GRU — Khanh | `src/uwb_falltrack/models/gru.py`, `scripts/train_gru.py`, `configs/gru.yaml`, `notebooks/modeling/02_gru.ipynb`, `report/modeling/gru.md` |
| Transformer — Tai | `src/uwb_falltrack/models/transformer.py`, `scripts/train_transformer.py`, `configs/transformer.yaml`, `notebooks/modeling/03_transformer.ipynb`, `report/modeling/transformer.md` |
| SVM — Tuan | `src/uwb_falltrack/models/linear_svm.py`, `scripts/train_linear_svm.py`, `configs/linear_svm.yaml`, `notebooks/modeling/04_linear_svm.ipynb`, `report/modeling/linear_svm.md` |

`modeling.py` nằm trong `src/uwb_falltrack/`. Phần kiểm thử, nếu cần, đặt trong `tests/test_<model>.py`. Muốn sửa loader, tiền xử lý hoặc evaluator dùng chung thì trao đổi trong issue/PR trước để tránh mỗi nhánh chấm một cách.

Mỗi mô hình bàn giao:

1. **Code và cấu hình:** một lệnh học, một lệnh dự đoán, thư viện/phiên bản cần thiết và seed. Notebook đọc, phân tích kết quả; phần tính toán dùng lại được đặt trong module/script.
2. **Kết quả tái lập:** danh sách luồng học/chọn/chấm, cấu hình từng lượt, phiên bản code, dự đoán OOF, báo cáo evaluator, kết quả từng luồng và chi phí chạy.
3. **Báo cáo tiếng Việt:** theo luồng **câu hỏi → lý do chọn mô hình → cách làm → kết quả và hình → lỗi còn gặp → kết luận có nên tiếp tục**. Giải thích thuật ngữ khi xuất hiện lần đầu.
4. **Nhận xét phù hợp với cuộc thi:** có giảm FP sinh hoạt/chỗ nối không, có bỏ sót nhiều hơn không, xác định biên tốt không và có chạy được trên thiết bị hiện có không.

Đặt checkpoint, cache và đầu ra lớn trong `experiments/modeling/<model>/`; thư mục `experiments/` hiện được gitignore. Commit code, cấu hình, notebook đã dọn output lớn và báo cáo/bảng số liệu gọn. Không ép thêm dataset, checkpoint hoặc cache vào Git; không để mỗi người cùng sửa PDF báo cáo tổng trong PR mô hình.

## Quy trình Git

```text
main                         ← cập nhật bằng PR khi cả giai đoạn đã được duyệt
  └─ develop                 ← nhánh tích hợp của nhóm
       ├─ khanh/model-protocol
       ├─ duy/lightgbm
       ├─ khanh/gru
       ├─ tai/transformer
       └─ tuan/linear-svm
```

**Không commit hoặc push trực tiếp lên `main` hay `develop`. Mỗi người làm trên nhánh riêng xuất phát từ `develop`, rồi mở PR vào `develop`.**

1. Với nhánh mới, bảo đảm công việc đang làm đã được lưu đúng nhánh, rồi tạo từ bản `develop` trên remote:

   ```bash
   git fetch origin
   git switch -c <nhanh-cua-minh> origin/develop
   ```

2. Với nhánh đã tồn tại:

   ```bash
   git fetch origin
   git switch <nhanh-cua-minh>
   git merge origin/develop
   ```

3. Chỉ thêm các file thuộc phần mình, commit và push lên chính nhánh đó:

   ```bash
   git add <cac-file-can-commit>
   git commit -m "Mo ta thay doi"
   git push -u origin <nhanh-cua-minh>
   ```

4. Mở PR có **base: `develop`**, ghi mô hình, cách chạy, cách chia dữ liệu, bảng kết quả và giới hạn.
5. Người kiểm định chạy lại và Approve; Khanh kiểm tra cuối rồi merge. PR do Khanh viết phải được thành viên khác Approve trước khi Khanh merge; tác giả không tự Approve PR của mình.
6. Khi phần dùng chung được merge, các nhánh cập nhật lại `origin/develop`. Nếu có xung đột, xử lý trên nhánh công việc rồi push; không sửa trực tiếp `develop`.
7. Chỉ sau khi hoàn thành bảng so sánh và cả nhóm duyệt, mở PR **`develop` → `main`**.

## Kiểm định chéo

| Phần | Người làm | Người kiểm định | Kiểm tra cuối và merge |
|---|---|---|---|
| 00. Quy trình chung | Khanh | Duy | Khanh |
| 01. LightGBM/CNN | Duy | Khanh | Khanh |
| 02. GRU | Khanh | Tai | Khanh |
| 03. Transformer | Tai | Khanh | Khanh |
| 04. SVM | Tuan | Duy | Khanh |
| 05. Tổng hợp | Khanh | Duy và cả nhóm | Khanh |
| `develop` → `main` | Khanh mở PR | cả nhóm | Khanh sau khi nhóm thống nhất |

**Checklist cho mỗi PR mô hình:**

- [ ] PR vào `develop`, chỉ sửa file thuộc phạm vi phụ trách hoặc phần dùng chung đã thống nhất.
- [ ] Có giải thích mô hình, đầu vào/đầu ra và lệnh chạy tái lập; notebook mở kernel mới chạy được.
- [ ] Báo cáo trả lời từng câu hỏi của phần phụ trách bằng kết quả, hình hoặc giới hạn được nêu rõ; không suy tác dụng riêng của cơ chế từ một phép so sánh thay nhiều yếu tố.
- [ ] Đầu vào theo quy ước sáu kênh; SVM/LightGBM dùng cùng bảng đặc trưng, GRU/Transformer dùng cùng cửa sổ và cách ghép điểm.
- [ ] Dùng đúng danh sách chia luồng; không chia ngẫu nhiên frame/cửa sổ.
- [ ] Chuẩn hóa chỉ fit trên phần học; không dùng thống kê chung của 13 luồng trong lượt chấm.
- [ ] Frame flagged được bỏ qua; cách lấy mẫu/trọng số không làm thay đổi tập chấm.
- [ ] Chọn cấu hình, dừng sớm, ngưỡng và hậu xử lý bằng phần chọn cấu hình; không đọc `val_*` để điều chỉnh.
- [ ] Dự đoán phủ đủ luồng và xuất đúng định dạng sự kiện; pipeline nhiều tầng không học gián tiếp từ luồng chấm.
- [ ] Điểm chính do evaluator chính thức tính; có TP/FP/FN, FP/giờ, kết quả từng luồng và chi phí chạy.
- [ ] Có phân tích sinh hoạt dễ nhầm, **chỗ nối**, các cú bỏ sót và sai lệch biên.
- [ ] Người kiểm định chấm lại CSV hoặc tự tính ít nhất một số chính, đối chiếu được với báo cáo.
- [ ] Ghi rõ mức độc lập của val, phạm vi nhìn trước/sau, nguồn bản ghi tái sử dụng và các quyết định thiết kế dựa trên OOF.
- [ ] Không đưa dataset, checkpoint, cache lớn hoặc PDF báo cáo tổng vào PR mô hình.

## Thứ tự thực hiện

1. **A — Chuẩn bị:** Khanh hoàn thành bước 00; mọi người đọc phần tiền xử lý, phân tích nhầm lẫn và lý thuyết của mô hình mình. Mỗi người viết sơ đồ đầu vào → mô hình → đầu ra trước khi chạy.
2. **B — Bản chạy đầu:** các mô hình làm song song, chạy thử cùng một lượt theo file chia luồng. Kiểm tra nhãn, thời gian, bộ nhớ và đầu ra sự kiện.
3. **C — So sánh đầy đủ:** chạy đủ 13 lượt theo quy trình đã chốt, viết báo cáo và kiểm định chéo. Kết quả mới hoàn thành một phần ghi rõ là tạm thời.
4. **D — Tổng hợp:** Khanh hoàn thành bước 05; nhóm chọn hướng phát triển tiếp và duyệt PR `develop` → `main`.

Sau khi chốt phương án, nhóm mới học bản bàn giao trên toàn bộ 13 train với cấu hình và quy tắc chọn ngưỡng đã thống nhất, rồi chạy đợt đánh giá val. Báo cáo tách riêng kết quả này và ghi đúng việc val đã từng được tham khảo.
