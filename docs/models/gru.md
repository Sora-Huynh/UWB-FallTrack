# Khảo sát mô hình GRU nhận diện ngã từ tín hiệu radar UWB

**Kết quả chọn để bàn giao:** GRU một tầng, một chiều, đầu vào 528 giá trị/frame, Linear 64, trạng thái GRU 32, learning rate 0.001, batch 4, tối đa 10 epoch mỗi lượt. Cấu hình này có điểm sự kiện gộp cao nhất trong bốn đợt hoàn tất: **0.820799**. Ở mức khớp thời gian tIoU 0.3, mô hình nhận đúng **154/186 cú ngã**, có **19 báo nhầm**, tương đương **3.07 báo nhầm/giờ**.

Chênh lệch với đợt 20 epoch cùng kiến trúc chỉ là 0.000428, nên chưa đủ để nói 10 epoch vượt trội về mặt thống kê. Lựa chọn giữ cấu hình nhỏ có điểm đo cao nhất và không cần tăng ngân sách học. Đây là kết quả phát triển trên 13 luồng train, chưa phải kết luận cuối về dữ liệu mới.

## 1. Bắt đầu từ vấn đề nào?

Radar ghi lại thay đổi của tín hiệu phản xạ theo thời gian. Một đỉnh tín hiệu lớn có thể xuất hiện khi ngã, nhưng cũng có thể do sinh hoạt, chuyển động trước/sau ngã hoặc chỗ nối giữa các đoạn dữ liệu. Vì vậy, chỉ hỏi “tín hiệu có mạnh không?” chưa đủ. Cần xét thêm “nó đã thay đổi theo trình tự nào?”.

GRU, viết tắt của *Gated Recurrent Unit*, được chọn để khảo sát khả năng đọc trình tự đó. Thay vì rút mỗi cửa sổ thành vài con số như trung bình và cực đại rồi phân loại, mạng đọc lần lượt các frame, giữ một trạng thái tóm tắt thông tin trước đó và xuất điểm ngã ở mỗi thời điểm. Đầu ra vẫn phải xác định khoảng ngã, vì cuộc thi chấm cả việc phát hiện lẫn mức khớp thời gian.

Luồng phân tích của phần này là:

1. Dùng đầu vào và cách chia dữ liệu chung để kết quả có thể đối chiếu với các mô hình khác.
2. Xây một GRU nhỏ, kiểm tra đường đi từ cửa sổ tín hiệu tới điểm frame và khoảng báo động.
3. Chạy đủ 13 lượt làm mốc; lần lượt xét học lâu hơn, giảm learning rate và tăng số trạng thái nhớ.
4. Tách lỗi bỏ sót khỏi lỗi khoảng báo động chưa khớp; khảo sát hậu xử lý bằng điểm đã lưu.
5. Giữ một cấu hình thống nhất, ghi nhận kết quả và giới hạn thay vì tiếp tục tăng thông số theo phỏng đoán.

## 2. Mô hình nhận dữ liệu gì?

Phần tiền xử lý chung đã chuyển dữ liệu thành sáu kênh: `diff_r0`, `diff_r1`, `diff_r2`, `ema_r0`, `ema_r1`, `ema_r2`. Mỗi kênh có 88 ô khoảng cách ở mỗi frame; tốc độ là 50 frame/giây. Chi tiết tạo các kênh nằm trong phần tiền xử lý và [quy trình mô hình dùng chung](../../docs/modeling_protocol.md).

Trong phạm vi GRU, cần hiểu hai loại thông tin: các kênh `diff` biểu diễn thay đổi giữa frame liên tiếp; các kênh `ema` biểu diễn phần khác với nền được cập nhật dần. Chúng bổ sung góc nhìn về biến động nhanh và sự thay đổi so với nền. Mô hình đọc **log-amplitude** đã xử lý, không trực tiếp nhận I/Q phức, góc pha hay nhãn hoạt động.

Mỗi frame có `6 × 88 = 528` giá trị. Đây là các giá trị ở những kênh và ô khoảng cách khác nhau, không phải 528 nhãn. Những đường năng lượng dùng trong hình phân tích lỗi chỉ là công cụ quan sát; chúng không phải đặc trưng bổ sung được đưa vào GRU.

| Bước | Dạng dữ liệu | Ý nghĩa |
|---|---|---|
| Cache một luồng | `(6, T, 88)` | Sáu kênh trên toàn thời gian; chưa chuẩn hóa mean/std |
| Lấy một cửa sổ | `(6, 1280, 88)` | Đoạn 25.6 giây, giữ nguyên thứ tự frame |
| Chuẩn hóa và sắp xếp | `(1280, 528)` | Mỗi hàng là một frame; các kênh/ô khoảng cách được trải thành 528 cột |
| Gom batch | `(4, 1280, 528)` | Bốn cửa sổ cho một lần cập nhật trọng số |
| Điểm đầu ra | `(4, 1280)` | Một điểm cho mỗi frame trong mỗi cửa sổ |

Cửa sổ dài 1,280 frame, bước trượt 640 frame, tức hai cửa sổ liên tiếp chồng nhau 12.8 giây. Chia cửa sổ giúp giới hạn bộ nhớ và số bước mà mạng phải xử lý trong một lần. Danh sách vị trí cửa sổ cố định; mỗi epoch chỉ trộn thứ tự học, không rút ngẫu nhiên một tập cửa sổ mới. Đợt chạy đầy đủ không đặt giới hạn số cửa sổ mỗi luồng.

Mean/std được tính từ **toàn bộ frame của 10 luồng fit trong từng lượt**, không tính riêng mỗi cửa sổ và không lấy từ tune/test. Cùng thống kê đó được áp dụng khi lấy cửa sổ cho cả ba phần. Vì vậy mức tín hiệu giữa các cửa sổ vẫn được đặt trên cùng thang đo của lượt, không bị tự đưa về trung bình 0 riêng từng cửa sổ.

Khi dự đoán, các cửa sổ được ghép lại thành đúng `T` điểm trên trục thời gian gốc. Trong vùng chồng, chương trình lấy phần gần giữa cửa sổ theo quy tắc dùng chung, không cộng hai lần và không lấy trung bình tùy ý. GRU bắt đầu lại trạng thái ở mỗi cửa sổ; nó không mang bộ nhớ xuyên suốt toàn bộ luồng.

## 3. Từ 528 con số tới điểm ngã như thế nào?

Kiến trúc thực hiện trong [`FrameGRU`](../../src/uwb_falltrack/models/gru/):

```text
528 giá trị/frame
    → Linear: 64 giá trị
    → ReLU
    → GRU một tầng, một chiều: trạng thái 32 giá trị/frame
    → Linear: 1 logit/frame
    → sigmoid: 1 điểm từ 0 đến 1/frame
    → hậu xử lý: các khoảng báo động
```

**Linear 64 làm gì?** Nó học cách phối hợp 528 đầu vào thành 64 giá trị. Một giá trị có thể kết hợp nhiều radar và nhiều ô khoảng cách. Không có quy ước rằng một cột luôn là “tốc độ” hay “tư thế”; đó là biểu diễn mạng tự học để giảm lỗi dự đoán.

**ReLU làm gì?** Sau Linear, giá trị âm được đưa về 0, giá trị dương giữ nguyên. Nó giúp mạng tạo quan hệ phức tạp hơn một phép cộng tuyến tính. Bước này tác động lên biểu diễn đã học, không phải xóa trực tiếp phần âm của tín hiệu I/Q gốc.

**GRU nhớ như thế nào?** Ở frame hiện tại, GRU nhận 64 giá trị vừa tạo và trạng thái của frame trước. Các “cổng” bên trong là những phép tính được học để điều chỉnh lượng thông tin cũ được giữ và cách thông tin cũ tham gia tạo trạng thái mới. Có thể hình dung mạng liên tục sửa một bản ghi nhớ ngắn về diễn biến đang đọc. Ba mươi hai giá trị trạng thái cùng biểu diễn diễn biến đó; không phải 32 loại hoạt động hay 32 frame được nhớ nguyên vẹn.

GRU ở đây đọc theo một chiều, từ trước tới sau trong cửa sổ. Không dùng GRU hai chiều. Tuy vậy, toàn bộ pipeline còn nội suy và làm mượt đặt giữa, nên chưa thể từ lựa chọn một chiều này mà gọi hệ thống là cảnh báo trực tuyến.

**Vì sao lấy trạng thái ở mọi frame?** Nếu chỉ lấy trạng thái cuối, mô hình chủ yếu trả lời cả cửa sổ có ngã hay không. Bài toán cần điểm theo thời gian để xác định đầu/cuối, nên lớp cuối đọc trạng thái ở từng frame và trả một logit tương ứng.

**Sigmoid có nghĩa gì?** Với logit `a`, điểm là `1 / (1 + exp(-a))`. Ví dụ logit 0 cho điểm 0.5; logit lớn hơn cho điểm gần 1. Trong báo cáo gọi đây là **điểm ngã**, không diễn giải điểm 0.9 thành bảo đảm có 90% xác suất ngã: chưa có bước đánh giá hiệu chỉnh xác suất.

Ví dụ minh họa cơ chế, không phải một kết quả thực đo: chuỗi frame có thể cho điểm `0.05 → 0.20 → 0.85 → 0.92 → 0.40 → 0.08`. GRU tạo các điểm từ tín hiệu và trạng thái, còn bước sau quyết định đoạn nào đủ mạnh/dài để trở thành báo động. Một đỉnh cao riêng lẻ chưa tự động là TP.

Mạng H32 có **43,297 tham số**; H64 có **58,881 tham số** khi vẫn giữ Linear 64. Tăng H32 lên H64 là tăng số giá trị trong trạng thái nhớ, không tăng số frame đầu vào hoặc tự kéo dài cửa sổ.

## 4. Học và chọn mô hình ra sao?

### 4.1. Mười ba lượt, mỗi lượt ba vai trò

Mỗi lượt có **10 luồng fit** để cập nhật trọng số và tính chuẩn hóa, **hai luồng tune** để chọn epoch/ngưỡng, **một luồng test giữ lại** để chấm. Ví dụ lượt 00 học `train_03`–`train_12`, chọn bằng `train_01` và `train_02`, rồi chấm `train_00`. Quay đủ 13 lượt để mỗi luồng có một lần được chấm bởi mô hình chưa học luồng đó.

Các dự đoán giữ lại được gộp thành OOF. Đây là **13 mô hình độc lập theo lượt**, không phải một mô hình học liên tiếp qua 13 lượt, cũng không phải một ensemble đã kết hợp 13 đầu ra. Mỗi lượt khởi tạo lại trọng số và Adam với seed 42; không học thêm trên tune trước khi chấm.

Các cấu hình được khảo sát trên 13 train; không lấy `val_*` để chọn epoch, ngưỡng hoặc cấu hình trong những phép so sánh này. `val_00` đã từng được mở riêng để phân tích lỗi, và val cũng đã được tham khảo ở giai đoạn khám phá. Do đó không gọi năm luồng val là tập hoàn toàn chưa từng được quan sát; đánh giá cuối sau khi chốt phương án vẫn cần ghi rõ lịch sử sử dụng này.

### 4.2. Nhãn, loss và mất cân bằng

Nhãn `1` là frame ngã hợp lệ, `0` là không ngã, `-1` là phần cần bỏ qua. Frame ngã gắn cờ không được đổi thành 0 để dạy mạng rằng đó là sinh hoạt. Phần đệm cuối cửa sổ cũng được bỏ qua khi tính loss.

Mạng học bằng binary cross-entropy trên logits, chỉ tính các frame hợp lệ. **Loss càng thấp càng tốt cho mục tiêu đang học**, khác với điểm ngã: điểm nên cao khi nhãn 1 và thấp khi nhãn 0. Loss giảm không bảo đảm điểm sự kiện tăng, vì việc chấm còn phụ thuộc ngưỡng, báo nhầm và độ khớp đầu/cuối.

Số frame không ngã lớn hơn nhiều số frame ngã. `pos_weight` lấy bằng số frame nhãn 0 chia số frame nhãn 1 của 10 luồng fit, đếm mỗi frame gốc một lần trước khi tạo cửa sổ chồng. Ví dụ lượt 00 có 825,440 frame không ngã và 13,269 frame ngã hợp lệ, cho trọng số khoảng 62.21. Trọng số làm lỗi trên frame ngã được tính nặng hơn; nó không bảo đảm phát hiện đủ mọi cú và không lấy từ tune.

Mỗi batch thực hiện: xóa gradient cũ → dự đoán → tính loss → `backward()` tính gradient → chặn độ lớn gradient ở 1.0 → Adam cập nhật trọng số. Vì vậy có nhiều lần cập nhật trong một epoch. Một epoch là một lần đi qua toàn bộ tập cửa sổ fit đã chọn, không phải một lần cập nhật duy nhất.

### 4.3. Chọn epoch và ngưỡng

Sau mỗi epoch, mô hình dự đoán hai luồng tune và thử ngưỡng cao từ 0.05 tới 0.95, bước 0.05. Tiêu chí chọn là F1 sự kiện trung bình tại tIoU 0.1/0.3/0.5; ưu tiên ít FP ở 0.3 khi bằng điểm. Khi một epoch không tốt hơn checkpoint đang giữ theo tiêu chí chọn, chương trình tiếp tục giữ checkpoint cũ. Không mặc định dùng epoch cuối hoặc loss fit thấp nhất.

“Tối đa 10 epoch” nghĩa là học đủ ngân sách đó rồi giữ checkpoint tốt nhất đã chọn bằng tune; các lượt có thể giữ epoch khác nhau. **Không có một ngưỡng cao cố định cho tất cả 13 mô hình.** Ngưỡng thuộc về checkpoint của từng lượt và được lưu kèm nó. Không ghép các checkpoint từ nhiều đợt bằng cách lấy lượt nào có điểm test cao nhất.

## 5. Điểm frame được biến thành sự kiện và chấm thế nào?

Hậu xử lý giữ cấu hình chung:

| Thông số | Giá trị giữ | Vai trò |
|---|---:|---|
| Trung bình làm mượt | 25 frame = 0.5 giây | Giảm dao động và đỉnh rất ngắn |
| Ngưỡng cao | Chọn trên tune theo lượt | Một đoạn phải có điểm sau làm mượt đạt ngưỡng này |
| Tỉ lệ ngưỡng thấp | 0.5 | Mở rộng hai đầu khi điểm còn đạt một nửa ngưỡng cao |
| Khoảng nối | Nhỏ hơn 0.8 giây | Nối ứng viên nằm gần nhau |
| Độ dài tối thiểu | 0.6 giây, xét sau nối | Loại báo động quá ngắn |

Ví dụ ngưỡng cao 0.65 thì ngưỡng thấp là 0.325. Hai ngưỡng có vai trò khác nhau: ngưỡng cao yêu cầu một đỉnh đủ rõ, ngưỡng thấp giúp đoạn không chỉ còn đúng một vài điểm quanh đỉnh. Cùng lúc, mở rộng/nối quá nhiều có thể làm báo động dài hơn đáp án.

Với hai khoảng thời gian, `tIoU = thời lượng phần giao / thời lượng phần hợp`. Nếu đáp án là 10–12 giây và dự đoán là 9–13 giây thì tIoU bằng `2/4 = 0.5`. Tăng yêu cầu từ 0.3 lên 0.5 nghĩa là đòi báo động khớp đáp án hơn, không phải tăng ngưỡng điểm ngã của mạng.

Bộ chấm ghép dự đoán và đáp án theo quy tắc chính thức, một-một. TP là dự đoán được ghép đủ tIoU, FP là dự đoán không được ghép và không thuộc diện bỏ qua, FN là đáp án hợp lệ chưa được ghép. Một dự đoán có giao đáp án nhưng không đủ tIoU có thể gây cả một FP và một FN. Ngã gắn cờ cùng vùng bỏ qua được xử lý bởi evaluator, không tự đếm lại bằng quy tắc tùy ý.

`Precision = TP / (TP + FP)`, `Recall = TP / (TP + FN)`, `F1 = 2TP / (2TP + FP + FN)`. Điểm chính là trung bình ba F1 ở tIoU **0.1, 0.3, 0.5**, sau khi gộp TP/FP/FN từ 13 luồng giữ lại. **Không lấy trung bình 13 F1 riêng từng lượt để thay điểm này.** tIoU 0.7 chỉ dùng quan sát thêm, không nằm trong ba mức chính.

## 6. Đã thử những thông số nào và kết quả ra sao?

Bốn đợt dưới đây đều hoàn thành 13 lượt, giữ seed 42, batch 4, Linear 64, đầu vào/cửa sổ/cách chấm chung. Khi so 10 và 20 epoch chỉ đổi ngân sách epoch; hai đợt LR/H64 được đối chiếu với mốc 20 epoch để chỉ đổi một thông số tương ứng. Các số TP/FP/FN trong bảng là tại tIoU 0.3.

| Cấu hình | Mục đích khảo sát | F1 chung | TP | FP | FN | FP/giờ |
|---|---|---:|---:|---:|---:|---:|
| **10E, H32, LR 0.001** | Mốc GRU nhỏ | **0.820799** | **154** | **19** | **32** | **3.07** |
| 20E, H32, LR 0.001 | Học lâu hơn có ích không? | 0.820370 | 155 | 19 | 31 | 3.07 |
| 20E, H32, LR 0.0005 | Bước cập nhật nhỏ hơn có ích không? | 0.793824 | 153 | 28 | 33 | 4.53 |
| 20E, H64, LR 0.001 | Thêm trạng thái nhớ có ích không? | 0.807306 | 156 | 23 | 30 | 3.72 |

![So sánh bốn đợt GRU](../../report/figures/gru_model/01_experiment_comparison.png)

**Học thêm từ 10 lên 20 epoch:** F1 chung gần như ngang. Ở 0.3 có thêm một TP, nhưng ở mức lỏng 0.1 số TP giảm và FP tăng; vì thế điểm trung bình không tăng. Có tám lượt chọn checkpoint sau epoch 10, nhưng checkpoint được tune đánh giá cao hơn chưa chắc tốt hơn trên luồng giữ lại. Không kết luận học thêm luôn vô ích; chỉ nói nó chưa giúp điểm chung trong đợt này.

**Giảm LR từ 0.001 xuống 0.0005 trong 20 epoch:** F1 chung giảm khoảng 0.02655; FP tăng 19 lên 28 và TP giảm 155 xuống 153. Bước học nhỏ hơn chưa tạo lợi ích với ngân sách và seed đang xét. Điều này không chứng minh LR 0.0005 luôn kém ở mọi điều kiện.

**Tăng H32 lên H64 trong 20 epoch:** TP ở 0.3 tăng một nhưng FP tăng bốn. Ở 0.5, TP giảm 131 xuống 127; F1 chung giảm khoảng 0.01306. Thêm khả năng biểu diễn chưa giải quyết được vấn đề khoảng thời gian và bỏ sót loại ngã khó. Không có cơ sở từ kết quả này để tiếp tục tăng bộ nhớ chỉ vì cho rằng mạng lớn hơn sẽ tốt hơn.

Ở tIoU 0.7, hai đợt LR nhỏ/H64 có chỉ số tốt hơn mốc 20E H32, trong khi ba mức chính giảm. Một mô hình có thể tốt hơn ở một khía cạnh nhưng không tốt hơn theo mục tiêu cuộc thi. Vì vậy không chọn chỉ theo số TP ở 0.3 hoặc riêng mức 0.7.

Các đợt chạy bằng RTX 4050 Laptop 6 GB. Thời gian ghi nhận lần lượt khoảng 108.3, 112.1, 256.6 và 219.1 phút. Tốc độ vận hành giữa các đợt khác nhau; đây không phải phép đo tốc độ đã kiểm soát điều kiện. Không suy ra từ bảng rằng tăng gấp đôi epoch chỉ tốn thêm bốn phút, hoặc LR nhỏ tự làm tính toán chậm hơn.

## 7. Mô hình còn yếu ở đâu?

### 7.1. Chute04 bị bỏ sót nhiều hơn

Mạng chỉ học ngã/không ngã. Bốn nhãn Chute01–04 được dùng để phân tích sau khi chấm, không phải bốn lớp đầu ra mà mạng đang học.

| Loại ngã | Tổng hợp lệ | TP 10E H32 | TP 20E H32 | TP 20E, LR nhỏ | TP 20E H64 |
|---|---:|---:|---:|---:|---:|
| Chute01 | 42 | 39 | 39 | 38 | 40 |
| Chute02 | 52 | 43 | 43 | 44 | 46 |
| Chute03 | 51 | 45 | 47 | 47 | 45 |
| **Chute04** | **41** | **27** | **26** | **24** | **25** |

Tất cả số TP trong bảng ở tIoU 0.3. Mốc giữ lại nhận đúng Chute04 **65.85%**, thấp hơn ba loại còn lại. Không gán mọi FP cho một loại ngã thật để tính F1 riêng theo loại; bảng này trình bày khả năng nhận ra các cú đã biết loại.

Khảo sát sâu trên hai luồng tune của từng mô hình **20E H32** ghi nhận 22 lượt Chute04 bị FN ở 0.3. Cả 22 không có báo động giao đáp án; 18 lượt đã có đỉnh điểm ban đầu dưới ngưỡng cao, và cả 22 có đỉnh sau làm mượt dưới ngưỡng. Điều này cho thấy có nhiều trường hợp điểm mạng chưa đủ cao, nên chỉ rút/ngắt đầu cuối không tự tìm lại được cú ngã.

Các số tune ở trên là **lượt xuất hiện sự kiện–mô hình**: một cú thật xuất hiện trong tune của hai mô hình khác nhau. Không hiểu 22 lượt lỗi là 22 cú ngã độc lập, cũng không thay chúng cho số FN OOF của cấu hình 10E.

Chưa đo riêng độ mạnh chuyển động của toàn bộ TP/FN trên cùng thang năng lượng để kết luận rằng Chute04 bị bỏ sót vì chuyển động yếu. Điểm ngã thấp không đồng nghĩa năng lượng vật lý thấp. Muốn kiểm tra giả thuyết đó cần đối chiếu tín hiệu, nhãn và điểm trên fit/tune; việc này chưa được thực hiện trong phạm vi bàn giao.

### 7.2. Báo động có thể bắt đúng chuyển động nhưng sai khoảng

F1 của cấu hình giữ lại giảm từ 0.857939 ở tIoU 0.3 xuống 0.724234 ở 0.5. Số TP giảm từ 154 xuống 130. Điều này chỉ ra rằng tìm thấy vùng ngã và đặt khoảng đủ sát là hai yêu cầu khác nhau.

Trên tune của mốc **20E H32**, tại tIoU 0.5 có 39 lượt FN đã có báo động giao đáp án nhưng thiếu độ khớp. Trong đó 33 khoảng dài hơn đáp án, năm ngắn hơn và một bằng; trung vị độ dài dự đoán bằng 2.15 lần độ dài đáp án. Đây là bằng chứng cụ thể về lỗi biên trong tập khảo sát đó, không phải kết luận mọi dự đoán của GRU đều dài gấp đôi.

![Độ dài các khoảng giao đáp án nhưng thiếu tIoU, trên tune của mốc 20E H32](../../report/figures/gru_model/02_boundary_duration_ratios.png)

### 7.3. Trước/sau ngã, sinh hoạt và chỗ nối

Các phân nhóm sau chỉ dùng đọc lỗi, không đưa `frame_groups` hoặc `streams_composition.csv` vào đầu vào mô hình. Một FP được gán theo vị trí **đỉnh điểm đã làm mượt bên trong báo động**, sau khi evaluator loại dự đoán thuộc vùng bỏ qua.

| Nhóm tại đỉnh FP | 20E H32, LR 0.001 | 20E H32, LR 0.0005 | 20E H64, LR 0.001 |
|---|---:|---:|---:|
| Trước ngã | 5 | 8 | 5 |
| Sau ngã | 3 | 8 | 6 |
| Sinh hoạt | 4 | 6 | 5 |
| Trong đáp án ngã | 1 | 2 | 1 |
| Autre | 5 | 4 | 4 |
| Empty | 0 | 0 | 2 |
| Chỗ nối | 1 | 0 | 0 |

Trước/sau ngã là phần tăng rõ khi đổi LR; sau ngã tăng khi đổi H64. Đây là các vùng cần quan sát vì chuyển động chuẩn bị ngã, quá trình ổn định hoặc cử động sau ngã có thể giống một phần tín hiệu đang ngã. Bảng chỉ mô tả lỗi đã xuất hiện, chưa chứng minh mạng đang dùng một đặc trưng cụ thể làm nguyên nhân.

**Chỗ nối vẫn cần được giữ trong phân tích.** Đây là nơi hai đoạn nguồn được ghép để tạo luồng, có thể tạo thay đổi không tương ứng với một cú ngã thật. Số FP có đỉnh nằm ở nhóm nối thấp trong các đợt trên, nhưng không đủ để kết luận GRU đã miễn nhiễm với chỗ nối: báo động có thể đi qua chỗ nối mà đỉnh nằm ngoài vùng đó; nhóm còn chịu thứ tự ưu tiên gán frame. Muốn so tỉ lệ báo nhầm giữa vùng nối và vùng khác phải thống nhất đỉnh/tâm báo động và đối chiếu với thời lượng từng vùng.

Chưa có cùng bảng phân tích nhóm cho tất cả mô hình theo đúng quy trình 13 lượt này. Vì vậy chưa kết luận GRU giảm bao nhiêu nhầm ở từng hoạt động so với SVM, LightGBM hoặc mốc năng lượng.

## 8. Thử hậu xử lý có giải quyết được không?

Khảo sát giữ checkpoint của **20E H32** và dùng lại điểm đã lưu, không học lại. Bảy cách được ghi trước: giữ nguyên; đổi tỉ lệ ngưỡng thấp thành 0.35 hoặc 0.65; giảm khoảng nối còn 0.4 giây; giảm làm mượt còn 11 frame; đổi độ dài tối thiểu thành 0.4 hoặc 0.8 giây. Mỗi cách đổi một trường và thử cùng 19 ngưỡng cao.

Tổng cộng có `13 × 7 × 19 = 1,729` tổ hợp trên tune. Mỗi lượt chỉ dùng hai luồng tune của chính nó để chọn. Sau đó lưu cố định 13 lựa chọn trước khi đọc/chấm điểm của các luồng giữ lại, không thử lại lưới trên test và không sửa quyết định theo điểm test.

| Chỉ số | Giữ hậu xử lý chung | Chọn hậu xử lý riêng trên tune |
|---|---:|---:|
| F1 gộp tune, chỉ để mô tả | 0.891314 | 0.897996 |
| **F1 chung OOF** | **0.820370** | **0.820091** |
| TP ở 0.3 | 155 | 157 |
| FP ở 0.3 | 19 | 22 |
| FN ở 0.3 | 31 | 29 |
| Chute04 TP ở 0.3 | 26/41 | 26/41 |

Tune tốt hơn một ít nhưng điểm giữ lại không tăng: bắt thêm hai cú và thêm ba FP. Chute04 không cải thiện. Không áp dụng các thay đổi này vào cấu hình giữ lại; cũng không xem việc khảo sát mốc 20E là đã thử hậu xử lý trên mốc 10E.

Một ví dụ giúp giải thích vì sao các thanh trượt không tác động riêng lẻ: cú `train_06_0006`, đáp án 75.82–77.32 giây. Với mô hình mà luồng này thuộc tune, tăng tỉ lệ ngưỡng thấp giúp khoảng rút lại và tIoU tăng khoảng 0.452 lên 0.694. Nhưng ở mô hình khác, khi chính luồng đó được giữ lại để chấm, lựa chọn từ tune riêng của mô hình làm tIoU giảm 0.728 xuống 0.487.

Ở trường hợp sau, ngưỡng cao được chọn hạ từ 0.70 xuống 0.65. Một đỉnh trước ngã khoảng 0.670 trở thành ứng viên mới; nó cách ứng viên ngã 0.32 giây nên được nối theo quy tắc dưới 0.8 giây. Dù tỉ lệ ngưỡng thấp tăng, tổng báo động lại dài hơn vì có thêm thành phần trước ngã. Hai mô hình có đường điểm khác nhau; không thể nhìn một hình tune rồi coi cùng cách chỉnh sẽ luôn có ích.

![Cùng cú ngã trên hai mô hình: điều chỉnh hữu ích ở tune nhưng bất lợi ở luồng giữ lại](../../report/figures/gru_model/03_same_event_different_models.png)

## 9. Đánh giá cuối của cấu hình giữ lại

| Chỉ số | Kết quả 10E H32, LR 0.001 |
|---|---:|
| F1 chung, trung bình 0.1/0.3/0.5 | **0.820799** |
| F1 tại tIoU 0.1 | 0.880223 |
| F1 tại tIoU 0.3 | 0.857939 |
| F1 tại tIoU 0.5 | 0.724234 |
| F1 tại tIoU 0.7, tham khảo | 0.389972 |
| TP / FP / FN tại 0.3 | 154 / 19 / 32 |
| Precision tại 0.3 | 89.02% |
| Recall tại 0.3 | 82.80% |
| FP/giờ tại 0.3 | 3.07 |
| Trung vị sai số tuyệt đối đầu/cuối trên TP tại 0.3 | 0.32 / 0.30 giây |

Sai số biên chỉ tính trên các TP đã ghép ở mức tương ứng, không tính các cú bị bỏ sót. Nó không thể hiện toàn bộ độ chính xác thời gian. Không dùng cột `t_alarm` được xuất mặc định bằng đầu đoạn để kết luận hệ thống đã cảnh báo sớm hoặc đo được độ trễ trực tuyến.

Trong 13 luồng, F1 riêng từng lượt của cấu hình này nằm khoảng 0.707–0.961. Sự khác nhau đáng kể giữa luồng nhắc rằng một điểm tổng cao chưa có nghĩa mọi hoàn cảnh đều ổn định. Cấu hình được giữ nguyên cho cả đợt, không lấy từng lượt tốt nhất từ các đợt khác nhau.

## 10. Trả lời các câu hỏi đặt ra cho mô hình

| Câu hỏi | Trả lời từ khảo sát |
|---|---|
| GRU đọc chuỗi có làm được bài toán không? | Có: đã tạo đủ điểm frame, báo động và kết quả 13 lượt; F1 chung đạt 0.820799 ở cấu hình giữ lại. |
| Có chứng minh tốt hơn năng lượng, SVM hoặc LightGBM không? | Chưa. Cần kết quả của các phương án đó với đúng split, đầu vào phù hợp và bộ chấm chung. Không so trực tiếp với số ở giai đoạn dùng quy trình khác. |
| Có chứng minh lợi ích đến từ thứ tự thời gian không? | Chưa tách riêng. GRU có cơ chế đọc chuỗi, nhưng cần đối chiếu có kiểm soát, chẳng hạn thay đổi thứ tự trong một thiết kế thử hợp lệ, để đo riêng đóng góp đó. |
| Có giảm nhầm ở sinh hoạt và chỗ nối không? | Đã quan sát các nhóm FP, nhưng chưa đủ phép đối chiếu chung để kết luận mức giảm. Ít đỉnh FP ở nối không đồng nghĩa nối không tác động. |
| Điểm có kéo dài sang sau ngã không? | Có dấu hiệu cụ thể về khoảng quá dài trên tune và FP sau ngã. Cần phân biệt điểm mạng kéo dài với thao tác mở rộng/nối tạo đoạn dài; không quy hết cho trạng thái nhớ GRU. |
| Chuyển động yếu có bị bỏ sót không? | Chute04 bỏ sót nhiều và có nhiều lần điểm thấp. Chưa có phép đo đủ để đồng nhất nguyên nhân với chuyển động yếu. |
| Tăng epoch, giảm LR hay tăng bộ nhớ có tốt hơn không? | Trong các đợt đã hoàn tất, chưa phương án nào vượt điểm chung của mốc 10E. Chưa thử nhiều seed hoặc mọi kết hợp tham số. |
| Vì sao không lấy cấu hình ít FN nhất? | H64 có ít FN hơn ở 0.3 nhưng tăng FP và giảm độ khớp ở 0.5. Mục tiêu cần cân bằng cả ba mức F1. |
| Giữ 13 mô hình có nghĩa là đã có mô hình cuối để thi không? | Đây là bộ checkpoint kiểm tra chéo và cấu hình tham chiếu. Chưa chốt cách học một mô hình cuối hoặc kết hợp mô hình để nộp thi. |

## 11. Lợi ích và giới hạn của phần khảo sát

**Lợi ích.** Phần này cung cấp một mốc mạng học chuỗi nhỏ, có đường chạy từ sáu kênh tới kết quả sự kiện và các file đủ để đối chiếu. Khảo sát cho thấy tăng độ phức tạp hoặc kéo dài học chưa tự giải quyết được bài toán. Nó còn tách được hai nhóm việc cho giai đoạn sau: những cú chưa tạo được đỉnh điểm đủ rõ, và những cú đã được báo nhưng thời gian chưa khớp. Các hình GT/điểm/báo động và nhóm lỗi giúp so sánh các mô hình bằng cùng trường hợp, thay vì chỉ nhìn một con số tổng.

**Giới hạn cần giữ khi diễn giải:**

- Mới dùng một seed. Chênh lệch rất nhỏ giữa 10E và 20E chưa được kiểm tra độ ổn định bằng nhiều lần học.
- Các đợt được khảo sát nối tiếp và OOF đã được xem để định hướng, nên OOF ở đây là kết quả phát triển. Không xem việc chọn cấu hình cao nhất trong bảng là ước lượng hoàn toàn độc lập về hiệu năng tương lai.
- Chia theo luồng chưa bảo đảm độc lập theo người hoặc bản ghi gốc; các luồng có tái sử dụng nguồn sinh hoạt.
- Chute04 vẫn yếu; tăng epoch, đổi LR, tăng H và bảy cách hậu xử lý đã khảo sát chưa giải quyết được.
- Loss theo frame chưa trực tiếp tối ưu tIoU sự kiện; biên báo động còn phụ thuộc đường điểm và hậu xử lý.
- Đầu vào không giữ trực tiếp I/Q hoặc pha; chưa khảo sát đóng góp riêng từng radar, kênh hay biểu diễn pha.
- Trạng thái GRU bắt đầu lại theo cửa sổ, và việc ghép đổi cửa sổ sở hữu điểm có thể tạo khác biệt cục bộ. Chưa tách riêng ảnh hưởng đó bằng một phép đối chiếu.
- Chưa đo tốc độ suy luận, bộ nhớ và độ trễ cảnh báo trong một thiết kế vận hành trực tuyến. Nội suy và làm mượt đặt giữa đang dùng thông tin phía sau.
- Nhãn nhóm tại đỉnh chỉ tóm tắt một thời điểm của FP; không thay cho phân tích toàn khoảng và thời lượng từng nhóm.

Kết quả đủ để giữ GRU 10E H32 làm phương án tham chiếu cho bước so sánh mô hình. Nếu tiếp tục phát triển, nên bắt đầu từ các lỗi cụ thể: kiểm tra điểm Chute04 trên fit/tune, phân biệt trước/trong/sau ngã và mục tiêu học biên. Đây là hướng đề xuất, chưa phải các thử nghiệm đã làm hay cải thiện đã chứng minh.

## 12. Cấu hình, kết quả và cách chạy

### 12.1. Đối chiếu số liệu

Thông số riêng của mô hình nằm trong [`model_configs/gru.py`](../../src/uwb_falltrack/model_configs/gru.py). Đường dẫn dùng chung lấy từ [`config.py`](../../src/uwb_falltrack/config.py); seed, cách chia, cửa sổ và hậu xử lý chung ở [`configs/modeling/`](../../configs/modeling/). Bằng chứng cho báo cáo được gộp trong một file [`gru_results.json`](../../report/modeling/gru_results.json):

| Phần trong JSON | Nội dung |
|---|---|
| `experiments` | Bốn cấu hình thực tế, giao thức và báo cáo evaluator của từng đợt |
| `per_type_results` | TP/FN theo Chute01–04 tại tIoU 0.3 và 0.5 |
| `per_fold_results` | Kết quả và vai trò luồng của bốn đợt × 13 lượt |
| `selected_fold_results` | Epoch, ngưỡng và kết quả 13 mô hình được giữ |
| `selected_predictions`, `selected_oof_report` | Dự đoán OOF và báo cáo chính thức của cấu hình giữ lại |
| `postprocess` | Phạm vi khảo sát hậu xử lý, kết quả, thống kê lỗi và ví dụ dùng trong hình |

`official_tiou` chỉ có khi bộ chấm ghép dự đoán với đáp án. Độ khớp lớn nhất với một dự đoán giao đáp án chỉ dùng mô tả lỗi, không thay cho TP chính thức. Với bảng theo loại, số `ignored` là số ngã bị bỏ qua; không cộng chúng vào tổng 186 ngã hợp lệ. Các bảng tune gộp nhiều lượt chứa lần xuất hiện sự kiện–mô hình, không phải các mẫu ngã độc lập.

Ba hình được tạo lại từ file kết quả này, không cần checkpoint, dữ liệu gốc hoặc GPU:

```bash
python scripts/gru/figures.py
```

Checkpoint và cache lớn là đầu ra cục bộ, được Git bỏ qua. Bộ được giữ ở `experiments/modeling/gru_cv/cv13_10epoch_cuda_20261025_024414/`: mỗi `fold_XX/` có `best.pt`, `norm_stats.npz`, `run.json`, `history.csv`, ngưỡng và điểm tune/test của lượt. Chúng cần đi cùng nhau khi dùng lại mô hình. Dấu SHA-256 trong kết quả ghi nhận xuất xứ khi tổng hợp; không có nghĩa các checkpoint của cấu hình không được giữ vẫn đi kèm repo.

Mã và đầu ra được sắp xếp theo cấu trúc của dự án:

| Đường dẫn | Vai trò |
|---|---|
| `src/uwb_falltrack/model_configs/gru.py` | Thông số riêng của GRU |
| `src/uwb_falltrack/models/gru/` | Mạng, học, dự đoán và tổng hợp kiểm tra chéo |
| `scripts/gru/` | Các lệnh train, predict, CV, vẽ hình và thư viện PyTorch cần cài |
| `docs/models/gru.md` | Báo cáo và hướng dẫn này |
| `report/modeling/gru_results.json` | Số liệu gộp dùng đối chiếu và vẽ hình |
| `report/figures/gru_model/` | Ba hình trong báo cáo |
| `experiments/gru/` | Đợt chạy và log tạo từ các lệnh GRU, không đưa vào Git |

Các đường dẫn mô hình dùng `config.model_dirs("gru")`. `saved_models/gru/` dành cho bản xuất của mô hình; khảo sát hiện tại vẫn giữ bộ checkpoint kiểm tra chéo, chưa xuất một mô hình cuối học trên đủ 13 train. Không sửa các file cấu hình chung hoặc README trong phần bàn giao GRU.

### 12.2. Chuẩn bị và huấn luyện

Chạy từ thư mục gốc repo, bằng Python của môi trường đang dùng. Trên máy hiện tại có thể gọi `python` bằng `.\env\Scripts\python.exe`. Cần dữ liệu gốc tại `data/raw/abc2027_uwb_train_v1/`, hoặc đặt `UWB_DATA_ROOT` tới vị trí khác.

```bash
python -m pip install -r requirements.txt
python -m pip install -r scripts/gru/requirements_cuda.txt
python -m pip install -e data/raw/abc2027_uwb_train_v1
python -m pip install -e .
python scripts/check_modeling_protocol.py --fold 0
python scripts/prepare_modeling.py --all-train
python scripts/gru/cv.py --epochs 10 --device cuda
```

Máy dùng CPU cài `scripts/gru/requirements_cpu.txt` thay bản CUDA và đổi thành `--device cpu`. Khi yêu cầu CUDA mà máy không có CUDA sẵn sàng, chương trình báo lỗi. Cache sáu kênh chưa chuẩn hóa dùng chung; mean/std vẫn được tính riêng từ 10 luồng fit của từng lượt.

Lệnh CV tạo một thư mục mới trong `experiments/gru/`, học đủ 13 lượt và gộp kết quả vào `oof_report.json`. Mỗi lượt học đủ 10 epoch, rồi giữ checkpoint tốt nhất theo tune. Có thể chỉ định nơi lưu bằng `--out`, nhưng phải dùng thư mục mới. `--resume` chỉ bỏ qua những lượt đã hoàn tất và được xác minh; chưa tiếp tục giữa epoch hoặc dùng tiếp thư mục có lượt học dở dang. Không sửa mã hay cấu hình trong lúc CV đang chạy vì runner kiểm tra chúng giữa các lượt.

Để kiểm tra nhanh đường chạy trước khi học đủ, dùng `python scripts/gru/train.py --fold 0 --smoke --device cuda`. Chế độ này chỉ học một phần cửa sổ, không dùng công bố hiệu năng.

### 12.3. Dùng notebook, dự đoán và kiểm tra

[`02_gru.ipynb`](../../notebooks/modeling/02_gru.ipynb) giải thích từ cửa sổ, chuẩn hóa, mạng và loss tới điểm tune. Mặc định nó đọc kết quả đã chọn và có ví dụ cập nhật một batch trên CPU; học nhiều epoch cần bật cờ riêng. [`03_gru_cross_validation.ipynb`](../../notebooks/modeling/03_gru_cross_validation.ipynb) đọc kết quả hoặc theo dõi một đợt CV; mặc định không khởi chạy huấn luyện. Người clone repo cần học trước hoặc có bộ checkpoint cục bộ để chạy các ô đọc kết quả.

Muốn dự đoán lại luồng giữ lại của một lượt, dùng `scripts/gru/predict.py` với đúng thư mục lượt đã học. Ngưỡng được đọc từ checkpoint, không chọn lại bằng test:

```bash
python scripts/gru/predict.py --run-dir experiments/gru/TEN_DOT_CHAY/fold_00 --role test --device cuda
python -m pytest tests -q
```

Thay `TEN_DOT_CHAY` bằng thư mục thực tế. File kết quả gọn phục vụ đọc và kiểm tra số liệu, không thay thế trọng số khi dự đoán. Các hình val đã xem thuộc phân tích lỗi khám phá, không thay cho kết quả 13 lượt hoặc một đánh giá cuối độc lập.

Commit mã, cấu hình, hai notebook, báo cáo, hình, file kết quả và test liên quan; không đưa dataset, cache, checkpoint hoặc môi trường Python vào Git. Làm việc trên nhánh riêng dựa trên `develop`, rồi mở PR vào `develop`; không commit/push trực tiếp vào `main` hoặc `develop`.
