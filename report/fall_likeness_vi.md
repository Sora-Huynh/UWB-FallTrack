# Phân tích nhầm lẫn theo năng lượng chuyển động

## 1. Từ tiền xử lý đến câu hỏi về báo động nhầm

Phần Tiền xử lý dữ liệu đã xác định một điểm đo mức thay đổi tín hiệu; các frame đang ngã thường có điểm cao. Câu hỏi tiếp theo là: những lúc không ngã có điểm cao hay không, và nếu dùng điểm này để báo ngã thì hệ thống sẽ nhầm ở đâu?

Đi bộ, cúi người, dọn dẹp hoặc chuyển giữa hai bản ghi cũng có thể làm tín hiệu thay đổi mạnh. Vì vậy cần phân tích các báo động tạo từ điểm số, rồi xem rõ báo đúng, báo nhầm và bỏ sót trước khi chọn cách cải thiện.

Phân tích này kiểm tra ba việc: nhóm không ngã nào cũng có nhiều điểm cao; các frame đó có ghép thành báo động kéo dài không; và khoảng báo động có khớp thời gian của ngã thật không. Một gai cao rất ngắn, một đợt chuyển động dài và một cú ngã đúng biên thời gian là ba tình huống khác nhau.

Luồng phân tích. Kế thừa điểm chuyển động và cách gán nhóm đã có, chọn mức điểm để đánh dấu nghi ngờ rồi thử trên luồng khác. Sau đó so các nhóm, ghép frame thành khoảng báo động, chấm kết quả và xem lại các ví dụ lỗi. Kết quả của mỗi bước quyết định câu hỏi cần xem ở bước kế tiếp.

![Đọc từ 1 đến 6: kế thừa kết quả tiền xử lý, nêu câu hỏi còn thiếu, thiết kế phân tích rồi dùng sai số để định hướng các phần sau.](figures/fall_likeness_vi/00_analysis_flow.png)

## 2. Dữ liệu và nhóm dùng để phân tích lỗi

Phạm vi. Chỉ dùng 13 luồng train, tổng cộng 1 112 735 frame và 6.18 giờ. Có 18 008 frame ngã hợp lệ; 14 794 frame thuộc ngã bị gắn cờ được bỏ qua khi chọn ngưỡng và tính thước đo theo frame. Năm luồng validation dành cho đánh giá cuối.

Dữ liệu đầu vào và 26 nhóm được kế thừa từ các phần Tiền xử lý dữ liệu và Gán nhóm cho từng frame. Các nhóm cho biết điểm cao xuất hiện trong ngã, sinh hoạt, trước/sau ngã hay quanh chỗ nối. Nhãn nhóm chỉ dùng để giải thích lỗi, không đưa vào công thức tính điểm.

Để đọc các mốc thời gian bên dưới, chỉ cần nhớ một frame là dữ liệu ở một mốc, có 50 frame mỗi giây. Một luồng được ghép từ nhiều đoạn lấy ở các bản ghi gốc. Số luồng, số đoạn và số bản ghi vì vậy không giống nhau; khi đọc tỉ lệ báo nhầm cần xem cả thời lượng và số nguồn đã quan sát.

## 3. Phân tích tham chiếu bằng điểm chuyển động

Chúng tôi dùng nguyên định nghĩa điểm từ phần Tiền xử lý dữ liệu: nội suy frame lặp, lấy hiệu hai frame liên tiếp, bình phương rồi cộng trên ba radar và 368 giá trị mỗi radar, cuối cùng lấy trung bình 25 frame (0.5 giây). Điểm được tính trước các bước bỏ ô mép, gộp ô và đổi thang giá trị.

Ví dụ đọc điểm. Nếu chỉ có hai số, frame trước là (1; 2), frame sau là (2; 4), thì hiệu là (1; 2) và tổng bình phương là 1² + 2² = 5. Nếu hai frame giống nhau, điểm bằng 0. Dữ liệu thật dùng cùng phép tính trên 1 104 giá trị. Đây là ví dụ minh họa, không phải một đoạn đo thực tế.

Lý do chọn. Giữ cùng định nghĩa giúp phần này kiểm tra trực tiếp giới hạn của điểm đã có. Điểm cao nghĩa là tín hiệu thay đổi mạnh; nó chưa cho biết thay đổi do ngã hay do hoạt động khác. Vì vậy, bước tiếp theo là chọn một mức cắt để thử xem những hoạt động nào cũng bị đánh dấu nghi ngờ.

## 4. Chọn mức nghi ngờ và thử mức đó trên dữ liệu khác ra sao?

Có điểm rồi vẫn chưa có quyết định. Cần một ngưỡng, tức một mức cắt: frame có điểm lớn hơn hoặc bằng ngưỡng được đánh dấu nghi ngờ; thấp hơn ngưỡng thì chưa đánh dấu. Ký hiệu ngưỡng trong công thức là τ, đọc là tau. Nó chỉ là một con số để so sánh, không phải một loại tín hiệu mới.

Tại sao nhắm giữ 90% frame ngã? Ở bước tìm nhầm lẫn, chúng tôi muốn giữ phần lớn những thời điểm thực sự đang ngã để xem những hoạt động nào cũng lọt qua cùng mức cắt. Nếu đặt mức quá cao, nhiều ngã thật đã bị loại và bảng sinh hoạt có vẻ ít nhầm một cách dễ gây hiểu sai. Con số 90% là mục tiêu khảo sát đã chọn, không phải bằng chứng rằng nó cân bằng tốt nhất giữa bỏ sót và báo nhầm.

Để chọn mức cắt, lấy điểm của các frame ngã hợp lệ rồi xếp từ thấp đến cao. Chọn gần vị trí 10% đầu danh sách: khoảng 10% điểm thấp nằm phía dưới, phần lớn còn lại nằm từ ngưỡng trở lên. Tên kỹ thuật là phân vị 10%, hay Q10. Tùy số lượng và các điểm bằng nhau, tỉ lệ giữ lại có thể cao hơn 90%. Cách lower trong code lấy một điểm có sẵn ở vị trí phía dưới, thay vì tạo giá trị ở giữa hai điểm.

Ví dụ minh họa. Có 11 điểm ngã là 1; 2; ...; 11. Quy tắc trên chọn ngưỡng 2; giữ các điểm từ 2 đến 11, tức 10/11, khoảng 90.9%. Dấu bằng rất quan trọng: điểm đúng bằng ngưỡng vẫn được giữ. Mục tiêu này đếm frame, không đếm số cú ngã; một cú ngã dài đóng góp nhiều frame hơn cú ngã ngắn.

Nhưng không thể chỉ đặt ngưỡng rồi chấm ngay trên đúng các điểm đã dùng đặt nó. Ví dụ chọn một mức đủ giữ 90% điểm của luồng A thì đạt 90% trên A chủ yếu là do cách chọn. Ta cần biết mức đó còn giữ được ngã trong luồng khác không.

Cách kiểm tra. Có 13 luồng train. Ở lượt thứ nhất, dùng 12 luồng để đặt ngưỡng, giữ nguyên mức đó rồi đo trên luồng còn lại. Lần lượt đổi luồng được giữ lại cho đủ 13 lượt. Ví dụ khi đo train_02, chỉ lấy frame ngã của 12 luồng khác để chọn ngưỡng. Cách này có tên leave-one-stream-out, viết tắt LOSO: mỗi lần để một luồng ra ngoài. Kết quả OOF là kết quả của mỗi luồng ở đúng lượt nó không được dùng chọn ngưỡng.

Bằng chứng. Ngưỡng của các lượt nằm từ 0.000003688 đến 0.000005462. Đây là các số nhỏ theo thang dữ liệu radar, không phải phần trăm. Tỉ lệ frame ngã được giữ trên luồng đang kiểm tra dao động 70.5–100.0%; gộp toàn bộ frame là 89.96%. Vì vậy, giữ ít nhất 90% trên dữ liệu đặt ngưỡng không bảo đảm luồng khác cũng đạt 90%.

Từ đây, câu hỏi chuyển sang phía không ngã. Mức cắt đã giữ được nhiều frame ngã; nếu nó cũng giữ rất nhiều frame đi bộ hoặc dọn dẹp thì tín hiệu chuyển động mạnh đang chưa đủ để phân biệt. Vì vậy chúng tôi xem từng nhóm hoạt động trước khi kết luận về các khoảng báo động.

## 5. Hoạt động không ngã nào cũng có nhiều điểm cao?

Mỗi luồng dùng một ngưỡng hơi khác nhau. Để nhìn chúng trên cùng biểu đồ, chúng tôi chia điểm cho ngưỡng của chính luồng đó. Tỉ số bằng 1 nghĩa là vừa chạm ngưỡng; bằng 3 nghĩa là điểm cao gấp ba lần ngưỡng; bằng 0.5 nghĩa là mới bằng nửa ngưỡng. Phép chia này chỉ đổi cách vẽ, không thay quyết định ban đầu.

Cách đọc hình hộp. Mỗi hàng là một nhóm hoạt động hoặc bối cảnh. Đường đỏ dọc tại 1 là mức nghi ngờ. Đường ở giữa hộp là trung vị: một nửa số điểm ở dưới và một nửa ở trên giá trị đó. Hộp bao phần 50% điểm ở giữa; hai nét kéo dài đến vị trí có 5% và 95% điểm nằm phía dưới. Các nét này không phải điểm nhỏ nhất và lớn nhất, nên không được đọc chúng như toàn bộ phạm vi có thể xuất hiện.

Trục ngang giãn theo bội số, được gọi là trục log: khoảng từ 0.1 đến 1 rộng như khoảng từ 1 đến 10. Cách vẽ này giúp nhìn được các nhóm có điểm chênh nhau nhiều lần. Một hàng dịch sang phải có nghĩa là điểm của nhóm đó thường lớn hơn so với mức cắt; không có nghĩa người ở nhóm đó chắc chắn ngã.

Điều thấy trên số liệu. Đi bộ có 78.7% frame vượt mức cắt; dọn dẹp có 77.2%. Hiểu gần đúng là cứ 100 frame của mỗi nhóm thì khoảng 79 và 77 frame bị đánh dấu nghi ngờ. Trung vị điểm/ngưỡng của hai nhóm là 3.35 và 2.59; của ngã hợp lệ là 8.46. Ngã thường có điểm lớn hơn, nhưng vẫn có rất nhiều điểm sinh hoạt nằm cùng phía trên ngưỡng.

Nhóm phòng trống mang nhãn Empty cũng có 50.4% frame vượt ngưỡng, chỉ từ 6 bản ghi gốc. Đây là điều cần xem lại ở tín hiệu cụ thể. Tên phòng trống không tự chứng minh các điểm cao là nhiễu; bảng này chưa phân biệt được nhiễu, thay đổi nền hay nguyên nhân khác.

Kết luận của bước này. Điểm tổng đã làm gọn 1 104 thay đổi thành một số, nên mất thông tin thay đổi xảy ra ở radar nào và vùng khoảng cách nào. Đi bộ và ngã có thể khác cách phân bố chuyển động nhưng vẫn cho tổng lớn. Đây là lý do cần xem sâu hơn cách chuyển động trải ra theo vị trí và thời gian ở bước tiếp theo, thay vì chỉ tìm một mức cắt cao hơn.

Tuy nhiên, một frame bị đánh dấu chưa phải một lần báo nhầm. Một đợt kéo dài một giây có 50 frame; không thể đếm thành 50 báo động. Để biết các nhóm trên có gây báo động nhầm nhiều hay không, trước hết phải ghép các frame thành từng khoảng thời gian.

![Mỗi hàng là một nhóm; hộp màu cam là ngã hợp lệ. So vị trí hộp và đường giữa với vạch đỏ tại 1. Đi bộ và dọn dẹp vẫn có nhiều điểm trên vạch này. Trục ngang dùng bội số, nên khoảng cách bằng nhau biểu diễn mức tăng theo lần, không phải tăng cùng một lượng.](figures/fall_likeness_vi/03_group_ratio_boxplots.png)

## 6. Từ nhiều frame nghi ngờ đến một báo động được chấm đúng

Trước hết gom các frame nghi ngờ liên tiếp thành một đợt. Nếu hai đợt chỉ bị ngắt bởi khoảng trống ngắn hơn 0.8 giây, chúng tôi nối lại. Sau khi nối xong, chỉ giữ khoảng dài ít nhất 0.6 giây. Trong code, nhóm thao tác này gọi là hậu xử lý: biến dãy điểm thành các khoảng bắt đầu và kết thúc.

Ví dụ minh họa. Hai đợt nghi ngờ [10.0; 10.4) và [10.7; 11.1) giây cách nhau 0.3 giây. Chúng được ghép thành [10.0; 11.1), dài 1.1 giây nên được giữ. Nếu một đợt riêng lẻ chỉ dài 0.4 giây và không được ghép với đợt nào, nó bị loại. Ký hiệu [a; b) nghĩa là lấy từ a đến trước b, giúp hai khoảng kề nhau không đếm trùng mốc cuối.

Thứ tự thao tác có ý nghĩa: ghép trước, kiểm tra độ dài sau. Ở 50 frame/giây, khoảng trống dưới 40 frame mới được ghép; đúng 40 frame thì không. Khoảng đã ghép phải có ít nhất 30 frame. Một khoảng đã ghép có thể chứa cả một số frame dưới ngưỡng nằm trong khe giữa hai đợt.

Vì sao dùng cách này? Nó loại bớt gai quá ngắn và tránh chẻ một chuyển động thành nhiều báo động chỉ vì điểm tạm hạ xuống. Nhưng ghép cũng có rủi ro nối nhiều chuyển động khác nhau thành một khoảng quá dài. Các mốc 0.8 và 0.6 giây là cấu hình đang được kiểm tra, chưa được chứng minh tối ưu.

Có báo động rồi cần so thời gian với nhãn ngã thật. Chúng tôi dùng bộ chấm do ban tổ chức cung cấp, gọi là evaluator. Bộ chấm đo phần thời gian hai khoảng cùng có mặt, chia cho phần thời gian có mặt ít nhất một khoảng. Tỉ số này gọi là tIoU: bằng 1 khi hai khoảng trùng hoàn toàn, bằng 0 khi không giao nhau.

Ví dụ tIoU. Ngã thật từ giây 10 đến 12; dự đoán từ 10 đến 13. Phần chung dài 2 giây, phần bao phủ chung dài 3 giây, nên tIoU = 2/3, khoảng 0.667. Nếu dự đoán từ 10 đến 20 thì vẫn chứa toàn bộ cú ngã nhưng tIoU chỉ bằng 2/10 = 0.2. Vì vậy, báo đúng vùng có ngã nhưng kéo dài quá lâu vẫn có thể bị tính sai.

Quy tắc ghép. Ở mức tIoU 0.3, một dự đoán cần khớp ít nhất mức này và chỉ được ghép với một ngã thật; một ngã thật cũng chỉ ghép với một dự đoán. Nếu nhiều dự đoán tranh nhau, bộ chấm xét điểm cao trước. Điểm của một khoảng báo động là điểm frame lớn nhất bên trong khoảng đó. Dự đoán thừa quanh một ngã đã ghép có thể thành báo nhầm.

Báo động không đủ căn cứ để chấm được xử lý riêng. Sau khi ưu tiên ghép với ngã hợp lệ, dự đoán chưa ghép mà có phần giao dài hơn 0 giây với vùng ngã bị gắn cờ mở rộng 2 giây mỗi bên sẽ được bỏ qua. Chỉ chạm một đầu mút thì chưa đủ. Vùng nối 1 giây mỗi bên trong cách gán nhóm là quy tắc khác, không tự làm báo động được bỏ qua.

## 7. Kết quả: giữ được nhiều frame ngã nhưng báo động vẫn chưa tốt

Để đọc bảng, cần tách ba cách đếm. TP là một báo động được ghép đúng với ngã thật. FP là một báo động được chấm nhưng không ghép đúng, nên gọi là báo nhầm. FN là một ngã thật còn lại không được tìm đúng, nên gọi là bỏ sót. Những báo động bị bỏ qua không tính vào TP hoặc FP.

Ở mức khớp thời gian tIoU 0.3, tìm đúng 143 cú ngã và bỏ sót 43; tổng cộng 186 cú ngã hợp lệ. Vì vậy tỉ lệ tìm được là 143/186 = 76.88%. Tên kỹ thuật của tỉ lệ tìm được là recall. Nó trả lời trong những cái thật sự có, hệ thống bắt được bao nhiêu.

Ở chiều ngược lại, trong 1 055 báo động được chấm chỉ có 143 báo đúng. Tỉ lệ là 13.55%, gọi là precision. Có thể hình dung cứ 100 báo động được chấm thì chỉ khoảng 14 báo đúng; phần lớn là báo nhầm. Vì vậy, nói tìm được khoảng 77% cú ngã chưa đủ để mô tả chất lượng hệ thống.

F1 gộp tỉ lệ tìm được và tỉ lệ báo đúng thành một điểm từ 0 đến 1; càng gần 1 càng tốt. Điểm sẽ thấp khi một trong hai tỉ lệ thấp; báo nhiều lần để đỡ bỏ sót không bảo đảm F1 tăng. F1 bằng 0.2 không có nghĩa hệ thống đúng 20% số frame hoặc tìm được 20% số ngã.

Ban tổ chức lấy trung bình F1 ở ba mức khớp thời gian. Với cùng các dự đoán, F1 tại mức 0.1 là 0.2691, mức 0.3 là 0.2305, mức 0.5 là 0.1015; trung bình bằng 0.2004. Khi yêu cầu khớp thời gian chặt hơn, nhiều khoảng không còn được tính đúng. Điều đó chỉ ra việc tìm biên thời gian còn là một vấn đề bên cạnh việc có điểm cao.

Vì sao khác tỉ lệ frame? Kết quả giữ 89.96% frame ngã chỉ hỏi từng thời điểm đang ngã có vượt mức cắt không. Nó chưa đòi một khoảng dự đoán phải bắt đầu và kết thúc đúng, chưa đếm bao nhiêu khoảng dư và cũng không cho mọi cú ngã cùng trọng số. Tỉ lệ tìm được sự kiện 76.88% trả lời một câu hỏi khác. Vì vậy hai con số không mâu thuẫn.

Cách đọc hình bốn ô. Mỗi cột là một luồng được để riêng để kiểm tra. Ô trên trái cho ngưỡng chọn từ 12 luồng còn lại; để dễ đọc, số hiển thị được nhân một triệu, nên cột 4 nghĩa là ngưỡng 0.000004. Ô trên phải là phần trăm frame ngã giữ được; vạch 90% là mục tiêu ở dữ liệu đặt ngưỡng. Ô dưới trái là F1 sự kiện, ô dưới phải là số báo nhầm chia cho toàn bộ giờ của luồng đó.

Xu hướng. Luồng train_10 chỉ giữ khoảng 70.5% frame ngã. Luồng train_07 giữ 100% nhưng vẫn có nhiều báo nhầm, nên F1 thấp. Một cấu hình có thể giữ gần hết chuyển động ngã mà vẫn không phân biệt được các chuyển động khác. Đây là lý do cần lần tiếp các FP theo nhóm hoạt động, thay vì chỉ cố đẩy tỉ lệ giữ frame lên cao.

| Điều đang đếm, tại tIoU 0.3 nếu không ghi khác | Kết quả |
| --- | --- |
| Báo đúng (TP) | 143 |
| Báo nhầm (FP) | 912 |
| Ngã thật bị bỏ sót (FN) | 43 |
| Báo động được bỏ qua khi chấm | 84 |
| Trong các báo động được chấm, bao nhiêu là đúng? | 13.55% |
| Trong các cú ngã hợp lệ, tìm được bao nhiêu? | 76.88% |
| F1 tại mức khớp thời gian 0.3 | 0.2305 |
| F1 trung bình ở ba mức 0.1; 0.3; 0.5 | 0.2004 |
| Báo nhầm / toàn bộ giờ quan sát | 147.53 |

![Đọc từng cột theo cùng mã luồng 00–12. Hai ô trên mô tả mức cắt và số frame ngã vượt mức đó; hai ô dưới cho biết chất lượng của cả khoảng báo động. Giữ nhiều frame ngã không tự làm F1 cao hoặc số báo nhầm thấp. Ngưỡng trên hình được đổi sang đơn vị một phần triệu để dễ đọc.](figures/fall_likeness_vi/02_fold_variability.png)

## 8. Báo nhầm tập trung ở đâu, và vì sao cần hai cách chia theo giờ?

Một báo động có thể chạy qua nhiều nhóm. Nếu tính nó cho mọi nhóm đã đi qua, tổng sẽ bị đếm lặp. Vì vậy chúng tôi tìm frame có điểm lớn nhất trong khoảng và gán báo động cho nhóm ở frame đó. Nếu có nhiều đỉnh bằng nhau thì lấy đỉnh đầu tiên. Chỉ các báo động FP mới đi vào bảng báo nhầm.

Quy ước này giúp đếm mỗi FP một lần, không xác định nguyên nhân vật lý. Ví dụ một báo động bắt đầu ở chỗ nối, kéo qua hoạt động khác rồi đạt đỉnh ở hoạt động đó sẽ mang tên nhóm ở đỉnh. Một FP cũng có thể đạt đỉnh trong cú ngã hợp lệ nhưng bị tính sai vì biên quá dài hoặc là dự đoán thừa.

Bằng chứng. Nấu mì có 173 FP và nối sinh hoạt–sinh hoạt có 149 FP, nhiều nhất trong các nhóm không ngã. Chia hai số này cho toàn bộ 6.18 giờ quan sát, ta được 27.99 và 24.10 báo nhầm/giờ toàn tập. Đây là đóng góp của mỗi nhóm vào tổng 147.53 báo nhầm/giờ.

Chỗ nối so với thời gian xuất hiện. Gộp cả năm nhóm nối, có 208/912 = 22.8% số FP có đỉnh nằm trong vùng nối, trong khi các vùng này chỉ chiếm 15.3% toàn bộ thời gian train. Chia hai tỉ lệ cho nhau được 1.49: báo nhầm quy theo đỉnh tập trung ở vùng nối khoảng 1.5 lần mức trung bình theo thời gian. Đây là mô tả vị trí của báo nhầm, chưa chứng minh chỗ nối gây ra chúng.

Vì sao phần phân tích chỗ nối có tỉ lệ khác? Nếu vẫn giữ nguyên 912 FP của bộ chấm chính thức nhưng lấy nhóm ở tâm báo động thay cho đỉnh, số thuộc vùng nối là 156, tức 17.1%. Kết quả 17.2% trong PR #5 còn dùng quy tắc báo nhầm khác: chỉ cần có giao thời gian với ngã hợp lệ đã được gọi là trúng, nên còn 153/887 báo nhầm ở nối. Mẫu số thời gian của phần đó cũng bỏ frame ngã và ngã bị gắn cờ. Phụ lục đặt các cách đếm cạnh nhau; không dùng hai tỉ lệ khác định nghĩa để kết luận rằng điểm số gần như không bị ảnh hưởng bởi chỗ nối.

Cách đọc hình hai cột. Hình bên trái cho phần trăm frame của từng nhóm vượt ngưỡng. Hình bên phải cho số báo nhầm mà nhóm đóng góp trên mỗi giờ toàn tập. Hai hình dùng cùng các hàng. Cột trái dài không bắt buộc cột phải cũng dài: các frame vượt ngưỡng có thể nối thành một khoảng dài, bị loại vì quá ngắn hoặc tạo ra nhiều đợt riêng.

Thời lượng cũng ảnh hưởng số đếm. Một hoạt động xuất hiện lâu có nhiều cơ hội tạo FP hơn một hoạt động chỉ xuất hiện vài phút. Vì vậy chúng tôi còn chia FP cho chính số giờ của từng nhóm để biết sai số tập trung dày đến mức nào khi nhóm xuất hiện. Đây là mẫu số khác với toàn bộ giờ quan sát.

Ví dụ thực tế. Mặc áo khoác có 27 báo nhầm trong 4.58 phút. Đổi 4.58 phút sang giờ rồi lấy 27 chia cho nó, được 353.7 báo nhầm/giờ của nhóm. Nếu vẫn lấy 27 chia cho 6.18 giờ toàn tập thì đóng góp chỉ là 4.37 báo nhầm/giờ. Cùng số FP nhưng hai phép chia trả lời hai câu hỏi khác nhau.

Cách đọc hình thời lượng. Cột bên trái là FP chia cho giờ của chính nhóm; cột bên phải là số phút thực sự quan sát nhóm đó. Mặc áo khoác và đi bộ có cột trái cao nhưng chỉ được quan sát vài phút. Không được đọc con số quy đổi theo giờ thành cam kết rằng hệ thống sẽ tạo đúng chừng đó báo động trong một giờ sử dụng thật.

Kết luận. Nếu muốn giảm nhiều báo nhầm trong bộ dữ liệu hiện tại, nấu mì và nối sinh hoạt–sinh hoạt là những nơi nên xem trước vì đóng góp tổng lớn. Nếu muốn tìm hoạt động có tín hiệu giống ngã mạnh, cần xem cả đi bộ và dọn dẹp. Hai cách ưu tiên phục vụ hai mục tiêu khác nhau. Các phép chia đều dùng toàn bộ thời gian được gán nhóm, không trừ thêm vùng được bỏ qua khi chấm.

| Nhóm tại đỉnh báo nhầm | Phút | Số FP | FP/giờ toàn tập |
| --- | --- | --- | --- |
| Nấu mì | 48.08 | 173 | 27.99 |
| Nối sinh hoạt / sinh hoạt | 34.73 | 149 | 24.10 |
| Dọn dẹp | 18.42 | 92 | 14.88 |
| Pha trà | 26.07 | 87 | 14.07 |
| Hoạt động khác | 22.23 | 87 | 14.07 |
| Nối ngã / sinh hoạt | 9.50 | 35 | 5.66 |

![Cùng một hàng, so cột phần trăm frame nghi ngờ bên trái với phần đóng góp báo nhầm bên phải. Nấu mì và vùng nối sinh hoạt–sinh hoạt đóng góp nhiều FP, trong khi một số hoạt động khác có tỉ lệ frame vượt ngưỡng cao hơn.](figures/fall_likeness_vi/04_oof_group_confusion.png)

![Đặt mức báo nhầm quy đổi theo giờ nhóm cạnh số phút thật sự có dữ liệu. Cột báo nhầm cao đi cùng ít phút quan sát cần được đọc thận trọng; hình không dự báo số cảnh báo trong một giờ sử dụng thực tế.](figures/fall_likeness_vi/05_group_exposure_risk.png)

## 9. Xem lại hai đoạn tín hiệu để kiểm tra cách hiểu từ các bảng

Các bảng cho biết có vấn đề nhưng chưa cho thấy hình dạng điểm qua thời gian. Chúng tôi chọn một FP và một TP có đỉnh lớn nhất trong từng loại để xem cụ thể. Đây là hai ví dụ nổi bật, không phải hai trường hợp đại diện cho mọi báo động.

Cách đọc hình. Trục ngang là giây trong luồng, trục dọc là điểm chia ngưỡng. Đường xám là điểm trước làm mượt; đường xanh là điểm sau làm mượt được dùng quyết định. Vùng xanh nhạt là khoảng máy báo động; vùng cam là khoảng ngã thật. Cần nhìn cả độ dài vùng xanh và mức trùng với vùng cam, không chỉ nhìn đỉnh đường xanh.

Báo nhầm. train_09, từ 130.96 đến 187.60 giây, dài 56.64 giây. Đỉnh điểm cao gấp 238.1 lần ngưỡng và thuộc nhóm hoạt động khác. Khoảng này không giao với ngã hợp lệ. Trên hình có nhiều đỉnh chuyển động trong một đợt dài. Ví dụ này cho thấy điểm cao và kéo dài vẫn có thể đến từ hoạt động khác, nên không đủ để nhận ra ngã.

Báo đúng ở mức 0.3. train_07, từ 1 454.24 đến 1 459.34 giây, dài 5.10 giây. Đỉnh điểm cao gấp 855.7 lần ngưỡng và thuộc nhóm sau ngã trong đoạn nguồn. Khoảng dự đoán có tIoU 0.396 với ngã thật: đủ mức 0.3 nhưng chưa đủ 0.5. Đỉnh điểm nằm sau khoảng ngã được gán nhãn. Vì vậy, lấy đỉnh lớn nhất không tự tìm được thời điểm ngã bắt đầu hay kết thúc.

Điều rút ra. Độ mạnh tín hiệu, độ dài một đợt chuyển động và biên của cú ngã cần được phân biệt. Làm mượt hạ bớt gai nhưng cũng trải điểm ra xung quanh; ghép các đợt gần nhau có thể tạo khoảng dài. Hai ví dụ chỉ ra nơi cần kiểm tra thêm, chưa chứng minh rằng thay riêng một tham số sẽ làm kết quả tốt hơn.

![Hình trên là báo nhầm, không có vùng ngã hợp lệ để ghép; hình dưới có vùng cam là ngã thật nhưng vùng báo động xanh dài hơn. Xám và xanh là điểm trước/sau làm mượt; vạch đỏ là mức cắt 1. Hai trục thời gian có độ dài khác nhau, nên không so độ rộng hai vùng bằng mắt mà bỏ qua số giây trên trục.](figures/fall_likeness_vi/06_train_oof_alarm_examples.png)

## 10. Kết quả này giúp gì cho các phần tiếp theo?

Chuỗi bằng chứng. Điểm thay đổi tín hiệu giữ được phần lớn frame ngã, nhưng đi bộ và dọn dẹp cũng thường vượt ngưỡng. Khi chuyển thành khoảng thời gian, còn nhiều báo nhầm và sai biên. Báo nhầm tập trung nhiều ở nấu mì và vùng nối sinh hoạt–sinh hoạt. Vì thế, điểm tổng là đại lượng tham chiếu để phân tích và tìm ví dụ khó; riêng nó chưa đủ cho một bộ phát hiện dùng được.

Phân tích chỗ nối. Các báo nhầm quanh chỗ nối và mức đóng góp của từng nhóm nối cho biết nơi cần xem sâu: loại nối nào dễ gây nhầm và có cần cách xử lý riêng hay không.

So sánh trực quan và kiểm tra đường tắt vị trí. Danh sách khoảng dễ nhầm cung cấp các đoạn để vẽ cạnh ngã thật, xem chuyển động khác nhau ở radar, vùng khoảng cách và diễn biến thời gian nào. Các nhóm này cũng giúp kiểm tra liệu phương pháp phân biệt chuyển động hay chỉ dựa vào nơi thường xuất hiện ngã.

Tổng kết và huấn luyện. Bảng lỗi giúp đề xuất nhóm cần bổ sung ví dụ khi học, còn quy trình chấm là mốc để đo phương pháp sau có giảm báo nhầm hay không. Chưa thể suy ra trọng số lấy mẫu hoặc mức cải thiện chỉ từ bảng năng lượng.

Ngưỡng dùng khi áp dụng lại phương pháp. Nếu cần một giá trị duy nhất sau khi đã xác định quy trình, có thể lấy toàn bộ frame ngã hợp lệ của cả 13 luồng train để đặt ngưỡng: 0.000004556, xấp xỉ 4.56 phần triệu theo thang điểm. Trong file kết quả, giá trị này mang nhãn handoff_only. Các số kiểm tra chéo ở trên vẫn dùng 13 ngưỡng chọn từ từng nhóm 12 luồng, không dùng giá trị chung để chấm lại chính các luồng đã góp vào nó.

Giới hạn về nguồn dữ liệu. Có 90 bản ghi sinh hoạt gốc. Trong 13/13 lượt, mọi bản ghi gốc của phần sinh hoạt trong luồng đang kiểm tra cũng có mặt trong 12 luồng đặt ngưỡng. Có thể hình dung một bản ghi bị cắt thành nhiều đoạn và đưa vào các luồng khác nhau. Cùng tên bản ghi chưa chứng minh dùng trùng chính đoạn thời gian, nhưng đã cho thấy các luồng không hoàn toàn tách biệt về nguồn.

Ngưỡng chỉ dùng frame ngã, nên việc dùng lại bản ghi sinh hoạt không trực tiếp đưa điểm sinh hoạt vào phép chọn ngưỡng. Tuy nhiên, khi đếm báo nhầm, các đoạn từ cùng nguồn có thể mang đặc điểm giống nhau. Vì thế, đây là kiểm tra bên trong tập train theo luồng, chưa chứng minh chất lượng trên bản ghi hoặc người hoàn toàn mới. Nhiều frame từ cùng một đoạn cũng không tương đương nhiều lần thử độc lập.

Giới hạn khác. Các cú ngã được diễn ở vị trí cố định; chỗ nối là sản phẩm ghép dữ liệu; biên nhãn còn sai số. Nhóm ít bản ghi có thể cho kết quả thay đổi mạnh nếu thêm một đoạn mới. Nhãn vùng nối vẫn theo quy tắc của phần Gán nhóm cho từng frame; khi hai vùng nối chồng nhau, vùng được gán sau thắng. Những điều này cần được giữ trong cách diễn giải các bảng.

Chưa phải báo động thời gian thực. Nội suy cần biết frame thật phía sau; trung bình đặt giữa cần 12 frame tương lai, tương đương 0.24 giây. Xác nhận độ dài và nối các đợt cũng phải chờ dữ liệu sau đó. Cách chạy này gọi là offline: xử lý khi đã có luồng. Thời điểm bắt đầu khoảng trong file dự đoán không phải thời điểm sớm nhất một thiết bị thực tế có thể phát cảnh báo.

## Phụ lục. Công thức và chi tiết để đối chiếu với code

Phần chính giải thích bằng lời và ví dụ. Các công thức dưới đây ghi chính xác phép tính để người đọc đối chiếu code khi cần. r là số thứ tự radar từ 0 đến 2; b là số thứ tự giá trị trong frame từ 0 đến 367; t là mốc frame. x̂ là tín hiệu sau khi điền frame lặp. E là điểm trước làm mượt, s là điểm sau làm mượt.

Hiệu tại frame đầu được đặt bằng 0 vì không có frame trước để trừ. Trung bình 25 điểm gồm mốc hiện tại, 12 mốc trước và 12 mốc sau. Ở hai mép luồng, bộ lọc phản chiếu các giá trị quanh mép để có đủ phần tử; tên trong code là reflect.

Ngưỡng Q10 được lấy bằng cách sắp N điểm ngã hợp lệ từ thấp đến cao, đánh số từ 0, rồi lấy vị trí floor[0.1 × (N−1)]. floor nghĩa là bỏ phần lẻ để lấy số nguyên phía dưới. Dùng điều kiện s ≥ τ giữ cả các điểm bằng ngưỡng. Các frame mang nhãn −1, tức ngã bị gắn cờ, không vào danh sách này hoặc phần được chấm theo frame.

$$
E_t=\sum_{r=0}^{2}\sum_{b=0}^{367}(\hat{x}_{r,t,b}-\hat{x}_{r,t-1,b})^2
$$

$$
s_t=\frac{1}{25}\sum_{u=-12}^{12}E_{t+u}
$$

$$
\mathrm{precision}=\frac{TP}{TP+FP},\quad\mathrm{recall}=\frac{TP}{TP+FN}
$$

$$
F1=\frac{2TP}{2TP+FP+FN}
$$

## Đọc kết quả xếp hạng frame cùng số báo nhầm

Cách đọc ROC, precision–recall, AUC và AP đã trình bày ở phần Tiền xử lý dữ liệu. Với hai hình dưới đây, bên trái nên giữ được nhiều frame ngã mà đánh dấu nhầm ít; bên phải nên giữ được nhiều frame ngã trong khi phần được đánh dấu vẫn có tỉ lệ đúng cao.

Ở phép phân tích này, AUC là 0.9287, AP là 0.2119, còn ngã chỉ chiếm 1.64% số frame được chấm. Điểm thường xếp ngã cao hơn sinh hoạt, nhưng phần không ngã quá nhiều: chỉ một phần nhỏ lọt qua cũng tạo ra nhiều báo nhầm. Vì vậy AUC cao chưa đủ để kết luận phát hiện sự kiện tốt, và không được hiểu thành độ chính xác 92.87%.

Các đường cong dùng điểm sau nội suy và làm mượt ở đơn vị gốc, gộp 13 luồng và loại frame bị gắn cờ. Các báo động trong phần chính dùng ngưỡng riêng của từng lượt kiểm tra; không coi 13 ngưỡng đó là một mức cắt chung trên ROC. AP theo frame cũng không phải tỉ lệ báo đúng theo sự kiện 13.55% trong phần chính.

![Bên trái thể hiện đánh đổi giữa giữ frame ngã và đánh dấu nhầm; bên phải thể hiện tỉ lệ đúng khi cố giữ nhiều frame ngã hơn. Các trục ghi phần trăm. Hai hình chưa xét biên thời gian của khoảng báo động.](figures/fall_likeness_vi/01_raw_frame_curves.png)

## So sánh quy thuộc báo nhầm ở chỗ nối

Một báo động là cả một khoảng nên đỉnh và tâm có thể rơi vào hai nhóm khác nhau. Phần này giữ cách quy theo đỉnh để thống nhất các bảng bước 01. Để tách ảnh hưởng của vị trí quy thuộc, hai hàng đầu dưới đây dùng đúng cùng tập FP của bộ chấm chính thức ở mức tIoU 0.3.

Cách lấy tâm trong PR #5. Lấy trung bình thời điểm bắt đầu và kết thúc, nhân 50 rồi làm tròn đến chỉ số frame gần nhất bằng round; nếu vượt frame cuối thì lấy frame cuối. Trên cùng 912 FP, đổi đỉnh sang tâm làm số thuộc nối giảm từ 208 xuống 156. Không thay ngưỡng, khoảng dự đoán hay kết quả TP/FP của bộ chấm.

Khác biệt về báo nhầm. PR #5 gọi một khoảng là trúng nếu có phần giao thời gian dài hơn 0 với ngã hợp lệ; cách này không yêu cầu tIoU đạt 0.3 hoặc ghép một-một như bộ chấm chính thức. Trong dữ liệu này, 25 FP chính thức được cách đếm đó gọi là trúng vì có giao với ngã, dù tIoU lớn nhất vẫn dưới 0.3. Do đó mẫu số đổi từ 912 xuống 887, còn số ở nối theo tâm đổi từ 156 xuống 153.

Khác biệt về thời gian. Bước 01 chia 169 999 frame vùng nối cho toàn bộ 1 112 735 frame, được 15.3%. PR #5 loại frame ngã và ngã bị gắn cờ khỏi mẫu số, nên tỉ lệ thời gian vùng nối là 15.7%. Cột cuối là tỉ lệ FP ở nối chia cho tỉ lệ thời gian tương ứng: bằng 1 là ngang mức trung bình; lớn hơn 1 là tập trung nhiều hơn.

Diễn giải. Cách quy theo đỉnh nhấn mạnh nơi điểm cao nhất xuất hiện; cách quy theo tâm mô tả vị trí giữa khoảng báo động. Kết quả nhạy với cách quy thuộc và cách chấm, nên chưa đủ để kết luận chỗ nối gây toàn bộ các FP này, hoặc hiệu frame gần như không bị ảnh hưởng. Đối chiếu mã và định nghĩa của PR #5 tại commit e6a6129f4686, hàm label_alarms trong analysis_joins.py.

| Cách đếm | FP nối / tổng FP | % FP ở nối | % thời gian nối | Gấp trung bình |
| --- | --- | --- | --- | --- |
| Chính thức, đỉnh | 208/912 | 22.8 | 15.3 | 1.49 |
| Chính thức, tâm | 156/912 | 17.1 | 15.3 | 1.12 |
| PR #5, tâm | 153/887 | 17.2 | 15.7 | 1.10 |

## Các phép kiểm tra lại số liệu

### Có dùng nhầm luồng đang chấm để đặt ngưỡng không?

**Cách làm.** Tính riêng từ điểm ngã hợp lệ của 12 luồng còn lại bằng thao tác sắp xếp và lấy vị trí Q10; so với số lưu cho từng lượt.

**Kỳ vọng.** Mỗi lượt bỏ đúng một luồng; ngưỡng tính riêng phải khớp và phần fit phải giữ ít nhất 90% frame ngã.

**Kết quả.** Cả 13 ngưỡng khớp phép tính riêng. Tỉ lệ giữ frame trên luồng được kiểm tra vẫn được đo riêng, không ép nó đạt 90%.

### Các nhóm và báo nhầm có bị đếm lặp không?

**Cách làm.** Cộng số frame của 26 nhóm; cộng TP, FP, FN của 13 lượt; cộng FP và đóng góp theo giờ của mọi nhóm.

**Kỳ vọng.** Tổng theo nhóm phải phủ đúng toàn bộ frame; mỗi FP xuất hiện đúng một lần; các tổng phải khớp bộ chấm chính thức.

**Kết quả.** Tổng nhóm là 1 112 735 frame; có 912 FP, tương ứng 147.53 báo nhầm/giờ toàn tập. Có 84 dự đoán được bỏ qua tại mức tIoU 0.3.

### Kết quả có chứng minh điểm cao là ngã không?

**Cách làm.** So nhóm sinh hoạt với ngã, rồi ghép các frame và kiểm tra khoảng dự đoán bằng bộ chấm.

**Kỳ vọng.** Nếu điểm đủ phân biệt, sinh hoạt phải ít vượt mức cắt và ít gây báo nhầm.

**Kết quả.** Đi bộ và dọn dẹp vẫn có 78.7% và 77.2% frame vượt mức cắt; có 912 báo nhầm. Bằng chứng không ủng hộ việc chỉ dùng mức độ thay đổi tổng để nhận biết ngã.

## Bảng đầy đủ từng luồng và lượng dữ liệu của mỗi nhóm

Trong bảng từng luồng, phần trăm frame ngã là số đo trên luồng được giữ lại để kiểm tra. F1 TB là F1 sự kiện trung bình ở ba mức khớp thời gian. FP/giờ lấy toàn bộ thời gian của luồng làm mẫu số. F1 gộp trong phần chính tính từ toàn bộ dự đoán, không phải trung bình số học các F1 trong bảng này.

Đoạn nguồn là một đoạn được đưa vào luồng; bản ghi gốc là file đã dùng để cắt ra đoạn đó. Một bản ghi có thể tạo nhiều đoạn và đi vào nhiều luồng. Trong bảng nhóm, một nguồn được tính nếu nó giao ít nhất một frame mang nhóm đó; vì vậy một nguồn có thể được đếm ở nhiều hàng. Không cộng cột đoạn hoặc bản ghi để suy ra số nguồn độc lập toàn tập.

Tên và thứ tự nhóm giữ theo phần Gán nhóm cho từng frame để đối chiếu với file kết quả. Bảng này giữ thời lượng và số nguồn vì chúng là mẫu số cần thiết khi diễn giải báo nhầm theo nhóm.

| Luồng kiểm tra | Ngưỡng | % frame ngã giữ được | F1 TB | FP/giờ |
| --- | --- | --- | --- | --- |
| train_00 | 0.000005462 | 75.1 | 0.233 | 110.3 |
| train_01 | 0.000004132 | 93.0 | 0.239 | 151.1 |
| train_02 | 0.000004935 | 86.0 | 0.205 | 155.0 |
| train_03 | 0.000003860 | 95.6 | 0.305 | 104.2 |
| train_04 | 0.000004783 | 87.4 | 0.202 | 165.2 |
| train_05 | 0.000004572 | 89.9 | 0.168 | 165.1 |
| train_06 | 0.000003732 | 99.9 | 0.187 | 167.1 |
| train_07 | 0.000003688 | 100.0 | 0.139 | 197.7 |
| train_08 | 0.000003876 | 97.5 | 0.211 | 140.5 |
| train_09 | 0.000005155 | 81.9 | 0.197 | 126.7 |
| train_10 | 0.000005244 | 70.5 | 0.115 | 161.6 |
| train_11 | 0.000004322 | 91.1 | 0.222 | 157.6 |
| train_12 | 0.000004094 | 99.8 | 0.222 | 98.2 |

| Nhóm trong file | Phút | Đoạn nguồn | Bản ghi gốc |
| --- | --- | --- | --- |
| fall | 6.00 | 186 | 186 |
| fall_flagged | 4.93 | 173 | 173 |
| join_adl_adl | 34.73 | 1 312 | 95 |
| join_adl_fall | 9.29 | 567 | 352 |
| join_fall_adl | 9.50 | 576 | 374 |
| join_fall_fall | 2.04 | 116 | 116 |
| join_other | 1.11 | 50 | 44 |
| pre_fall | 11.10 | 313 | 313 |
| post_fall | 38.52 | 359 | 359 |
| Boire | 3.97 | 33 | 6 |
| Dormir | 8.55 | 56 | 6 |
| Enfiler_une_veste | 4.58 | 42 | 6 |
| Faire_menage | 18.42 | 99 | 6 |
| Faire_pates | 48.08 | 250 | 6 |
| Faire_the | 26.07 | 144 | 6 |
| Faire_vaisselle | 14.70 | 91 | 6 |
| Laver_dents | 23.14 | 135 | 6 |
| Laver_mains | 4.19 | 29 | 6 |
| Lire_livre | 17.65 | 103 | 6 |
| Manger | 17.90 | 101 | 6 |
| Marcher | 4.10 | 35 | 6 |
| Mettre_des_chaussures | 6.44 | 50 | 6 |
| Prendre_medicaments | 4.60 | 33 | 6 |
| Utiliser_ordinateur | 18.02 | 104 | 6 |
| Autre | 22.23 | 12 | 12 |
| Empty | 11.06 | 6 | 6 |
