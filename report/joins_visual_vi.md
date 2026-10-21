# Chỗ nối giữa các bản ghi và so sánh trực quan

## 1. Từ bước 01 đến câu hỏi về chỗ nối

Bước 01 cho thấy điểm chuyển động giữ được khoảng 90% frame ngã, nhưng khi ghép thành báo động thì phần lớn là báo nhầm, và một trong hai nhóm đóng góp nhiều báo nhầm nhất là vùng nối sinh hoạt–sinh hoạt. Câu hỏi của bước 02 là: chỗ nối giữa hai bản ghi có phải là một nguồn báo nhầm riêng không, loại nối nào nặng nhất, và cách loại nền nào nhạy với nó.

Các luồng của cuộc thi không phải một lần ghi liên tục. Bộ sinh dữ liệu cắt đoạn từ nhiều bản ghi gốc rồi nối lại. Ở mỗi chỗ nối, phòng, vị trí đồ vật và cả người có thể đổi trong một khoảnh khắc. Một hệ thống thật trong nhà sẽ không gặp kiểu thay đổi này, nên nếu mô hình học được cách bắt chỗ nối thì điểm trên dữ liệu cuộc thi sẽ không phản ánh khả năng nhận ra ngã.

Bước 03 trả lời câu hỏi tiếp theo: khi đã biết đoạn nào dễ bị báo nhầm, chúng trông khác cú ngã thật ở đâu trên đặc trưng 6 kênh, để gợi ý mô hình cần nhìn vào thông tin gì.

Luồng phân tích. Bắt đầu bằng baseline của ban tổ chức vì nó không dùng nhãn để chọn tham số; sau đó so hai kênh loại nền của phần Tiền xử lý; tiếp theo xem chỗ nối gần cú ngã có làm lệch biên không; cuối cùng nhìn trực tiếp các đoạn tín hiệu. Mỗi kết quả quyết định câu hỏi ở bước kế tiếp.

![Đọc từ 1 đến 6: kế thừa kết quả bước 01, nêu câu hỏi về chỗ nối, kiểm tra trên baseline, so hai kênh nền, xem biên cú ngã rồi nhìn tận mắt.](figures/joins_visual_vi/00_analysis_flow.png)

## 2. Dữ liệu, chỗ nối và cách đếm báo nhầm

Phạm vi. Chỉ dùng 13 luồng train, khoảng 6,18 giờ. Năm luồng validation không được mở ở bất kỳ bước nào và để dành cho đánh giá cuối. Các nhóm frame và chỗ nối lấy từ phần Gán nhóm cho từng frame (bước 00); chúng chỉ dùng để giải thích lỗi, không đưa vào điểm số.

Chỗ nối. Có 1745 chỗ nối trên 13 luồng. Tâm chỗ nối là giữa đoạn chuyển trộn giữa hai bản ghi; cửa sổ chỗ nối là ±1 giây quanh tâm. Theo loại bản ghi hai bên, có năm loại: sinh hoạt / sinh hoạt (1067), sinh hoạt / ngã (290), ngã / sinh hoạt (290), ngã / ngã (64) và loại khác (34). Các cửa sổ này chiếm 15,7% thời gian ngoài cú ngã.

Báo động. Giống bước 01: gom các frame có điểm ≥ ngưỡng, nối hai đợt cách nhau dưới 0,8 giây, rồi chỉ giữ khoảng dài ít nhất 0,6 giây.

Báo nhầm theo chồng lấn. Để tìm nguồn gốc báo nhầm, một báo động được gọi là trúng nếu nó chồng lên một cú ngã hợp lệ dù chỉ một phần; được bỏ qua nếu chồng lên vùng ngã bị gắn cờ mở rộng 2 giây mỗi bên; còn lại là báo nhầm. Cách đếm này dễ dãi hơn bộ chấm chính thức (bộ chấm còn đòi tIoU và chỉ ghép một-một), nên số báo nhầm ở đây hơi ít hơn ở bước 01. F1 vẫn chỉ tính bằng bộ chấm của ban tổ chức.

Ví dụ tính tay. Cú ngã thật từ giây 20 đến 22. Báo động từ 21 đến 23 chồng lên 1 giây nên là trúng theo chồng lấn; tIoU của nó là 1/3, nên ở mức 0,3 bộ chấm chính thức cũng tính đúng. Báo động từ 21,8 đến 25 vẫn trúng theo chồng lấn, nhưng tIoU chỉ 0,2/5 = 0,04, bộ chấm sẽ tính là báo nhầm. Đó là lý do hai cách đếm cho số khác nhau một chút.

## 3. Vì sao chỗ nối có thể tạo báo động?

Ở chỗ nối, nền tĩnh của phòng (tường, đồ đạc) đổi từ giá trị của bản ghi trước sang giá trị của bản ghi sau. Gọi phần thay đổi đó là Δ: một vectơ gồm 3 × 368 số. Hai cách loại nền của phần Tiền xử lý phản ứng với Δ rất khác nhau.

Hiệu frame lấy frame sau trừ frame trước. Δ chỉ xuất hiện ở đúng một frame, nên năng lượng là ‖Δ‖² trong 1 frame; sau khi làm mượt 25 frame, đỉnh chỉ còn ‖Δ‖²/25 và kéo dài 0,5 giây. EMA trừ một nền được cập nhật chậm, nên ngay sau chỗ nối phần dư bằng gần trọn Δ, rồi giảm dần theo hệ số α = e^(−1/50) ≈ 0,980 mỗi frame. Năng lượng giảm theo α² mỗi frame, tức e^(−2t/τ) theo thời gian.

Ví dụ tính tay, với ‖Δ‖² = 1 và τ = 1 giây, chạy đúng các hàm frame_difference và remove_background_ema của nhóm trên một bước nhảy đơn vị. Đỉnh của hiệu frame sau làm mượt là 0,040, đúng 1/25. Đỉnh của EMA sau làm mượt là 0,620, lớn hơn khoảng 15 lần. Sau 1 giây, năng lượng EMA còn e^(−2) ≈ 0,135 so với ngay sau chỗ nối; phải đến khoảng 1,62 giây sau chỗ nối nó mới tụt xuống dưới đỉnh của hiệu frame. Đây là số minh họa từ một tín hiệu tự tạo, không phải đoạn đo thật.

Hệ quả cần kiểm tra. Nếu một bước nhảy nền đủ lớn, EMA sẽ vượt ngưỡng ngay sau chỗ nối và tạo một báo động ngắn khoảng vài phần mười đến một giây; hiệu frame thì gần như không. Nếu ngay sau chỗ nối có cú ngã, đuôi EMA có thể nối liền với cú ngã thành một báo động dài. Các mục sau kiểm tra từng hệ quả này trên dữ liệu.

![Trục dọc dùng thang log. Đường xanh là hiệu frame: một bậc thấp, rộng 0,5 giây. Đường cam là EMA: đỉnh cao hơn nhiều lần rồi giảm dần như đường thẳng trên thang log, đặc trưng của hàm mũ.](figures/joins_visual_vi/01_step_response.png)

## 4. Báo nhầm của baseline dồn vào chỗ nối

Lựa chọn. Baseline của ban tổ chức tính năng lượng sau EMA τ = 3 giây và đặt ngưỡng ở phân vị 98 của chính từng luồng. Nó không chọn tham số nào bằng nhãn, nên dùng làm phép thử khách quan cho câu hỏi về chỗ nối. Trên 13 luồng train, bộ chấm chính thức cho F1 trung bình 0,177; ở tIoU 0,3 tìm đúng 44 cú ngã, bỏ sót 142 và có 221 báo nhầm, khoảng 35,7 báo nhầm mỗi giờ.

Bằng chứng chính. Trong 211 báo nhầm theo chồng lấn, 166 báo nhầm, tức 78,7%, có tâm nằm trong cửa sổ chỗ nối, trong khi các cửa sổ này chỉ chiếm 15,7% thời gian ngoài cú ngã. Riêng ba loại nối giáp bản ghi té ngã chiếm 67,8% báo nhầm.

Cách đọc hình. Mỗi thanh là một cách loại nền; vạch đỏ là phần thời gian thuộc cửa sổ chỗ nối. Nếu chỗ nối không có gì đặc biệt, báo nhầm rơi vào đó theo đúng tỉ lệ thời gian và thanh sẽ dừng gần vạch đỏ. Thanh của baseline dài gấp khoảng năm lần vạch đỏ.

Vị trí và độ dài. 98% báo nhầm ở chỗ nối nằm sau tâm chỗ nối; tâm báo động cách tâm chỗ nối 0,38 / 0,50 / 0,74 giây (phân vị 10 / 50 / 90), và báo động dài trung vị 0,92 giây. Đúng như ví dụ ở mục 3: một bộ lọc nhân quả phản ứng ngay sau bước nhảy nền rồi tắt dần.

Thời lượng cũng ảnh hưởng số đếm, nên bảng dưới chia số báo nhầm cho số giờ của chính nhóm (như bước 01). Các loại nối giáp bản ghi té ngã có vài trăm báo nhầm mỗi giờ của nhóm, gấp nhiều lần nhóm sinh hoạt cao nhất; nối sinh hoạt / sinh hoạt thì ngang sinh hoạt.

| Nhóm ở tâm báo nhầm (baseline) | Phút | Số báo nhầm | Báo nhầm / giờ của nhóm |
| --- | --- | --- | --- |
| Nối ngã / ngã | 2,0 | 19 | 557,9 |
| Chỗ nối khác | 1,1 | 8 | 431,3 |
| Nối ngã / sinh hoạt | 9,5 | 63 | 398,0 |
| Nối sinh hoạt / ngã | 9,3 | 61 | 394,2 |
| Dọn dẹp | 18,4 | 16 | 52,1 |
| Trước ngã trong đoạn nguồn | 11,1 | 5 | 27,0 |

![So độ dài mỗi thanh với vạch đỏ. Baseline và EMA τ = 1 s có phần lớn báo nhầm ở chỗ nối; hiệu frame gần đúng tỉ lệ thời gian.](figures/joins_visual_vi/02_false_alarm_share.png)

## 5. Loại nối nào hay bị báo nhầm?

Cách làm. Với mỗi chỗ nối, xem cửa sổ ±1 giây của nó có bị ít nhất một báo nhầm chạm vào không, rồi tính tỉ lệ theo loại nối. Sai số chuẩn của một tỉ lệ p trên n chỗ nối là √(p(1−p)/n); ví dụ p = 0,25 với n = 290 cho sai số chuẩn khoảng 0,025, tức khoảng 2,5 điểm phần trăm.

Bằng chứng. Nối ngã / ngã bị báo nhầm ở 32,8% chỗ nối, ngã / sinh hoạt 26,2%, sinh hoạt / ngã 22,4%, còn sinh hoạt / sinh hoạt chỉ 1,9% (20/1067). Khoảng cách lớn hơn nhiều lần sai số chuẩn.

Theo bộ dữ liệu ngã. Với nối giữa sinh hoạt và ngã, Dataset 1 nặng nhất (36% và 48%), Dataset 2 ở giữa, Dataset 3 gần như không bị (4% và 9%).

Hàm ý. Báo nhầm phụ thuộc độ lớn của bước nhảy nền: hai bản ghi sinh hoạt được ghi trong cùng căn hộ nên nền gần giống nhau; bản ghi té ngã, nhất là Dataset 1, được ghi trong bối cảnh khác nên nền nhảy mạnh. Vì vậy câu hỏi đúng không phải là có chỗ nối hay không, mà là nền hai bên khác nhau bao nhiêu và kênh loại nền có nhạy với khác biệt đó không.

![Bên trái: tỉ lệ chỗ nối bị báo nhầm theo loại, số ghi bên cạnh là số chỗ bị chạm trên tổng số chỗ nối. Bên phải: hai loại nối giữa sinh hoạt (SH) và ngã, tách theo bộ dữ liệu ngã.](figures/joins_visual_vi/03_baseline_join_types.png)

## 6. Hai kênh nền: hiệu frame và EMA τ = 1 giây

Lựa chọn ngưỡng. Mỗi kênh có thang điểm riêng nên cần ngưỡng riêng. Dùng đúng quy tắc của bước 01: với mỗi luồng, chọn ngưỡng trên 12 luồng còn lại sao cho ít nhất 90% frame ngã hợp lệ của chúng vượt ngưỡng (phân vị 10% kiểu lower), rồi mới áp dụng cho luồng đó. Với kênh hiệu frame, điểm và ngưỡng khớp với bước 01 tới sai số làm tròn. Ngưỡng hiệu frame nằm từ 3,69 đến 5,46 phần triệu; trên luồng bị bỏ ra, trung bình 89,8% frame ngã vượt ngưỡng (thấp nhất 70,5%). Kênh EMA: 19,7 đến 24,0 phần triệu, trung bình 89,5%.

Bằng chứng theo frame. Kênh EMA vượt ngưỡng ở 62–68% frame trong cửa sổ chỗ nối, khoảng ba lần mức sinh hoạt (19,0%), kể cả nối sinh hoạt / sinh hoạt (62,0%), loại gần như không gây báo động ở baseline. Kênh hiệu frame ở bốn loại nối chính chỉ 18,3–22,5%, ngang sinh hoạt (21,1%).

Bằng chứng theo báo động. Với ngưỡng giữ 90% frame ngã, cả hai kênh báo nhiều: hiệu frame 887 báo nhầm (143,5/giờ), EMA 1644 (265,9/giờ). Nhưng 56,5% báo nhầm của EMA nằm ở chỗ nối, còn của hiệu frame là 17,2%, gần đúng tỉ lệ thời gian 15,7%. Với kênh EMA, 92% chỗ nối sinh hoạt / sinh hoạt bị báo nhầm chạm vào; với hiệu frame là 39%.

Khác với baseline, ở hai kênh này loại nối giáp bản ghi té ngã không nặng hơn nối sinh hoạt / sinh hoạt. Ngưỡng giữ 90% frame ngã thấp hơn nhiều so với phân vị 98 của baseline, nên EMA vượt ngưỡng ở hầu hết chỗ nối, không phân biệt bước nhảy lớn hay nhỏ.

Hàm ý. Kết quả khớp với ví dụ tính tay ở mục 3: kênh EMA nhìn thấy bước nhảy nền gần như nguyên vẹn, kênh hiệu frame chỉ thấy khoảng một phần hai mươi lăm trong nửa giây.

| Nhóm | Hiệu frame vượt ngưỡng | EMA τ = 1 s vượt ngưỡng |
| --- | --- | --- |
| Trong cú ngã hợp lệ | 90,0% | 89,3% |
| Nối sinh hoạt / sinh hoạt | 20,3% | 62,0% |
| Nối sinh hoạt / ngã | 22,5% | 67,1% |
| Nối ngã / sinh hoạt | 18,3% | 64,5% |
| Nối ngã / ngã | 18,6% | 62,4% |
| Chỗ nối khác | 35,1% | 67,7% |
| Trước ngã trong đoạn nguồn | 41,8% | 57,4% |
| Sau ngã trong đoạn nguồn | 10,9% | 22,1% |
| Sinh hoạt (trung bình theo thời lượng) | 21,1% | 19,0% |

![Mỗi hàng là một nhóm; thanh xanh là hiệu frame, thanh cam là EMA. Ở năm hàng chỗ nối, thanh cam dài gấp khoảng ba lần hàng sinh hoạt cuối cùng; thanh xanh thì gần bằng.](figures/joins_visual_vi/04_exceed_two_channels.png)

## 7. Chỗ nối ngay trước cú ngã có làm lệch biên không?

Cách làm. Với mỗi cú ngã hợp lệ, đo khoảng cách từ tâm chỗ nối gần nhất phía trước tới lúc bắt đầu ngã. Lấy báo động có tIoU lớn nhất với cú ngã; sai số biên đầu là lúc báo động bắt đầu trừ lúc ngã bắt đầu (âm là báo sớm). So tỉ lệ cú ngã khớp tIoU ≥ 0,3 giữa nhóm có chỗ nối ≤ 3 giây phía trước và nhóm còn lại bằng kiểm định chính xác Fisher trên bảng 2 × 2.

Kênh EMA bị kéo. Khi chỗ nối ≤ 2 giây trước cú ngã, 100% báo động khớp nhất chạm luôn cửa sổ chỗ nối, biên đầu sớm trung vị 2,12 giây, và chỉ 50% cú ngã đạt tIoU ≥ 0,3. Ở 2–3 giây: 84% bị kéo, sớm 2,72 giây. Tỉ lệ khớp khi gần là 38% so với 57% khi xa (Fisher p = 0,013). Trong 86 cú ngã có chỗ nối ≤ 3 giây phía trước, 79 cú bị gộp với chỗ nối thành một báo động.

Kênh hiệu frame không bị kéo. Khi chỗ nối gần, tỉ lệ khớp lại cao hơn: 94% ở 0–2 giây và 84% ở 2–3 giây, so với 67% khi xa (Fisher p = 0,0008). Biên đầu sớm dần khi chỗ nối xa ra: trung vị -0,15 → -1,23 → -1,81 → -2,75 giây.

Giải thích. Với hiệu frame, biên đầu bị kéo sớm bởi chuyển động trước khi ngã trong chính bản ghi té ngã (đi lại, cúi người), không phải bởi chỗ nối. Khi chỗ nối ở ngay trước, bản ghi té ngã bắt đầu sát cú ngã nên phần chuyển động trước bị cắt ngắn, báo động bắt đầu gần nhãn hơn. Nhóm 0–2 giây không có cú ngã nào của Dataset 3, nên một phần chênh lệch cũng có thể do bộ dữ liệu.

Với baseline, độ phủ thấp ở mọi khoảng cách (24% khi gần, 23% khi xa, p = 0,86); trong các cú ngã có chỗ nối ngay trước, 40 cú không được báo ở đâu và 20 cú chỉ được báo ở chỗ nối. Baseline thường báo ở chỗ nối thay cho cú ngã ngay sau đó.

![Hai ô trái: trục ngang là khoảng cách từ chỗ nối tới lúc bắt đầu ngã. Đường cam (EMA) báo sớm khoảng 2–3 giây khi chỗ nối gần; đường xanh (hiệu frame) gần 0 khi chỗ nối gần và sớm dần khi chỗ nối xa. Ô phải: kết cục của các cú ngã có chỗ nối ≤ 3 giây phía trước; màu đỏ là báo động gộp chỗ nối với cú ngã.](figures/joins_visual_vi/05_boundaries_near_joins.png)

## 8. Nhìn tận mắt: chỗ nối, sinh hoạt và cú ngã khác nhau ở đâu?

Đặc trưng dùng ở đây là đầu ra của phần Tiền xử lý: 6 kênh (hiệu frame và EMA cho 3 radar), 88 range bin, đã chuẩn hoá bằng thống kê train. Trên heatmap, trục ngang là thời gian, trục dọc là range bin (gần radar ở dưới), màu đậm là giá trị lớn.

Một chỗ nối thuần tuý. Trong train_00, ở khoảng 1.644,5 giây, kênh EMA có một khối sọc dọc sáng gần khắp 88 bin rồi mờ dần trong khoảng 3 giây; kênh hiệu frame tại đó chỉ có một vạch mảnh. Đoạn trắng ngay sau vạch là các frame lặp đã được nội suy, nên chỗ nối này còn trùng với một đoạn mất dữ liệu. Chuyển động thật gần đó (1.634,7 giây) làm sáng cả hai kênh quanh vài chục bin.

Cách đọc hình nhiều cột. Mỗi cột là một đoạn, chỉ vẽ kênh hiệu frame của radar 1; vạch cam là biên báo động. Bốn cột đầu là cú ngã thật được báo đúng, các cột sau là báo nhầm có điểm cao nhất của những nhóm sinh hoạt hay bị nhầm nhất và của nhóm sau ngã.

Điều thấy trên hình. Cú ngã là một bước dịch ngắn: vệt chuyển động trượt về vài bin gần hơn trong khoảng 1 giây rồi tắt vì người đã nằm. Đi bộ tạo đường chéo hình chữ V qua gần hết dải bin trong khoảng 15 giây; mang giày là một vệt cong đi chậm; dọn dẹp và mặc áo khoác sáng dày nhiều giây liền. Báo động trên cú ngã thật dài hơn nhãn vì gồm cả chuyển động trước khi ngã.

Ba đại lượng. Để kiểm tra trên mọi đoạn chứ không chỉ vài ví dụ, mỗi cú ngã (theo biên nhãn) và mỗi báo nhầm của kênh hiệu frame (theo biên báo động) được tóm bằng: thời lượng; độ trải, tức số range bin có giá trị chuẩn hoá lớn hơn 1, trung bình theo frame, lấy radar lớn nhất; và mức EMA trung bình 2 giây sau trừ 2 giây trước.

Ví dụ tính tay cho độ trải. Một đoạn 3 frame có số bin sáng lần lượt 40, 50, 60 ở radar 0 và 10, 10, 10 ở hai radar còn lại. Trung bình theo frame là 50 ở radar 0 và 10 ở radar khác; lấy lớn nhất được độ trải 50 trên 88 bin.

Bằng chứng. Độ trải của kênh hiệu frame tách cú ngã tốt nhất: trung vị 63,1 bin so với 38,7–56,0 ở các nhóm báo nhầm. Nhưng theo từng luồng có chồng lấn: trung vị của cú ngã ở luồng thấp nhất là 52,1, trong khi mặc áo khoác, đi bộ và dọn dẹp ở luồng cao nhất lên 58,5–62,4.

Một kỳ vọng sai. Chúng tôi đoán EMA sau trừ trước sẽ dương ở cú ngã vì người nằm yên ở chỗ mới, nhưng trung vị là -0,80. Hai giây trước cú ngã thường có chỗ nối hoặc chuyển động nên EMA đang cao sẵn. Đại lượng này lấy trung bình trên mọi bin nên không bắt được dải ngang mới ở vài bin thấy trên hình. Ngoài ra cú ngã dùng biên nhãn còn báo nhầm dùng biên báo động, nên đây chưa phải cùng một phép đo.

| Nhóm | Thời lượng (s) | Độ trải hiệu frame | Theo luồng | EMA sau − trước |
| --- | --- | --- | --- | --- |
| Trong cú ngã hợp lệ | 1,82 | 63,1 | 52,1–68,8 | -0,80 |
| Nấu mì | 2,70 | 39,4 | 36,0–44,1 | 0,00 |
| Dọn dẹp | 7,22 | 49,2 | 42,7–58,5 | 0,57 |
| Nối sinh hoạt / sinh hoạt | 1,48 | 41,9 | 35,7–51,6 | 0,91 |
| Pha trà | 2,40 | 38,7 | 33,9–43,1 | 0,02 |
| Hoạt động khác | 4,14 | 45,7 | 42,4–54,2 | 0,05 |
| Mang giày | 2,82 | 42,7 | 29,4–49,7 | 0,01 |
| Đi bộ | 7,50 | 53,3 | 44,1–60,6 | 0,70 |
| Mặc áo khoác | 3,66 | 56,0 | 49,2–62,4 | 0,01 |

![Trên: hiệu frame; dưới: EMA τ = 1 s, cùng radar 2 và cùng 30 giây. Vạch cam ở mép trên đánh dấu chỗ nối, vạch đỏ đánh dấu đợt chuyển động. Ở chỗ nối, khối sáng chỉ xuất hiện ở hình dưới.](figures/joins_visual_vi/06_join_vs_motion.png)

![Bốn cột đầu là cú ngã thật, các cột sau là báo nhầm của sinh hoạt và của nhóm sau ngã. So hình dạng vệt sáng: cú ngã là một bước dịch ngắn rồi tắt; sinh hoạt là chuyển động kéo dài.](figures/joins_visual_vi/07_falls_vs_confusers.png)

![Hàng đầu (màu cam) là cú ngã hợp lệ, các hàng sau là báo nhầm theo nhóm. Hộp là 50% giá trị ở giữa; vạch trong hộp là trung vị. Độ trải hiệu frame của cú ngã nằm cao nhất nhưng vẫn chồng với mặc áo khoác và đi bộ.](figures/joins_visual_vi/08_descriptor_boxplots.png)

## 9. Kết quả này giúp gì cho các phần tiếp theo?

Chuỗi bằng chứng. Với baseline, chỗ nối là nguồn báo nhầm chính (78,7% báo nhầm trong 15,7% thời gian), chủ yếu chỗ nối giáp bản ghi té ngã. Nguyên nhân là kênh EMA: nó vượt ngưỡng ở hầu hết chỗ nối và, khi chỗ nối ngay trước cú ngã, gộp hai thứ thành một báo động bắt đầu sớm 2–3 giây. Kênh hiệu frame gần như không bị chỗ nối ảnh hưởng.

Đề xuất. Nếu điểm chính dựa trên hiệu frame thì không cần xử lý riêng chỗ nối. Nếu dùng EMA hoặc baseline, cần một trong ba cách: đặt lại trạng thái EMA khi phát hiện bước nhảy nền; cho mô hình thêm đặc trưng có bước nhảy nền tính từ chính tín hiệu (không dùng streams_composition.csv); hoặc chỉ dùng EMA làm kênh phụ, không dùng để đặt biên.

Cho mô hình. Cú ngã khác sinh hoạt ở hình dạng theo range và thời gian, không chỉ ở tổng năng lượng. Nên giữ chiều range (ví dụ mạng tích chập 2 chiều trên thời gian × range), cho mô hình nhìn ít nhất 5 giây mỗi bên, và ở hậu xử lý tách phần chuyển động trước ngã ra khỏi cú ngã.

Cho đánh giá. Mức tách thay đổi theo luồng, nên mọi so sánh về sau tiếp tục dùng kiểm tra chéo bỏ ra một luồng trên train, và báo cả mức dao động giữa các luồng.

Giới hạn. Chỉ có 13 luồng train; các bản ghi sinh hoạt được dùng lại giữa nhiều luồng (xem bước 01), nên đây là kiểm chứng nội bộ, chưa phải đánh giá trên người hoặc bản ghi mới. Biên nhãn cú ngã có sai số khoảng ±0,5–1 giây. Báo nhầm ở đây đếm theo chồng lấn. Ngưỡng của bước 02 tính lại theo đúng quy tắc của bước 01; khi bước 01 vào develop, nên nạp trực tiếp ngưỡng của bước 01 rồi chạy lại hai notebook.

## Phụ lục. Công thức để đối chiếu với code

x_t là frame sau nội suy frame lặp, gồm 3 × 368 giá trị; α = e^(−1/(50τ)). Hiệu frame và phần dư EMA được tính như trong preprocess.py. Năng lượng E_t cộng bình phương trên mọi radar và giá trị (với kênh EMA thay d_t bằng y_t); điểm s_t là trung bình 25 frame.

Với một bước nhảy nền Δ tại frame 0 và nền trước đó ổn định, phần dư EMA ở frame k ≥ 0 bằng α^(k+1)Δ, nên năng lượng giảm theo α^(2(k+1)). Hiệu frame chỉ khác 0 ở frame 0. Hai công thức cuối là sai số chuẩn của một tỉ lệ và tIoU của bộ chấm.

$$
d_t=x_t-x_{t-1},\qquad b_t=\alpha b_{t-1}+(1-\alpha)x_t,\qquad y_t=x_t-b_t
$$

$$
E_t=\Vert d_t\Vert^2,\qquad s_t=\frac{1}{25}\sum_{u=-12}^{12}E_{t+u}
$$

$$
\Vert y_k\Vert^2=\alpha^{2(k+1)}\Vert\Delta\Vert^2\approx e^{-2k/(50\tau)}\Vert\Delta\Vert^2
$$

$$
\mathrm{SE}(\hat p)=\sqrt{\hat p(1-\hat p)/n},\qquad \mathrm{tIoU}=\frac{|A\cap B|}{|A\cup B|}
$$

## Các phép kiểm tra lại số liệu

### Có dùng luồng validation không?

**Cách làm.** Mọi bảng đầu vào đều được kiểm tra chỉ chứa 13 mã train_00 đến train_12; notebook gọi frame_groups và joins với allow_validation mặc định là False.

**Kỳ vọng.** Không có mã luồng nào ngoài 13 luồng train.

**Kết quả.** Script dừng với lỗi nếu gặp luồng khác; báo cáo này được tạo thành công nên đầu vào chỉ có 13 luồng train.

### Ngưỡng có dùng nhầm luồng đang đo không, và có khớp quy tắc bước 01 không?

**Cách làm.** Hàm loso_thresholds bỏ luồng đang đo khỏi tập chọn ngưỡng; threshold_for_recall dùng phân vị 0,1 kiểu lower. Kiểm thử tests/test_analysis_joins.py dựng một luồng có điểm rất lớn và kiểm tra nó không ảnh hưởng ngưỡng của chính nó.

**Kỳ vọng.** Ngưỡng của mỗi luồng chỉ phụ thuộc 12 luồng còn lại; với điểm 1…11 ngưỡng phải là 2.

**Kết quả.** Các kiểm thử đều qua. Điểm hiệu frame tính bằng hai cách (của bước 01 và của notebook 02) chỉ khác nhau từ khoảng chữ số có nghĩa thứ 15 (sai số làm tròn của phép cộng). Gộp 13 luồng, 89,96% trong 18.008 frame ngã hợp lệ vượt ngưỡng của lượt mình, ngưỡng nằm từ 0,000003688 đến 0,000005462; các con số này trùng với báo cáo bước 01.

### Quy tắc tạo báo động có đúng không?

**Cách làm.** Kiểm thử với chuỗi tự tạo: hai đợt cách nhau 0,3 giây phải được gộp; cách đúng 0,8 giây thì không; đợt dài 0,58 giây bị bỏ, 0,6 giây được giữ.

**Kỳ vọng.** Giống quy tắc của bước 01: gộp khi khoảng trống dưới 40 frame, giữ khi dài từ 30 frame.

**Kết quả.** Các kiểm thử đều qua.

### Số liệu trong báo cáo có khớp notebook không?

**Cách làm.** Mọi con số trong báo cáo được đọc từ các bảng mà ô cuối của notebook 02 và 03 ghi ra, không gõ tay.

**Kỳ vọng.** Chạy lại notebook rồi chạy lại script thì báo cáo cập nhật theo.

**Kết quả.** Ví dụ: 211 báo nhầm của baseline theo chồng lấn và 1745 chỗ nối đều lấy từ summary.json.

## Ngưỡng của từng luồng

Ngưỡng ghi theo đơn vị một phần triệu. Phần trăm là frame ngã hợp lệ vượt ngưỡng trên chính luồng bị bỏ ra khi chọn ngưỡng.

| Luồng | Ngưỡng hiệu frame | % frame ngã | Ngưỡng EMA | % frame ngã |
| --- | --- | --- | --- | --- |
| train_00 | 5,462 | 75,1 | 24,02 | 67,2 |
| train_01 | 4,132 | 93,0 | 20,88 | 91,2 |
| train_02 | 4,935 | 86,0 | 21,64 | 85,7 |
| train_03 | 3,860 | 95,6 | 19,66 | 99,1 |
| train_04 | 4,783 | 87,4 | 20,88 | 91,3 |
| train_05 | 4,572 | 89,9 | 20,91 | 90,6 |
| train_06 | 3,732 | 99,9 | 20,65 | 94,1 |
| train_07 | 3,688 | 100,0 | 20,22 | 97,8 |
| train_08 | 3,876 | 97,5 | 20,04 | 99,9 |
| train_09 | 5,155 | 81,9 | 22,39 | 77,9 |
| train_10 | 5,244 | 70,5 | 21,70 | 78,7 |
| train_11 | 4,322 | 91,1 | 21,07 | 89,6 |
| train_12 | 4,094 | 99,8 | 20,64 | 100,0 |
