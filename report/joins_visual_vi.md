# Chỗ nối giữa các bản ghi và so sánh trực quan

## Tổng quan

### 1. Hai câu hỏi sau bước 01

Bước 01 cho thấy điểm chuyển động giữ được khoảng 90% frame ngã, nhưng khi ghép thành báo động thì phần lớn là báo nhầm, và vùng nối sinh hoạt–sinh hoạt là một trong hai nhóm đóng góp nhiều báo nhầm nhất. Phần này gồm hai bước nối tiếp nhau.

Bước 02 — chỗ nối. Các luồng của cuộc thi được ghép từ nhiều bản ghi gốc. Ở mỗi chỗ nối, phòng, đồ vật và cả người có thể đổi trong một khoảnh khắc; một hệ thống thật trong nhà không bao giờ gặp kiểu thay đổi này. Câu hỏi: chỗ nối có phải nguồn báo nhầm riêng không, loại nối nào nặng nhất, kênh loại nền nào nhạy với nó, và chỗ nối nằm gần cú ngã có kéo lệch biên không.

Bước 03 — so sánh trực quan. Khi đã biết đoạn nào hay bị báo nhầm, câu hỏi tiếp theo là chúng trông khác cú ngã thật ở đâu trên đặc trưng 6 kênh của phần Tiền xử lý, để gợi ý mô hình cần nhìn vào thông tin gì.

Phạm vi. Cả hai bước chỉ dùng 13 luồng train, khoảng 6.18 giờ. Năm luồng validation không được mở ở bất kỳ đâu. Nhóm frame và chỗ nối lấy từ phần Gán nhóm cho từng frame (bước 00), chỉ dùng để giải thích lỗi, không đưa vào điểm số hay mô hình.

![Đi theo mũi tên. Ô xám là kết quả bước 01; bốn ô xanh là bước 02 (câu hỏi, baseline, hai kênh nền, biên cú ngã); ô cam là bước 03 (nhìn trực tiếp tín hiệu của chỗ nối, sinh hoạt và cú ngã).](figures/joins_visual_vi/00_analysis_flow.png)

## Bước 02 — Chỗ nối giữa các bản ghi

### 2.1 Dữ liệu, chỗ nối và cách đếm báo nhầm

Chỗ nối. Có 1745 chỗ nối trên 13 luồng. Tâm chỗ nối là giữa đoạn chuyển trộn giữa hai bản ghi; cửa sổ chỗ nối là ±1 giây quanh tâm. Theo loại bản ghi hai bên có năm loại: sinh hoạt / sinh hoạt (1067), sinh hoạt / ngã (290), ngã / sinh hoạt (290), ngã / ngã (64) và loại khác (34). Các cửa sổ này chiếm 15.7% thời gian ngoài cú ngã.

Báo động. Giống bước 01: gom các frame có điểm ≥ ngưỡng, nối hai đợt cách nhau dưới 0.8 giây, rồi chỉ giữ khoảng dài ít nhất 0.6 giây.

Báo nhầm theo chồng lấn. Để tìm nguồn gốc báo nhầm, một báo động được gọi là trúng nếu nó chồng lên một cú ngã hợp lệ dù chỉ một phần; được bỏ qua nếu chồng lên vùng ngã bị gắn cờ mở rộng 2 giây mỗi bên; còn lại là báo nhầm. Cách đếm này dễ dãi hơn bộ chấm chính thức (bộ chấm còn đòi tIoU và chỉ ghép một-một), nên số báo nhầm ở đây hơi ít hơn ở bước 01. F1 vẫn chỉ tính bằng bộ chấm của ban tổ chức.

Ví dụ tính tay. Cú ngã thật từ giây 20 đến 22. Báo động từ 21 đến 23 chồng lên 1 giây nên là trúng theo chồng lấn; tIoU của nó là 1/3, nên ở mức 0.3 bộ chấm chính thức cũng tính đúng. Báo động từ 21.8 đến 25 vẫn trúng theo chồng lấn, nhưng tIoU chỉ 0.2/5 = 0.04, bộ chấm sẽ tính là báo nhầm. Đó là lý do hai cách đếm cho số khác nhau một chút.

### 2.2 Vì sao chỗ nối có thể tạo báo động?

Ở chỗ nối, nền tĩnh của phòng (tường, đồ đạc) đổi từ giá trị của bản ghi trước sang giá trị của bản ghi sau. Gọi phần thay đổi đó là Δ: một vectơ gồm 3 × 368 số. Hai cách loại nền của phần Tiền xử lý phản ứng với Δ rất khác nhau.

Hiệu frame lấy frame sau trừ frame trước. Δ chỉ xuất hiện ở đúng một frame, nên năng lượng là ‖Δ‖² trong 1 frame; sau khi làm mượt 25 frame, đỉnh chỉ còn ‖Δ‖²/25 và kéo dài 0.5 giây. EMA trừ một nền được cập nhật chậm, nên ngay sau chỗ nối phần dư bằng gần trọn Δ, rồi giảm dần theo hệ số α = e^(−1/50) ≈ 0.980 mỗi frame. Năng lượng giảm theo α² mỗi frame, tức e^(−2t/τ) theo thời gian.

Ví dụ tính tay, với ‖Δ‖² = 1 và τ = 1 giây, chạy đúng các hàm frame_difference và remove_background_ema của nhóm trên một bước nhảy đơn vị. Đỉnh của hiệu frame sau làm mượt là 0.040, đúng 1/25. Đỉnh của EMA sau làm mượt là 0.620, lớn hơn khoảng 15 lần. Sau 1 giây, năng lượng EMA còn e^(−2) ≈ 0.135 so với ngay sau chỗ nối; phải đến khoảng 1.62 giây sau chỗ nối nó mới tụt xuống dưới đỉnh của hiệu frame. Đây là số minh họa từ một tín hiệu tự tạo, không phải đoạn đo thật.

Hệ quả cần kiểm tra. Nếu bước nhảy nền đủ lớn, EMA sẽ vượt ngưỡng ngay sau chỗ nối và tạo một báo động ngắn, cỡ vài phần mười đến một giây; hiệu frame thì gần như không. Nếu ngay sau chỗ nối có cú ngã, đuôi EMA có thể nối liền với cú ngã thành một báo động dài. Các mục 2.3–2.6 kiểm tra từng hệ quả này trên dữ liệu.

![Trục dọc dùng thang log. Đường xanh là hiệu frame: một bậc thấp, rộng 0.5 giây. Đường cam là EMA: đỉnh cao hơn nhiều lần rồi giảm dần như đường thẳng trên thang log, đặc trưng của hàm mũ. Cả hai đường bắt đầu trước 0 vì trung bình 25 frame đặt ở giữa.](figures/joins_visual_vi/01_step_response.png)

### 2.3 Baseline của ban tổ chức: báo nhầm dồn vào chỗ nối

Lựa chọn. Baseline của ban tổ chức tính năng lượng sau EMA τ = 3 giây và đặt ngưỡng ở phân vị 98 của chính từng luồng. Nó không chọn tham số nào bằng nhãn, nên là cách phân tích khách quan cho câu hỏi về chỗ nối. Trên 13 luồng train, bộ chấm chính thức cho F1 trung bình 0.177; ở tIoU 0.3 tìm đúng 44 trong 186 cú ngã, có 221 báo nhầm, khoảng 35.7 báo nhầm mỗi giờ.

Bằng chứng chính. Trong 211 báo nhầm theo chồng lấn, 166 báo nhầm, tức 78.7%, có tâm nằm trong cửa sổ chỗ nối, trong khi các cửa sổ này chỉ chiếm 15.7% thời gian ngoài cú ngã. Riêng ba loại nối giáp bản ghi té ngã chiếm 67.8% báo nhầm.

Cách đọc hình. Mỗi thanh là một cách loại nền; vạch đỏ là phần thời gian thuộc cửa sổ chỗ nối. Nếu chỗ nối không có gì đặc biệt, báo nhầm rơi vào đó theo đúng tỉ lệ thời gian và thanh sẽ dừng gần vạch đỏ. Thanh của baseline dài gấp khoảng năm lần vạch đỏ.

Vị trí và độ dài. 98% báo nhầm ở chỗ nối nằm sau tâm chỗ nối; tâm báo động cách tâm chỗ nối 0.38 / 0.50 / 0.74 giây (phân vị 10 / 50 / 90), và báo động dài trung vị 0.92 giây. Đúng như ví dụ ở mục 2.2: bộ lọc nhân quả phản ứng ngay sau bước nhảy nền rồi tắt dần.

Thời lượng cũng ảnh hưởng số đếm, nên bảng dưới chia số báo nhầm cho số giờ của chính nhóm, như bước 01. Các loại nối giáp bản ghi té ngã có vài trăm báo nhầm mỗi giờ của nhóm, gấp nhiều lần nhóm sinh hoạt cao nhất; nối sinh hoạt / sinh hoạt thì ngang sinh hoạt.

| Nhóm ở tâm báo nhầm (baseline) | Phút | Số báo nhầm | Báo nhầm / giờ của nhóm |
| --- | --- | --- | --- |
| Nối ngã / ngã | 2.0 | 19 | 557.9 |
| Chỗ nối khác | 1.1 | 8 | 431.3 |
| Nối ngã / sinh hoạt | 9.5 | 63 | 398.0 |
| Nối sinh hoạt / ngã | 9.3 | 61 | 394.2 |
| Dọn dẹp | 18.4 | 16 | 52.1 |
| Trước ngã trong đoạn nguồn | 11.1 | 5 | 27.0 |

![So độ dài mỗi thanh với vạch đỏ. Baseline và EMA τ = 1 s có phần lớn báo nhầm ở chỗ nối; hiệu frame gần đúng tỉ lệ thời gian.](figures/joins_visual_vi/02_false_alarm_share.png)

### 2.4 Loại nối nào hay bị báo nhầm?

Cách làm. Với mỗi chỗ nối, xem cửa sổ ±1 giây của nó có bị ít nhất một báo nhầm của baseline chạm vào không, rồi tính tỉ lệ theo loại nối. Sai số chuẩn của một tỉ lệ p trên n chỗ nối là √(p(1−p)/n); ví dụ p = 0.25 với n = 290 cho sai số chuẩn khoảng 0.025, tức 2.5 điểm phần trăm.

Bằng chứng. Nối ngã / ngã bị báo nhầm ở 32.8% chỗ nối, ngã / sinh hoạt 26.2%, sinh hoạt / ngã 22.4%, còn sinh hoạt / sinh hoạt chỉ 1.9% (20/1067). Khoảng cách lớn hơn nhiều lần sai số chuẩn.

Theo bộ dữ liệu ngã. Với nối giữa sinh hoạt và ngã, Dataset 1 nặng nhất (36% và 48%), Dataset 2 ở giữa, Dataset 3 gần như không bị (4% và 9%). Nối ngã / ngã giữa hai bộ dữ liệu khác nhau bị 17/37, giữa cùng bộ dữ liệu chỉ 4/27.

Hàm ý. Báo nhầm phụ thuộc độ lớn của bước nhảy nền: hai bản ghi sinh hoạt được ghi trong cùng căn hộ nên nền gần giống nhau; bản ghi té ngã, nhất là Dataset 1, và hai bản ghi ngã từ hai bộ dữ liệu khác nhau thì nền nhảy mạnh. Câu hỏi đúng không phải là có chỗ nối hay không, mà là nền hai bên khác nhau bao nhiêu và kênh loại nền có nhạy với khác biệt đó không.

![Bên trái: tỉ lệ chỗ nối bị báo nhầm theo loại, số ghi bên cạnh là số chỗ bị chạm trên tổng số chỗ nối. Bên phải: hai loại nối giữa sinh hoạt (SH) và ngã, tách theo bộ dữ liệu ngã.](figures/joins_visual_vi/03_baseline_join_types.png)

### 2.5 Hai kênh nền: hiệu frame và EMA τ = 1 giây

Lựa chọn ngưỡng. Mỗi kênh có thang điểm riêng nên cần ngưỡng riêng. Dùng đúng quy tắc của bước 01: với mỗi luồng, chọn ngưỡng trên 12 luồng còn lại sao cho ít nhất 90% frame ngã hợp lệ của chúng vượt ngưỡng (phân vị 10% kiểu lower), rồi mới áp dụng cho luồng đó. Với kênh hiệu frame, kết quả trùng bước 01: gộp 13 luồng giữ 89.96% frame ngã, ngưỡng từ 3.688 đến 5.462 phần triệu, luồng thấp nhất chỉ giữ 70.5%. Kênh EMA: ngưỡng 19.7 đến 24.0 phần triệu, trung bình 89.5% frame ngã vượt ngưỡng.

Bằng chứng theo frame. Kênh EMA vượt ngưỡng ở 62–68% frame trong cửa sổ chỗ nối, khoảng 3.5–3.8 lần mức 15 hoạt động sinh hoạt (17.8%, trung bình có trọng số theo số frame), kể cả nối sinh hoạt / sinh hoạt (62.0%), loại gần như không gây báo động ở baseline. Kênh hiệu frame ở bốn loại nối chính chỉ 18.3–22.5%, so với sinh hoạt 17.5%: ít nhạy hơn EMA rõ rệt, nhưng vẫn cao hơn sinh hoạt khoảng 1.04–1.28 lần.

Bằng chứng theo báo động. Với ngưỡng giữ 90% frame ngã, cả hai kênh báo nhiều: hiệu frame 887 báo nhầm (143.5/giờ), EMA 1644 (265.9/giờ). Nhưng 56.5% báo nhầm của EMA nằm ở chỗ nối, còn của hiệu frame là 17.2%, so với tỉ lệ thời gian 15.7%.

Hai cách đếm. Cách trên gán mỗi báo nhầm theo tâm và đếm theo chồng lấn. Bước 01 gán theo đỉnh điểm và đếm FP bằng bộ chấm chính thức; theo cách đó, hiệu frame có 208/912 = 22.8% FP ở chỗ nối, trong khi chỗ nối chiếm 15.3% toàn bộ thời gian, tức gấp 1.49 lần mức trung bình (cách trên: 1.10 lần). Với EMA là 73.3%, gấp 4.80 lần. Hai cách cùng kết luận EMA bị chỗ nối ảnh hưởng nặng; với hiệu frame, mức ảnh hưởng nhỏ hơn nhiều nhưng không bằng 0. Từ đây mọi tỉ lệ báo nhầm ở chỗ nối đều được đặt cạnh tỉ lệ thời gian của vùng chỗ nối.

So với mốc ngẫu nhiên. Lấy ngẫu nhiên 400 thời điểm mỗi luồng trong 15 hoạt động sinh hoạt, ngoài chỗ nối: 23.6% (hiệu frame) và 30.9% (EMA) số thời điểm bị một báo nhầm chạm trong ±1 giây. Với kênh EMA, 92% chỗ nối sinh hoạt / sinh hoạt bị chạm, gấp 2.98 lần mốc. Với hiệu frame là 39.1%, gấp 1.66 lần mốc; kiểm định Fisher cho p < 0.001 ở cả hai kênh. Vậy hiệu frame cũng bị chỗ nối sinh hoạt / sinh hoạt ảnh hưởng một phần, dù yếu hơn EMA nhiều. Chỗ nối ngã / sinh hoạt với hiệu frame: 28%.

Khác với baseline, ở hai kênh này loại nối giáp bản ghi té ngã không nặng hơn nối sinh hoạt / sinh hoạt. Ngưỡng giữ 90% frame ngã thấp hơn nhiều so với phân vị 98 của baseline, nên EMA vượt ngưỡng ở hầu hết chỗ nối, không phân biệt bước nhảy lớn hay nhỏ. Kết quả khớp ví dụ tính tay ở mục 2.2.

| Nhóm | Hiệu frame vượt ngưỡng | EMA τ = 1 s vượt ngưỡng |
| --- | --- | --- |
| Trong cú ngã hợp lệ | 90.0% | 89.3% |
| Nối sinh hoạt / sinh hoạt | 20.3% | 62.0% |
| Nối sinh hoạt / ngã | 22.5% | 67.1% |
| Nối ngã / sinh hoạt | 18.3% | 64.5% |
| Nối ngã / ngã | 18.6% | 62.4% |
| Chỗ nối khác | 35.1% | 67.7% |
| Trước ngã trong đoạn nguồn | 41.8% | 57.4% |
| Sau ngã trong đoạn nguồn | 10.9% | 22.1% |
| 15 hoạt động sinh hoạt (theo số frame) | 17.5% | 17.8% |

![Mỗi hàng là một nhóm; thanh xanh là hiệu frame, thanh cam là EMA. Ở năm hàng chỗ nối, thanh cam dài gấp khoảng 3.5 lần hàng sinh hoạt cuối cùng; thanh xanh chỉ dài hơn một chút.](figures/joins_visual_vi/04_exceed_two_channels.png)

### 2.6 Chỗ nối ngay trước cú ngã có làm lệch biên không?

Cách làm. Với mỗi cú ngã hợp lệ, đo khoảng cách từ tâm chỗ nối gần nhất phía trước tới lúc bắt đầu ngã. Lấy báo động có tIoU lớn nhất với cú ngã; sai số biên đầu là lúc báo động bắt đầu trừ lúc ngã bắt đầu (âm là báo sớm). So tỉ lệ cú ngã khớp tIoU ≥ 0.3 giữa nhóm có chỗ nối ≤ 3 giây phía trước và nhóm còn lại bằng kiểm định chính xác Fisher trên bảng 2 × 2.

Hai cách đo "bị chỗ nối kéo". Cách lỏng: một báo động chạm cả cửa sổ ±1 giây của chỗ nối và cú ngã. Cách này dễ đếm thừa: chỗ nối ở giây 11, ngã từ 12 đến 13, báo động từ 11.98 đến 13 vẫn chạm cả hai vùng dù chỉ sớm 0.02 giây và không chứa tâm chỗ nối. Cách chặt: báo động chạm cú ngã chứa tâm chỗ nối và bắt đầu sớm hơn cú ngã ít nhất 0.5 giây. Báo cáo dùng cách chặt để kết luận.

Kênh EMA bị kéo. Khi chỗ nối ≤ 2 giây trước cú ngã, 100% báo động khớp nhất chạm luôn cửa sổ chỗ nối, biên đầu sớm trung vị 2.12 giây, và chỉ 50% cú ngã đạt tIoU ≥ 0.3. Ở 2–3 giây: 84% bị kéo, sớm 2.72 giây. Khi chỗ nối xa hơn 3 giây, biên đầu chỉ sớm 0.60 giây. Tỉ lệ khớp khi gần là 38% so với 57% khi xa (Fisher p = 0.013). Trong 86 cú ngã có chỗ nối ≤ 3 giây phía trước, 79 cú có báo động chạm cả hai vùng, và theo cách chặt 79 cú bị kéo lệch thật (trung vị sớm 2.56 giây). Biên cuối của EMA trễ trung vị 1.29 giây ở mọi khoảng cách: đó là đuôi EMA sau khi người nằm yên, không do chỗ nối.

Kênh hiệu frame bị kéo ít hơn nhiều, nhưng không phải không có. Theo cách lỏng 23/86 cú chạm cả hai vùng; theo cách chặt còn 17/86 cú bị kéo lệch (trung vị sớm 2.04 giây). Dù vậy, khi chỗ nối gần, tỉ lệ khớp lại cao hơn: 94% ở 0–2 giây và 84% ở 2–3 giây, so với 67% khi xa (Fisher p = 0.0008). Biên đầu sớm dần khi chỗ nối xa ra: trung vị -0.15 → -1.23 → -1.81 → -2.75 giây.

Giải thích. Với hiệu frame, biên đầu chủ yếu bị kéo sớm bởi chuyển động trước khi ngã trong chính bản ghi té ngã (đi lại, cúi người); báo động dài do chuyển động này có thể trùm qua chỗ nối, nên một phần trường hợp "chứa tâm chỗ nối" không hẳn do chỗ nối gây ra. Khi chỗ nối ở ngay trước, bản ghi té ngã bắt đầu sát cú ngã nên phần chuyển động trước bị cắt ngắn, báo động bắt đầu gần nhãn hơn. Nhóm 0–2 giây không có cú ngã nào của Dataset 3, nên một phần chênh lệch cũng có thể do bộ dữ liệu.

Với baseline, độ phủ thấp ở mọi khoảng cách (24% khi gần, 23% khi xa, p = 0.86). Trong các cú ngã có chỗ nối ngay trước, 40 cú không được báo ở đâu và 20 cú chỉ được báo ở chỗ nối: baseline thường báo ở chỗ nối thay cho cú ngã ngay sau đó.

![Hai ô trái: trục ngang là khoảng cách từ chỗ nối tới lúc bắt đầu ngã. Đường cam (EMA) báo sớm khoảng 2–3 giây khi chỗ nối gần; đường xanh (hiệu frame) gần 0 khi chỗ nối gần và sớm dần khi chỗ nối xa. Ô phải: kết cục của các cú ngã có chỗ nối ≤ 3 giây phía trước; màu đỏ là báo động chạm cả chỗ nối và cú ngã (cách đo lỏng; số bị kéo lệch theo cách chặt ghi trong bài).](figures/joins_visual_vi/05_boundaries_near_joins.png)

### 2.7 Kết luận bước 02

Phát hiện. Với baseline, chỗ nối là nguồn báo nhầm chính: 78.7% báo nhầm trong 15.7% thời gian, chủ yếu ở chỗ nối giáp bản ghi té ngã, nặng nhất với Dataset 1 và nối giữa hai bộ dữ liệu khác nhau. Nguyên nhân là kênh EMA: nó vượt ngưỡng ở hầu hết chỗ nối, và theo cách đo chặt 79/86 cú ngã có chỗ nối ngay trước bị kéo biên đầu sớm khoảng 2–3 giây. Kênh hiệu frame ít nhạy hơn rõ rệt nhưng không miễn nhiễm: báo nhầm ở chỗ nối gấp 1.10–1.49 lần mức trung bình tuỳ cách đếm, chỗ nối sinh hoạt / sinh hoạt bị chạm gấp 1.66 lần mốc, và 17/86 cú ngã bị kéo lệch theo cách chặt.

Đề xuất. Ưu tiên hiệu frame làm kênh chính. Với cấu hình hiện tại, chưa có bằng chứng cần thêm xử lý riêng cho chỗ nối, nhưng điều này phải được phân tích ở mức sự kiện với mô hình thật (F1, báo nhầm ở chỗ nối, độ phủ của cú ngã có và không có chỗ nối ngay trước). Nếu dùng EMA hoặc baseline, cần một trong ba cách: đặt lại trạng thái EMA khi phát hiện bước nhảy nền; cho mô hình thêm đặc trưng có bước nhảy nền tính từ chính tín hiệu (không dùng streams_composition.csv); hoặc chỉ dùng EMA làm kênh phụ, không dùng để đặt biên.

Câu hỏi còn lại. Bỏ qua chỗ nối, hiệu frame vẫn có hơn 140 báo nhầm mỗi giờ ở ngưỡng giữ 90% frame ngã, chủ yếu từ sinh hoạt. Bước 03 xem các đoạn đó khác cú ngã ở đâu.

## Bước 03 — So sánh trực quan cú ngã và đoạn dễ nhầm

### 3.1 Câu hỏi và cách nhìn

Câu hỏi. Điểm chuyển động là tổng của 1.104 thay đổi, nên mất thông tin thay đổi xảy ra ở radar nào, vùng khoảng cách nào và diễn biến ra sao. Bước 03 xem lại chính đặc trưng 6 kênh để tìm điều cú ngã có mà chỗ nối và sinh hoạt không có.

Đặc trưng. Đầu ra của phần Tiền xử lý: 6 kênh (hiệu frame và EMA τ = 1 s cho 3 radar), 88 range bin, đã chuẩn hoá bằng thống kê train. Trên heatmap, trục ngang là thời gian, trục dọc là range bin (gần radar ở dưới), màu đậm là giá trị lớn.

Chọn đoạn để xem. Lấy báo động của kênh hiệu frame với ngưỡng bỏ ra một luồng ở bước 02, gắn nhãn như bước 02. Xếp các nhóm theo số báo nhầm mỗi giờ của nhóm, lấy bốn nhóm đầu và nhóm sau ngã; mỗi nhóm lấy báo nhầm có điểm cao nhất. Lấy ngẫu nhiên, với seed cố định, bốn cú ngã được báo đúng.

Ba đại lượng. Để kiểm tra trên mọi đoạn chứ không chỉ vài ví dụ, mỗi cú ngã (theo biên nhãn) và mỗi báo nhầm (theo biên báo động) được tóm bằng: thời lượng; độ trải, tức số range bin có giá trị chuẩn hoá lớn hơn 1, trung bình theo frame, lấy radar lớn nhất, tính riêng cho kênh hiệu frame và kênh EMA; và mức EMA trung bình 2 giây sau trừ 2 giây trước sự kiện.

Ví dụ tính tay cho độ trải. Một đoạn 3 frame có số bin sáng lần lượt 40, 50, 60 ở radar 0 và 10, 10, 10 ở hai radar còn lại. Trung bình theo frame là 50 ở radar 0 và 10 ở radar khác; lấy lớn nhất được độ trải 50 trên 88 bin.

Kỳ vọng. Chỗ nối: độ trải hiệu frame nhỏ, độ trải EMA lớn. Sinh hoạt mạnh: độ trải hiệu frame gần cú ngã nhưng EMA sau − trước gần 0 vì không có tư thế tĩnh mới. Cú ngã: EMA sau − trước dương vì người nằm yên ở chỗ mới.

### 3.2 Một chỗ nối thuần tuý trông thế nào?

Cách chọn. Trong các báo nhầm của kênh EMA có tâm ở nối sinh hoạt / sinh hoạt mà kênh hiệu frame không báo, lấy cái có điểm cao nhất: train_00, từ 1 644.5 đến 1 647.4 giây. So với đợt chuyển động gần nhất mà kênh hiệu frame báo, thuộc nhóm sau ngã trong đoạn nguồn, từ 1 634.7 giây.

Bằng chứng. Tại đỉnh của đợt chỗ nối, năng lượng EMA gấp 20.0 lần ngưỡng, còn hiệu frame chỉ bằng 0.32 lần ngưỡng. Độ trải hiệu frame là 9.5 bin, độ trải EMA 65.4 bin, EMA sau − trước 1.02. Đợt chuyển động: độ trải hiệu frame 56.3, EMA 47.1, EMA sau − trước -1.39.

Cách đọc hình. Hình trên là hiệu frame, hình dưới là EMA, cùng radar và cùng 30 giây. Ở chỗ nối, EMA có một khối sọc dọc sáng gần khắp dải range rồi mờ dần trong khoảng 3 giây; hiệu frame tại đó chỉ có một vạch mảnh rồi gần như trắng. Đoạn trắng là các frame lặp đã được nội suy: dữ liệu gốc có khoảng 92 frame lặp mỗi radar trong đoạn này, nên chỗ nối này còn trùng một đoạn mất dữ liệu. Chuyển động thật thì làm sáng cả hai kênh quanh vài chục bin.

Kết luận nhỏ. Đúng dạng kỳ vọng của chỗ nối: nền đổi đột ngột, không kèm chuyển động, khớp mục 2.2 và 2.5. Đây là một ví dụ; mục 3.4 kiểm tra trên mọi đoạn.

![Trên: hiệu frame; dưới: EMA τ = 1 s, cùng radar 2 và cùng 30 giây. Vạch cam ở mép trên đánh dấu chỗ nối, vạch đỏ đánh dấu đợt chuyển động. Ở chỗ nối, khối sáng chỉ xuất hiện ở hình dưới.](figures/joins_visual_vi/06_join_vs_motion.png)

### 3.3 Cú ngã thật và các đoạn dễ nhầm nhất

Nhóm dễ nhầm nhất. Với kênh hiệu frame, 887 báo nhầm và 168 báo động trúng cú ngã. Tính theo giờ của chính nhóm, bốn nhóm cao nhất là: đi bộ 497; mặc áo khoác 380; dọn dẹp 378; mang giày 345 báo nhầm mỗi giờ. Đây là các hoạt động có chuyển động liên tục của cả người.

Cách đọc hình nhiều cột. Mỗi ô là một đoạn, chỉ vẽ kênh hiệu frame của radar 1, từ 3 giây trước tới 5 giây sau báo động; vạch cam là biên báo động. Hàng trên là cú ngã thật được báo đúng, hàng dưới là báo nhầm có điểm cao nhất của từng nhóm.

Thời lượng. Báo động trên cú ngã thật dài 2.7–8.7 giây, dài hơn nhãn (khoảng 1.8 giây) vì gồm cả chuyển động trước khi ngã. Các báo nhầm: đi bộ 15.6 giây; mặc áo khoác 10.2 giây; dọn dẹp 16.2 giây; mang giày 10.1 giây; sau ngã trong đoạn nguồn 4.9 giây.

Hình dạng theo range. Cú ngã là một bước dịch ngắn: vệt chuyển động trượt về vài bin gần hơn trong khoảng 1 giây rồi tắt vì người đã nằm. Đi bộ tạo đường chéo hình chữ V qua gần hết dải bin trong khoảng 15 giây (người tiến lại rồi ra xa); mang giày là một vệt cong đi chậm; dọn dẹp và mặc áo khoác sáng dày nhiều giây liền. Báo nhầm của nhóm sau ngã là người đang nằm có cử động nhỏ ở vài chục bin.

Sau sự kiện. Sau cú ngã, kênh hiệu frame gần như tắt; sau báo nhầm của sinh hoạt, chuyển động vẫn tiếp tục.

![Hàng trên: cú ngã thật. Hàng dưới: báo nhầm của sinh hoạt và của nhóm sau ngã. So hình dạng vệt sáng: cú ngã là một bước dịch ngắn rồi tắt; sinh hoạt là chuyển động kéo dài.](figures/joins_visual_vi/07_falls_vs_confusers.png)

### 3.4 Ba đại lượng trên mọi cú ngã và mọi báo nhầm

Phạm vi. 186 cú ngã hợp lệ và 887 báo nhầm của kênh hiệu frame. Bảng giữ chín nhóm nhiều nhất; cột theo luồng là trung vị độ trải của từng luồng, lấy thấp nhất và cao nhất.

Độ trải hiệu frame tách cú ngã tốt nhất. Trung vị của cú ngã là 63.1 bin, của các nhóm báo nhầm là 38.7–56.0; gần nhất là mặc áo khoác (56.0) và đi bộ (53.3).

Nhưng có chồng lấn theo luồng. Trung vị của cú ngã ở luồng thấp nhất là 52.1, trong khi mặc áo khoác, đi bộ và dọn dẹp ở luồng cao nhất lên 58.5–62.4. Một ngưỡng chung cho độ trải sẽ không tách được ở mọi người hay phòng đo.

Một kỳ vọng sai. EMA sau − trước của cú ngã có trung vị -0.80, không dương như dự đoán. Đây là câu hỏi còn mở, có hai cách giải thích chưa được kiểm tra: hai giây trước cú ngã thường có chỗ nối hoặc chuyển động mạnh nên mức EMA trước đã cao; hoặc sau khi ngã người nằm ở vị trí khác, năng lượng dồn vào vài bin ở chỗ mới nên trung bình trên mọi bin của phần dư EMA ngay sau ngã nhỏ hơn. Đại lượng này lấy trung bình trên mọi bin nên không bắt được dải ngang mới ở vài bin thấy trên hình. Dù vậy, hộp của cú ngã nằm hẳn dưới 0 trong khi các nhóm khác quanh 0 hoặc dương; nhưng cú ngã dùng biên nhãn còn báo nhầm dùng biên báo động, nên chưa phải cùng một phép đo.

Chỗ nối trong bảng. Nối sinh hoạt / sinh hoạt có EMA sau − trước 0.91, đúng đuôi EMA sau bước nhảy nền. Độ trải hiệu frame của nó không nhỏ (41.9) vì đây là báo nhầm của kênh hiệu frame quanh chỗ nối, tức chuyển động thật gần chỗ nối, không phải bản thân bước nhảy nền.

Thời lượng. Thời lượng của báo nhầm và của nhãn ngã không cùng thước đo vì báo động trên cú ngã thật cũng dài hơn nhãn. Chỉ có thể nói đi bộ và dọn dẹp tạo báo động rất dài.

| Nhóm | n | Thời lượng (s) | Độ trải hiệu frame | Theo luồng | EMA sau − trước |
| --- | --- | --- | --- | --- | --- |
| Trong cú ngã hợp lệ | 186 | 1.82 | 63.1 | 52.1–68.8 | -0.80 |
| Nấu mì | 180 | 2.70 | 39.4 | 36.0–44.1 | 0.00 |
| Dọn dẹp | 116 | 7.22 | 49.2 | 42.7–58.5 | 0.57 |
| Nối sinh hoạt / sinh hoạt | 108 | 1.48 | 41.9 | 35.7–51.6 | 0.91 |
| Pha trà | 89 | 2.40 | 38.7 | 33.9–43.1 | 0.02 |
| Hoạt động khác | 87 | 4.14 | 45.7 | 42.4–54.2 | 0.05 |
| Mang giày | 37 | 2.82 | 42.7 | 29.4–49.7 | 0.01 |
| Đi bộ | 34 | 7.50 | 53.3 | 44.1–60.6 | 0.70 |
| Mặc áo khoác | 29 | 3.66 | 56.0 | 49.2–62.4 | 0.01 |

![Hàng đầu (màu cam) là cú ngã hợp lệ, các hàng sau là báo nhầm theo nhóm. Hộp là 50% giá trị ở giữa, vạch trong hộp là trung vị. Độ trải hiệu frame của cú ngã nằm cao nhất nhưng vẫn chồng với mặc áo khoác và đi bộ.](figures/joins_visual_vi/08_descriptor_boxplots.png)

### 3.5 Kết luận bước 03

Phát hiện. Cú ngã khác các đoạn dễ nhầm ở hình dạng: vệt chuyển động quét qua nhiều range bin trong khoảng 1 giây, rồi chuyển sang trạng thái tĩnh ở vị trí mới. Chỗ nối thuần tuý rất dễ nhận ra (EMA sáng toàn dải, hiệu frame gần như im). Không đại lượng tổng hợp nào tách sạch ở mọi luồng: độ trải hiệu frame tốt nhất nhưng vẫn chồng lấn với mặc áo khoác, đi bộ và dọn dẹp.

Gợi ý cho mô hình, kèm cảnh báo từ bước 04. Hình dạng chuyển động theo range có vẻ hữu ích, nhưng bước 04 cho thấy vị trí tuyệt đối đã là một đường tắt mạnh (chỉ biết vị trí, AUC khoảng 0.94). Giữ nguyên chiều range có thể khiến mô hình học vị trí tấm đệm thay vì hình dạng cú ngã. Vì vậy cần tách hình dạng khỏi vị trí: ưu tiên đặc trưng hoặc kiến trúc ít phụ thuộc vị trí tuyệt đối (độ trải, độ dịch tương đối, hồ sơ căn theo trọng tâm chuyển động, gộp trên toàn dải range, dịch range ngẫu nhiên khi huấn luyện), và luôn so với một biến thể có vị trí để đo phần điểm đến từ đường tắt. Các heatmap ở đây chỉ gợi ý giả thuyết, chưa đủ để kết luận mô hình giữ chiều range sẽ tổng quát tốt hơn. Ngoài ra, cho mô hình nhìn ít nhất 5 giây mỗi bên.

Giới hạn. Biên cú ngã lấy từ nhãn, sai số khoảng ±0.5–1 giây; biên báo nhầm lấy từ ngưỡng của bước 02. Một số nhóm chỉ có khoảng 30 báo nhầm. Hình ở mục 3.2–3.3 là các ví dụ có điểm cao nhất, không đại diện cho mọi đoạn.

## Dùng kết quả cho các phần sau

### 4. Kết quả này giúp gì cho các phần tiếp theo?

Kiểm tra đường tắt vị trí. Chỗ nối là một đường tắt do cách ghép dữ liệu: mô hình có thể học bắt chỗ nối giáp bản ghi té ngã thay vì bắt cú ngã. Khi kiểm tra đường tắt, nên xem riêng các cú ngã có chỗ nối ≤ 3 giây phía trước.

Huấn luyện. Ưu tiên hiệu frame làm kênh chính; nếu dùng EMA thì xử lý chỗ nối như bước 02 đề xuất. Các nhóm đi bộ, mặc áo khoác, dọn dẹp, mang giày là ví dụ khó nên được lấy mẫu nhiều hơn khi học.

Đánh giá. Mức tách thay đổi theo luồng, nên mọi so sánh về sau tiếp tục dùng kiểm tra chéo bỏ ra một luồng trên train và báo cả mức dao động giữa các luồng. Bảng báo nhầm theo nhóm và theo chỗ nối ở đây có thể dùng lại cho mọi mô hình.

Giới hạn chung. Chỉ có 13 luồng train; các bản ghi sinh hoạt được dùng lại giữa nhiều luồng (xem bước 01), nên đây là phân tích nội bộ, chưa phải đánh giá trên người hoặc bản ghi mới. Báo nhầm ở đây đếm theo chồng lấn. Ngưỡng tính lại theo đúng quy tắc của bước 01; khi bước 01 vào develop, có thể nạp thẳng ngưỡng của bước 01 rồi chạy lại hai notebook.

## Phụ lục

### Công thức để đối chiếu với code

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

### Các phép kiểm tra lại số liệu

#### Bước 02 và 03 có dùng luồng validation không?

**Cách làm.** Mọi bảng đầu vào đều được kiểm tra chỉ chứa 13 mã train_00 đến train_12; hai notebook gọi frame_groups và joins với allow_validation mặc định là False.

**Kỳ vọng.** Không có mã luồng nào ngoài 13 luồng train.

**Kết quả.** Script dừng với lỗi nếu gặp luồng khác; báo cáo này được tạo thành công nên đầu vào chỉ có 13 luồng train.

#### Bước 02: ngưỡng có dùng nhầm luồng đang đo không, và có khớp bước 01 không?

**Cách làm.** Hàm loso_thresholds bỏ luồng đang đo khỏi tập chọn ngưỡng; threshold_for_recall dùng phân vị 0.1 kiểu lower. Kiểm thử dựng một luồng có điểm rất lớn và kiểm tra nó không ảnh hưởng ngưỡng của chính nó.

**Kỳ vọng.** Ngưỡng của mỗi luồng chỉ phụ thuộc 12 luồng còn lại; với điểm 1…11 ngưỡng phải là 2.

**Kết quả.** Các kiểm thử đều qua. Điểm hiệu frame tính bằng hai cách (của bước 01 và của notebook 02) chỉ khác nhau từ khoảng chữ số có nghĩa thứ 15. Gộp 13 luồng, 89.96% trong 18 008 frame ngã hợp lệ vượt ngưỡng của lượt mình, ngưỡng từ 0.000003688 đến 0.000005462; trùng báo cáo bước 01.

#### Bước 02: quy tắc tạo báo động và số chỗ nối có đúng không?

**Cách làm.** Kiểm thử với chuỗi tự tạo: hai đợt cách nhau 0.3 giây phải được gộp; cách đúng 0.8 giây thì không; đợt dài 0.58 giây bị bỏ, 0.6 giây được giữ. Đếm chỗ nối theo loại và so với bước 00.

**Kỳ vọng.** Gộp khi khoảng trống dưới 40 frame, giữ khi dài từ 30 frame; tổng số chỗ nối bằng bước 00.

**Kết quả.** Các kiểm thử đều qua; có 1745 chỗ nối, khớp bước 00.

#### Bước 03: ba đại lượng có tính đúng không?

**Cách làm.** Kiểm thử describe_event trên một đặc trưng tự tạo: kênh hiệu frame sáng đúng 40 bin trong 1 giây, kênh EMA còn cao 2 đơn vị sau sự kiện.

**Kỳ vọng.** Thời lượng 1 giây, độ trải hiệu frame 40, độ trải EMA 0, EMA sau − trước bằng 2.

**Kết quả.** Kiểm thử qua.

#### Số liệu trong báo cáo có khớp notebook không?

**Cách làm.** Mọi con số được đọc từ các bảng mà ô cuối của notebook 02 và 03 ghi ra; số của ví dụ ở mục 3.2 tính lại từ điểm, ngưỡng và đặc trưng đã lưu.

**Kỳ vọng.** Chạy lại notebook rồi chạy lại script thì báo cáo cập nhật theo.

**Kết quả.** Ví dụ: 211 báo nhầm của baseline theo chồng lấn và 887 báo nhầm của kênh hiệu frame đều lấy từ bảng của notebook.

### Ngưỡng của từng luồng (bước 02)

Ngưỡng ghi theo đơn vị một phần triệu. Phần trăm là frame ngã hợp lệ vượt ngưỡng trên chính luồng bị bỏ ra khi chọn ngưỡng.

| Luồng | Ngưỡng hiệu frame | % frame ngã | Ngưỡng EMA | % frame ngã |
| --- | --- | --- | --- | --- |
| train_00 | 5.462 | 75.1 | 24.02 | 67.2 |
| train_01 | 4.132 | 93.0 | 20.88 | 91.2 |
| train_02 | 4.935 | 86.0 | 21.64 | 85.7 |
| train_03 | 3.860 | 95.6 | 19.66 | 99.1 |
| train_04 | 4.783 | 87.4 | 20.88 | 91.3 |
| train_05 | 4.572 | 89.9 | 20.91 | 90.6 |
| train_06 | 3.732 | 99.9 | 20.65 | 94.1 |
| train_07 | 3.688 | 100.0 | 20.22 | 97.8 |
| train_08 | 3.876 | 97.5 | 20.04 | 99.9 |
| train_09 | 5.155 | 81.9 | 22.39 | 77.9 |
| train_10 | 5.244 | 70.5 | 21.70 | 78.7 |
| train_11 | 4.322 | 91.1 | 21.07 | 89.6 |
| train_12 | 4.094 | 99.8 | 20.64 | 100.0 |
