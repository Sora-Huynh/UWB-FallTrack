# Bước 01: Phân tích nhầm lẫn theo năng lượng chuyển động

Phân tích này nối tiếp hai phần **Tiền xử lý dữ liệu** và **Gán nhóm cho từng frame**. Điểm thay đổi tín hiệu thường cao trong cú ngã, nhưng cần xác định hoạt động nào cũng tạo điểm cao và các khoảng báo động có khớp thời gian ngã hay không. Phần này kiểm tra nhầm lẫn theo nhóm và sai số sự kiện để định hướng bước tiếp theo.

Nội dung tập trung vào phép thử và bằng chứng mới; lý thuyết tín hiệu, tiền xử lý và quy tắc gán nhóm được dẫn chiếu sang các phần tương ứng thay vì trình bày lại.

Chỉ dùng 13 luồng train. Mỗi lượt giữ lại một luồng, chọn ngưỡng Q10 từ frame ngã hợp lệ của 12 luồng còn lại và áp dụng cho luồng giữ lại. Phân vị lower và điều kiện ≥ giữ ít nhất 90% frame ngã trên phần fit; mức này không được bảo đảm cho luồng giữ lại. Frame fall_flagged được loại khỏi fit và thước đo theo frame.

## Nội dung

- analysis_scores.py: năng lượng hiệu trên 3 radar × 368 giá trị sau nội suy, làm mượt 25 frame; kiểm tra chéo theo luồng; tạo khoảng báo động và chấm bằng evaluator chính thức. Mỗi FP được quy một lần về nhóm tại đỉnh điểm. Ngưỡng từ cả 13 luồng được lưu riêng, không dùng chấm OOF.
- Notebook 01 và báo cáo trình bày phép thử LOSO, phân bố điểm theo nhóm, sự khác biệt giữa kết quả theo frame và theo sự kiện, cùng các ví dụ báo đúng và báo nhầm. Ví dụ tính tay và hướng dẫn đọc hình giúp người mới theo dõi lập luận.
- Thuật ngữ được giải thích bằng lời khi xuất hiện. Phần chính phân biệt rõ frame, khoảng báo động và cú ngã; công thức, đường ROC và phép đối chiếu chi tiết nằm ở phụ lục. Cùng một nội dung được xuất sang Markdown, PDF và LaTeX; phần chính và phụ lục được ghép vào report_vi.tex.

## Phát hiện chính

- AUC theo frame **0,9287**, AP **0,2119** và recall frame OOF **89,96%**. Recall giữa các luồng dao động **70,5–100%**: ngưỡng không ổn định như nhau trên mọi luồng.
- Tại tIoU 0,3: **143 TP, 912 FP, 43 FN**, 84 báo động được ignore. F1 trung bình tại tIoU 0,1/0,3/0,5 là **0,2004**, với **147,53 FP/giờ**. Xếp hạng frame tốt chưa đủ để định vị sự kiện chính xác và hạn chế báo động thừa.
- Đi bộ và dọn dẹp có khoảng **78,7%** và **77,2%** frame vượt ngưỡng. Nấu mì và nối sinh hoạt–sinh hoạt đóng góp nhiều FP nhất: **173** và **149**, tương ứng **27,99** và **24,10 FP/giờ toàn train**.
- FP/giờ nhóm và đóng góp FP/giờ tổng trả lời hai câu hỏi khác nhau. Rate theo nhóm cao trên vài phút dữ liệu chưa đủ để suy rộng sang sử dụng thực tế.
- Trong cả 13 lượt, mọi recording sinh hoạt của luồng giữ lại đều có cùng danh tính nguồn xuất hiện trong phần còn lại. Đây là kiểm chứng nội bộ theo luồng, chưa chứng minh độc lập theo recording, người hay chính xác đoạn thời gian nguồn.

Các nhóm và thông tin ghép đoạn chỉ dùng giải thích sai số, không đưa vào đầu vào tính điểm. Quy nhóm tại đỉnh mô tả nơi FP đạt cực đại, không chứng minh nguyên nhân. Phương pháp chạy offline, chưa đo độ trễ cảnh báo thực tế.

## Cách kiểm tra

```bash
pip install -e .
pip install -r report/requirements_fall_likeness.txt
python -m uwb_falltrack.analysis_scores
python report/make_fall_likeness_report.py
python -m pytest tests/test_analysis_scores.py -q
```

Cần dữ liệu tại data/raw/abc2027_uwb_train_v1/, hoặc cấu hình UWB_DATA_ROOT. Mở notebooks/confusion_analysis/01_fall_likeness.ipynb, chọn **Restart & Run All**. Kết quả phân tích nằm ở experiments/fall_likeness_train_only/; đường dẫn PDF đọc riêng được in sau khi xuất báo cáo và lưu trong report_artifacts.json. Phần LaTeX được biên dịch qua report/report_vi.tex.

## Điểm cần kiểm định

Đã kiểm tra: 15 kiểm thử đạt; notebook chạy trọn 16 ô code với kernel mới, không truy cập HDF5/cache validation hoặc cache phân tích cũ. Phần LaTeX ghép trong báo cáo chung biên dịch thành công.

- [ ] Notebook chạy trọn vẹn với kernel mới; số liệu trong báo cáo và hình khớp các bảng kết quả.
- [ ] Chỉ có 13 luồng train; mỗi lượt fit đúng 12 luồng khác luồng đang đo.
- [ ] Phép tính độc lập trong phụ lục khớp cả 13 ngưỡng; flagged không thành ví dụ âm.
- [ ] Tổng frame theo nhóm, TP/FP/FN theo luồng và đóng góp FP/giờ khớp kết quả gộp của evaluator.
- [ ] Gộp gap nhỏ hơn 40 frame, giữ khoảng dài ít nhất 30 frame; FP/giờ nhóm được đọc cùng mẫu số và số nguồn.
- [ ] Ngưỡng cả 13 luồng không tham gia tạo dự đoán OOF; không diễn giải LOSO thành đánh giá theo recording độc lập.

Nhánh đích: `develop`.
