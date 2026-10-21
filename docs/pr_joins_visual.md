Bước 01 cho thấy điểm chuyển động giữ được khoảng 90% frame ngã nhưng báo nhầm nhiều, trong đó vùng nối sinh hoạt–sinh hoạt là một nguồn lớn. PR này kiểm tra chỗ nối giữa các bản ghi có phải nguồn báo nhầm riêng không, loại nối nào nặng nhất, kênh loại nền nào nhạy với chỗ nối, chỗ nối gần cú ngã có làm lệch biên không (bước 02), và cú ngã thật khác các đoạn dễ nhầm ở đâu trên đặc trưng 6 kênh (bước 03).

Chỉ dùng 13 luồng train; 5 luồng val để dành cho đánh giá cuối.

## Nội dung

- **Bước 02 — chỗ nối** (`notebooks/confusion_analysis/02_joins.ipynb`):
  - phần A: baseline của ban tổ chức (EMA 3 s, phân vị 98 của từng luồng, không dùng nhãn), chấm bằng bộ đánh giá chính thức, rồi lần báo nhầm theo nhóm của bước 00, theo loại nối và theo bộ dữ liệu ngã;
  - phần B: so kênh hiệu frame với kênh EMA τ = 1 s; ngưỡng chọn bằng kiểm tra chéo bỏ ra một luồng theo đúng quy tắc của bước 01 (phân vị 10% kiểu `lower` trên frame ngã hợp lệ của 12 luồng còn lại);
  - đối chiếu với mốc ngẫu nhiên (thời điểm sinh hoạt bất kỳ), kiểm định Fisher cho biên cú ngã khi có chỗ nối ≤ 3 s phía trước.
- **Bước 03 — so sánh trực quan** (`notebooks/confusion_analysis/03_visual_comparison.ipynb`):
  - một chỗ nối thuần tuý cạnh một đợt chuyển động trên cùng luồng;
  - 4 cú ngã thật và báo nhầm có điểm cao nhất của các nhóm dễ nhầm nhất;
  - ba đại lượng (thời lượng, độ trải theo range bin, EMA sau − trước) trên mọi cú ngã và mọi báo nhầm, kèm mức dao động giữa các luồng.
- **Hàm dùng chung** `src/uwb_falltrack/analysis_joins.py` và kiểm thử `tests/test_analysis_joins.py`.
- **Báo cáo tiếng Việt** `report/joins_visual_vi.md`, `.tex`, phụ lục `.tex`, hình trong `report/figures/joins_visual_vi/`, PDF `output/pdf/joins_visual_vi.pdf`; tạo bằng `report/make_joins_visual_report.py` từ các bảng mà ô cuối của hai notebook ghi ra. Trình bày theo mạch câu hỏi → phép thử → bằng chứng → kết luận, có ví dụ tính tay và hướng dẫn đọc từng biểu đồ, cùng bố cục với báo cáo bước 01.

Báo nhầm ở đây đếm theo chồng lấn (để tìm nguồn), nên hơi ít hơn số của bộ chấm chính thức ở bước 01; F1 luôn tính bằng bộ chấm chính thức.

## Kết quả chính — 13 luồng train

| Kiểm chứng | Kết quả |
|---|---|
| Baseline ban tổ chức: F1 trung bình (tIoU 0,1; 0,3; 0,5) | 0,177 |
| Baseline: báo nhầm có tâm trong cửa sổ chỗ nối / thời gian các cửa sổ chiếm | 78,7% / 15,7% |
| Baseline: tỉ lệ chỗ nối bị báo nhầm, nối giáp bản ghi ngã / nối sinh hoạt–sinh hoạt | 22–33% / 1,9% |
| Ngưỡng hiệu frame (bỏ ra một luồng): frame ngã giữ được, gộp 13 luồng | 89,96% (trùng bước 01) |
| Frame trong cửa sổ chỗ nối vượt ngưỡng: EMA τ = 1 s / hiệu frame / sinh hoạt (EMA) | 62–68% / 18–23% / 19% |
| Báo nhầm có tâm ở chỗ nối: EMA τ = 1 s / hiệu frame | 56,5% / 17,2% |
| Cú ngã có chỗ nối ≤ 3 s phía trước bị gộp với chỗ nối: EMA / hiệu frame | 79/86 / 23/86 |
| Độ trải hiệu frame (trung vị): cú ngã / các nhóm báo nhầm | 63,1 / 38,7–56,0 bin trên 88 |

Kênh EMA nhìn thấy bước nhảy nền ở chỗ nối gần như nguyên vẹn và để lại đuôi vài giây; kênh hiệu frame chỉ thấy khoảng 1/25 trong 0,5 giây. Vì vậy nếu điểm chính dựa trên hiệu frame thì không cần xử lý riêng chỗ nối; nếu dùng EMA thì cần đặt lại EMA khi nền nhảy, thêm đặc trưng bước nhảy nền tính từ tín hiệu, hoặc chỉ dùng EMA làm kênh phụ. Cú ngã khác sinh hoạt ở hình dạng theo range và thời gian, nhưng không đại lượng tổng hợp nào tách sạch ở mọi luồng.

Các bản ghi sinh hoạt được tái sử dụng giữa nhiều luồng, nên đây là kiểm chứng nội bộ theo luồng, chưa phải đánh giá độc lập theo bản ghi hoặc người mới.

## Cách kiểm tra

Sau khi cài môi trường theo README và tạo đặc trưng bằng `scripts/preprocess.py`, chuyển sang nhánh:

```
git fetch origin
git switch tuan/joins-visual
pip install -e .
pip install -r report/requirements_joins_visual.txt
```

Mở notebook 02 rồi notebook 03 trong thư mục phân tích nhầm lẫn, mỗi notebook chọn Restart & Run All (02 phải chạy trước vì tạo điểm, ngưỡng và bảng cho 03). Cần có dữ liệu train tại vị trí cấu hình trong README. Sau đó tạo lại báo cáo:

```
python report/make_joins_visual_report.py
```

Chạy kiểm thử:

```
python -m pytest tests/test_analysis_joins.py -q
```

## Checklist kiểm định

- [ ] Notebook 02 rồi 03 chạy từ đầu đến cuối với kernel mới, không lỗi.
- [ ] Chỉ dùng 13 luồng train; `frame_groups` và `joins` gọi với `allow_validation` mặc định.
- [ ] Mỗi lượt chọn ngưỡng đúng từ 12 luồng còn lại; ngưỡng hiệu frame trùng với bước 01.
- [ ] Số chỗ nối theo loại khớp bước 00 (1 745 chỗ nối).
- [ ] F1 của baseline tính bằng `abc2027.evaluate`, cú ngã gắn cờ là vùng bỏ qua.
- [ ] Quy tắc gộp khoảng dưới 0,8 giây và giữ khoảng từ 0,6 giây được áp dụng đúng (kiểm thử).
- [ ] Số liệu trong báo cáo và biểu đồ khớp output notebook (báo cáo đọc trực tiếp từ bảng notebook ghi ra).
- [ ] Kết luận phân biệt rõ kết quả theo frame, theo báo động và giới hạn do tái sử dụng nguồn dữ liệu.

## Ghi chú khi merge

- PR này không sửa `report/report_vi.tex`, `README.md` hay `docs/confusion_analysis_plan.md` để tránh xung đột với PR bước 01 (#4). Sau khi #4 được merge, chỉ cần thêm `\input{joins_visual_vi.tex}` sau `\input{fall_likeness_vi.tex}` và `\input{joins_visual_appendix_vi.tex}` sau `\input{fall_likeness_appendix_vi.tex}` trong `report_vi.tex`.
- `report/joins_visual_render.py` cùng bố cục với `fall_likeness_render.py` của bước 01; có thể gộp hai file sau khi cả hai PR vào `develop`.
