Bước 01 cho thấy điểm chuyển động giữ được khoảng 90% frame ngã nhưng báo nhầm nhiều, trong đó vùng nối sinh hoạt–sinh hoạt là một nguồn lớn. PR này gồm hai bước nối tiếp:

- **Bước 02 — chỗ nối:** chỗ nối giữa các bản ghi có phải nguồn báo nhầm riêng không, loại nối nào nặng nhất, kênh loại nền nào nhạy với chỗ nối, chỗ nối gần cú ngã có làm lệch biên không.
- **Bước 03 — so sánh trực quan:** cú ngã thật khác chỗ nối và các đoạn sinh hoạt dễ nhầm ở đâu trên đặc trưng 6 kênh.

Chỉ dùng 13 luồng train; 5 luồng val để dành cho đánh giá cuối.

---

## Bước 02 — Chỗ nối giữa các bản ghi

**File:** `notebooks/confusion_analysis/02_joins.ipynb`

**Nội dung**
- Phần A, baseline của ban tổ chức (EMA 3 s, phân vị 98 của từng luồng, không dùng nhãn):
  - chấm bằng bộ đánh giá chính thức;
  - lần báo nhầm theo nhóm của bước 00, theo loại nối và theo bộ dữ liệu ngã.
- Phần B, so kênh hiệu frame với kênh EMA τ = 1 s:
  - ngưỡng chọn bằng kiểm tra chéo bỏ ra một luồng theo đúng quy tắc của bước 01 (phân vị 10% kiểu `lower` trên frame ngã hợp lệ của 12 luồng còn lại);
  - so với mốc ngẫu nhiên (thời điểm sinh hoạt bất kỳ).
- Biên cú ngã khi có chỗ nối ≤ 3 s phía trước, kiểm định Fisher.

Báo nhầm ở bước này đếm theo chồng lấn (để tìm nguồn), nên hơi ít hơn số của bộ chấm chính thức ở bước 01; F1 luôn tính bằng bộ chấm chính thức.

**Kết quả chính**

| Kiểm chứng | Kết quả |
|---|---|
| Baseline: F1 trung bình (tIoU 0,1; 0,3; 0,5) | 0,177 |
| Baseline: báo nhầm có tâm trong cửa sổ chỗ nối / thời gian các cửa sổ chiếm | 78,7% / 15,7% |
| Baseline: tỉ lệ chỗ nối bị báo nhầm, nối giáp bản ghi ngã / nối sinh hoạt–sinh hoạt | 22–33% / 1,9% |
| Ngưỡng hiệu frame: frame ngã giữ được, gộp 13 luồng | 89,96% (trùng bước 01) |
| Frame trong cửa sổ chỗ nối vượt ngưỡng: EMA τ = 1 s / hiệu frame (15 hoạt động sinh hoạt: 17,8% / 17,5%) | 62–68% / 18–23% |
| `join_adl_adl` bị báo nhầm so với mốc ngẫu nhiên trong sinh hoạt: EMA / hiệu frame | 92% vs 31% / 39% vs 24% (gấp 2,98 / 1,66 lần, Fisher p < 0,001) |
| Báo nhầm có tâm ở chỗ nối: EMA τ = 1 s / hiệu frame | 56,5% / 17,2% |
| Cú ngã có chỗ nối ≤ 3 s phía trước, báo động chạm cả hai vùng (đo lỏng): EMA / hiệu frame | 79/86 / 23/86 |
| Như trên, bị kéo lệch theo phép đo chặt (chứa tâm chỗ nối, sớm ≥ 0,5 s): EMA / hiệu frame | 79/86 / 17/86 |

**Kết luận:** chỗ nối gây báo nhầm chủ yếu qua kênh EMA (bước nhảy nền để lại đuôi vài giây). Hiệu frame ít nhạy hơn rõ rệt nhưng không miễn nhiễm (`join_adl_adl` gấp 1,66 lần mốc; 17/86 cú ngã bị kéo lệch theo phép đo chặt). Với cấu hình hiện tại chưa có bằng chứng cần thêm xử lý riêng cho chỗ nối khi dùng hiệu frame làm kênh chính, nhưng phải kiểm chứng ở mức sự kiện với mô hình thật. Nếu dùng EMA thì cần đặt lại EMA khi nền nhảy, thêm đặc trưng bước nhảy nền tính từ tín hiệu, hoặc chỉ dùng EMA làm kênh phụ.

---

## Bước 03 — So sánh trực quan

**File:** `notebooks/confusion_analysis/03_visual_comparison.ipynb` (cần chạy 02 trước)

**Nội dung**
- Một chỗ nối thuần tuý cạnh một đợt chuyển động trên cùng luồng.
- 4 cú ngã thật và báo nhầm có điểm cao nhất của các nhóm dễ nhầm nhất (kênh hiệu frame).
- Ba đại lượng trên mọi cú ngã và mọi báo nhầm: thời lượng, độ trải theo range bin, EMA sau − trước; kèm mức dao động giữa các luồng.

**Kết quả chính**

| Kiểm chứng | Kết quả |
|---|---|
| Chỗ nối thuần tuý: độ trải hiệu frame / độ trải EMA | 9,5 / 65,4 bin trên 88 |
| Nhóm báo nhầm nhiều nhất theo giờ của nhóm | đi bộ, mặc áo khoác, dọn dẹp, mang giày |
| Độ trải hiệu frame (trung vị): cú ngã / các nhóm báo nhầm | 63,1 / 38,7–56,0 bin |
| Độ trải hiệu frame theo luồng: cú ngã thấp nhất / sinh hoạt mạnh cao nhất | 52,1 / 58–62 bin (chồng lấn) |
| EMA sau − trước của cú ngã (trung vị) | −0,80 (ngược kỳ vọng) |

**Kết luận:** cú ngã khác sinh hoạt ở hình dạng theo range và thời gian (vệt chuyển động dịch ngắn trong khoảng 1 s rồi tắt), không chỉ ở tổng năng lượng; không đại lượng tổng hợp nào tách sạch ở mọi luồng. Gợi ý cho mô hình, kèm cảnh báo của bước 04: vị trí tuyệt đối là đường tắt mạnh, nên nếu dùng thông tin theo range cần tách hình dạng chuyển động khỏi vị trí (đặc trưng ít phụ thuộc vị trí, dịch range khi huấn luyện, so với biến thể có vị trí); heatmap chưa đủ để kết luận mô hình giữ range tổng quát tốt hơn. Nhìn ngữ cảnh ít nhất 5 s mỗi bên.

---

## File dùng chung

- `src/uwb_falltrack/analysis_joins.py`: tạo báo động, gắn nhãn báo động theo nhóm, ngưỡng bỏ ra một luồng, bảng biên, `describe_event`.
- `tests/test_analysis_joins.py`: 12 kiểm thử cho các hàm trên.
- Báo cáo tiếng Việt chia hai phần Bước 02 / Bước 03: `report/joins_visual_vi.md`, `.tex`, phụ lục `.tex`, hình trong `report/figures/joins_visual_vi/`, (bản đọc riêng: `python report/make_joins_visual_report.py --pdf`). Tạo bằng `report/make_joins_visual_report.py` từ các bảng mà ô cuối của hai notebook ghi ra, cùng bố cục với báo cáo bước 01.

Các bản ghi sinh hoạt được tái sử dụng giữa nhiều luồng, nên đây là kiểm chứng nội bộ theo luồng, chưa phải đánh giá độc lập theo bản ghi hoặc người mới.

## Cách kiểm tra

Sau khi cài môi trường theo README và tạo đặc trưng bằng `scripts/preprocess.py`, chuyển sang nhánh:

```
git fetch origin
git switch tuan/joins-visual
pip install -e .
pip install -r report/requirements_joins_visual.txt
```

Mở notebook 02 rồi notebook 03, mỗi notebook chọn Restart & Run All. Sau đó tạo lại báo cáo và chạy kiểm thử:

```
python report/make_joins_visual_report.py
python -m pytest tests/test_analysis_joins.py -q
```

## Checklist kiểm định

**Bước 02**
- [ ] Notebook 02 chạy từ đầu đến cuối với kernel mới, không lỗi.
- [ ] Chỉ dùng 13 luồng train; `frame_groups` và `joins` gọi với `allow_validation` mặc định.
- [ ] Mỗi lượt chọn ngưỡng đúng từ 12 luồng còn lại; ngưỡng hiệu frame trùng bước 01.
- [ ] Số chỗ nối theo loại khớp bước 00 (1 745 chỗ nối).
- [ ] F1 của baseline tính bằng `abc2027.evaluate`, cú ngã gắn cờ là vùng bỏ qua.
- [ ] Quy tắc gộp khoảng dưới 0,8 giây và giữ khoảng từ 0,6 giây được áp dụng đúng (kiểm thử).

**Bước 03**
- [ ] Notebook 03 chạy sau 02, không lỗi.
- [ ] Đoạn được vẽ lấy từ báo động của bước 02 trên train, chọn theo quy tắc ghi trong notebook (seed cố định).
- [ ] `describe_event` tính đúng trên ví dụ tự tạo (kiểm thử).

**Chung**
- [ ] Số liệu trong báo cáo và biểu đồ khớp output notebook (báo cáo đọc trực tiếp từ bảng notebook ghi ra).
- [ ] Kết luận phân biệt rõ kết quả theo frame, theo báo động và giới hạn do tái sử dụng nguồn dữ liệu.

## Cập nhật sau review của Tai
- "Gộp với chỗ nối" chỉ là chạm cả hai vùng: thêm phép đo chặt (`contains_center`, `lead_s` trong `near_join_outcomes`; `covers_center` trong `boundary_table`) và kiểm thử dùng đúng ví dụ 11 s / 12–13 s / 11,98–13 s.
- Kết luận về hiệu frame sửa thành "chưa có bằng chứng cần xử lý riêng trong cấu hình hiện tại; cần kiểm chứng ở mức sự kiện", kèm so sánh `join_adl_adl` với mốc bằng kiểm định Fisher.
- "Sinh hoạt" thống nhất là 15 hoạt động (bỏ `Autre`, `Empty`) như bước 04; mọi tỉ lệ gộp, kể cả mức dao động theo luồng, là trung bình có trọng số theo số frame.
- Gợi ý giữ chiều range có thêm cảnh báo đường tắt vị trí từ bước 04.

## Cập nhật sau review cuối của Duy (sửa trực tiếp trên `develop` theo yêu cầu của Duy)
- Đưa mục này vào báo cáo chung: `report_vi.tex` có `\input{joins_visual_vi.tex}` sau `\input{fall_likeness_vi.tex}` và `\input{joins_visual_appendix_vi.tex}` sau `\input{fall_likeness_appendix_vi.tex}`; `report_vi.pdf` biên dịch lại.
- Thống nhất cách đếm báo nhầm ở chỗ nối với bước 01: notebook 02 (B.4b) và báo cáo nêu cả hai cách. Cách bước 02 (tâm, chồng lấn): hiệu frame 17.2% so với 15.7% thời gian ngoài ngã (gấp 1.10). Cách bước 01 (đỉnh, bộ chấm chính thức): 208/912 = 22.8% so với 15.3% toàn bộ thời gian (gấp 1.49). Bỏ câu "hiệu frame gần như không bị ảnh hưởng".
- Dùng lại code của bước 01: `threshold_for_recall`, `alarms_from_score`, `loso_thresholds` gọi thẳng `fit_threshold`, `alarms_from_scores`, `fit_loso_thresholds` của `analysis_scores.py`; thêm 3 test đối chiếu hai bên.
- Cách viết: số thập phân dùng dấu chấm, nhóm nghìn bằng `\,`; "kiểm chứng/phép thử" trong báo cáo đổi thành "phân tích".
- **Bản tiếng Anh của mục này sẽ bổ sung sau.**
- `output/pdf/joins_visual_vi.pdf` không còn được commit; `make_joins_visual_report.py --pdf` vẫn tạo được bản đọc riêng khi cần.
- Kết quả "EMA sau − trước của cú ngã = −0.80" được ghi là câu hỏi còn mở, kèm hai cách giải thích có thể.

## Ghi chú khi merge

- PR này không sửa `report/report_vi.tex`, `README.md` hay `docs/confusion_analysis_plan.md` để tránh xung đột với PR bước 01 (#4). Sau khi #4 được merge, chỉ cần thêm `\input{joins_visual_vi.tex}` sau `\input{fall_likeness_vi.tex}` và `\input{joins_visual_appendix_vi.tex}` sau `\input{fall_likeness_appendix_vi.tex}` trong `report_vi.tex`.
- `report/joins_visual_render.py` cùng bố cục với `fall_likeness_render.py` của bước 01; có thể gộp hai file sau khi cả hai PR vào `develop`.
