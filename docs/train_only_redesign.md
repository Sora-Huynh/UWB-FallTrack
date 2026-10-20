# Kiểm chứng lại tiền xử lý chỉ trên tập train

**Lý do.** Nhận xét 3.5 của GVHD (ngày 19/10/2026): nhiều phân tích và lựa chọn tiền xử lý được dẫn dắt bởi kết quả trên các luồng validation, khiến val không còn là phép đánh giá độc lập.

**Quy tắc từ nay:**
- Mọi lựa chọn thiết kế (bước nào, tham số nào, ngưỡng nào) chỉ dựa trên **13 luồng train**.
- **5 luồng val để dành** cho đánh giá cuối, không dùng để chọn hay chỉnh phương pháp.
- Thống kê chuẩn hoá vốn đã chỉ tính trên train; quy tắc mới mở rộng nguyên tắc đó cho mọi quyết định.

## Chọn luồng cho các kiểm chứng chi tiết

Các phép so sánh để chọn phương pháp (bảng AUC) dùng **cả 13 luồng train**. Các kiểm chứng chi tiết (frame lặp, I/Q, range bin, log, ví dụ minh hoạ) dùng hai luồng.

**Lần 1** chọn `train_03` và `train_01` theo độ đầy đủ (đủ kiểu ngã, đủ hoạt động, AUC gần trung vị). Sau đó, khi đo frame lặp trên cả 13 luồng, nhóm quyết định **chọn hai luồng có frame lặp nặng nhất**: nếu tiền xử lý đúng trong điều kiện xấu nhất thì sẽ đúng ở các luồng còn lại.

**Lần 2 (bản hiện tại).** Xếp hạng 13 luồng theo ba chỉ số, lấy trung bình trên 3 radar:
1. tỉ lệ frame lặp;
2. tỉ lệ frame nằm trong chuỗi lặp từ 5 frame trở lên;
3. chuỗi lặp dài nhất.

Mỗi chỉ số xếp hạng riêng (1 = lặp nặng nhất); chọn hai luồng có hạng trung bình nhỏ nhất. Khi bằng hạng, ưu tiên luồng có tỉ lệ lặp cao hơn.

| Luồng | Tỉ lệ lặp | Frame trong chuỗi ≥ 5 | Chuỗi dài nhất | Hạng TB |
|---|---|---|---|---|
| **train_02** | 26.43% | **1.06%** | **74** | **2.33** |
| **train_04** | **27.81%** | 0.92% | 51 | **3.00** |
| train_06 | 27.30% | 0.87% | 52 | 3.00 |
| train_11 | 26.91% | 0.83% | 52 | 4.00 |
| train_03 | 26.21% | 0.64% | 52 | 5.67 |
| train_08 | 26.94% | 0.58% | 51 | 6.00 |
| train_09 | 26.29% | 0.90% | 50 | 6.00 |
| train_07 | 25.61% | 0.66% | 51 | 7.67 |
| train_05 | 26.17% | 0.64% | 50 | 8.33 |
| train_01 | 25.87% | 0.55% | 50 | 9.67 |
| train_00 | 25.90% | 0.49% | 32 | 10.67 |
| train_10 | 24.63% | 0.44% | 42 | 12.00 |
| train_12 | 25.52% | 0.36% | 26 | 12.67 |

`train_04` và `train_06` bằng hạng (3.00); chọn `train_04` vì có tỉ lệ lặp cao nhất trong 13 luồng.

Hai luồng được chọn vẫn là luồng đầy đủ: `train_02` có 17 cú ngã được đánh giá, `train_04` có 16; cả hai đủ 4 kiểu ngã, 3 bộ dữ liệu té ngã và 15 hoạt động sinh hoạt.

**Frame lặp trên cả 13 luồng train:** 24.2–28.0% tuỳ luồng và radar (trung bình 26.3%, cùng mức với `val_01` đo trước đây); ba radar có cùng trạng thái lặp ở 95–96% số frame; cặp frame thật trùng tối đa 2–3 giá trị; chuỗi lặp dài nhất 26–74 frame tuỳ luồng. **Tập train không "sạch" hơn val**: frame lặp là đặc tính của hệ thống ghi.

## So sánh kết quả: val (cũ) → train (mới: `train_02`; `train_04`)

### Bước 1: frame lặp

| Kiểm chứng | Cũ (`val_01`) | Mới | Thay đổi |
|---|---|---|---|
| Tỉ lệ frame lặp radar 0/1/2 | 26.0 / 26.3 / 26.4% | 26.4 / 26.4 / 26.6%; 27.7 / 27.8 / 28.0% (13 luồng: 24.2–28.0%) | không |
| 1.1 Số giá trị trùng ở cặp frame thật | 0, 1 hoặc 2 | 0–3 (mỗi luồng có 1 cặp trùng 3) | **sửa "nhiều nhất 2" thành "nhiều nhất 3"** |
| 1.1 Chênh lệch khác 0 nhỏ nhất | 2.2e-10 | 5.8e-11; 1.8e-12 | không (vẫn khác 0) |
| 1.2 Khoảng cách giữa hai bản sao | chủ yếu 2–4 | chủ yếu 2–4 (trung bình 3.80; 3.61) | không |
| 1.2 $f_r$ ước lượng | 37.0 Hz | 36.8 Hz; 36.2 Hz | không |
| 1.2 Chuỗi lặp dài nhất | 25 frame (0.5 s) | **74 frame (≈1.5 s)**; 51 frame | **sửa câu "tới 25 frame (0.5 s)"** |
| 1.3 P(radar 0 và 1 cùng lặp) | 0.247 so với 0.068 | 0.248 so với 0.070; 0.261 so với 0.077 | không |
| Tác dụng: frame năng lượng 0 quanh cú ngã | 27% → 0% | xem notebook 00 (cú ngã 16.12–17.40 s của `train_02`) | đổi ví dụ |

**Quyết định:** giữ nguyên (so sánh bằng tuyệt đối + nội suy tuyến tính).

### Bước 2: loại nền

| Kiểm chứng | Cũ | Mới | Thay đổi |
|---|---|---|---|
| 2.1 EMA khớp mã ban tổ chức | `val_04`: sai khác 0.0 | `train_02`: sai khác 0.0 (τ = 1, 2, 3 s) | không |
| 2.2 Chỗ nối và người nằm yên | 1 ví dụ (`val_04`) | **cả 17 cú ngã của `train_02`**: đỉnh tại chỗ nối lớn hơn đỉnh cú ngã ở **16/17** cú với EMA τ = 1 s (trung vị tỉ lệ 1.74) và 16/17 với τ = 3 s, chỉ **1/17** với hiệu frame (trung vị 0.20). Năng lượng 1–4 s sau ngã so với đỉnh cú ngã (trung vị): hiệu frame 0.6%, EMA τ = 1 s 2.1%, EMA τ = 3 s 14.1% | **kết luận mạnh hơn, dựa trên 17 cú ngã** |
| 2.3 AUC | bảng train + val | **chỉ train**: thô / làm mượt: EMA τ=1 0.879 / 0.889; τ=2 – / 0.873; τ=3 – / 0.870; hiệu frame 0.780 / 0.930; hiệu frame + nội suy 0.910 / 0.929 | bỏ cột val |
| 2.3 Theo từng luồng | 18/18 luồng | **13/13 luồng train**, khoảng cách nhỏ nhất ở `train_10` (0.843 so với 0.832) | chỉ dùng train |

**Quyết định:** giữ nguyên (hiệu frame là kênh chính, EMA τ = 1 s là kênh phụ).

### Bước 3: I/Q và range bin

| Kiểm chứng | Cũ | Mới (`train_02`; `train_04`) | Thay đổi |
|---|---|---|---|
| 3.1 Tương quan hồ sơ hai nửa | 0.63 / 0.85 / 0.96 | 0.66 / 0.89 / 0.91; 0.64 / 0.90 / 0.98 | không |
| 3.2 Tương quan $(k, k+184)$, trung vị | −0.005 | −0.003; −0.007 | không |
| 3.2 Tương quan hai bin cạnh nhau | 0.770 | 0.767; 0.774 | không |
| 3.2 Tỉ lệ năng lượng hai nửa | 0.953 | 0.993; 1.025 | không |
| 3.3 Bất đối xứng phổ, $d = 0$ | 0.272 (21.5% > 0.5), 3 591 cửa sổ trên `val_00`–`val_02` | **0.282 (22.7% > 0.5)**, 1 848 cửa sổ | không |
| 3.3 Đối chứng radar khác | 0.062 (0%) | 0.059 (0%) | không |
| 3.3 Lệch ±1 / ±2 / ≥ ±3 | 0.25 / 0.18 / 0.07–0.12 | 0.26 / 0.18–0.19 / 0.07–0.13 | không |
| 3.4 Ba bin liền kề cùng chiều quay | 70.7% | 71.4% | không |
| 3.5 Chiều quay và chiều di chuyển | `val_01`: −0.26 / −0.33 / −0.41; `val_03`: −0.22 / −0.30 / −0.48 | −0.22 / −0.31 / −0.36; −0.20 / −0.37 / −0.48; đối chứng −0.11 đến +0.08 | không |
| Bảo toàn năng lượng khi lấy biên độ | `val_04` | `train_02`: 0.53832 cả trước và sau | không |
| Bin mép | bin 183 nhảy vọt; bin 0–3 bất thường | bin 183 gấp 4–6 lần bin 176–180 ở cả 3 radar, cả 2 luồng; bin 182 gấp 1.5–2.1 lần; bin 0–3 không đều | không |

**Quyết định:** giữ nguyên (ghép biên độ I/Q, cắt bin 4–179, gộp từng cặp).

### Bước 4: log và chuẩn hoá

| Kiểm chứng | Cũ | Mới | Thay đổi |
|---|---|---|---|
| Phân vị biên độ (0.1% / 1% / 50% / 99%) | không đo cụ thể | `train_02`: 1.4e-7 / 7.3e-7 / 1.1e-5 / 2.5e-4; `train_04`: phân vị 0.1% = 1.9e-7 | **sửa "ε gần phân vị 0.1%" thành "ε = 10⁻⁷ nhỏ hơn phân vị 0.1%"** |
| Kênh sau chuẩn hoá | `val_04` | `train_02`: trung bình −0.05…0.05, độ lệch chuẩn 0.98…1.03, không NaN/inf | đổi luồng |

**Quyết định:** giữ nguyên.

## Kết luận
- **Không lựa chọn tiền xử lý nào thay đổi**, kể cả khi kiểm chứng trên hai luồng có frame lặp nặng nhất. Đặc trưng đã lưu trong `data/processed/` vẫn dùng được.
- Các câu trong báo cáo đã sửa: frame thật trùng tối đa 3 giá trị; chuỗi lặp dài tới khoảng 1.5 s; ε nhỏ hơn phân vị 0.1%; kết luận về chỗ nối dựa trên 17 cú ngã.
- Từ nay **val chưa được dùng để chọn bất kỳ điều gì** trong tiền xử lý. Số liệu val cũ được bỏ khỏi báo cáo và notebook.

## Việc còn liên quan tới val
- Bảng baseline của ban tổ chức (F1 = 0.315 trên val) là kết quả **họ** công bố, giữ làm mốc tham khảo, không phải lựa chọn thiết kế của nhóm.
- `docs/confusion_analysis_plan.md` đã đổi sang kiểm tra chéo theo luồng bên trong tập train.
