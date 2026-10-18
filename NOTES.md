# Nhật ký dự án UWB-FallTrack

Ghi lại những việc đã làm, các phát hiện về dữ liệu và các câu hỏi còn mở. Mục mới nhất ở trên cùng.

---

## 2026-10-18: Khởi động, khám phá dữ liệu, tiền xử lý bước 0–1

### 1. Việc đã làm

| Việc | Kết quả |
|---|---|
| Tạo repo GitHub `Sora-Huynh/UWB-FallTrack` (private) | Đã clone về `F:\ABC Challenge 2027\UWB-FallTrack` |
| Tải gói dữ liệu `abc2027_uwb_train_v1.zip` (8.17 GB) | Giải nén vào `data/raw/abc2027_uwb_train_v1/` (12 GB, không đưa lên Git) |
| Tạo môi trường `.venv` | Cài đúng phiên bản thư viện của BTC + gói `abc2027` (evaluator, baseline) |
| Chạy evaluator chính thức trên `sample_submission.csv` | **F1 mean = 0.3151**, khớp con số BTC công bố |
| Dựng khung dự án | `src/uwb_falltrack/` (io, submission, preprocess), `scripts/evaluate.py`, README |
| Viết tiền xử lý bước 0–1 | `preprocess.py`: nội suy frame lặp, trừ nền EMA, sai phân frame |
| Tài liệu tham khảo | 4 PDF trong `F:\ABC Challenge 2027\references\` |

Commit: `eb0dde2` (khung dự án), `de42317` (tiền xử lý bước 0–1).

### 2. Tóm tắt dữ liệu

- **18 luồng liên tục** dạng `.h5`: 13 train (6.18 giờ), 5 val (2.05 giờ). BTC giữ lại 5 luồng test, chưa công bố.
- Mỗi luồng có `cir` shape **`(3, T, 368)`** float32 (3 radar XeThru X4M200), lưới thời gian **50 Hz**.
- Luồng là **dữ liệu ghép nhân tạo**: các đoạn ADL và đoạn té ngã được nối với nhau, mỗi chỗ nối có crossfade 0.2 s. Mật độ khoảng 57 lần té mỗi giờ.
- **478 lần té** trong `streams_events.csv` (train 359, val 119). Thời lượng: trung vị **1.74 s** (0.48–5.0 s).
- **Lần té bị gắn cờ** (`quality=low` hoặc `needs_review`) bị bỏ qua khi chấm test:
  - Train: chỉ còn **186/359** lần té được tính.
  - Val: chỉ còn **67/119** lần té được tính.
- **Điểm xếp hạng** = trung bình event-F1 tại tIoU θ = 0.1, 0.3, 0.5.
- **Baseline của BTC trên val:** năng lượng 0.315, logistic 0.258.

### 3. Các phát hiện

#### 3.1 Lệnh chấm điểm mẫu trong README của BTC chấm sai tập val
README dùng `--streams streams`, nên evaluator gộp cả train lẫn val. Mọi lần té của train bị tính là bỏ sót, và điểm tụt từ 0.315 xuống **0.164**.
**Cách dùng đúng:** `--streams streams/val --ignore-flagged`. `scripts/evaluate.py` đã tự làm đúng như vậy.

#### 3.2 Khoảng 26% số frame là bản sao của frame trước đó
Tần số radar thật chỉ khoảng **37 Hz**. Khi đưa dữ liệu lên lưới 50 Hz, chỗ thiếu frame được lấp bằng cách **lặp lại frame trước** (sample-and-hold). README không nhắc đến điều này.

Bằng chứng (đo trên `val_01`, notebook `02_repeated_frames.ipynb`):
1. 26.0 / 26.3 / 26.4% số frame (radar 0/1/2) trùng **đủ 368/368 giá trị** với frame trước.
2. Hai frame thật liền kề trùng **tối đa 2/368 bin** (97.96% cặp trùng 0 bin). **Không có cặp nào trùng từ 3 đến 367 bin.** Phân phối có hai đỉnh tách biệt hoàn toàn, chứng tỏ đây là sao chép chứ không phải trùng hợp tự nhiên.
3. Khoảng cách giữa hai frame lặp tập trung ở **2–4 frame** (trung bình lý thuyết 50/13 ≈ 3.85), đúng với việc chuyển từ khoảng 37 Hz lên 50 Hz.
4. Bước thời gian `t` đều tuyệt đối 0.02 s, tức đã được đặt lên lưới.
5. **Ba radar lặp cùng lúc:** P(cả hai cùng lặp) = 0.247, so với 0.068 nếu độc lập. Vậy 3 radar được thu đồng bộ rồi căn chỉnh chung.

**Xử lý:** nội suy tuyến tính các frame lặp (`fill_repeated_frames`).

#### 3.3 368 giá trị nhiều khả năng là I/Q của 184 range bin (giả thuyết, cần BTC xác nhận)
README ghi "368 range bins", nhưng có ba bằng chứng cho thấy đây là **184 bin × (I, Q)**:
- Năng lượng chuyển động theo khoảng cách của nửa đầu (bin 0–183) và nửa sau (bin 184–367) **gần như giống nhau** (tương quan 0.69–0.96).
- Nhưng từng cặp bin `k` và `k+184` **không tương quan** (r ≈ 0.0), đúng tính chất của hai thành phần vuông pha.
- Năng lượng hai nửa bằng nhau (tỉ lệ 0.98).

**Hệ quả:** biên độ đúng là `|I + jQ| = √(I² + Q²)` trên 184 bin. Các kết quả AUC theo năng lượng **không bị ảnh hưởng**, vì Σ(I² + Q²) = Σ|z|². **Chưa áp dụng vào code.**

#### 3.4 Chỗ nối giữa các đoạn ghép trông giống một sự kiện khi dùng EMA
Mỗi bản ghi có nền tĩnh riêng. Tại chỗ nối, nền đổi đột ngột, làm phần dư EMA nhảy lên rồi giảm dần trong vài giây. Một luồng 30 phút có khoảng 130 chỗ nối, nên đây là **nguồn báo động nhầm tiềm năng**. Sai phân frame thì chỉ tạo một gai trong 1 frame tại chỗ nối.
Hình minh họa: `experiments/step1_background.png`.

#### 3.5 "Lối tắt" tĩnh (BTC đã cảnh báo trong README)
Người ngã trên thảm đặt ở 3 vị trí cố định. Sau cú ngã, phản xạ tĩnh đổi hẳn (người nằm trên thảm), và đoạn trước cú ngã cũng dễ phân biệt với ADL. Mô hình có thể học "thảm có người" thay vì học chuyển động ngã. Cần nói rõ điều này nếu viết paper.

### 4. Kết quả so sánh cách loại bỏ nền

Phép đo: năng lượng mỗi frame (tổng bình phương qua 3 radar × 368 bin), AUC theo frame. Các lần té bị gắn cờ được loại khỏi phép tính. Chưa có mô hình nào được train.

**Chọn τ cho EMA và so với sai phân frame** (năng lượng làm mượt 0.5 s, chưa nội suy):

| | ema1 | ema2 | ema3 | **diff** |
|---|---|---|---|---|
| Train (13 luồng) | 0.889 | 0.873 | 0.870 | **0.930** |
| Val (5 luồng) | 0.915 | 0.908 | 0.909 | **0.961** |

- `diff` thắng ở **18/18 luồng**.
- τ càng lớn càng kém, vì phần dư EMA kéo "đuôi" sau cú ngã (khi người đã nằm yên, nhãn là 0 nhưng năng lượng vẫn cao).

**Ảnh hưởng của làm mượt và nội suy frame lặp:**

| | Train: thô | Train: làm mượt 0.5 s | Val: thô | Val: làm mượt 0.5 s |
|---|---|---|---|---|
| diff | 0.779 | 0.930 | 0.790 | 0.961 |
| diff + nội suy | **0.910** | 0.929 | **0.938** | 0.962 |
| ema1 | 0.879 | 0.889 | 0.903 | 0.915 |
| ema1 + nội suy | 0.878 | 0.888 | 0.902 | 0.914 |

- **Nội suy tăng mạnh AUC của `diff` thô** (+0.13 train, +0.15 val), nhưng **sau khi làm mượt thì không còn khác biệt**, vì làm mượt cũng lấp được các khoảng 0.
- Vẫn giữ bước nội suy, vì mô hình sẽ nhìn tín hiệu thô (convolution ngắn, vận tốc, FFT).
- **AUC theo frame chưa phải event-F1.** Đây chỉ là phép đo xem kênh nào chứa nhiều tín hiệu hơn.

**Quyết định hiện tại:** đầu vào = `diff` (kênh chính) + `ema1` (kênh phụ, mang thông tin đổi tư thế), cả hai sau khi nội suy. Bỏ `ema2` và `ema3`.

### 5. Trạng thái code

| File | Nội dung | Trạng thái |
|---|---|---|
| `src/uwb_falltrack/io.py` | `load_stream`, `load_events`, `list_streams`, `frame_labels`, `FallEvent.flagged` | ✅ |
| `src/uwb_falltrack/submission.py` | Đọc và ghi file nộp bài | ✅ |
| `scripts/evaluate.py` | Chấm điểm đúng theo từng tập, mặc định `--ignore-flagged` | ✅ |
| `src/uwb_falltrack/preprocess.py` | `find/fill_repeated_frames`, `remove_background_ema`, `frame_difference`, `background_variants` | ✅ (kết quả EMA khớp tuyệt đối với `abc2027.background`) |
| `windows.py`, `postprocess.py`, `models/` | | ⬜ còn trống |

Notebook (chưa commit): `notebooks/01_background.ipynb`, `notebooks/02_repeated_frames.ipynb`.

### 6. Câu hỏi cần gửi BTC (abc2027@autocare.ai, tiêu đề "ABC Challenge")
1. Tần số frame gốc của radar là bao nhiêu, và dữ liệu được căn chỉnh lên lưới 50 Hz bằng cách nào (lặp frame?).
2. 368 giá trị mỗi frame có phải là I và Q của 184 range bin không?
3. Có được dùng thư mục `segments/` trong gói dữ liệu (ví dụ để tự ghép thêm luồng train) không, khi luật cấm dùng bản ghi gốc của LIARA?

### 7. Việc tiếp theo
- [ ] Hiểu và viết bước 2: I/Q → biên độ, gộp bin (tạm hoãn)
- [ ] Bước 3: nén log và chuẩn hóa (thống kê tính trên train)
- [ ] Bước 4: `preprocess_stream` + `scripts/preprocess.py`, lưu `data/processed/*.npy`
- [ ] `windows.py`: cửa sổ trượt, nhãn theo frame, mask cho lần té bị gắn cờ
- [ ] `postprocess.py` + điểm F1 thật đầu tiên (năng lượng `diff` + ngưỡng chọn trên train) để so với baseline 0.315
- [ ] Gửi email hỏi BTC

**Quy tắc:** mọi lựa chọn (ngưỡng, tham số) đều chọn trên **train**, chỉ dùng **val** để kiểm tra.
