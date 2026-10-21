# Giai đoạn 2: Phân tích nhầm lẫn (confusion analysis)

**Câu hỏi trung tâm:** cái gì trong dữ liệu trông giống một cú ngã, và mô hình có thể học nhầm điều gì?

Kết quả của giai đoạn này quyết định cách lấy mẫu khi huấn luyện, cách hậu xử lý, và có dùng thông tin vị trí hay không.

- Notebook: `notebooks/confusion_analysis/`
- Code dùng chung: `src/uwb_falltrack/`

## Phân công

| Thành viên | Bước | Branch | File phụ trách |
|---|---|---|---|
| Duy Huynh Huu | 00. Gán nhóm cho từng frame; 05. Tổng kết | `duy/frame-groups` | `src/uwb_falltrack/analysis.py`, `00_frame_groups.ipynb`, `05_summary.ipynb` |
| Khanh An Vuong Quoc | 01. Điểm "giống ngã" và báo động nhầm theo nhóm | `khanh/fall-likeness` | `01_fall_likeness.ipynb` |
| Tuan Ho Nguyen Anh | 02. Chỗ nối giữa các bản ghi; 03. So sánh trực quan | `tuan/joins-visual` | `02_joins.ipynb`, `03_visual_comparison.ipynb` |
| Tai Nguyen Thanh | 04. Đường tắt vị trí và đường tắt bộ dữ liệu | `tai/shortcuts` | `04_shortcuts.ipynb` |

Mỗi người **chỉ sửa file mình phụ trách**, để tránh xung đột khi merge.
- Hàm dùng lại được ở bước sau: đặt trong file riêng `src/uwb_falltrack/analysis_<chủ đề>.py`. Ví dụ Khanh dùng `analysis_scores.py`.
- Muốn sửa `analysis.py` của Duy: nhắn Duy hoặc mở issue, không sửa trực tiếp.

## Nội dung từng bước

### 00. Gán nhóm cho từng frame (Duy), làm trước tiên
Dựa vào `streams_composition.csv` và `streams_events.csv`, gán mỗi frame của 13 luồng train vào đúng một nhóm.

**Giao diện cố định**, để các bạn khác viết code trước khi bước 00 xong:

```python
# src/uwb_falltrack/analysis.py
GROUPS: list[str]                                  # tên các nhóm, theo thứ tự chỉ số
def frame_groups(stream_id: str) -> np.ndarray:    # shape (T,), int16, chỉ số vào GROUPS
```

**Các nhóm.** Khi một frame thuộc nhiều nhóm, nhóm đứng trước trong danh sách được ưu tiên.

1. `fall`: trong một cú ngã được đánh giá.
2. `fall_flagged`: trong một cú ngã bị gắn cờ (`quality = low`, `needs_review` hoặc `ignore`).
3. `join_adl_adl`, `join_adl_fall`, `join_fall_adl`, `join_fall_fall`, `join_other`: trong khoảng ±1 s quanh tâm một chỗ nối. Tâm chỗ nối là trung điểm vùng chồng giữa hai đoạn liền nhau (thường 0.2 s; trên 13 luồng train có 19 chỗ 0 s). `join_other`: có đoạn `Autre`/`Empty`. (`join_fall_fall` được thêm khi làm bước 00: 13 luồng train có 64 chỗ nối giữa hai đoạn té ngã.)
4. `pre_fall`: trong đoạn té ngã, trước cú ngã.
5. `post_fall`: trong đoạn té ngã, sau cú ngã (người nằm trên sàn).
6. Nhãn hoạt động của đoạn: 15 hoạt động sinh hoạt, `Autre`, `Empty`.

**Kiểm tra:** số frame của mọi nhóm cộng lại đúng bằng T; bảng số phút theo nhóm trên 13 luồng train.

**Đã xong** (`notebooks/confusion_analysis/00_frame_groups.ipynb`). Lưu ý cho các bước sau:
- Có 26 nhóm. Nhóm `fall` trùng khớp từng frame với `frame_labels` của các cú ngã được đánh giá.
- Khi tính số liệu cho cú ngã và khi huấn luyện: **bỏ qua frame `fall_flagged`**, đừng coi là "không ngã".
- Chỉ dùng 13 luồng train: `frame_groups` và `joins` báo lỗi nếu gọi với luồng val.
- 41 cú ngã train có lề trước dưới 1 s (19 cú bắt đầu đúng tại chỗ nối không chuyển trộn); tất cả đều `needs_review`. Cả 186 cú ngã được đánh giá đều cách chỗ nối ít nhất 1 s.
- Nhóm ít đoạn trên train: `Empty` (6 đoạn), `Autre` (12), `Laver_mains`, `Boire`, `Prendre_medicaments`, `Marcher` (35–42 đoạn).

### 01. Điểm "giống ngã" (Khanh)
- **Điểm:** tổng bình phương hiệu frame sau nội suy trên 3 radar × 368 giá trị, làm mượt đặt giữa 25 frame (0.5 s). Tính trước cắt bin, pooling, log và chuẩn hóa; AUC mô tả theo frame trên 13 luồng train là 0.9287.
- **Ngưỡng:** mỗi lượt giữ lại một luồng, chọn Q10 bằng phân vị `lower` trên frame `fall` hợp lệ của 12 luồng còn lại, rồi áp dụng điều kiện điểm ≥ ngưỡng cho luồng giữ lại. Mục tiêu ≥90% chỉ bảo đảm trên phần fit; `fall_flagged` không tham gia fit hoặc thước đo theo frame.
- **Đo cho từng nhóm:**
  - tỉ lệ frame vượt ngưỡng;
  - gộp các run vượt ngưỡng cách nhau dưới 0.8 s trước, rồi giữ khoảng dài ít nhất 0.6 s; chấm sự kiện bằng evaluator chính thức;
  - quy mỗi FP về nhóm tại đỉnh điểm, báo cáo cả FP/giờ nhóm và đóng góp FP/giờ toàn train;
  - boxplot tỉ số điểm/ngưỡng của chính luồng, đặt cạnh nhóm `fall`, tính phân vị từ toàn bộ frame.
- **Kết quả:** notebook `01_fall_likeness.ipynb`, module `analysis_scores.py` và báo cáo `report/fall_likeness_vi.md`. Recall frame OOF 89.96%, F1 sự kiện trung bình 0.2004, 147.53 FP/giờ; biểu đồ thể hiện dao động giữa các lượt. Ngưỡng từ cả 13 luồng chỉ dùng để áp dụng phương pháp, không dùng chấm OOF. Nguồn sinh hoạt tái sử dụng giữa các luồng khiến LOSO chưa bảo đảm độc lập theo recording hoặc người.

### 02. Chỗ nối (Tuan)
- Loại nối nào hay vượt ngưỡng (dùng ngưỡng của bước 01); so kênh hiệu frame với kênh EMA τ = 1 s.
- Chỗ nối cách cú ngã 3–10 s có làm lệch biên của đoạn vượt ngưỡng không.
- **Kết quả:** có cần xử lý riêng chỗ nối không, và đề xuất cách xử lý (một đặc trưng, hoặc một luật ở bước hậu xử lý).

### 03. So sánh trực quan (Tuan)
- Lấy vài đoạn dễ nhầm nhất (từ bước 01) và vài cú ngã thật, vẽ heatmap đặc trưng `(6, T, 88)` cạnh nhau.
- Mô tả điểm khác nhau: thời lượng, độ trải rộng theo range bin, nền có thay đổi sau sự kiện không.

### 04. Đường tắt (Tai)
- **Vị trí:** từ đặc trưng 88 bin, tính vị trí trung bình của chuyển động trên từng radar; vẽ cú ngã và từng hoạt động trên cùng một hình; xem hoạt động nào diễn ra gần tấm đệm.
- **Độ mạnh của đường tắt:** huấn luyện một bộ phân loại đơn giản (ví dụ hồi quy logistic) **chỉ dùng vị trí**, so AUC với một bộ **không biết vị trí** (chỉ dùng năng lượng đã gộp theo range). Huấn luyện và đo bằng kiểm tra chéo theo luồng trên 13 luồng train (mỗi lượt bỏ ra một hoặc vài luồng).
- **Bộ dữ liệu:** xem `pre_fall` có phân biệt được với sinh hoạt không, khi chỉ dùng kênh hiệu frame.

### 05. Tổng kết (Duy), sau khi 01–04 đã vào `develop`
- Danh sách nhóm cần lấy mẫu nhiều khi huấn luyện, kèm trọng số đề xuất.
- Quyết định về chỗ nối.
- Quyết định về vị trí: (a) chấp nhận đường tắt, hay (b) mô hình chính không phụ thuộc vị trí.
- Mẫu bảng "báo động nhầm theo nhóm" để dùng lại khi đánh giá mô hình.

## Nguyên tắc chung
- `streams_composition.csv` **chỉ dùng để phân tích**, không bao giờ làm đầu vào mô hình (tập test không có file này).
- **Chỉ dùng 13 luồng train** (quy tắc từ ngày 20/10/2026, xem `docs/train_only_redesign.md`). Ngưỡng, trọng số và mô hình đơn giản được chọn và kiểm tra bằng kiểm tra chéo theo luồng bên trong tập train. **5 luồng val không được dùng** trong giai đoạn này; chúng để dành cho đánh giá cuối.
- Ghi rõ số lượng của các nhóm ít dữ liệu (ví dụ `Empty` chỉ có 6 đoạn trên train), không kết luận quá đà.
- Mỗi kiểm chứng ghi theo khuôn **câu hỏi / cách làm / kỳ vọng / kết quả**, giống mục tiền xử lý trong báo cáo.
- Notebook viết bằng tiếng Việt, dùng đặc trưng đã lưu trong `data/processed/` (`load_features`) khi có thể, để chạy nhanh.

## Quy trình git

```
main      ← chỉ cập nhật khi xong toàn bộ giai đoạn
  └─ develop   ← nơi gộp công việc của cả nhóm
       ├─ duy/frame-groups
       ├─ khanh/fall-likeness
       ├─ tuan/joins-visual
       └─ tai/shortcuts
```

1. Lấy branch của mình:
   ```bash
   git fetch origin
   git switch <tên-branch>
   ```
2. Làm việc, commit thường xuyên, push lên branch của mình:
   ```bash
   git push origin <tên-branch>
   ```
3. Cập nhật từ `develop` khi có phần mới được merge (nhất là sau khi bước 00 vào `develop`):
   ```bash
   git fetch origin
   git merge origin/develop
   ```
4. Xong việc: mở **pull request vào `develop`** và gán người kiểm định (bảng dưới).
5. Người kiểm định chạy lại theo checklist, comment kết quả rồi **Approve**.
6. **Duy kiểm tra lại lần cuối** và là người merge vào `develop`.
7. Khi 00–05 đã vào `develop`: cả nhóm chạy lại toàn bộ notebook trên `develop`; Duy mở và merge pull request **`develop` → `main`**.

**Không ai commit hay push trực tiếp lên `main` hoặc `develop`.**

## Kiểm định chéo

Mỗi pull request qua hai lớp kiểm tra:
1. **Người kiểm định** (bảng dưới) chạy lại notebook, tự tính lại số liệu, rồi Approve.
2. **Duy kiểm tra lại lần cuối** (quản lý dự án), rồi merge.

GitHub không cho tác giả tự Approve PR của mình, nên PR của Duy do Khanh Approve.

| Bước | Người làm | Người kiểm định | Kiểm tra cuối và merge |
|---|---|---|---|
| 00 | Duy | Khanh | Duy |
| 01 | Khanh | Duy | Duy |
| 02, 03 | Tuan | Tai | Duy |
| 04 | Tai | Tuan | Duy |
| 05 | Duy | Khanh | Duy |
| `develop` → `main` | Duy | cả nhóm | Duy |

**Danh sách kiểm định cho mỗi pull request:**
- [ ] Notebook chạy từ đầu đến cuối với kernel mới (Restart & Run All), không lỗi.
- [ ] Mọi con số viết trong markdown khớp với output.
- [ ] Ngưỡng, trọng số và mô hình chỉ được chọn hoặc huấn luyện trên train.
- [ ] `streams_composition.csv` không được dùng làm đầu vào mô hình.
- [ ] Chỉ sửa các file mình phụ trách.
- [ ] Người kiểm định tự tính lại ít nhất một con số chính bằng cách khác (hoặc đoạn code riêng), và ra cùng kết quả.
- [ ] Không dùng luồng val ở bất kỳ đâu.
- [ ] Kết luận được nêu kèm giới hạn (nhóm ít dữ liệu, mức dao động giữa các luồng, …).

## Thứ tự thời gian
1. **Giai đoạn A:** Duy làm bước 00 và merge vào `develop` sớm nhất có thể. Các bạn khác đọc kế hoạch và viết code theo giao diện ở trên.
2. **Giai đoạn B:** 01, 02–03, 04 làm song song. Bước 02 dùng ngưỡng của bước 01: Tuan có thể tạm dùng ngưỡng tự chọn, rồi cập nhật sau khi 01 vào `develop`.
3. **Giai đoạn C:** Duy làm bước 05; cả nhóm kiểm định; merge `develop` → `main`.
