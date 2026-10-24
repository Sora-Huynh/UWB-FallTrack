# Bước 00: Quy trình dùng chung cho các mô hình

Tài liệu này hướng dẫn chuẩn bị dữ liệu và giao diện bàn giao để các mô hình dùng cùng cách chia luồng, chuẩn hóa và xuất kết quả. Quy trình so sánh gồm 13 lượt trên train; trong mỗi lượt, 10 luồng dùng để học, hai luồng chọn cấu hình và một luồng chấm.

Có thể hiểu công việc này là chuẩn bị chung cách ra đề và chấm bài. Mỗi người có thể dùng mô hình khác nhau, nhưng phải nhận cùng dạng dữ liệu và làm bài trên cùng luồng giữ lại. Nếu một mô hình được dùng thông tin của luồng chấm để chuẩn hóa hoặc chọn ngưỡng, điểm của nó sẽ không còn so sánh công bằng với các mô hình khác.

## 1. Các file dùng chung

| File | Nội dung |
|---|---|
| `configs/modeling/splits.json` | Danh sách học / chọn cấu hình / chấm của đủ 13 lượt |
| `configs/modeling/protocol.yaml` | Seed, tốc độ lấy mẫu, thứ tự kênh, cửa sổ, nhãn và hậu xử lý |
| `src/uwb_falltrack/modeling.py` | Đọc cấu hình, tạo nhãn, chuẩn hóa theo lượt, chuẩn bị cache và kiểm tra điểm |
| `src/uwb_falltrack/windows.py` | Lấy cửa sổ và ghép điểm về toàn luồng |
| `src/uwb_falltrack/postprocess.py` | Chuyển điểm từng frame thành các khoảng báo động |

Các đường dẫn cấu hình mặc định được xác định từ thư mục repo: `configs/modeling/`. Dữ liệu gốc ở `data/raw/abc2027_uwb_train_v1/`; có thể đặt biến môi trường `UWB_DATA_ROOT` trước khi chạy để dùng vị trí khác. Cache mặc định ở `data/processed/`.

## 2. Chia 13 lượt trước khi tạo mẫu

`splits.json` có `schema_version: 1`, `split: train` và danh sách `folds`. Mỗi phần tử có bốn trường:

- `fold_id`: số lượt, từ 0 đến 12.
- `fit_stream_ids`: 10 luồng học tham số và tính thống kê chuẩn hóa.
- `tune_stream_ids`: hai luồng chọn cấu hình, checkpoint/epoch và ngưỡng.
- `test_stream_id`: một luồng giữ lại để chấm.

Ở lượt `i`, luồng chấm là `train_i`, hai luồng chọn cấu hình là `(i+1) mod 13` và `(i+2) mod 13`; tên luồng luôn có hai chữ số. Mười luồng còn lại dùng để học. Ba phần không giao nhau và hợp lại thành đủ 13 luồng train.

Ví dụ lượt 0: học trên `train_03` đến `train_12`, chọn cấu hình trên `train_01` và `train_02`, chấm trên `train_00`. Lượt 12 chọn cấu hình trên `train_00` và `train_01`, học trên `train_02` đến `train_11`, chấm trên `train_12`.

Mỗi lượt bắt đầu lại mô hình và optimizer với seed trong cấu hình. Sau khi chọn cấu hình trên hai luồng tune, giữ mô hình đã học trên 10 luồng để dự đoán luồng test; không học thêm trên tune trước khi chấm. Gộp kết quả 13 luồng test thành OOF. Không chọn lại ngưỡng trên OOF rồi dùng chính điểm đó để báo cáo.

## 3. Cache, nhãn và chuẩn hóa

Đầu vào chung là cache float32 `(6, T, 88)` ở 50 frame/giây. Thứ tự kênh là `diff_r0`, `diff_r1`, `diff_r2`, `ema_r0`, `ema_r1`, `ema_r2`. Cache chứa log-amplitude sau nội suy frame lặp, hiệu frame / trừ nền EMA và xử lý vùng khoảng cách; **chưa chuẩn hóa mean/std**.

`prepare_stream_cache` dùng pipeline tiền xử lý hiện có để tạo từng cache train. Việc chuẩn bị cache không tự tính lại thống kê toàn bộ 13 luồng. Tránh dùng `scripts/preprocess.py` như lệnh chuẩn bị cho lượt này vì script đó còn xử lý val và ghi `norm_stats.npz` chung.

Mỗi cache gồm file `.npy` và file `.json` đi kèm, ghi nguồn dữ liệu, thứ tự kênh, tham số và mã kiểm tra file tiền xử lý. Cache thiếu thông tin hoặc được tạo từ nguồn/cách xử lý khác sẽ báo lỗi; không tự dùng lại chỉ vì trùng tên file. Thống kê chuẩn hóa cũng ghi nhận các cache fit đã dùng.

Nhãn theo frame lấy từ sự kiện trong `streams_events.csv`, không cần `streams_composition.csv`: `1` là ngã hợp lệ, `0` là không ngã, `-1` là ngã bị gắn cờ. Khi hai loại ngã chồng nhau, ngã hợp lệ được ưu tiên. Bỏ qua `-1` trong loss và các thước đo theo frame; không đổi nó thành ví dụ không ngã.

`fit_norm_stats` chỉ đọc cache của 10 `fit_stream_ids` trong lượt. Cùng mean/std đó được áp dụng cho fit, tune và test. Giữ thông tin luồng đã dùng cùng thống kê khi lưu; `load_norm_stats(path, fold=fold)` kiểm tra thống kê có đúng phần học của lượt hay không. Không dùng thẳng `data/processed/norm_stats.npz` được tính từ toàn bộ 13 train.

`load_fold_stream` trả đặc trưng cache **chưa chuẩn hóa** cùng nhãn và kiểm tra luồng thuộc đúng vai trò đã yêu cầu. `get_window` nhận thống kê của lượt và chuẩn hóa khi lấy cửa sổ. Vì vậy không chuẩn hóa toàn mảng trước rồi lại gọi `get_window`. Với bảng đặc trưng cho SVM/LightGBM, các biến đổi phụ thuộc mean/std cũng phải dùng thống kê đúng lượt; cache riêng phải ghi nhận danh sách fit và thống kê đã dùng.

## 4. Kiểm tra và chuẩn bị dữ liệu

Chạy các lệnh từ thư mục gốc repo, sau khi đã cài môi trường Python và package của dự án.

```bash
python scripts/check_modeling_protocol.py --fold 0
```

Lệnh trên trả JSON kiểm tra cấu hình, cách chia lượt, header HDF5 của 13 luồng train và sự hiện diện của cache; không học mô hình hoặc nạp toàn bộ mảng CIR. Kết quả cần đối chiếu là 10 luồng fit, hai luồng tune và một luồng test như ví dụ lượt 0. Thiếu cache không làm lệnh thất bại. Trường `ready_for_training` vẫn là `false` ở bước kiểm tra metadata vì nội dung và nguồn tạo cache chưa được xác nhận.

Để thử chuẩn bị riêng hai cache train:

```bash
python scripts/prepare_modeling.py --streams train_00 train_01
```

Lệnh này chuẩn bị cache của đúng các luồng được nêu, không chuẩn hóa toàn bộ 13 train và không yêu cầu luồng val. Hai cache trên dùng để kiểm tra thao tác chuẩn bị, **chưa đủ** để tính mean/std lượt 0; lượt đó cần cache `train_03` đến `train_12`.

Có thể chuẩn bị cache chưa chuẩn hóa cho đủ 13 luồng train bằng `python scripts/prepare_modeling.py --all-train`. Chuẩn bị cache cho toàn bộ train không thay quy tắc tính mean/std riêng từ 10 luồng fit của từng lượt. Nếu cache đã có, lệnh mặc định không ghi đè; chỉ dùng `--overwrite` khi muốn tính lại.

## 5. Giao diện các thành viên sử dụng

| Giao diện trong `modeling.py` | Mục đích |
|---|---|
| `load_protocol` | Đọc và kiểm tra cấu hình chung |
| `load_folds`, `get_fold` | Đọc danh sách lượt hoặc lấy một lượt theo ID |
| `load_frame_targets` | Tạo nhãn frame `1/0/-1` từ sự kiện |
| `fit_norm_stats` | Tính mean/std từ đúng phần fit của lượt |
| `save_norm_stats`, `load_norm_stats` | Lưu, đọc và kiểm tra nguồn thống kê |
| `prepare_stream_cache` | Chuẩn bị một cache train chưa chuẩn hóa |
| `load_fold_stream` | Đọc cache và nhãn, kiểm tra vai trò fit/tune/test |
| `validate_frame_scores` | Kiểm tra điểm theo frame trước khi hậu xử lý |

Ví dụ dưới đây chạy **sau khi cache của đủ 10 luồng fit lượt 0 đã có**:

```python
from pathlib import Path

from uwb_falltrack.modeling import (
    load_protocol, get_fold, fit_norm_stats, load_fold_stream,
)
from uwb_falltrack.windows import get_window

processed_dir = Path("data/processed")
protocol = load_protocol()
fold = get_fold(0)
stats = fit_norm_stats(fold, processed_dir)
stream = load_fold_stream(
    fold, "train_03", stats, role="fit", processed_dir=processed_dir,
)
x, y = get_window(
    stream, 0, stats, length=protocol["window"]["length_frames"],
)
# x: (6, 1280, 88), đã chuẩn hóa; y: (1280,), gồm 1/0/-1.
```

GRU/Transformer lấy cửa sổ bằng `windows.get_window`, tạo các vị trí trượt bằng `sliding_starts`, rồi ghép điểm bằng `stitch`. Cửa sổ mặc định dài 1 280 frame = 25.6 giây, bước trượt 640 frame. Mỗi cửa sổ trả một điểm cho mỗi frame; sau ghép, toàn luồng có mảng `(T,)` ở 50 Hz, phủ cả đầu và cuối.

Ở vùng hai cửa sổ chồng nhau, `stitch` lấy phần nằm gần giữa mỗi cửa sổ, không lấy trung bình hai dự đoán. Ranh giới chia nằm giữa vùng chồng thực tế, kể cả khi cửa sổ cuối phải lùi lại để phủ hết đuôi luồng. Cửa sổ ngắn được thêm số 0 **sau chuẩn hóa**, với nhãn thêm là `-1`. Khi mô hình cần mặt nạ phần đệm, xác định bằng vị trí frame và độ dài luồng; nhãn `-1` còn bao gồm ngã bị gắn cờ nên không dùng riêng nhãn này để xác định phần đệm.

Điểm đưa vào `postprocess.events_from_probs` là điểm 0–1. Với SVM, sigmoid của điểm quyết định chỉ là phép đổi thang, chưa phải xác suất đã được hiệu chỉnh. Ngưỡng cao được chọn trên hai luồng tune; cấu hình mặc định dùng ngưỡng thấp bằng 0.5 lần ngưỡng cao, làm mượt 25 frame, nối khoảng trống ngắn hơn 0.8 giây rồi giữ khoảng dài ít nhất 0.6 giây.

Làm mượt dùng trung bình đặt giữa, với biên phản chiếu (`mode="reflect"`). Một đoạn phải có ít nhất một điểm đạt ngưỡng cao; hai đầu được mở tới nơi còn đạt ngưỡng thấp. Độ dài tối thiểu được kiểm tra sau khi nối đoạn. Điểm của sự kiện là đỉnh của đường điểm đã làm mượt trong khoảng đó.

Ví dụ chuyển điểm của một luồng thành file sự kiện, sau khi đã chọn `chosen_hi` trên tune và đã có mảng `frame_probs` phủ đủ luồng:

```python
from uwb_falltrack.modeling import validate_frame_scores
from uwb_falltrack.postprocess import events_from_probs
from uwb_falltrack.submission import Prediction, write_submission

scores = validate_frame_scores(frame_probs, stream.n_frames)
post = protocol["postprocess"]
events = events_from_probs(
    scores, hi=chosen_hi, lo_ratio=post["lo_ratio"],
    smooth=post["smooth_frames"], merge_gap_s=post["merge_gap_s"],
    min_len_s=post["min_len_s"], rate_hz=protocol["rate_hz"],
)
predictions = [Prediction(stream_id=stream.stream_id, **event) for event in events]
write_submission(predictions, Path("experiments/modeling/example/predictions.csv"))
```

`events_from_probs` trả `t_alarm=None` vì cách xử lý này chưa đo thời điểm phát cảnh báo trực tuyến. Khi ghi CSV, `write_submission` hiện thay giá trị đó bằng đầu đoạn để đúng giao diện; không dùng cột mặc định này để khẳng định độ trễ cảnh báo.

CNN xác minh từng đoạn có thể trả một điểm cho cả đoạn. Giữ đầu ra đó theo candidate và chấm toàn bộ pipeline bằng sự kiện, không tạo điểm từng frame giả để ép vào giao diện dense.

## 6. Bàn giao và phần còn tiếp tục

Phụ trách quy trình chung quản lý cấu hình chia luồng, helper trong `modeling.py`, cửa sổ, hậu xử lý, chương trình kiểm tra và hướng dẫn này. Thành viên phụ trách mô hình quản lý module mô hình, cấu hình riêng, cách chạy và kết quả của mình; dùng các giao diện chung thay vì tự sửa cách chia dữ liệu hoặc cách chấm.

Mỗi lượt cần lưu ID lượt; danh sách fit/tune/test; cấu hình và seed; thông tin thống kê chuẩn hóa; checkpoint đã chọn và tiêu chí chọn; dự đoán cùng trục thời gian gốc. Các bảng hoặc cache dẫn xuất phải phân biệt đúng lượt và cấu hình để tránh dùng nhầm kết quả.

Đầu ra sự kiện theo `submission.py` có các cột `stream_id,t_start,t_end,score,t_alarm`, thời gian tính bằng giây. Khi gộp đủ 13 lượt, kèm danh sách đầy đủ luồng đã chạy, kể cả luồng không có dự đoán. Dùng evaluator chính thức, giữ quy tắc bỏ qua ngã bị gắn cờ và báo cáo F1 sự kiện trung bình ở ba mức tIoU 0.1/0.3/0.5.

Gói bàn giao này chuẩn bị cấu hình và giao diện. Việc chạy mốc năng lượng đủ 13 lượt, chốt bảng đặc trưng SVM/LightGBM, huấn luyện mô hình và xây dựng chương trình so sánh đầy đủ là các phần cần tiếp tục; chưa có kết quả so sánh 13 lượt từ riêng gói này.

Kiểm tra các giao diện dùng chung bằng `python -m pytest tests -q`. Các bài kiểm tra nhỏ dùng dữ liệu giả để đối chiếu cách chia luồng, nhãn, thống kê chỉ từ fit, đệm cửa sổ, ghép điểm và biên sự kiện; chúng không thay cho một lần huấn luyện mô hình thực tế.

Năm luồng val để dành cho đợt đánh giá cuối; dữ liệu này đã được tham khảo nên không gọi là tập hoàn toàn chưa từng được quan sát. Chia theo luồng cũng chưa tách độc lập nguồn bản ghi sinh hoạt. Các xử lý nhìn dữ liệu phía sau, như nội suy hoặc làm mượt đặt giữa, cần được ghi rõ khi diễn giải khả năng cảnh báo thời gian thực.

Xem [kế hoạch phát triển mô hình](model_development_plan.md) để đối chiếu phần việc tiếp theo và tiêu chí phân tích lỗi.

Code đang làm trên nhánh `khanh/model-protocol`, mở PR vào `develop` để kiểm định. Các nhánh mô hình cập nhật phần dùng chung từ `develop` sau khi PR được duyệt và merge. Không commit/push trực tiếp vào `main` hoặc `develop`.

