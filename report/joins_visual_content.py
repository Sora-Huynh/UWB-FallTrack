"""One explanation for steps 02-03: from the question about joins to what the signal looks like."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

JOIN_GROUPS = ["join_adl_adl", "join_adl_fall", "join_fall_adl", "join_fall_fall", "join_other"]


def _near_table(boundary: pd.DataFrame) -> tuple[list[list[int]], float, float, float]:
    near, det = boundary["pre_join"] <= 3, boundary["iou"] >= 0.3
    t = [[int((near & det).sum()), int((near & ~det).sum())], [int((~near & det).sum()), int((~near & ~det).sum())]]
    return t, t[0][0] / max(1, sum(t[0])), t[1][0] / max(1, sum(t[1])), float(fisher_exact(t).pvalue)


def _bin(boundary: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    return boundary[(boundary["pre_join"] > lo) & (boundary["pre_join"] <= hi)]


def make_sections(d: dict, figures: dict, *, number, label, step) -> list[dict]:
    n = number
    s = d["summary"]
    base = s["baseline"]
    b03 = base["by_theta"]["0.3"]
    ch = s["channels"]
    folds = d["folds"]
    fd, fe = folds[folds["channel"] == "diff"], folds[folds["channel"] == "ema1"]
    pooled = float((fd["frame_recall"] * fd["n_fall_frames"]).sum() / fd["n_fall_frames"].sum())
    ex = d["exceed_by_group"]
    exd = ex[ex["channel"] == "diff"].set_index("group")
    exe = ex[ex["channel"] == "ema1"].set_index("group")
    adl = [g for g in exd.index if g not in JOIN_GROUPS + ["fall", "fall_flagged", "pre_fall", "post_fall"]]
    adl_d = np.average(exd.loc[adl, "exceed"], weights=exd.loc[adl, "minutes"])
    adl_e = np.average(exe.loc[adl, "exceed"], weights=exe.loc[adl, "minutes"])
    jh = d["baseline_join_hits"].set_index("group")
    bd = d["baseline_join_hits_by_dataset"].set_index(["group", "fall_dataset"])["ti_le"]
    rates = d["baseline_group_rates"]
    la = d["baseline_alarms"]
    fa_a = la[la["status"] == "false_alarm"]
    fa_join = fa_a[fa_a["center_group"].isin(JOIN_GROUPS)]
    near_fall_share = base["fa_near_fall_join"]
    q10, q50, q90 = base["dist_join_q"]
    hits_by_ch = d["channel_join_hits"].set_index(["channel", "group"])["ti_le"]

    # hand example: unit background step through the team's own functions
    t = step["t"]
    peak_d, peak_e = float(step["diff"].max()), float(step["ema1"].max())
    after = (t > 0) & (step["ema1"] < peak_d)
    cross = float(t[after][0]) if after.any() else float("nan")

    bt = {"baseline": d["boundary_baseline"], "diff": d["boundary_diff"], "ema1": d["boundary_ema1"]}
    nt = {k: _near_table(v) for k, v in bt.items()}
    near = {"baseline": d["near_baseline"], "diff": d["near_diff"], "ema1": d["near_ema1"]}
    cnt = {k: v["outcome"].value_counts() for k, v in near.items()}
    n_near = len(near["diff"])
    e02, e23 = _bin(bt["ema1"], 0, 2), _bin(bt["ema1"], 2, 3)
    d02, d23, d35, d510 = (_bin(bt["diff"], a, b) for a, b in ((0, 2), (2, 3), (3, 5), (5, 10)))

    de = d["describe_events"]
    med = de.groupby("kind")[["duration_s", "spread_diff", "spread_ema", "ema_after_minus_before"]].median()
    per = de.groupby(["kind", "stream"])["spread_diff"].median().unstack()
    vx = d["visual_examples"]
    j0 = vx[vx["role"] == "join_example"].iloc[0]
    m0 = vx[vx["role"] == "motion_example"].iloc[0]

    sections = []
    sections.append({
        'title': '1. Từ bước 01 đến câu hỏi về chỗ nối',
        'paragraphs': [
            'Bước 01 cho thấy điểm chuyển động giữ được khoảng 90% frame ngã, nhưng khi ghép thành báo động thì phần lớn là báo nhầm, và một trong hai nhóm đóng góp nhiều báo nhầm nhất là vùng nối sinh hoạt–sinh hoạt. Câu hỏi của bước 02 là: chỗ nối giữa hai bản ghi có phải là một nguồn báo nhầm riêng không, loại nối nào nặng nhất, và cách loại nền nào nhạy với nó.',
            'Các luồng của cuộc thi không phải một lần ghi liên tục. Bộ sinh dữ liệu cắt đoạn từ nhiều bản ghi gốc rồi nối lại. Ở mỗi chỗ nối, phòng, vị trí đồ vật và cả người có thể đổi trong một khoảnh khắc. Một hệ thống thật trong nhà sẽ không gặp kiểu thay đổi này, nên nếu mô hình học được cách bắt chỗ nối thì điểm trên dữ liệu cuộc thi sẽ không phản ánh khả năng nhận ra ngã.',
            'Bước 03 trả lời câu hỏi tiếp theo: khi đã biết đoạn nào dễ bị báo nhầm, chúng trông khác cú ngã thật ở đâu trên đặc trưng 6 kênh, để gợi ý mô hình cần nhìn vào thông tin gì.',
            'Luồng phân tích. Bắt đầu bằng baseline của ban tổ chức vì nó không dùng nhãn để chọn tham số; sau đó so hai kênh loại nền của phần Tiền xử lý; tiếp theo xem chỗ nối gần cú ngã có làm lệch biên không; cuối cùng nhìn trực tiếp các đoạn tín hiệu. Mỗi kết quả quyết định câu hỏi ở bước kế tiếp.'
        ],
        'figures': [(figures['00_analysis_flow'], 'Đọc từ 1 đến 6: kế thừa kết quả bước 01, nêu câu hỏi về chỗ nối, kiểm tra trên baseline, so hai kênh nền, xem biên cú ngã rồi nhìn tận mắt.')]
    })
    sections.append({
        'title': '2. Dữ liệu, chỗ nối và cách đếm báo nhầm',
        'paragraphs': [
            f'Phạm vi. Chỉ dùng 13 luồng train, khoảng {n(s["hours"], 2)} giờ. Năm luồng validation không được mở ở bất kỳ bước nào và để dành cho đánh giá cuối. Các nhóm frame và chỗ nối lấy từ phần Gán nhóm cho từng frame (bước 00); chúng chỉ dùng để giải thích lỗi, không đưa vào điểm số.',
            f'Chỗ nối. Có {s["n_joins"]} chỗ nối trên 13 luồng. Tâm chỗ nối là giữa đoạn chuyển trộn giữa hai bản ghi; cửa sổ chỗ nối là ±1 giây quanh tâm. Theo loại bản ghi hai bên, có năm loại: sinh hoạt / sinh hoạt ({int(jh.loc["join_adl_adl", "so_cho_noi"])}), sinh hoạt / ngã ({int(jh.loc["join_adl_fall", "so_cho_noi"])}), ngã / sinh hoạt ({int(jh.loc["join_fall_adl", "so_cho_noi"])}), ngã / ngã ({int(jh.loc["join_fall_fall", "so_cho_noi"])}) và loại khác ({int(jh.loc["join_other", "so_cho_noi"])}). Các cửa sổ này chiếm {n(100 * s["join_time_share"], 1)}% thời gian ngoài cú ngã.',
            'Báo động. Giống bước 01: gom các frame có điểm ≥ ngưỡng, nối hai đợt cách nhau dưới 0,8 giây, rồi chỉ giữ khoảng dài ít nhất 0,6 giây.',
            'Báo nhầm theo chồng lấn. Để tìm nguồn gốc báo nhầm, một báo động được gọi là trúng nếu nó chồng lên một cú ngã hợp lệ dù chỉ một phần; được bỏ qua nếu chồng lên vùng ngã bị gắn cờ mở rộng 2 giây mỗi bên; còn lại là báo nhầm. Cách đếm này dễ dãi hơn bộ chấm chính thức (bộ chấm còn đòi tIoU và chỉ ghép một-một), nên số báo nhầm ở đây hơi ít hơn ở bước 01. F1 vẫn chỉ tính bằng bộ chấm của ban tổ chức.',
            'Ví dụ tính tay. Cú ngã thật từ giây 20 đến 22. Báo động từ 21 đến 23 chồng lên 1 giây nên là trúng theo chồng lấn; tIoU của nó là 1/3, nên ở mức 0,3 bộ chấm chính thức cũng tính đúng. Báo động từ 21,8 đến 25 vẫn trúng theo chồng lấn, nhưng tIoU chỉ 0,2/5 = 0,04, bộ chấm sẽ tính là báo nhầm. Đó là lý do hai cách đếm cho số khác nhau một chút.',
        ]
    })
    sections.append({
        'title': '3. Vì sao chỗ nối có thể tạo báo động?',
        'paragraphs': [
            'Ở chỗ nối, nền tĩnh của phòng (tường, đồ đạc) đổi từ giá trị của bản ghi trước sang giá trị của bản ghi sau. Gọi phần thay đổi đó là Δ: một vectơ gồm 3 × 368 số. Hai cách loại nền của phần Tiền xử lý phản ứng với Δ rất khác nhau.',
            'Hiệu frame lấy frame sau trừ frame trước. Δ chỉ xuất hiện ở đúng một frame, nên năng lượng là ‖Δ‖² trong 1 frame; sau khi làm mượt 25 frame, đỉnh chỉ còn ‖Δ‖²/25 và kéo dài 0,5 giây. EMA trừ một nền được cập nhật chậm, nên ngay sau chỗ nối phần dư bằng gần trọn Δ, rồi giảm dần theo hệ số α = e^(−1/50) ≈ 0,980 mỗi frame. Năng lượng giảm theo α² mỗi frame, tức e^(−2t/τ) theo thời gian.',
            f'Ví dụ tính tay, với ‖Δ‖² = 1 và τ = 1 giây, chạy đúng các hàm frame_difference và remove_background_ema của nhóm trên một bước nhảy đơn vị. Đỉnh của hiệu frame sau làm mượt là {n(peak_d, 3)}, đúng 1/25. Đỉnh của EMA sau làm mượt là {n(peak_e, 3)}, lớn hơn khoảng {n(peak_e / peak_d, 0)} lần. Sau 1 giây, năng lượng EMA còn e^(−2) ≈ 0,135 so với ngay sau chỗ nối; phải đến khoảng {n(cross, 2)} giây sau chỗ nối nó mới tụt xuống dưới đỉnh của hiệu frame. Đây là số minh họa từ một tín hiệu tự tạo, không phải đoạn đo thật.',
            'Hệ quả cần kiểm tra. Nếu một bước nhảy nền đủ lớn, EMA sẽ vượt ngưỡng ngay sau chỗ nối và tạo một báo động ngắn khoảng vài phần mười đến một giây; hiệu frame thì gần như không. Nếu ngay sau chỗ nối có cú ngã, đuôi EMA có thể nối liền với cú ngã thành một báo động dài. Các mục sau kiểm tra từng hệ quả này trên dữ liệu.'
        ],
        'figures': [(figures['01_step_response'], 'Trục dọc dùng thang log. Đường xanh là hiệu frame: một bậc thấp, rộng 0,5 giây. Đường cam là EMA: đỉnh cao hơn nhiều lần rồi giảm dần như đường thẳng trên thang log, đặc trưng của hàm mũ.')]
    })
    top = rates[rates["bao_dong_nham"] > 0].head(6)
    top_rows = [[label(g), n(r["phut"], 1), str(int(r["bao_dong_nham"])), n(r["moi_gio_cua_nhom"], 1)] for g, r in top.iterrows()]
    sections.append({
        'title': '4. Báo nhầm của baseline dồn vào chỗ nối',
        'paragraphs': [
            f'Lựa chọn. Baseline của ban tổ chức tính năng lượng sau EMA τ = 3 giây và đặt ngưỡng ở phân vị 98 của chính từng luồng. Nó không chọn tham số nào bằng nhãn, nên dùng làm phép thử khách quan cho câu hỏi về chỗ nối. Trên 13 luồng train, bộ chấm chính thức cho F1 trung bình {n(base["f1_mean"], 3)}; ở tIoU 0,3 tìm đúng {b03["tp"]} cú ngã, bỏ sót {b03["fn"]} và có {b03["fp"]} báo nhầm, khoảng {n(b03["false_alarms_per_hour"], 1)} báo nhầm mỗi giờ.',
            f'Bằng chứng chính. Trong {len(fa_a)} báo nhầm theo chồng lấn, {len(fa_join)} báo nhầm, tức {n(100 * base["fa_in_join"], 1)}%, có tâm nằm trong cửa sổ chỗ nối, trong khi các cửa sổ này chỉ chiếm {n(100 * s["join_time_share"], 1)}% thời gian ngoài cú ngã. Riêng ba loại nối giáp bản ghi té ngã chiếm {n(100 * near_fall_share, 1)}% báo nhầm.',
            'Cách đọc hình. Mỗi thanh là một cách loại nền; vạch đỏ là phần thời gian thuộc cửa sổ chỗ nối. Nếu chỗ nối không có gì đặc biệt, báo nhầm rơi vào đó theo đúng tỉ lệ thời gian và thanh sẽ dừng gần vạch đỏ. Thanh của baseline dài gấp khoảng năm lần vạch đỏ.',
            f'Vị trí và độ dài. {n(100 * (fa_join["dist_join"] > 0).mean(), 0)}% báo nhầm ở chỗ nối nằm sau tâm chỗ nối; tâm báo động cách tâm chỗ nối {n(q10, 2)} / {n(q50, 2)} / {n(q90, 2)} giây (phân vị 10 / 50 / 90), và báo động dài trung vị {n((fa_join["t_end"] - fa_join["t_start"]).median(), 2)} giây. Đúng như ví dụ ở mục 3: một bộ lọc nhân quả phản ứng ngay sau bước nhảy nền rồi tắt dần.',
            'Thời lượng cũng ảnh hưởng số đếm, nên bảng dưới chia số báo nhầm cho số giờ của chính nhóm (như bước 01). Các loại nối giáp bản ghi té ngã có vài trăm báo nhầm mỗi giờ của nhóm, gấp nhiều lần nhóm sinh hoạt cao nhất; nối sinh hoạt / sinh hoạt thì ngang sinh hoạt.'
        ],
        'tables': [(['Nhóm ở tâm báo nhầm (baseline)', 'Phút', 'Số báo nhầm', 'Báo nhầm / giờ của nhóm'], top_rows)],
        'figures': [(figures['02_false_alarm_share'], 'So độ dài mỗi thanh với vạch đỏ. Baseline và EMA τ = 1 s có phần lớn báo nhầm ở chỗ nối; hiệu frame gần đúng tỉ lệ thời gian.')]
    })
    sections.append({
        'title': '5. Loại nối nào hay bị báo nhầm?',
        'paragraphs': [
            'Cách làm. Với mỗi chỗ nối, xem cửa sổ ±1 giây của nó có bị ít nhất một báo nhầm chạm vào không, rồi tính tỉ lệ theo loại nối. Sai số chuẩn của một tỉ lệ p trên n chỗ nối là √(p(1−p)/n); ví dụ p = 0,25 với n = 290 cho sai số chuẩn khoảng 0,025, tức khoảng 2,5 điểm phần trăm.',
            f'Bằng chứng. Nối ngã / ngã bị báo nhầm ở {n(100 * jh.loc["join_fall_fall", "ti_le"], 1)}% chỗ nối, ngã / sinh hoạt {n(100 * jh.loc["join_fall_adl", "ti_le"], 1)}%, sinh hoạt / ngã {n(100 * jh.loc["join_adl_fall", "ti_le"], 1)}%, còn sinh hoạt / sinh hoạt chỉ {n(100 * jh.loc["join_adl_adl", "ti_le"], 1)}% ({int(jh.loc["join_adl_adl", "bi_bao_nham"])}/{int(jh.loc["join_adl_adl", "so_cho_noi"])}). Khoảng cách lớn hơn nhiều lần sai số chuẩn.',
            f'Theo bộ dữ liệu ngã. Với nối giữa sinh hoạt và ngã, Dataset 1 nặng nhất ({n(100 * bd[("join_adl_fall", "Dataset 1")], 0)}% và {n(100 * bd[("join_fall_adl", "Dataset 1")], 0)}%), Dataset 2 ở giữa, Dataset 3 gần như không bị ({n(100 * bd[("join_adl_fall", "Dataset 3")], 0)}% và {n(100 * bd[("join_fall_adl", "Dataset 3")], 0)}%).',
            'Hàm ý. Báo nhầm phụ thuộc độ lớn của bước nhảy nền: hai bản ghi sinh hoạt được ghi trong cùng căn hộ nên nền gần giống nhau; bản ghi té ngã, nhất là Dataset 1, được ghi trong bối cảnh khác nên nền nhảy mạnh. Vì vậy câu hỏi đúng không phải là có chỗ nối hay không, mà là nền hai bên khác nhau bao nhiêu và kênh loại nền có nhạy với khác biệt đó không.'
        ],
        'figures': [(figures['03_baseline_join_types'], 'Bên trái: tỉ lệ chỗ nối bị báo nhầm theo loại, số ghi bên cạnh là số chỗ bị chạm trên tổng số chỗ nối. Bên phải: hai loại nối giữa sinh hoạt (SH) và ngã, tách theo bộ dữ liệu ngã.')]
    })
    ch_rows = []
    for g in ["fall"] + JOIN_GROUPS + ["pre_fall", "post_fall"]:
        ch_rows.append([label(g), n(100 * exd.loc[g, "exceed"], 1) + "%", n(100 * exe.loc[g, "exceed"], 1) + "%"])
    ch_rows.append(["Sinh hoạt (trung bình theo thời lượng)", n(100 * adl_d, 1) + "%", n(100 * adl_e, 1) + "%"])
    sections.append({
        'title': '6. Hai kênh nền: hiệu frame và EMA τ = 1 giây',
        'paragraphs': [
            f'Lựa chọn ngưỡng. Mỗi kênh có thang điểm riêng nên cần ngưỡng riêng. Dùng đúng quy tắc của bước 01: với mỗi luồng, chọn ngưỡng trên 12 luồng còn lại sao cho ít nhất 90% frame ngã hợp lệ của chúng vượt ngưỡng (phân vị 10% kiểu lower), rồi mới áp dụng cho luồng đó. Với kênh hiệu frame, điểm và ngưỡng khớp với bước 01 tới sai số làm tròn. Ngưỡng hiệu frame nằm từ {n(fd["threshold"].min() * 1e6, 2)} đến {n(fd["threshold"].max() * 1e6, 2)} phần triệu; trên luồng bị bỏ ra, trung bình {n(100 * fd["frame_recall"].mean(), 1)}% frame ngã vượt ngưỡng (thấp nhất {n(100 * fd["frame_recall"].min(), 1)}%). Kênh EMA: {n(fe["threshold"].min() * 1e6, 1)} đến {n(fe["threshold"].max() * 1e6, 1)} phần triệu, trung bình {n(100 * fe["frame_recall"].mean(), 1)}%.',
            f'Bằng chứng theo frame. Kênh EMA vượt ngưỡng ở {n(100 * exe.loc[JOIN_GROUPS, "exceed"].min(), 0)}–{n(100 * exe.loc[JOIN_GROUPS, "exceed"].max(), 0)}% frame trong cửa sổ chỗ nối, khoảng ba lần mức sinh hoạt ({n(100 * adl_e, 1)}%), kể cả nối sinh hoạt / sinh hoạt ({n(100 * exe.loc["join_adl_adl", "exceed"], 1)}%), loại gần như không gây báo động ở baseline. Kênh hiệu frame ở bốn loại nối chính chỉ {n(100 * exd.loc[JOIN_GROUPS[:4], "exceed"].min(), 1)}–{n(100 * exd.loc[JOIN_GROUPS[:4], "exceed"].max(), 1)}%, ngang sinh hoạt ({n(100 * adl_d, 1)}%).',
            f'Bằng chứng theo báo động. Với ngưỡng giữ 90% frame ngã, cả hai kênh báo nhiều: hiệu frame {ch["diff"]["fa"]} báo nhầm ({n(ch["diff"]["fa_per_hour"], 1)}/giờ), EMA {ch["ema1"]["fa"]} ({n(ch["ema1"]["fa_per_hour"], 1)}/giờ). Nhưng {n(100 * ch["ema1"]["fa_in_join"], 1)}% báo nhầm của EMA nằm ở chỗ nối, còn của hiệu frame là {n(100 * ch["diff"]["fa_in_join"], 1)}%, gần đúng tỉ lệ thời gian {n(100 * s["join_time_share"], 1)}%. Với kênh EMA, {n(100 * hits_by_ch[("ema1", "join_adl_adl")], 0)}% chỗ nối sinh hoạt / sinh hoạt bị báo nhầm chạm vào; với hiệu frame là {n(100 * hits_by_ch[("diff", "join_adl_adl")], 0)}%.',
            'Khác với baseline, ở hai kênh này loại nối giáp bản ghi té ngã không nặng hơn nối sinh hoạt / sinh hoạt. Ngưỡng giữ 90% frame ngã thấp hơn nhiều so với phân vị 98 của baseline, nên EMA vượt ngưỡng ở hầu hết chỗ nối, không phân biệt bước nhảy lớn hay nhỏ.',
            'Hàm ý. Kết quả khớp với ví dụ tính tay ở mục 3: kênh EMA nhìn thấy bước nhảy nền gần như nguyên vẹn, kênh hiệu frame chỉ thấy khoảng một phần hai mươi lăm trong nửa giây.'
        ],
        'tables': [(['Nhóm', 'Hiệu frame vượt ngưỡng', 'EMA τ = 1 s vượt ngưỡng'], ch_rows)],
        'figures': [(figures['04_exceed_two_channels'], 'Mỗi hàng là một nhóm; thanh xanh là hiệu frame, thanh cam là EMA. Ở năm hàng chỗ nối, thanh cam dài gấp khoảng ba lần hàng sinh hoạt cuối cùng; thanh xanh thì gần bằng.')]
    })
    sections.append({
        'title': '7. Chỗ nối ngay trước cú ngã có làm lệch biên không?',
        'paragraphs': [
            'Cách làm. Với mỗi cú ngã hợp lệ, đo khoảng cách từ tâm chỗ nối gần nhất phía trước tới lúc bắt đầu ngã. Lấy báo động có tIoU lớn nhất với cú ngã; sai số biên đầu là lúc báo động bắt đầu trừ lúc ngã bắt đầu (âm là báo sớm). So tỉ lệ cú ngã khớp tIoU ≥ 0,3 giữa nhóm có chỗ nối ≤ 3 giây phía trước và nhóm còn lại bằng kiểm định chính xác Fisher trên bảng 2 × 2.',
            f'Kênh EMA bị kéo. Khi chỗ nối ≤ 2 giây trước cú ngã, {n(100 * e02["covers_join"].mean(), 0)}% báo động khớp nhất chạm luôn cửa sổ chỗ nối, biên đầu sớm trung vị {n(-e02["start_err"].median(), 2)} giây, và chỉ {n(100 * (e02["iou"] >= .3).mean(), 0)}% cú ngã đạt tIoU ≥ 0,3. Ở 2–3 giây: {n(100 * e23["covers_join"].mean(), 0)}% bị kéo, sớm {n(-e23["start_err"].median(), 2)} giây. Tỉ lệ khớp khi gần là {n(100 * nt["ema1"][1], 0)}% so với {n(100 * nt["ema1"][2], 0)}% khi xa (Fisher p = {n(nt["ema1"][3], 3)}). Trong {n_near} cú ngã có chỗ nối ≤ 3 giây phía trước, {int(cnt["ema1"].get("gop", 0))} cú bị gộp với chỗ nối thành một báo động.',
            f'Kênh hiệu frame không bị kéo. Khi chỗ nối gần, tỉ lệ khớp lại cao hơn: {n(100 * (d02["iou"] >= .3).mean(), 0)}% ở 0–2 giây và {n(100 * (d23["iou"] >= .3).mean(), 0)}% ở 2–3 giây, so với {n(100 * nt["diff"][2], 0)}% khi xa (Fisher p = {n(nt["diff"][3], 4)}). Biên đầu sớm dần khi chỗ nối xa ra: trung vị {n(d02["start_err"].median(), 2)} → {n(d23["start_err"].median(), 2)} → {n(d35["start_err"].median(), 2)} → {n(d510["start_err"].median(), 2)} giây.',
            'Giải thích. Với hiệu frame, biên đầu bị kéo sớm bởi chuyển động trước khi ngã trong chính bản ghi té ngã (đi lại, cúi người), không phải bởi chỗ nối. Khi chỗ nối ở ngay trước, bản ghi té ngã bắt đầu sát cú ngã nên phần chuyển động trước bị cắt ngắn, báo động bắt đầu gần nhãn hơn. Nhóm 0–2 giây không có cú ngã nào của Dataset 3, nên một phần chênh lệch cũng có thể do bộ dữ liệu.',
            f'Với baseline, độ phủ thấp ở mọi khoảng cách ({n(100 * nt["baseline"][1], 0)}% khi gần, {n(100 * nt["baseline"][2], 0)}% khi xa, p = {n(nt["baseline"][3], 2)}); trong các cú ngã có chỗ nối ngay trước, {int(cnt["baseline"].get("khong_bao", 0))} cú không được báo ở đâu và {int(cnt["baseline"].get("chi_cho_noi", 0))} cú chỉ được báo ở chỗ nối. Baseline thường báo ở chỗ nối thay cho cú ngã ngay sau đó.'
        ],
        'figures': [(figures['05_boundaries_near_joins'], 'Hai ô trái: trục ngang là khoảng cách từ chỗ nối tới lúc bắt đầu ngã. Đường cam (EMA) báo sớm khoảng 2–3 giây khi chỗ nối gần; đường xanh (hiệu frame) gần 0 khi chỗ nối gần và sớm dần khi chỗ nối xa. Ô phải: kết cục của các cú ngã có chỗ nối ≤ 3 giây phía trước; màu đỏ là báo động gộp chỗ nối với cú ngã.')]
    })
    order = ["fall"] + [g for g in de["kind"].value_counts().index if g != "fall"][:8]
    desc_rows = [[label(k), n(med.loc[k, "duration_s"], 2), n(med.loc[k, "spread_diff"], 1),
                  f'{n(per.loc[k].min(), 1)}–{n(per.loc[k].max(), 1)}', n(med.loc[k, "ema_after_minus_before"], 2)]
                 for k in order]
    sections.append({
        'title': '8. Nhìn tận mắt: chỗ nối, sinh hoạt và cú ngã khác nhau ở đâu?',
        'paragraphs': [
            'Đặc trưng dùng ở đây là đầu ra của phần Tiền xử lý: 6 kênh (hiệu frame và EMA cho 3 radar), 88 range bin, đã chuẩn hoá bằng thống kê train. Trên heatmap, trục ngang là thời gian, trục dọc là range bin (gần radar ở dưới), màu đậm là giá trị lớn.',
            f'Một chỗ nối thuần tuý. Trong {j0["stream"]}, ở khoảng {n(j0["t_start"], 1)} giây, kênh EMA có một khối sọc dọc sáng gần khắp 88 bin rồi mờ dần trong khoảng 3 giây; kênh hiệu frame tại đó chỉ có một vạch mảnh. Đoạn trắng ngay sau vạch là các frame lặp đã được nội suy, nên chỗ nối này còn trùng với một đoạn mất dữ liệu. Chuyển động thật gần đó ({n(m0["t_start"], 1)} giây) làm sáng cả hai kênh quanh vài chục bin.',
            'Cách đọc hình nhiều cột. Mỗi cột là một đoạn, chỉ vẽ kênh hiệu frame của radar 1; vạch cam là biên báo động. Bốn cột đầu là cú ngã thật được báo đúng, các cột sau là báo nhầm có điểm cao nhất của những nhóm sinh hoạt hay bị nhầm nhất và của nhóm sau ngã.',
            'Điều thấy trên hình. Cú ngã là một bước dịch ngắn: vệt chuyển động trượt về vài bin gần hơn trong khoảng 1 giây rồi tắt vì người đã nằm. Đi bộ tạo đường chéo hình chữ V qua gần hết dải bin trong khoảng 15 giây; mang giày là một vệt cong đi chậm; dọn dẹp và mặc áo khoác sáng dày nhiều giây liền. Báo động trên cú ngã thật dài hơn nhãn vì gồm cả chuyển động trước khi ngã.',
            'Ba đại lượng. Để kiểm tra trên mọi đoạn chứ không chỉ vài ví dụ, mỗi cú ngã (theo biên nhãn) và mỗi báo nhầm của kênh hiệu frame (theo biên báo động) được tóm bằng: thời lượng; độ trải, tức số range bin có giá trị chuẩn hoá lớn hơn 1, trung bình theo frame, lấy radar lớn nhất; và mức EMA trung bình 2 giây sau trừ 2 giây trước.',
            'Ví dụ tính tay cho độ trải. Một đoạn 3 frame có số bin sáng lần lượt 40, 50, 60 ở radar 0 và 10, 10, 10 ở hai radar còn lại. Trung bình theo frame là 50 ở radar 0 và 10 ở radar khác; lấy lớn nhất được độ trải 50 trên 88 bin.',
            f'Bằng chứng. Độ trải của kênh hiệu frame tách cú ngã tốt nhất: trung vị {n(med.loc["fall", "spread_diff"], 1)} bin so với {n(med.loc[order[1:], "spread_diff"].min(), 1)}–{n(med.loc[order[1:], "spread_diff"].max(), 1)} ở các nhóm báo nhầm. Nhưng theo từng luồng có chồng lấn: trung vị của cú ngã ở luồng thấp nhất là {n(per.loc["fall"].min(), 1)}, trong khi mặc áo khoác, đi bộ và dọn dẹp ở luồng cao nhất lên {n(per.loc[["Enfiler_une_veste", "Marcher", "Faire_menage"]].max(axis=1).min(), 1)}–{n(per.loc[["Enfiler_une_veste", "Marcher", "Faire_menage"]].max(axis=1).max(), 1)}.',
            f'Một kỳ vọng sai. Chúng tôi đoán EMA sau trừ trước sẽ dương ở cú ngã vì người nằm yên ở chỗ mới, nhưng trung vị là {n(med.loc["fall", "ema_after_minus_before"], 2)}. Hai giây trước cú ngã thường có chỗ nối hoặc chuyển động nên EMA đang cao sẵn. Đại lượng này lấy trung bình trên mọi bin nên không bắt được dải ngang mới ở vài bin thấy trên hình. Ngoài ra cú ngã dùng biên nhãn còn báo nhầm dùng biên báo động, nên đây chưa phải cùng một phép đo.'
        ],
        'tables': [(['Nhóm', 'Thời lượng (s)', 'Độ trải hiệu frame', 'Theo luồng', 'EMA sau − trước'], desc_rows)],
        'figures': [
            (figures['06_join_vs_motion'], 'Trên: hiệu frame; dưới: EMA τ = 1 s, cùng radar 2 và cùng 30 giây. Vạch cam ở mép trên đánh dấu chỗ nối, vạch đỏ đánh dấu đợt chuyển động. Ở chỗ nối, khối sáng chỉ xuất hiện ở hình dưới.'),
            (figures['07_falls_vs_confusers'], 'Bốn cột đầu là cú ngã thật, các cột sau là báo nhầm của sinh hoạt và của nhóm sau ngã. So hình dạng vệt sáng: cú ngã là một bước dịch ngắn rồi tắt; sinh hoạt là chuyển động kéo dài.'),
            (figures['08_descriptor_boxplots'], 'Hàng đầu (màu cam) là cú ngã hợp lệ, các hàng sau là báo nhầm theo nhóm. Hộp là 50% giá trị ở giữa; vạch trong hộp là trung vị. Độ trải hiệu frame của cú ngã nằm cao nhất nhưng vẫn chồng với mặc áo khoác và đi bộ.')
        ]
    })
    sections.append({
        'title': '9. Kết quả này giúp gì cho các phần tiếp theo?',
        'paragraphs': [
            f'Chuỗi bằng chứng. Với baseline, chỗ nối là nguồn báo nhầm chính ({n(100 * base["fa_in_join"], 1)}% báo nhầm trong {n(100 * s["join_time_share"], 1)}% thời gian), chủ yếu chỗ nối giáp bản ghi té ngã. Nguyên nhân là kênh EMA: nó vượt ngưỡng ở hầu hết chỗ nối và, khi chỗ nối ngay trước cú ngã, gộp hai thứ thành một báo động bắt đầu sớm 2–3 giây. Kênh hiệu frame gần như không bị chỗ nối ảnh hưởng.',
            'Đề xuất. Nếu điểm chính dựa trên hiệu frame thì không cần xử lý riêng chỗ nối. Nếu dùng EMA hoặc baseline, cần một trong ba cách: đặt lại trạng thái EMA khi phát hiện bước nhảy nền; cho mô hình thêm đặc trưng có bước nhảy nền tính từ chính tín hiệu (không dùng streams_composition.csv); hoặc chỉ dùng EMA làm kênh phụ, không dùng để đặt biên.',
            'Cho mô hình. Cú ngã khác sinh hoạt ở hình dạng theo range và thời gian, không chỉ ở tổng năng lượng. Nên giữ chiều range (ví dụ mạng tích chập 2 chiều trên thời gian × range), cho mô hình nhìn ít nhất 5 giây mỗi bên, và ở hậu xử lý tách phần chuyển động trước ngã ra khỏi cú ngã.',
            'Cho đánh giá. Mức tách thay đổi theo luồng, nên mọi so sánh về sau tiếp tục dùng kiểm tra chéo bỏ ra một luồng trên train, và báo cả mức dao động giữa các luồng.',
            'Giới hạn. Chỉ có 13 luồng train; các bản ghi sinh hoạt được dùng lại giữa nhiều luồng (xem bước 01), nên đây là kiểm chứng nội bộ, chưa phải đánh giá trên người hoặc bản ghi mới. Biên nhãn cú ngã có sai số khoảng ±0,5–1 giây. Báo nhầm ở đây đếm theo chồng lấn. Ngưỡng của bước 02 tính lại theo đúng quy tắc của bước 01; khi bước 01 vào develop, nên nạp trực tiếp ngưỡng của bước 01 rồi chạy lại hai notebook.'
        ]
    })
    sections.append({
        'title': 'Công thức để đối chiếu với code', 'appendix': True,
        'paragraphs': [
            'x_t là frame sau nội suy frame lặp, gồm 3 × 368 giá trị; α = e^(−1/(50τ)). Hiệu frame và phần dư EMA được tính như trong preprocess.py. Năng lượng E_t cộng bình phương trên mọi radar và giá trị (với kênh EMA thay d_t bằng y_t); điểm s_t là trung bình 25 frame.',
            'Với một bước nhảy nền Δ tại frame 0 và nền trước đó ổn định, phần dư EMA ở frame k ≥ 0 bằng α^(k+1)Δ, nên năng lượng giảm theo α^(2(k+1)). Hiệu frame chỉ khác 0 ở frame 0. Hai công thức cuối là sai số chuẩn của một tỉ lệ và tIoU của bộ chấm.'
        ],
        'equations': [
            ('', r'd_t=x_t-x_{t-1},\qquad b_t=\alpha b_{t-1}+(1-\alpha)x_t,\qquad y_t=x_t-b_t'),
            ('', r'E_t=\Vert d_t\Vert^2,\qquad s_t=\frac{1}{25}\sum_{u=-12}^{12}E_{t+u}'),
            ('', r'\Vert y_k\Vert^2=\alpha^{2(k+1)}\Vert\Delta\Vert^2\approx e^{-2k/(50\tau)}\Vert\Delta\Vert^2'),
            ('', r'\mathrm{SE}(\hat p)=\sqrt{\hat p(1-\hat p)/n},\qquad \mathrm{tIoU}=\frac{|A\cap B|}{|A\cup B|}')
        ]
    })
    checks = [
        ('Có dùng luồng validation không?',
         'Mọi bảng đầu vào đều được kiểm tra chỉ chứa 13 mã train_00 đến train_12; notebook gọi frame_groups và joins với allow_validation mặc định là False.',
         'Không có mã luồng nào ngoài 13 luồng train.',
         'Script dừng với lỗi nếu gặp luồng khác; báo cáo này được tạo thành công nên đầu vào chỉ có 13 luồng train.'),
        ('Ngưỡng có dùng nhầm luồng đang đo không, và có khớp quy tắc bước 01 không?',
         'Hàm loso_thresholds bỏ luồng đang đo khỏi tập chọn ngưỡng; threshold_for_recall dùng phân vị 0,1 kiểu lower. Kiểm thử tests/test_analysis_joins.py dựng một luồng có điểm rất lớn và kiểm tra nó không ảnh hưởng ngưỡng của chính nó.',
         'Ngưỡng của mỗi luồng chỉ phụ thuộc 12 luồng còn lại; với điểm 1…11 ngưỡng phải là 2.',
         f'Các kiểm thử đều qua. Điểm hiệu frame tính bằng hai cách (của bước 01 và của notebook 02) chỉ khác nhau từ khoảng chữ số có nghĩa thứ 15 (sai số làm tròn của phép cộng). Gộp 13 luồng, {n(100 * pooled, 2)}% trong {n(fd["n_fall_frames"].sum(), 0)} frame ngã hợp lệ vượt ngưỡng của lượt mình, ngưỡng nằm từ {n(fd["threshold"].min(), 9)} đến {n(fd["threshold"].max(), 9)}; các con số này trùng với báo cáo bước 01.'),
        ('Quy tắc tạo báo động có đúng không?',
         'Kiểm thử với chuỗi tự tạo: hai đợt cách nhau 0,3 giây phải được gộp; cách đúng 0,8 giây thì không; đợt dài 0,58 giây bị bỏ, 0,6 giây được giữ.',
         'Giống quy tắc của bước 01: gộp khi khoảng trống dưới 40 frame, giữ khi dài từ 30 frame.',
         'Các kiểm thử đều qua.'),
        ('Số liệu trong báo cáo có khớp notebook không?',
         'Mọi con số trong báo cáo được đọc từ các bảng mà ô cuối của notebook 02 và 03 ghi ra, không gõ tay.',
         'Chạy lại notebook rồi chạy lại script thì báo cáo cập nhật theo.',
         f'Ví dụ: {base["status"].get("false_alarm", 0)} báo nhầm của baseline theo chồng lấn và {s["n_joins"]} chỗ nối đều lấy từ summary.json.')
    ]
    sections.append({'title': 'Các phép kiểm tra lại số liệu', 'checks': checks})
    fold_rows = []
    for sid in sorted(fd["stream_id"]):
        a, b = fd[fd["stream_id"] == sid].iloc[0], fe[fe["stream_id"] == sid].iloc[0]
        fold_rows.append([sid, n(a["threshold"] * 1e6, 3), n(100 * a["frame_recall"], 1), n(b["threshold"] * 1e6, 2),
                          n(100 * b["frame_recall"], 1)])
    sections.append({
        'title': 'Ngưỡng của từng luồng',
        'paragraphs': ['Ngưỡng ghi theo đơn vị một phần triệu. Phần trăm là frame ngã hợp lệ vượt ngưỡng trên chính luồng bị bỏ ra khi chọn ngưỡng.'],
        'tables': [(['Luồng', 'Ngưỡng hiệu frame', '% frame ngã', 'Ngưỡng EMA', '% frame ngã'], fold_rows)]
    })
    return sections
