# Sản phẩm: phiên âm podcast dài → phụ đề — kết quả (2026-10-27)

Thiết kế, quy tắc đo chốt trước và mục "Sửa đổi": `san_pham_podcast_quy_tac_2026-10-27.md`. Code `src/demo/longform.py`, tab
Gradio "Podcast dài → phụ đề" (`src/demo/app.py`). Số: `reports/results/longform_2026-10-27/` (`p1_p3.json`, `p2_speed.json`).
0 GPU, CPU local. Đo trên `val_unseen` với nhãn giả; clean-test không dùng.

## 1. Sản phẩm làm được gì

`python -m src.demo.longform transcribe <audio> --context-file <tiêu đề + mô tả>` (hoặc tab Gradio):
audio dài bất kỳ → cắt tại chỗ lặng thành đoạn 10–15 s → beam + LM của Bảng 3.4 (+ ngữ cảnh tiêu đề/mô tả tập, bổ sung A,
b = 2) → **SRT** (cue ≤ 6 s, ≤ 2 dòng × 42 ký tự), **TXT** có mốc thời gian theo đoạn, **JSON** từng từ (bắt đầu, kết thúc,
độ tin cậy), **HTML nghe-đọc** (bấm từ để nghe từ đó, từ đang phát được tô, từ kém chắc chắn nền đỏ đậm).

Kiểm: chữ ra trùng từng chữ `lm_hyp` (decoder đã khoá) 24/24 đoạn gốc; chạy thật chuỗi 17,8′ (tập Gojek, có ngữ cảnh) trong
41 s CPU (RTF 0,038); tab Gradio chạy thật (1,8′, đủ 4 file tải về).

## 2. P1 — tự cắt đoạn có hại không (38 chuỗi, 7 video, 3,01 h, 42.406 từ ref; Conformer relPE 40 ms, không ngữ cảnh)

| Cách cắt | WER | Số đoạn |
|---|---|---|
| Đoạn gốc của bộ dữ liệu (VAD của người làm nhãn) | 8,02% | 827 |
| Sản phẩm tự cắt tại chỗ lặng | 8,22% | 886 |

Hiệu **+0,20 điểm [+0,07; +0,37]** (bootstrap theo video, 10.000 lần) — CI không chứa 0 → **tự cắt kém hơn đoạn gốc**, mức
nhỏ (+2,5% tương đối); 6/7 video theo cùng chiều (riêng *Bao_gio…* −0,05 điểm). Theo video: 10,25 / 9,92 · 7,03 / 7,08 ·
5,98 / 5,40 · 7,39 / 7,13 · 8,91 / 8,85 · 10,41 / 10,23 · 8,79 / 8,44 (tự cắt / gốc, %).

**Đọc:** đoạn gốc là mốc "cắt lý tưởng" (VAD + nhãn giả làm trên chính các đoạn đó) nên phần thua là cái giá của việc không
có VAD tốt; suy luận: điểm năng lượng thấp nhất trong [10; 15] s không luôn là khoảng lặng thật (nói liền), cắt giữa từ làm
mất/đổi âm tiết ở biên. Không chỉnh luật cắt trên dữ liệu này rồi đo lại (quy tắc); cải tiến (cắt có chồng lấn, VAD) phải
đo trên tập khác.

## 3. P3 — độ tin cậy có báo được từ sai không (cùng output P1: 42.153 từ hyp, 6,2% sai so với nhãn giả)

| Độ đo độ tin cậy từ (gộp min trên khung của từ) | AUROC phát hiện từ sai |
|---|---|
| Entropy chuẩn hoá (1 − H/ln V; hướng Laptev & Ginsburg 2022) | **0,940** |
| Xác suất lớn nhất (max-prob) | 0,937 |

Hiệu entropy − max-prob **+0,003 [+0,002; +0,004]** (bootstrap theo video, 2.000 lần) → entropy tốt hơn, nhưng chênh rất
nhỏ; cả hai đều xếp từ sai xuống dưới rất tốt → **tô màu theo độ tin cậy có cơ sở**. Không thấy mức "tới 2×" của bài gốc
(bài đo trên Conformer-CTC và tiêu chí khác; ở đây cùng AUROC thì hai độ đo gần như ngang). Giới hạn: "sai" so với nhãn giả
(nhãn giả lệch 1,77% WER so với hiệu đính) → AUROC là ước lượng gần đúng.

## 4. P2 — tốc độ CPU (chuỗi 14,7′ *Bao_gio…seg026-091*; Intel Core thế hệ 7 "Family 6 Model 142", 2 luồng torch; 1 lần đo
sau làm ấm)

| Encoder 40 ms | Encoder (s) | Giải mã beam + LM (s) | Tổng (s) | RTF | 1 giờ audio ≈ |
|---|---|---|---|---|---|
| Conformer relPE | 23,8 | 14,6 | 38,4 | **0,044** | 2,6 phút |
| ConExtBiMamba | 44,3 | 14,7 | 59,0 | 0,067 | 4,0 phút |
| B1 Mamba | 79,8 | 16,8 | 96,7 | 0,109 | 6,6 phút |

Cắt đoạn < 0,1 s. **Đọc:** trên CPU cả ba đều nhanh hơn thời gian thực ≥ 9 lần → dùng được trên laptop không GPU. Conformer
relPE nhanh nhất (encoder nhanh hơn ConExt 1,9×, B1 3,4×), nhưng khối Mamba ở đây là bản tham chiếu thuần PyTorch
(`mamba_ref.py`, quét tuần tự), **không** phải kernel CPU tối ưu → chỉ kết luận cho cài đặt này, không suy ra "Mamba chậm
trên CPU" nói chung. Giải mã (LM Python) chiếm 15–17 s, ~40% thời gian của Conformer → chỗ tăng tốc tiếp là LM (KenLM C++).
Một lần đo, một máy: số mang tính chỉ dẫn.

## 5. Dùng trong khóa luận

- Ch4 (giải pháp/sản phẩm): sơ đồ quy trình + ảnh chụp HTML + bảng P1–P3; nói thẳng giá của tự cắt (+0,2 điểm) và vì sao
  mặc định Conformer relPE (nhanh nhất trên CPU trong cài đặt này), không phải vì WER (40 ms không phân biệt được).
- Trả lời "dùng thật được không" / "không có CUDA thì sao": 1 giờ podcast ≈ 2,6 phút trên laptop CPU 2 luồng (Conformer
  relPE), ≈ 4–7 phút với encoder Mamba bản tham chiếu. Thay câu "[chưa đo]" của khuyến nghị "không CUDA → Conformer PE".
