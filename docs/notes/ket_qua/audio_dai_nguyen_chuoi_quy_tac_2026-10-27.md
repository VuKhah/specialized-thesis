# WER khi encoder xử lý audio dài nguyên chuỗi (không cắt) — quy tắc chốt TRƯỚC khi chạy (2026-10-27)

Bối cảnh: việc treo "(1) WER audio dài" (`docs/notes/review/danh_gia_bo_sung_2026-10-26.md` mục 4). RQ2 đã đo tốc độ/bộ
nhớ theo độ dài, **chưa** đo độ chính xác khi encoder nhận cả chuỗi dài; mô hình chỉ train trên đoạn 10–15 s. Người dùng
27/10 khuya: "chạy việc 1", hạn dừng 31/10 (quá hạn → báo phần đã có). 0 GPU, CPU local, không train, không đổi checkpoint.
Sửa đổi phát sinh ghi mục cuối, kèm thời điểm, trước khi in số.

## 1. Câu hỏi

Khi đưa cho encoder một cửa sổ audio dài L (ghép các đoạn liên tiếp) thay vì từng đoạn 10–15 s, WER thay đổi thế nào
theo L, và mức thay đổi có khác giữa Mamba (B1, ConExtBiMamba — tuyến tính theo độ dài) và Conformer relPE (attention
toàn cục) không? Tài liệu: Miyazaki 2024 (Conformer suy giảm > 25 s, Mamba đỡ hơn), Alabi 2026 (cả hai suy giảm ở 60–240 s),
DeciMamba ICLR 2025 (Mamba ngoại suy kém ngoài độ dài train).

## 2. Thiết kế

- **Dữ liệu:** 38 chuỗi `data/processed/longform/chains.json` (val_unseen, đoạn `_seg` liền nhau, 7 video, 3,01 h, dài
  nhất 17,8′), tham chiếu = nhãn giả. Clean-test không dùng.
- **Cửa sổ:** trong mỗi chuỗi, gom các đoạn gốc liên tiếp theo thứ tự, mở cửa sổ mới khi thêm đoạn kế sẽ vượt L:
  `seg` (mỗi đoạn một cửa sổ — mốc so sánh), `L1` (≤ 60 s), `L5` (≤ 300 s), `all` (cả chuỗi). Cửa sổ chỉ gồm đoạn nguyên
  nên tham chiếu ghép khớp đúng.
- **Mô hình:** 9 checkpoint 40 ms ep37 (B1, ConExtBiMamba, Conformer relPE × seed 42/43/44), `checkpoints/final/`. CPU fp32;
  Mamba qua `mamba_ref.py`.
- **Giải mã: greedy CTC** (cô lập tác dụng của encoder; LM không đổi theo L). Không cắt, không chồng lấn trong cửa sổ.
- **Giới hạn bộ nhớ Conformer:** attention toàn cục O(T²) → chỉ chạy cửa sổ có T ≤ 9.000 khung 40 ms (6 phút); vượt → ghi
  `skip_mem`, không chạy (máy 16 GB). Mamba chạy mọi cửa sổ. Đo thời gian và RAM đỉnh mỗi cửa sổ (mô tả).
- **Chấm:** như P1 sản phẩm (`ref_tokens`/`hyp_tokens`, `canon_tone`, `alt_spellings`, bỏ từ đệm), cộng lỗi/từ theo video.

## 3. Thống kê và cách đọc

- **Chính:** với mỗi encoder và L ∈ {L1, L5, all}: ΔWER(L) = WER(L) − WER(seg) trên cùng tập đoạn (Conformer: chỉ đoạn
  thuộc cửa sổ chạy được, cả hai vế). CI 95% bootstrap theo video (có hoàn lại, 10.000 lần, seed 42), seed ghép cặp (cùng
  checkpoint hai vế). CI không chứa 0 → "tăng"/"giảm"; chứa 0 → "không phân biệt được".
- **So encoder (phụ):** hiệu ΔWER(L) giữa hai encoder, bootstrap hai tầng video × seed (seed độc lập, như `two_level_bootstrap`),
  chỉ trên đoạn cả hai encoder đều chạy được ở L đó.
- 7 video → CI theo video rộng; báo nguyên. Kết quả bất lợi cho Mamba báo nguyên. Không chọn gì theo kết quả rồi đo lại.
- Hình: ΔWER theo L (trục x: seg/1′/5′/cả chuỗi), 3 encoder, thanh CI; điểm Conformer thiếu ở cửa sổ `skip_mem` ghi rõ.

## Sửa đổi (ghi khi phát sinh, kèm thời điểm)

- **27/10 ~18:15 — cài đặt + kiểm (trước khi chạy dữ liệu thật, chưa in WER nào).** Code: `src/evaluation/long_audio.py`
  (chạy), `src/evaluation/long_audio_score.py` (chấm), `scripts/fig_audio_dai.py` (hình); chấm thử trên dữ liệu giả đúng
  (hyp = ref → Δ = 0; Δ tăng theo nhiễu; `skip_mem` loại khỏi cả hai vế). relPE dựng bảng vị trí theo T thật (không có
  max_len). **Ngưỡng RAM Conformer:** cửa sổ thật dài nhất ≤ 9.000 khung là 8.279 khung — chạy được (142 s, RAM đỉnh
  11,3 GB); cửa sổ thử 8.918 khung làm tiến trình chết (access violation, nhiều khả năng hết RAM) → ngưỡng 9.000 giữ nguyên
  vì dữ liệu không có cửa sổ trong khoảng 8.279–9.000 (tập chạy/bỏ không đổi); ghi rõ giới hạn thực tế trên máy này là
  ~8.300–8.900 khung (~5,5–6 phút). Conformer `skip_mem` 10/38 cửa sổ `all` (103 phút audio). B1 cửa sổ dài nhất (1.068 s)
  cũng đỉnh 11,2 GB (bản tham chiếu `mamba_ref` giữ tensor trạng thái cả chuỗi) → chạy **tuần tự** từng checkpoint, 2 luồng;
  `peak_mb` là RSS cả tiến trình (chỉ mô tả). Thứ tự chạy: seed 42 cả 3 encoder → 43 → 44.
- **27/10 23:40 — đính chính số RAM của B1 ở dòng trên (sau khi chạy xong, không đổi gì trong phân tích).** Lần chạy thật
  (một tiến trình mỗi checkpoint): B1 cửa sổ 17,8′ đỉnh **5,8–5,9 GB**, ConExt 6,7–7,1 GB; số 11,2 GB lúc kiểm là RSS cộng dồn
  của tiến trình thử đã chạy Conformer trước. Chạy tuần tự vẫn đúng (Conformer 9,6–12,9 GB ở 8.279 khung).
- **20:05 — chấm sơ bộ seed 42 (chỉ xem, không chỉnh gì).** Lần đầu chấm cả thư mục khi file Conformer s43 đang ghi dở →
  luật "cửa sổ ok ở mọi seed có mặt" loại gần hết cửa sổ Conformer; chấm lại trên bản sao 3 file s42 ở scratchpad. Số sơ bộ
  báo người dùng có ghi "sơ bộ"; kết quả cuối ở note kết quả mục 4 (một nhận định sơ bộ không giữ).
