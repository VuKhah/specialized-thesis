# Bổ sung A — tiêu đề tập làm ngữ cảnh khi giải mã: kết quả (2026-10-27)

Quy tắc chốt trước: `bo_sung_AB_quy_tac_2026-10-27.md` mục A + mục "Sửa đổi" (10:35, 10:45, 11:00 — đều ghi trước khi
giải mã (ii)/(iii) trên clean-test). Code: `src/evaluation/bias_title.py`; cờ cộng thêm `--bias-lists`/`--bias-bonus` trong
`src/evaluation/lm_decode.py` (mặc định giữ nguyên hành vi); demo: ô "tiêu đề tập" trong `src/demo/app.py`. Đầu ra:
`reports/results/bias_title_2026-10-27/` (`bias_lists.tsv`, `coverage.json`, `grid.json`, `hyps/`, `per_sentence.tsv`,
`results.json`). 0 GPU, CPU local.

## 1. Thiết lập và kiểm

- Danh sách tự động từ tên file video: 29 video, 144 mục (101 từ khác nhau). Theo đúng chữ quy tắc nên có cả từ Việt mất
  dấu không thành âm tiết hợp lệ (*nguoi, chuyen, nguyen*) và mã tập (*ep2*); *ceo* bị loại vì được coi là âm tiết hợp lệ.
- **Độ phủ clean-test: 29 / 10.352 từ ref (0,28%), 17 câu, 9 video** → < 30 nên B-WER chỉ mang tính mô tả (A6).
- Chọn b trên nửa tune `val_unseen_subset` (14 video, 441 câu, nhãn giả), tổng lỗi 3 encoder seed 42: b = 0: 5.493 ·
  2: 5.483 · **4: 5.481** · 8: 5.712 · 16: 6.935 (WER tb 7,97 / 7,95 / 7,95 / 8,28 / 10,06%) → **b = 4**.
- Kiểm tái lập: điều kiện (i) qua code mới trùng từng chữ 203/203 câu ở cả 9 run với output LM cũ; WER (i) trùng lần chấm
  chung 16/10 ở cả 9 run.

## 2. Kết quả trên clean-test (WER %, trung bình 3 seed)

| Encoder 40 ms | WER (i) | WER (iii) | B-WER (i) | B-WER (iii) | U-WER (i) | U-WER (iii) |
|---|---|---|---|---|---|---|
| B1 | 11,17 | 11,15 | 57,5 | 46,0 | 11,04 | 11,05 |
| ConExtBiMamba | 10,95 | 10,92 | 57,5 | 48,3 | 10,82 | 10,82 |
| Conformer PE | 10,59 | 10,60 | 52,9 | 43,7 | 10,47 | 10,51 |

(i) gốc · (ii) chỉ thêm từ vào từ điển · (iii) thêm từ điển + thưởng b = 4. **(ii) trùng (i) ở mọi run** (hiệu đúng 0).

Hiệu (iii) − (i), điểm phần trăm, CI 95% bootstrap hai tầng video × seed (hàm chính thức):

| Encoder | WER | B-WER | U-WER |
|---|---|---|---|
| B1 | −0,02 [−0,49; +0,45] | −11,5 [−40,9; +7,5] | +0,01 [−0,45; +0,48] |
| ConExtBiMamba | −0,03 [−0,48; +0,45] | −9,2 [−27,0; +9,8] | −0,01 [−0,45; +0,45] |
| Conformer PE | +0,01 [−0,75; +0,83] | −9,2 [−31,8; +15,0] | +0,03 [−0,78; +0,90] |

Hàm chính thức rút seed độc lập cho hai vế (thiết kế để so hai encoder) nên CI ở đây rộng hơn thật; CI ghép cùng seed (chỉ
mô tả) cho B-WER: B1 [−41,4; +7,1], ConExt [−26,5; +7,7], Conformer [−31,3; 0,0]. Hiệu B-WER từng run: B1 −20,7 / 0 /
−13,8 · ConExt −3,4 / −13,8 / −10,3 · Conformer −6,9 / −17,2 / −3,4.

## 3. Đọc kết quả

1. **Theo luật: không phân biệt được** ở cả WER, B-WER, U-WER cho cả ba encoder (mọi CI chứa 0).
2. **Mô tả:** B-WER giảm ở 8/9 run (1 run không đổi), trung bình 9–12 điểm, cùng chiều ở cả ba encoder; WER và U-WER gần
   như đứng yên (|hiệu| ≤ 0,03 điểm) → không thấy hại phần còn lại. 29 từ là quá ít để kết luận.
3. **Chỉ thêm từ vào từ điển không đổi gì** — không thưởng thì từ mới không thắng trong beam (suy luận: điểm LM của từ ngoài
   văn bản LM quá thấp).
4. **Thưởng phải có giới hạn:** b ≥ 8 làm tăng lỗi tổng trên tập tune (+4% với b = 8, +26% với b = 16) — khớp cảnh báo
   thiên lệch quá mức (overbiasing) của Le và cs., Interspeech 2021.
5. **Nút thắt là độ phủ của ngữ cảnh, không phải cơ chế:** tên file chỉ chứa 29 từ của clean-test. Hướng tiếp, không cần
   train: tiêu đề có dấu + mô tả tập (người dùng chép) → danh sách dài hơn; chạy lại đúng quy tắc A như một điều kiện riêng.

## 3b. Điều kiện riêng (iv) — tiêu đề có dấu + mô tả tập (quy tắc A8, ghi 27/10 chiều–tối)

Nguồn: trang tập trên vietcetera.com (tiêu đề + mô tả YouTube của tập; 28/29 video, 1 video giữ danh sách A2; không dùng
bản ghi lời nào — trường `transcriptSSR` thực ra chỉ chứa id tập, `docs/notes/du_lieu/vietcetera_transcript_2026-10-27.md`). Danh sách 858 mục / 431 từ (`bias_lists_iv.tsv`). **Độ phủ clean-test 56 / 10.352 từ
ref, 31 câu, 14 video** (≥ 30 → B-WER không còn chỉ mô tả). Chọn lại b trên nửa tune: tổng lỗi b = 0 / 2 / 4 / 8 / 16:
5.493 / **5.455** / 5.541 / 6.202 / 8.759 → **b = 2** (`grid_iv.json`). Kiểm: (i) tái lập 203/203 × 9 run.

| Encoder 40 ms | WER (i) → (iv) | B-WER (i) → (iv) | Hiệu B-WER [CI 95%] | Từng seed | Hiệu WER [CI 95%] |
|---|---|---|---|---|---|
| B1 | 11,17 → 11,21 | 50,6 → 44,6 | −6,0 [−18,2; +3,0] | −8,9 / −5,4 / −3,6 | +0,04 [−0,54; +0,63] |
| ConExtBiMamba | 10,95 → 10,91 | 51,2 → 43,5 | −7,7 [−23,8; +6,7] | −5,4 / −7,1 / −10,7 | −0,05 [−0,50; +0,43] |
| Conformer PE | 10,59 → 10,62 | 46,4 → 41,7 | −4,8 [−19,1; +10,0] | −7,1 / −5,4 / −1,8 | +0,02 [−0,76; +0,86] |

U-WER đổi ≤ 0,07 điểm, mọi CI chứa 0. CI ghép cùng seed (chỉ mô tả) cho B-WER: B1 [−15,8; 0,0], ConExt [−19,5; 0,0],
Conformer [−12,8; +2,3].

**Đọc:** theo luật **không phân biệt được** (mọi CI chứa 0). Mô tả: B-WER giảm ở **9/9 run** (A2: 8/9), cùng chiều ở cả ba
encoder; WER và U-WER không đổi → ngữ cảnh dài hơn không gây hại phần còn lại. Danh sách dài hơn (431 từ, nhiều từ tiếng Anh
thông dụng) làm b tối ưu nhỏ đi (4 → 2): thưởng b = 4 đã tăng lỗi tổng trên tập tune (overbiasing, Le và cs. 2021). B-WER
(i) ở đây khác bảng mục 2 vì mẫu số khác (56 từ thay vì 29).

## 4. Giới hạn

Danh sách lấy theo luật máy từ tên file ASCII (có từ Việt mất dấu, mã tập, thiếu tên riêng tiếng Việt); b chọn trên nhãn giả
và trên cùng 29 video với clean-test (cùng thông lệ lmw/ws đã khai); LM và từ điển gốc giữ nguyên; chỉ đo nhóm 40 ms.
Câu ví dụ trước/sau: `per_sentence.tsv`.
