# WER khi encoder xử lý audio dài nguyên chuỗi — kết quả (2026-10-27, xong 23:36)

Quy tắc chốt trước + "Sửa đổi": `audio_dai_nguyen_chuoi_quy_tac_2026-10-27.md`. Code: `src/evaluation/long_audio.py` (chạy),
`src/evaluation/long_audio_score.py` (chấm), `scripts/fig_audio_dai.py` (hình). Số: `reports/results/long_audio_2026-10-27/`
(`results.json`, `hyps/*.jsonl`). Hình: `reports/figures/audio_dai/fig_delta_wer_theo_L.png`. 0 GPU; CPU local, chạy tuần tự
18:17–23:36 (9 checkpoint × 1.140 cửa sổ, 0 lỗi; Conformer 10 `skip_mem`/seed).

## 1. Thiết lập (tóm tắt)

38 chuỗi đoạn liên tiếp val_unseen (7 video, 3,01 h, dài nhất 17,8′), nhãn giả. Cửa sổ: đoạn gốc (mốc) · ≤ 1′ · ≤ 5′ · cả
chuỗi. 9 checkpoint 40 ms ep37 (3 encoder × seed 42/43/44), greedy, CPU fp32, Mamba qua `mamba_ref`. Conformer PE chỉ chạy
cửa sổ ≤ 9.000 khung → 10/38 chuỗi "cả chuỗi" bỏ (dài nhất chạy được 331 s = 8.279 khung).

## 2. ΔWER = WER(cửa sổ) − WER(đoạn gốc), điểm %; CI 95% bootstrap theo video, seed ghép cặp

| Encoder 40 ms | ≤ 1′ | ≤ 5′ | Cả chuỗi |
|---|---|---|---|
| B1 Mamba | +0,38 [+0,25; +0,55] | +0,83 [+0,52; +1,23] | +0,96 [+0,59; +1,46] (38 chuỗi, tới 17,8′) |
| ConExtBiMamba | +0,34 [+0,25; +0,42] | +0,59 [+0,41; +0,76] | +0,65 [+0,44; +0,90] (38 chuỗi) |
| Conformer PE | +0,37 [+0,21; +0,52] | +1,50 [+1,21; +1,80] | +1,27 [+0,96; +1,48] (28 chuỗi ≤ 5,5′, 1,29 h) |

WER đoạn gốc (mốc): 9,90 / 9,89 / 9,90%. Δ từng seed (42/43/44): B1 ≤ 5′ +0,90 / +0,84 / +0,75 · ConExt ≤ 5′ +0,67 / +0,62 /
+0,48 · **Conformer ≤ 5′ +0,69 / +2,24 / +1,57**, ≤ 1′ +0,02 / +0,75 / +0,33.

**So encoder** (hiệu ΔWER, bootstrap hai tầng video × seed, chỉ cửa sổ cả hai chạy được):

| Cặp | ≤ 1′ | ≤ 5′ | Cả chuỗi |
|---|---|---|---|
| B1 − ConExt | +0,04 [−0,16; +0,28] | +0,24 [−0,07; +0,62] | **+0,31 [+0,01; +0,72]** |
| B1 − Conformer PE | +0,02 [−0,53; +0,50] | −0,67 [−1,63; +0,33] | −0,65 [−1,56; +0,37] (28 chuỗi) |
| ConExt − Conformer PE | −0,03 [−0,65; +0,44] | −0,91 [−1,89; +0,03] | −0,74 [−1,62; +0,25] (28 chuỗi) |

## 3. Tài nguyên (mô tả; RAM = RSS đỉnh của tiến trình, gồm cả mô hình đã nạp)

| Encoder | RTF CPU theo cửa sổ: đoạn gốc / 1′ / 5′ / cả chuỗi (tb) | Cửa sổ dài nhất chạy được: thời gian, RAM đỉnh |
|---|---|---|
| B1 Mamba | 0,071 / 0,065 / 0,067 / 0,066 | 17,8′ (26.694 khung): 65–73 s, **5,8–5,9 GB** |
| ConExtBiMamba | 0,039 / 0,037 / 0,038 / 0,038 | 17,8′: 38–39 s, **6,7–7,1 GB** |
| Conformer PE | 0,024 / 0,031 / 0,059 / 0,069 (tối đa 0,615) | 5,5′ (8.279 khung): 149–204 s, **9,6–12,9 GB**; 8.918 khung → tiến trình chết |

## 4. Đọc kết quả

1. **Cả ba encoder đều kém đi khi nhận cửa sổ dài hơn đoạn train** (mọi ô Δ có CI không chứa 0): +0,3–0,4 điểm ở 1′, +0,6–1,5
   ở 5′. Không encoder nào "sụp" — mức tăng ≤ 1,5 điểm trên nền ~9,9%. Khớp DeciMamba (ngoại suy kém ngoài độ dài train)
   và Alabi 2026 (cả hai họ suy giảm); không thấy lợi độ chính xác của Mamba như Miyazaki 2024.
2. **Mamba so với Conformer PE: không phân biệt được ở mọi độ dài** (CI chứa 0). Ước lượng điểm ở 5′ và cả chuỗi nghiêng về
   Mamba ít suy giảm hơn (−0,65 đến −0,91) nhưng CI rộng vì Δ của Conformer dao động mạnh theo seed (+0,69 đến +2,24 ở 5′),
   trong khi Mamba ổn định (B1 +0,75–0,90, ConExt +0,48–0,67).
3. **B1 suy giảm hơn ConExt ở cả chuỗi:** +0,31 [+0,01; +0,72] — cặp duy nhất phân biệt được, sát 0.
4. **Chi phí đúng lý thuyết, đo trên cùng máy CPU:** RTF của Mamba gần như không đổi theo độ dài và RAM không phình (chuỗi
   17,8′ vẫn ≤ 7,1 GB cả tiến trình); Conformer PE có RTF tăng ~3× từ đoạn gốc tới 5′ và cần 9,6–12,9 GB ở 5,5′, không chạy
   nổi chuỗi dài hơn trên máy 16 GB.
5. **"Nghĩa là":** chi phí tuyến tính cho Mamba chạy được chuỗi dài mà attention toàn cục không chạy nổi trên cùng máy,
   nhưng độ chính xác không đi theo: mô hình học trên đoạn 10–15 s kém đi khi ngữ cảnh dài hơn nhiều so với lúc học — ở
   Mamba cũng như Conformer. Với sản phẩm, cắt đoạn 10–15 s vẫn là lựa chọn đúng.

**Số sơ bộ seed 42 (báo người dùng 20:05) không giữ:** khi đó "ở 1′ Mamba kém đi hơn Conformer ~0,35 điểm (CI không chứa
0)"; đủ 3 seed thì +0,02 [−0,53; +0,50] — không phân biệt được. Seed 42 là run Conformer tốt nhất (đã biết từ clean-test) và
cũng suy giảm ít nhất ở đây → bài học đúng như lý do dùng 3 seed.

## 5. Giới hạn

Nhãn giả val_unseen (không phải bản hiệu đính); 7 video → CI theo video rộng; greedy (không LM); một máy CPU, Mamba bản tham
chiếu `mamba_ref` (không phải kernel CUDA); Conformer "cả chuỗi" chỉ trên 28 chuỗi ngắn hơn ~5,5′ nên cột "cả chuỗi" của hai
họ không cùng tập chuỗi (phép so encoder đã giới hạn về tập chung); RAM là RSS cả tiến trình (mô tả).
