# Bổ sung A và B — quy tắc phân tích chốt TRƯỚC khi chạy (2026-10-27)

Bối cảnh và nguồn: `docs/notes/review/danh_gia_bo_sung_2026-10-26.md` (mục 4, 6). Người dùng chọn A + B ngày 26/10; 0 GPU,
không train. Quy tắc dưới đây ghi trước khi giải mã/đo bất cứ thứ gì. Mọi sửa đổi phát sinh lúc code (lỗi kỹ thuật) ghi ở
mục "Sửa đổi" cuối file, kèm thời điểm, **trước** khi in số clean-test. Kết quả bất lợi vẫn báo nguyên; CI chứa 0 →
"không phân biệt được".

## A — Tiêu đề tập podcast làm ngữ cảnh khi giải mã

**A1. Câu hỏi.** Thêm từ trong tiêu đề tập (ngữ cảnh có thật khi dùng ngoài đời) vào bộ giải mã beam + LM có giảm lỗi ở các
từ đó mà không làm hại phần còn lại không?

**A2. Danh sách thưởng — tự động, cố định trước khi giải mã.** Với mỗi video: lấy tên file (phần trước `_seg`), tách theo
`_`, `-`, khoảng trắng; chữ thường; qua `normalize_text` và cùng ánh xạ `alt_spellings` như phía ref; bỏ token không có chữ
cái hoặc dài < 2; **giữ token không phải âm tiết tiếng Việt hợp lệ** theo `src/evaluation/vi_syllable.is_valid_syllable`.
Ghi `bias_lists.tsv` (video → danh sách). Lý do dùng tên file: có sẵn cho mọi video, không gõ tay; tên thương hiệu/tiếng Anh
giữ nguyên dạng ASCII. (Tiêu đề có dấu do người dùng chép: chưa làm; nếu có sau là điều kiện riêng, báo riêng.)

**A3. Ba điều kiện giải mã**, giữ nguyên cấu hình đã khoá của `src/evaluation/lm_decode.py` (`DECODE`: beam 10, lm_weight
0,8, word_score 1,0…; LM 3-gram, từ điển gốc; luật thay greedy tách từ dính):
- (i) **gốc** — như bảng phụ hiện có;
- (ii) **thêm từ điển** — từ trong danh sách của video được thêm vào từ điển (cách tách theo tokenizer BPE1000), không thưởng;
- (iii) **thêm từ điển + thưởng b** — cộng b vào điểm LM của từ thuộc danh sách (trước khi nhân lm_weight).

**A4. Chọn b** trên lưới {0; 2; 4; 8; 16}, dùng log-prob `val_unseen_subset` của seed 42 cho 3 encoder
(`D:/Model/kltn_checkpoints/logprobs_v2a_s4/`) — đúng tập đã dùng chọn lmw/ws (nếu tách được "nửa tune" thì dùng nửa tune).
Chọn **một b chung**: nhỏ nhất WER tổng trung bình 3 encoder; hoà → b nhỏ hơn. Không nhìn clean-test khi chọn. Khai: tập
chọn cùng 29 video với clean-test (cùng thông lệ lmw/ws đã khai).

**A5. Báo trên clean-test, 9 run 40 ms** (3 encoder × seed 42/43/44): WER, **B-WER**, **U-WER** cho (i), (ii), (iii).
Chấm như `score_clean_test` (chuẩn hoá, `canon_tone`, `alt_spellings`, bỏ từ đệm). Theo Le và cs. 2021: B-WER = (S + D trên
từ ref thuộc danh sách của video + I của từ hyp thuộc danh sách) / số từ ref thuộc danh sách; U-WER tương tự cho phần còn lại.
Báo kèm độ phủ: số từ ref thuộc danh sách, số câu chứa ít nhất một từ như vậy.

**A6. Thống kê.** Hiệu (ii) − (i) và (iii) − (i) cho từng encoder, trên WER, B-WER, U-WER: bootstrap hai tầng video × seed
như lần chấm chung (`paired_seeds`), CI 95%. "Giảm/tăng" chỉ khi CI không chứa 0. Không so encoder với nhau ở đây. Nếu số
từ ref thuộc danh sách < 30, B-WER chỉ mang tính mô tả.

**A7. Demo.** Ô "tiêu đề tập" (tuỳ chọn) trong `src/demo/app.py`, dùng đúng cơ chế (iii) với b đã chọn.

**A8. Điều kiện riêng (iv) — tiêu đề có dấu + mô tả tập (ghi 27/10 chiều, sau khi có kết quả (i)–(iii), TRƯỚC khi tải
trang của 29 video hay tính độ phủ).** Lý do: kết quả (iii) cho thấy nút thắt là độ phủ (29 từ). Người dùng 27/10: "tiếp
tục theo hướng đó". Thay người dùng chép tay bằng lấy tự động từ trang của chính nhà phát hành:
1. **Nguồn:** trang tập trên vietcetera.com của từng video. Ghép video → trang theo luật máy: lấy slug từ tên file (bỏ dấu,
   chữ thường, tách `_`/`-`), so với slug các URL trong sitemap của trang; chọn URL có Jaccard tập token cao nhất, ưu tiên
   `/vn/video/`; nhận nếu Jaccard ≥ 0,5. Không đạt → tìm tay theo tên tập, ghi URL; vẫn không có → video đó dùng danh sách A2
   (ghi rõ). URL lưu ở `bias_lists_iv.tsv`.
2. **Văn bản:** tiêu đề có dấu = thẻ `<title>` bỏ tiền tố "Xem Video "/hậu tố " | Vietcetera"; mô tả = trường mô tả đầy đủ
   của tập trong dữ liệu trang, lấy nguyên văn (kể cả câu mời đăng ký kênh lặp lại ở mọi tập). Chỉ bỏ, trước khi tách
   token: URL (`https?://…`, `www.…`, chuỗi có `.com`/`.vn`), email, hashtag `#…`, mốc thời gian dạng `mm:ss`. Không lọc tay.
3. **Danh sách:** áp đúng bộ lọc A2 (normalize_text, alt_spellings, bỏ token không có chữ cái hoặc dài < 2, **chỉ giữ token
   không phải âm tiết tiếng Việt hợp lệ**) lên tiêu đề + mô tả. Hợp với danh sách A2 của video đó (tên file vẫn là ngữ cảnh
   có thật).
4. **Giải mã:** chỉ (iv) = thêm từ điển + thưởng (cơ chế (iii)); không chạy lại (ii) vì (ii) trùng (i) ở mọi run. **Chọn lại
   b** theo đúng A4 (cùng lưới, cùng nửa tune 14 video, danh sách (iv) của các video đó), không nhìn clean-test.
5. **Báo** (iv) − (i) theo A5/A6 trên 9 run 40 ms (WER, B-WER, U-WER với danh sách (iv); độ phủ). (iv) − (iii) chỉ mô tả,
   vì hai danh sách khác nhau thì B-WER không cùng mẫu số. Bất lợi vẫn báo nguyên.
6. **Giới hạn khai trước:** mô tả do nhà phát hành viết, có thể nêu tên riêng nói trong tập — đúng tình huống dùng thật (người
   dùng dán mô tả YouTube/podcast), nhưng làm ngữ cảnh "mạnh" hơn chỉ tiêu đề; trang có thể đã sửa sau khi video đăng.

## B — Mở hộp đen Mamba (mô tả, không kiểm định nhân quả)

**B1. Câu hỏi.** (1) Bước chọn lọc Δ của khối Mamba thay đổi thế nào quanh ranh giới từ và ở đoạn lặng/từ đệm? (2) Khoảng
cách hiệu dụng mà Mamba (attention ẩn, Ali và cs. 2025) và Conformer (attention) dùng, theo lớp, ở 10 ms và 40 ms?

**B2. Mô hình** (`checkpoints/final/`): B1, ConExtBiMamba, Conformer relPE — 40 ms seed 42 và 10 ms ep37 (6 checkpoint).
Mamba chạy qua `src/models/mamba_ref.py` (CPU, fp32).

**B3. Câu.** 30 câu ngẫu nhiên (seed 42) từ `val_unseen` (không dùng clean-test), cố định trước, ghi `utterances.tsv`. Câu
minh hoạ = câu đầu tiên của danh sách (không chọn theo hình).

**B4. Đại lượng.**
- Δ_t = trung bình theo kênh của Δ (sau softplus) mỗi khối Mamba, tách theo chiều xuôi/ngược.
- Nhãn khung từ căn chỉnh greedy CTC của **chính mô hình đó**: khung phát token bắt đầu bằng "▁" = bắt đầu từ; vùng ranh giới
  = ±1 khung quanh đó; khung lặng = xác suất blank > 0,95 và ngoài vùng ranh giới; còn lại = trong từ.
- **M1** = Δ trung bình vùng ranh giới / Δ trung bình trong từ; **M2** = Δ trung bình khung lặng / Δ trung bình trong từ —
  mỗi khối, mỗi mô hình Mamba; trung bình theo câu, CI 95% bootstrap theo câu (1.000 lần).
- **M3** khoảng cách hiệu dụng (giây) mỗi lớp: Conformer — trung bình theo đầu và theo t của Σ_s a(t,s)·|t − s|; Mamba —
  attention ẩn α(t,s) theo Ali 2025, từng chiều, chuẩn hoá |α| theo hàng, cùng công thức. Nhân độ dài khung (10/40 ms). Ở
  10 ms được lấy mẫu kênh để giảm tính toán (ghi số kênh).
- Mọi diễn giải cơ chế ghi "(suy luận)" trừ khi có nguồn (Gu & Dao 2023 mục 3.5.2 cho ý nghĩa của Δ).

**B5. Hình.** (a) câu minh hoạ: log-mel + Δ_t của khối đầu/giữa/cuối (B1 và ConExt 40 ms) + vạch bắt đầu từ; (b) attention
Conformer và attention ẩn B1 ở lớp giữa (n_layers // 2), 40 ms; (c) M3 theo lớp cho 6 mô hình.

## Sửa đổi (ghi khi phát sinh, kèm thời điểm)

- **27/10 10:35 — A, làm rõ cách cài đặt (ghi trước khi chạy lưới A4, chưa giải mã (ii)/(iii) câu nào).** Không đổi
  danh sách, lưới hay tiêu chí.
  1. A2 áp đúng chữ: 29 video, 144 mục (101 từ). Danh sách có cả từ Việt mất dấu mà không thành âm tiết hợp lệ (*nguoi,
     chuyen, nguyen*: mất ô/ơ/ư/ê) và mã tập (*ep2, s3ep7*); *ceo* bị bỏ vì `is_valid_syllable` coi là âm tiết hợp lệ.
     Giữ nguyên, không lọc tay. Độ phủ clean-test 29 từ ref (< 30) → theo A6, B-WER chỉ mang tính mô tả.
  2. A3 (ii): chữ tokenizer không có (chữ số trong *ep2*, *3d*) được tách thành mảnh `<unk>` (id → mảnh), nếu không
     flashlight báo lỗi khi dựng trie. Từ đã có trong từ điển gốc thì không thêm lại.
  3. A3 (iii): b cộng trong `score` của LM bọc cho flashlight, nên vào cả điểm unigram torchaudio dùng dựng trie
     (smearing MAX, điểm nhìn trước của tiền tố) lẫn điểm khi hoàn tất từ.
  4. A4: nửa tune = cách chia của `run_exp.py` 15/10 (`sorted(video)[::2]` trên 28 video của `val_unseen_subset`; video
     *Khui_het_12_tap…* không có trong subset) → 14 video, 441 câu. "Cùng cách chấm": nhãn giả qua `ref_tokens`
     (normalize_text, canon_tone, alt_spellings, bỏ từ đệm FILLERS); không có bảng nhãn từ/từ vấp dở (của riêng
     clean-test). Mọi encoder cùng mẫu số → so tổng lỗi 3 encoder (tương đương WER trung bình), hoà xét đúng.
  5. A6: dùng đúng phép rút của `two_level_bootstrap`; với B-WER, mẫu lại có tổng số từ B = 0 bị bỏ và ghi số lượng
     (hàm gốc chia cho 0); không bỏ mẫu nào thì kết quả trùng hàm gốc (assert). Hàm gốc rút seed **độc lập** cho hai vế
     (thiết kế để so hai encoder) — ở đây hai vế là cùng checkpoint nên CI rộng hơn thật. Tiêu chí kết luận giữ nguyên
     theo hàm gốc; báo thêm, **chỉ mô tả**, hiệu từng seed (cùng checkpoint) và CI khi ghép cùng seed cho hai vế.
  6. Kiểm trước lưới: (i) qua đường code mới trùng từng chữ 203/203 câu cột `v2a_mamba_seed43_lm` cũ; (ii) với danh sách
     rỗng trùng (i).
- **27/10 10:45 — A, sửa lỗi đếm B/U (lỗi kỹ thuật, trước khi chấm lưới A4; chưa giải mã (ii)/(iii) clean-test).**
  `bu_counts` lấy chỉ số mảng numpy bằng bool trần (numpy hiểu là mặt nạ → cộng vào cả 4 ô). Sửa bằng `int(...)`; kiểm:
  WER tổng của (i) mamba seed 43 = 0,111186 trùng lần chấm chung, 0/203 câu lệch tổng lỗi/số từ so với
  `score_sentence`. Lệnh `grid` đang chạy đã nạp code cũ nên bảng in tự động ở cuối lệnh bị bỏ; lưới chấm lại bằng
  `python -m src.evaluation.bias_title score-grid` (output giải mã không đổi vì phần giải mã không dùng hàm này).
- **27/10 11:00 — A, ghi lại để minh bạch (trước khi giải mã (ii)/(iii) clean-test).** Bảng in tự động bằng code lỗi
  (WER ≈ 0,137, B-WER ≈ 0,98 — số vô nghĩa) chọn b = 2; bảng chấm lại bằng code đã sửa (WER (i) 0,077–0,082, khớp quét
  tune 15/10) chọn **b = 4** (tổng lỗi 3 encoder 5.481, b = 2: 5.483). Dùng b = 4 theo đúng A4; không hoà nên không
  áp luật "hoà → b nhỏ".
- **27/10 10:40 — B, làm rõ cách cài đặt (ghi trước khi tính M1/M2/M3, chưa in số nào).** Không đổi đại lượng, câu, lớp.
  Code: `src/analysis/mamba_blackbox.py`.
  1. B3: `random.Random(42).sample(rows, 30)` trên `manifest_rows(["val_unseen"])` (3.011 câu, thứ tự file; excluded.tsv
     không bỏ câu nào), giữ thứ tự rút, câu minh hoạ = dòng 1; 16 video; kiểm không câu nào thuộc clean-test. Audio local
     chỉ có 958/3.011 câu → rút trên đủ 3.011 câu rồi tải lẻ file thiếu từ HF (đúng `HF_REVISION`).
  2. B4 nhãn khung: "khung phát token" = khung đầu của một đoạn argmax giống nhau khác blank (đúng chỗ `greedy_collapse`
     giữ token); "từ" = đơn vị bắt đầu bằng "▁" của tokenizer (≈ âm tiết). Δ khối ngược (tính trên câu đã đảo) được đảo
     về trục thời gian gốc trước khi gán nhãn. Câu thiếu một loại khung → tỉ số câu đó bỏ khỏi trung bình khối, ghi n.
  3. M1/M2: tỉ số trong từng câu → trung bình theo câu; CI = percentile 2,5/97,5 của 1.000 lần rút lại câu
     (`default_rng(42)`). Đọc: CI chứa 1 → "không phân biệt được với Δ trong từ" (như quy ước CI chứa 0 của hiệu).
  4. M3 Mamba: α theo Ali và cs. 2025 mục 3.1, pt. 14/16, rời rạc hoá pt. 7 (Ā = exp(ΔA), B̄ = ΔB, trùng
     `selective_scan_ref`), trên đầu vào S6 (sau conv1d + SiLU), không gồm D·u và cổng SiLU(z) — như bài. Chuẩn hoá |α|
     tổng hàng = 1 là của quy tắc này (bài chỉ min-max |α| để vẽ). 40 ms: đủ 512 kênh; 10 ms: 128/512 kênh rút một lần
     (`torch.randperm`, seed 42), dùng chung mọi khối 10 ms; ở 40 ms báo thêm M3 trên cùng 128 kênh để thấy sai số lấy
     mẫu (chỉ mô tả). Conformer: trọng số softmax tính tường minh từ đầu vào MHSA (SDPA không trả trọng số), kiểm dựng
     lại đúng đầu ra. M3 báo trung bình theo câu, kèm CI bootstrap theo câu như M1/M2 (chỉ mô tả).
  5. B5: lớp đếm từ 1 như `layer_hook`/InterCTC → "giữa" = B1 lớp 7/14, ConExt 3/6, Conformer 4/8; (a) đầu/giữa/cuối =
     lớp 1, n_layers // 2, n_layers, vẽ cả hai chiều; (b) Conformer = trung bình 4 đầu, B1 = trung bình 512 kênh của |α|
     đã chuẩn hoá hàng, xuôi/ngược hai ô riêng.
- **27/10 chiều — A8, nguồn trang (ghi sau khi chạy `fetch-pages` lần đầu, TRƯỚC khi tạo danh sách (iv) hay tính độ phủ;
  chưa đọc mô tả nào ngoài câu đầu của tập Ruby Nguyễn lúc dò cấu trúc).**
  1. Sitemap (`/sitemap/tree.xml`, 16.606 URL) **không có trang `/vn/video/` nào**, chỉ có trang podcast. Luật Jaccard giữ
     nguyên → 22/29 video ghép được trang podcast cùng tập (Jaccard 0,53–0,94); 7 video < 0,5 → tìm tay (A8.1), URL ghi
     trong `MANUAL_URLS` của `bias_title.py` và `bias_lists_iv.tsv`.
  2. Trang podcast mang kèm dữ liệu video YouTube của tập. Văn bản = `episode.video.snippet.title` + `.description` (tiêu đề
     + mô tả YouTube, đúng ý "ưu tiên video" của A8.1); trang không có → `episode.snippet.title` + `.description` (mô tả
     podcast). Nguồn từng video ghi trong `episode_pages.json`. Thay cho "thẻ `<title>`" của A8.2 (thẻ đó là tên trang podcast).
  3. **Không dùng `transcriptSSR`** — trang có trường bản ghi lời của tập; dùng sẽ rò nội dung câu cần nhận dạng.
  4. Tìm tay 7 video (WebSearch giới hạn vietcetera.com + dựng URL `/vn/video/<chuỗi>/<slug tên file>`, `tat-ca-video` là
     đường chung): 6 video có trang video đúng tiêu đề. *Hay_cho_nguoi_co_hoi_yeu_thuong_minh_Yeu_Lanh_SS5_EP4*: trang SS5
     EP4 hiện mang tiêu đề khác ("Nuôi dưỡng tình cảm qua những cái ôm") → không xác minh được cùng tập → **giữ danh sách A2**.
- **27/10 tối — A8, sau `fetch-pages` + `lists-iv` (đã in độ phủ, TRƯỚC khi chạy lưới b (iv)).** 28/29 video có mô tả:
  19 nguồn YouTube, 9 nguồn podcast (trang không có `episode.video`). **Lệch so với A8.2:** snippet podcast không có tiêu đề
  và code lấy `episode.title` rỗng → 9 video này chỉ có mô tả + danh sách A2 (tên file), thiếu tiêu đề có dấu. Không sửa vì
  đã nhìn độ phủ clean-test; ảnh hưởng ước nhỏ (suy luận: bộ lọc A2 chỉ giữ token không phải âm tiết Việt, phần này của tiêu
  đề phần lớn đã có ở tên file ASCII). Danh sách: 858 mục / 431 từ; độ phủ clean-test 56/10.352 từ ref, 31 câu, 14 video
  (≥ 30 → B-WER không còn "chỉ mô tả" theo A6); nửa tune 103/22.983 từ, 71 câu, 5 video.
- **27/10 khuya — đính chính mục "Sửa đổi" A8 điểm 3.** `transcriptSSR` **không** phải bản ghi lời: kiểm 22/22 trang
  podcast, giá trị chỉ là `{"_id": …}` (id tập); bản ghi nếu có nằm sau API nội bộ, không truy cập
  (`docs/notes/du_lieu/vietcetera_transcript_2026-10-27.md`). Quy tắc "không dùng bản ghi lời" giữ nguyên; kết quả A (iv)
  không đổi (chưa bao giờ đọc trường này).
