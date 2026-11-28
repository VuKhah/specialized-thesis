# Sản phẩm: phiên âm podcast dài → phụ đề — thiết kế và quy tắc đo chốt TRƯỚC khi chạy (2026-10-27)

Bối cảnh: chấm Mẫu 2 (`docs/notes/review/danh_gia_bo_sung_2026-10-26.md` mục 1) — đòn bẩy lớn nhất là tiêu chí 2 phần
"giải pháp/sản phẩm". Người dùng 27/10: "tập trung hết mức cho phần Giải pháp/sản phẩm". Gộp các việc treo (2) công cụ
phiên âm dài + SRT, (3) tốc độ CPU, (C) độ tin cậy; 0 GPU, không train, không đổi mô hình hay tham số giải mã đã khoá.
Code: `src/demo/longform.py`. Mọi sửa đổi phát sinh ghi ở mục "Sửa đổi" cuối file, kèm thời điểm, trước khi in số.

## 1. Thiết kế (cố định, không chỉnh theo kết quả đo)

- **Cắt đoạn:** mô hình chỉ train trên đoạn 10–15 s → cắt tại khung 10 ms có năng lượng (RMS, trung bình trượt 200 ms)
  thấp nhất trong cửa sổ [10; 15] s tính từ điểm cắt trước; không chồng lấn. Phần cuối < 15 s giữ nguyên.
- **Mô hình mặc định:** Conformer relPE 40 ms seed 42 ep37 — lý do là chạy CPU (khối Mamba trên CPU chỉ có bản tham chiếu
  thuần PyTorch, `mamba_ref.py`, chậm), **không** phải vì WER (40 ms ba encoder không phân biệt được). Chọn được B1 /
  ConExtBiMamba 40 ms bằng `--model`.
- **Giải mã:** beam + từ điển + LM 3-gram, tham số khoá (`lm_decode.DECODE`), cùng luật thay greedy tách từ dính
  (`lm_hyp`). Ngữ cảnh tuỳ chọn (tiêu đề + mô tả tập) → cơ chế (iii)/(iv) của bổ sung A với b của `grid_iv.json` (chọn trên
  nửa tune val_unseen, = 2).
- **Mốc thời gian:** khung phát token của đường beam (`CTCHypothesis.timesteps`); từ = các mảnh từ mảnh bắt đầu "▁". Nhánh
  thay greedy → khung của greedy. Kích thước khung = 10 ms × hệ số lấy mẫu xuống.
- **Độ tin cậy từ:** theo hướng Laptev & Ginsburg (arXiv:2212.08703): khung t có c_t = 1 − H(p_t)/ln V (entropy Gibbs, chuẩn
  hoá tuyến tính); từ = min c_t trên các khung phát token của từ. Đối chứng: xác suất lớn nhất (max-prob) gộp min như nhau.
  Không chỉnh biến thể/ngưỡng theo dữ liệu. Tô màu HTML: thang liên tục theo c (không ngưỡng).
- **Phụ đề SRT:** ngắt cue khi > 6 s, > 84 ký tự (2 dòng × 42) hoặc khoảng lặng giữa hai từ > 0,8 s.

## 2. Đo (chỉ trên `val_unseen`, nhãn giả; clean-test không dùng ở đây)

Audio dài thử = nối các đoạn **liên tiếp** (số `_seg` liền nhau) của cùng video trong `val_unseen` có audio local, chuỗi
≥ 60 s; tham chiếu = nối nhãn giả. Chấm như nửa tune của bổ sung A (`ref_tokens`/`hyp_tokens`, `canon_tone`,
`alt_spellings`, bỏ từ đệm), WER trên cả chuỗi.

- **P1 — cắt đoạn tự động có hại không:** WER(sản phẩm trên chuỗi nối) − WER(giải mã từng đoạn gốc của bộ dữ liệu, cùng mô
  hình + decoder), mô hình mặc định. Bootstrap theo video (có hoàn lại, 10.000 lần, seed 42), CI 95%; CI chứa 0 → "không
  phân biệt được". Đoạn gốc do VAD của người làm nhãn cắt nên là mốc tham chiếu "cắt lý tưởng".
- **P2 — tốc độ CPU:** máy local (ghi CPU, số luồng), 1 chuỗi ≥ 5 phút, đủ 3 encoder 40 ms: thời gian cắt đoạn, encoder
  (front-end + encoder + CTC head), giải mã; RTF = tổng / độ dài audio. Làm ấm 1 đoạn trước khi đo. Mamba trên CPU là bản
  tham chiếu chưa tối ưu → ghi rõ, không suy ra "Mamba chậm trên CPU" nói chung.
- **P3 — độ tin cậy có báo được từ sai không:** trên output P1 của mô hình mặc định: căn hyp với ref (jiwer), từ hyp sai =
  thay hoặc chèn; AUROC của (1 − c) để phát hiện từ sai, entropy và max-prob; hiệu AUROC entropy − max-prob, bootstrap theo
  video như P1. Nhãn giả có lỗi (1,77% WER so với hiệu đính) → AUROC là ước lượng gần đúng.

Kết quả bất lợi báo nguyên. Không chọn gì theo P1–P3 rồi đo lại trên cùng dữ liệu.

## Sửa đổi (ghi khi phát sinh, kèm thời điểm)

- **27/10 16:45 — cài đặt (trước khi đo P1–P3).** Kiểm: giải mã có mốc thời gian trùng từng chữ `lm_hyp` 24/24 đoạn gốc
  (0 lần rơi vào nhánh thay greedy). CTC phát mỗi âm tiết ở ~1 khung → hết từ = đầu từ sau, tối đa 0,6 s (từ cuối đoạn: tới
  hết đoạn, tối đa 0,6 s). Chỉ ảnh hưởng mốc hết từ trong SRT/HTML; không ảnh hưởng chữ, WER hay độ tin cậy.
- **27/10 17:00 — P1/P3 cài đặt (trước khi chạy).** Chuỗi: 38 chuỗi ≥ 60 s, 7 video, 3,01 h (dài nhất 17,8′) — chỉ 7 video
  có đủ audio local nên CI theo video rộng. P1 không dùng ngữ cảnh (cô lập tác dụng của cắt đoạn). P3 căn từ chỉ qua
  `normalize_text` (không bỏ từ đệm/không `canon_tone`) để giữ đúng một-một từ hyp ↔ độ tin cậy; bootstrap AUROC 2.000 lần
  (tốn thời gian), cùng phép rút video với P1. Chạy thử trọn quy trình trên chuỗi 17,8′ (có ngữ cảnh): RTF 0,038 CPU.
- **27/10 17:40 — lỗi kỹ thuật, P1 dừng ở chuỗi 14/38.** `CTCHypothesis.timesteps` của flashlight đánh số trên đường
  T + 2 vị trí (SIL giả ở đầu, cuối) → khung thật = timestep − 1; bản cũ lệch muộn 1 khung (40 ms) và tràn chỉ số ở khung
  cuối. Sửa rồi chạy lại P1 từ đầu. Chữ và WER không đổi (lỗi chỉ ở mốc thời gian / khung lấy độ tin cậy); số WER của 13
  chuỗi đã in không được dùng để chỉnh gì.
- **27/10 tối, sau P1–P3 — lỗi kỹ thuật ở ngữ cảnh của sản phẩm.** `Decoder` lọc ngữ cảnh bằng `title_words` thay vì bỏ
  URL/email/hashtag trước như A8.2 → mô tả có link sinh từ rác (*http, www, subscribe*). Sửa: hàm chung
  `bias_title.context_words` (sản phẩm, demo, `lists-iv` cùng dùng); `bias_lists_iv.tsv` tạo lại trùng từng byte. P1–P3
  không dùng ngữ cảnh → không đổi. Demo 17,8′ tạo lại; ảnh `reports/figures/san_pham/fig_html_nghe_doc.png` chụp bằng
  Chrome headless từ bản đã sửa.
- **27/11 — bước Gemini tuỳ chọn (`src/demo/llm_fix.py`), không thuộc P1–P3, không đo WER.** Người dùng 27/11 quyết cài
  (⛔ cũ ở `TODO.md`). Đánh dấu theo hạng: 10% số từ có độ tin cậy thấp nhất của chính bản phiên âm (số tròn đặt trước,
  không chọn theo dữ liệu; theo hạng vì thang 1 − H/ln V dồn gần 1, đa số từ > 0,9). Gemini chỉ thấy mã của từ đánh dấu và
  chỉ đề xuất được cho các mã đó; mã code lọc lại (mã lạ, trùng, chữ số, > 4 từ); từ thay giữ mốc thời gian, độ tin cậy của
  từ gốc; không gì được áp khi người dùng chưa nhận. Gửi văn bản (không gửi audio). Kiểm bằng client giả + chạy giao diện
  thật trên Chrome; chưa gọi API thật (chưa có khoá). Trang HTML đổi giao diện (chữ, mốc thời gian, độ tin cậy giữ nguyên);
  Hình 4.3 chụp lại từ demo 17,8′ (Chrome headless, 1000×820, ×1,5).
