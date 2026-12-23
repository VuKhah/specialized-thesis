# TODO — Mamba vs Conformer ASR tiếng Việt

Viết lại gọn **2026-10-15** sau bản rà soát `docs/notes/review/review_fable_2026-10-15.md`. Bản cũ (lịch sử train full,
checklist kiểm kernel, lệnh đẩy từng phiên) lưu nguyên văn ở `docs/notes/luu_tru/todo_luu_tru_2026-10-15.md`. **Nguồn sự thật
duy nhất cho việc cần làm / đang chặn / đã xong.** Kế hoạch và quyết định ở `Plan.md`; kiến trúc ở `ARCHITECTURE.md`.

## ▶ PHIÊN SAU (đóng phiên 23/12 tối, hạn nộp 12:00 24/12)
- [x] Demo web: Space tĩnh https://huggingface.co/spaces/VuKhanh/phien-am-tieng-viet-mamba; thẻ podcast dùng Zipformer-30M fp32 (tốt nhất chạy được trong trình duyệt), ba mô hình khóa luận ở thẻ So sánh; đã thử trên Space thật.
- [ ] ⛔ Người dùng: khóa Gemini mới, giới hạn tên miền `vukhanh-phien-am-tieng-viet-mamba.static.hf.space` + API Generative Language, project không bật thanh toán; dán vào `config.js` trên Space. **Bắt buộc** (người dùng: Gemini luôn bật sẵn).
- [x] Bản chính thức: `build/KLTN-TNTT-22110349-TranVuKhanh-SV1.{docx,pdf}`. [ ] Nộp/lên Drive.
- [x] Commit `web_demo/` (mã + README; models/vendor/dist đã ignore), 23/12 tối. Demo 23/12: giao diện 3 cột + nền đêm đông, So sánh 2 khung, beam + LM 3-gram trong trình duyệt (trùng bản Python 147/147 đoạn), sửa thu âm (PCM), chế độ Trực tiếp. Chi tiết: nhật ký Plan.md 23/12.

(cũ) ## PHIÊN 23/12: MỘT MỤC TIÊU DUY NHẤT, HOÀN THÀNH DEMO WEB (hạn nộp 12:00 24/12)
- [ ] ⛔ Người dùng `hf auth login` token Write.
- [ ] Đẩy Space `VuKhanh/phien-am-tieng-viet-mamba` từ `D:/Model/kltn_space`, Secret GEMINI_API_KEY, chờ build, thử trên trình duyệt.
- [ ] Link khác thì sửa trang cuối; dựng bản khóa tên mới; lên Drive. Chi tiết: Plan.md nhật ký 23/12 (đóng phiên).

(cũ) ## ▶ 23/12: BẢN HOÀN CHỈNH, HẠN 12:00 24/12
- [x] Mở đầu mục 7: phần tự làm / dùng lại; trang cuối thông tin demo.
- [ ] ⛔ Token Hugging Face quyền Write (người dùng `hf auth login`) → đẩy Space từ `D:/Model/kltn_space`, thử trên trình duyệt.
- [x] A1-A4: A3, A4 sửa; A1, A2 giữ. Đầu dòng "-". Rà văn phong, lọc ý lặp: xong.

## ▶ PHIÊN SAU BẮT ĐẦU TỪ ĐÂY (đóng phiên 22/12 chiều)

**▶ 22/12: GVHD nói bài được rồi.** Việc còn lại thầy giao, **hạn 16:00 thứ Tư 23/12/2026**:
- [ ] ⛔ Nói rõ, nói nhiều hơn phần **"của mình làm"**. Hỏi người dùng trước: thêm vào đâu (quyển bản mới / slide / lời trình
      bày), thầy chỉ chỗ nào. Không ghi đè bản `SV1` đã nộp. Nguyên liệu: Mở đầu 7, Kết luận 2, Bảng 2.1, mục 2.6, 4.3.
- [ ] Gộp nhánh `phien-2026-11-28` vào `master` (đã đẩy, chưa gộp) nếu người dùng muốn.
- [ ] Slide bảo vệ 29/12 (`slide/kich_ban.md`), `hoi_dap_bao_ve.md` khớp bản đã nộp.

(cũ) ▶ PHIÊN SAU BẮT ĐẦU TỪ ĐÂY (đóng phiên 28/11 tối)

**▶ 19/12: GẶP GVHD (báo cáo cuối).** Trang chiếu: `docs/notes/de_cuong_gvhd/gap_thay_2026-12-19/tom_tat_2026-12-19.html` (+ `.pdf`).
- [ ] ⛔ GVHD: tên đề tài; ký đề cương in trong quyển (có cần khôi phục bảng điểm khác không); hỏi lại ý về hình audio dài 07/11.
- [x] Đề cương: chữ "Chủ yếu" đã sửa; Tuần 15 giữ nguyên (người dùng quyết 21/12).
- [x] Ghi biên bản (21/12): `docs/notes/de_cuong_gvhd/gap_thay_2026-12-19/bien_ban_gop_y.md`.
- [x] Sửa quyển theo ý thầy (21/12): bản `docs/khoa_luan/build/KhoaLuan_2026-12-21.{docx,pdf}`, 82 trang, thân văn 52.
- [ ] Người dùng đọc lại Ch1, Ch2, Mở đầu mục 7; tự giải thích được 15 công thức còn lại.
- [ ] Slide: `kich_ban.md` viết lại theo bố cục mới (Ch2 Phương pháp, Ch3 Kết quả).
- [ ] Gửi file mềm cho GVHD (hạn 21/12).

**▶ 16/12: SLIDE.** Người dùng chốt quyển như bản 14/12, chữ nghĩa để sau. Bản đề xuất nội dung, dẫn chuyện SCQA, phong cách Vox sạch xanh dương nhiều lớp giấy xé, giới hạn (bản 4):
`docs/khoa_luan/slide/chot_slide_2026-12-16.md`; mẫu `slide/mau_vox_lop_2026-12-16.pptx`.
- [ ] ⛔ Người dùng duyệt ba điểm ở mục 8 của tệp đó.
- [ ] Viết lại `kich_ban.md` theo khung 13 slide (thay số cũ ở mục 7), dựng đủ deck .pptx.

**▶ 14/12 khuya: CHỐT TẠM** bản `docs/khoa_luan/build/KhoaLuan_2026-12-14.{pdf,docx}` (86 trang, thân văn 52), đã lên Drive
thư mục `2026-12-14`. Phiên sau: (1) sửa nốt theo ghi chú người dùng đọc trên Drive; rà đoạn mở chương, Mở đầu mục 7,
Kết luận mục 1 theo giọng đoạn kết chương; quyết nháy “ ” hay nghiêng; 16 câu dễ hỏi ở `phan_bien_gon_quyen_2026-12-14.md`
mục 7. (2) Slide theo khung mới (`slide/kich_ban.md`) trước 17/12.

**▶ 14/12: ĐÃ GỌN QUYỂN** (TLTK 10 mục + Bảng A.2; Ch3 theo khuôn Zevallos; chi tiết Plan.md nhật ký 14/12). Bản dựng
`docs/khoa_luan/build/KhoaLuan_nhap.pdf` 84 trang, thân văn 50 = sàn Mẫu 5 (**không cắt thêm nếu không bù**). Việc tiếp:
- [ ] Người dùng đọc lại các mục đã sửa và phần được trích của 10 tài liệu.
- [ ] 16/12: slide theo khung mới (`slide/kich_ban.md`); 17/12 báo cáo GVHD.
- [ ] Đổi tên `KhoaLuan_nhap.*` → `KhoaLuan_chinh_thuc_*` khi người dùng duyệt.

**⏰ Lịch Khoa (TB 08/12/2026):** gửi file mềm cho GVHD để GVHD chuyển GVPB 21–24/12; phản biện + sửa 21–26/12; nộp 02 quyển
có chữ ký GVHD tại VP Khoa **trước 28/12**; bảo vệ TTNT **7g30 29/12/2026** (lịch hội đồng báo sau); sau bảo vệ nộp Thư viện,
phiếu xác nhận hạn 20/01/2027; code/demo nộp GVHD. Không nhắc đĩa CD → xem lại 4.3.4 và Phụ lục G.2 ("đĩa nộp kèm").

**▶ 13/12 tối: ĐÃ ĐÓNG QUYỂN** `docs/khoa_luan/build/KhoaLuan_chinh_thuc_2026-12-13.{docx,pdf}` (88 trang). Việc tiếp: gửi GVHD
trước 21/12, GVHD ký đề cương + quyển; slide + video thuyết trình; liên hệ GVPB 21–26/12.

(cũ) **▶ 13/12:** Ch3 đã rà và gọn theo trọng tâm (Plan.md nhật ký 13/12); bản dựng mới `docs/khoa_luan/build/KhoaLuan_nhap.pdf`
(90 trang). Người dùng đọc lại Ch3, Phụ lục C (thêm ngưỡng lọc), F (Hình F.2 mới); việc tiếp: cân nhắc gọn Ch4 4.1.1.

**Bước 1: người dùng đọc lại toàn bộ nội dung** `docs/khoa_luan/build/KhoaLuan_chinh_thuc_2026-11-28.pdf` (94 trang), ghi
chỗ cần sửa → AI sửa trên md (`docs/khoa_luan/**.md`, đề cương ở `de_cuong/de_cuong.md`) rồi dựng lại
`python scripts/build_thesis_docx.py` → đổi tên `KhoaLuan_nhap.*` thành `KhoaLuan_chinh_thuc_*`. Dò lỗi trình bày bằng PDF
(đường kẻ thừa, trang lửng, gạch dài) trước khi giao.
**Đọc trên điện thoại (29/11):** PDF đã lên Drive, thư mục `2026-11-29` (id 1C_N3GHHckJ1Z0ycQaUnrwik2S_4LOuuL); người dùng ghi
chỗ sửa vào Google Doc `Ghi chu sua khoa luan (ban 2026-11-28)` (id 1vhXonE0yLO8GRcZTLnCEt-KJxKre1h2xUCn_RwoTzDM; cột Trang = số
trang PDF). Phiên sau: đọc Doc đó qua connector Drive (`read_file_content`) → sửa md → dựng lại → tải PDF mới lên thư mục ngày mới.

### Chi tiết bản dựng 28/11

**Word CHƯA chốt (người dùng 28/11 tối): mọi sửa vẫn ở md, dựng lại bằng `build_thesis_docx.py`.** Bản dựng hiện hành: `docs/khoa_luan/build/KhoaLuan_chinh_thuc_2026-11-28.docx`
(+ `.pdf`, 94 trang, thân văn 60, TLTK 30 mục, 0 chỗ tô vàng).  Bản 14/11 lưu ở `build/luu_2026-11-14/`.
- [ ] ⛔ GVHD: đề cương (bản chính thức, kế hoạch 15 tuần) in thẳng vào quyển (tr. 7–11, `docs/khoa_luan/de_cuong/de_cuong.md`), Mở đầu mục 8 đã
      bỏ (bản gốc lưu `build/luu_2026-11-14/mo_dau_muc8_da_bo.md`). Mang cả quyển đi photo, thầy ký trang cuối đề cương (tr. 11). Thầy không đồng
      ý tên/đề cương → sửa trong Word và khôi phục mục 8.
- [ ] Người dùng: đọc phần được trích của [Laptev2023], [Jung2022], [Le2021] (Ch4; BenKish, Alabi đã bỏ 28/11).
- [ ] Người dùng: duyệt thử demo `scripts/chay_demo.bat`; đĩa CD theo Mẫu 5 (README mẫu ở `docs/khoa_luan/mau_dien_cho_trong.md`
      mục 3; bìa CD); sao lưu checkpoint ep37 lên Drive cho `SETUP`.
- [ ] Tùy chọn: đổi kiểu dấu mới trong `slide/kich_ban.md`, `hoi_dap_bao_ve.md`; ba đổi tên mục (1.3.3, 3.4.3, 4.1.1) nay
      phải sửa trong Word.

**▶ 28/11 chiều đã xong:** 9 chỗ tô vàng → 2 (logo, niên khóa 2022 - 2027, tên đề tài đề xuất, phạm vi AI phương án A, Lời
cảm ơn người dùng viết, liên hệ CD); xưng "Em" ở cam đoan/cảm ơn; GVHD "PGS.TS."; **đổi toàn quyển sang dấu kiểu mới**
("khóa", "hóa", "tùy"; "cảm ơn"), skill `van-phong-khoa-luan` 5b và Vale `ThuatNgu` theo; rà Mẫu 5 → sửa: mục cấp 1 Mở
đầu/Kết luận/Danh mục in hoa, tên Bảng 1.1 và Hình F.1 mất ký hiệu toán, bìa tràn sang trang 2, danh sách ngoài bảng
12/đơn → 13/1,5 (`build_thesis_docx.py`); đề cương điều chỉnh Mẫu 4 (`docs/de_cuong/de_cuong_dieu_chinh_2026-11-28.md`).

## ▷ (cũ) PHIÊN 28/11 SÁNG

Quyển đã qua lượt cắt gọt hậu trường + nén phụ lục (dựng thử 90 trang: thân văn 59, phụ lục 8). Nguyên tắc chốt 28/11:
chính văn ghi phương pháp cuối cùng, không kể lịch sử xử lý lỗi/thứ tự chạy (chi tiết thủ tục không đổi kết luận → chỉ ở
`hoi_dap_bao_ve.md`). Còn lại, theo thứ tự:
- [ ] Người dùng: đọc phần được trích của [Laptev2023], [Jung2022], [Le2021] (Ch4; BenKish, Alabi đã bỏ 28/11).
- [ ] Người dùng: điền 9 chỗ tô vàng (logo, tên đề tài ×2, năm học, lời cám ơn, phạm vi dùng AI, trang đề cương có chữ ký,
      mục GVHD ở Mở đầu 8, liên lạc trên đĩa) — danh sách in ra cuối mỗi lần dựng thử.
- [ ] Người dùng: duyệt thử demo bằng `scripts/chay_demo.bat` (EP16 có 150 đề xuất Gemini — dày; muốn ít hơn thì chạy lại
      `examples gemini` với `GEMINI_MODEL=gemini-3.5-flash`, chưa thử).
- [ ] ⛔ GVHD: hẹn gặp (lần cuối 07/11, quá lịch ≤ 2 tuần); chốt tên đề tài; có ký đề cương điều chỉnh không (quyết giữ/bỏ
      Mở đầu mục 8).
- [ ] Lượt đọc chốt văn phong (người dùng đọc Ch3 → Ch4 → Ch2 → Ch1 → Mở đầu/Kết luận; AI rà `but-phap` mục 7), rồi dựng
      Word **một lần** vào `build/`.
- [ ] Tuỳ chọn: Ch3 3.4.4 dòng "ước lượng điểm ở 5 phút nghiêng về Mamba" → chỉ nêu số (CI chứa 0).

**▶ 28/11 đã xong:** đánh giá ghi chú cắt gọt (`docs/khoa_luan/tra_loi_ghi_chu_cat_got_2026-11-28.md`); người dùng sửa
A1–A3, B, tóm tắt lặp, phụ lục; AI rà 4 lượt + sửa các chỗ dính luật CI/không nguồn; Ch1 1.2.3 câu transducer + LSTM (đã
kiểm [Gulati2020]); demo Gemini chạy thật (khoá `AQ.…` hợp lệ; `gemini-2.5-*` đóng → mặc định `gemini-3.5-flash-lite`;
EP17 42, EP16 150 đề xuất, 0 lỗi). Chi tiết: `Plan.md` nhật ký 28/11.

## ▷ MỤC TIÊU 25–27/11 (người dùng 25/11): sửa và chốt nội dung + mục lục trong 2 ngày; chưa đóng quyển

**▷ (cũ, 27/11):** đi từ tổng thể đến đọc chốt Ch3.
1. Nạp `but-phap` rồi `van-phong-khoa-luan` (đã có mục 7 rà văn máy, luật giữ nét riêng, bảng thuật ngữ 27/11; Vale: `~/.local/bin/vale.exe --output=line <file md>`).
2. Tổng thể: người dùng nắm mạch cả quyển (Tóm tắt → Kết luận mục 2 đóng góp mới → mục lục), rồi đọc Ch3 với `docs/khoa_luan/ra_soat_ch3_2026-11-27.md` bên cạnh; mỗi chỗ người dùng sửa ghi vào `but-phap` mục 9.
3. Chốt Ch3 khi người dùng tự giải thích được từng đoạn; quyết B2 (thứ tự 3.4.2/3.4.3) trong lúc đọc.
4. Còn chờ người dùng: đọc 5 trích dẫn Ch4, cắt tóm tắt lặp 5 lần, slide/hỏi đáp theo đóng góp mới.

**▶ 27/11 (việc treo sau lượt văn phong/thuật ngữ):**
- [x] (28/11) Cập nhật `docs/khoa_luan/slide/kich_ban.md` và `hoi_dap_bao_ve.md` theo đóng góp mới (Kết luận mục 2), số 3 seed 10 ms, thuật ngữ mới (depthwise, LayerNorm, mixed precision, hệ giải mã, kết nối tắt) và bỏ ý "một seed đủ để đảo thứ hạng" khỏi phần đóng góp.
- [x] (28/11) Danh mục chữ viết tắt (`danh_muc_ky_hieu.md`): sửa `$k$` ("tích chập depthwise"), `GLU` ("hàm kích hoạt cổng tuyến tính"), `LN` ("chuẩn hoá theo chiều đặc trưng (LayerNorm)").
- [x] (28/11) B2 (nhánh ablation) và thứ tự 3.4.2/3.4.3: người dùng chốt **giữ nguyên**.
- [x] (28/11) Cắt phần tóm tắt kết quả đang lặp 5 lần (Mở đầu 7 thành điểm mốc nêu chiều không lặp số; Tiểu kết 3.7 và 4.5 rút gọn thành 2–3 câu nối chương; giữ Tóm tắt và Kết luận 1–2).
- [x] (28/11) Câu "Conformer gốc dùng decoder LSTM/transducer" đã kiểm trong [Gulati2020] (mục 3.2 "Conformer Transducer", "single-LSTM-layer decoder") và thêm vào 1.2.3.
- [x] **Gemini (Ch4 4.3.4) đã cài 27/11** (người dùng giao toàn quyền): `src/demo/llm_fix.py` + giao diện mới (thẻ podcast làm thẻ chính, trình phát nghe–đọc trong trang, bảng duyệt đề xuất, nghe 4 s quanh từ); bỏ nhãn [CHỜ CODE], đoạn 4.3.4 còn 3 câu; Hình 4.3 chụp lại. Kiểm: chạy thật trên Chrome với client Gemini giả.
- [x] (28/11, chạy thật: 42 + 150 đề xuất, 0 lỗi) **Người dùng dán khoá vào `gemini.local.env`** (gốc repo, đã gitignore cùng `Gemini.Neno.md`) rồi chạy `python -m src.demo.examples gemini`: gọi API thật lần đầu và lưu đề xuất cho 2 tập dựng sẵn (EP17, EP16 Vietcetera, đã phiên âm 27/11). Xong thì demo mở được cả hai tập kèm đề xuất mà không cần mạng; chạy bằng `scripts/chay_demo.bat`. Phải làm trước khi dựng Word và trước buổi bảo vệ.
- [ ] (chuyển lên ▶ 28/11) Người dùng đọc phần được trích của [BenKish2025], [Alabi2026], [Laptev2023], [Jung2022], [Le2021] (Ch4; mới kiểm mức tóm tắt).
- [x] Rà Ch4 xong 27/11 (`docs/khoa_luan/ra_soat_ch4_2026-11-27.md`): 21 nhận định; sửa 4.1.1, 4.1.2, 4.2, 4.3.3, 4.4.
- [x] Rà Ch3 xong 27/11 (`docs/khoa_luan/ra_soat_ch3_2026-11-27.md`): 18/18 nhận định truy được nguồn; 561/562, Spearman 0,964, cột video Bảng 3.3 đã kiểm lại.
- [x] (28/11) Đọc Phụ lục: người dùng nén 11 → 8 trang, AI rà lại; `.vale.ini`, `.vale/` đã commit.

**▶ 27/11:** văn phong đã chốt bốn luật mới (`but-phap` mục 1, 4, 7; humanizer nhập vào mục 7). Đã sửa đóng góp (Kết luận mục 2), Mở đầu mục 7, vài chỗ Ch3 (chi tiết: `Plan.md` nhật ký 27/11). **Phiên sau:** người dùng đọc Kết luận mục 2 mới và sửa bằng giọng mình; rồi đọc từng chương Ch3 → Ch4 → Ch2 → Ch1 → Mở đầu/Kết luận, mỗi chương AI rà theo `but-phap` mục 7 + soạn câu hỏi hội đồng. Chưa cập nhật slide/`hoi_dap_bao_ve.md` theo đóng góp mới.

**▶ PHIÊN SAU BẮT ĐẦU TỪ ĐÂY (người dùng cuối phiên 25/11): CHƯA CHỐT. Văn phong và cách hành văn chưa chốt → phiên sau
làm việc này trước.** Nội dung đã gọt trên md nguồn (mục 7 phương án) nhưng chưa phải bản chốt; chưa dựng Word vào `build/`.
Phiên sau, theo thứ tự:
1. Nạp `but-phap` rồi `van-phong-khoa-luan`; mở `docs/khoa_luan/phuong_an_chot_noi_dung_2026-11-25.md` mục 7 (danh sách
   đoạn đã đổi 25/11) và các đoạn AI viết còn treo (3.3.2, 4.1.1, 4.1.2, Lời cám ơn, lời MC slide Kết luận).
2. Cùng người dùng chốt văn phong và hành văn: hỏi người dùng muốn chốt theo cách nào (đọc từng chương, hay chọn đoạn mẫu
   rồi áp cả quyển) trước khi sửa; người dùng sửa bằng giọng mình, AI ghi mỗi lần sửa vào `but-phap` mục 9.
3. Hai quyết định còn treo bên dưới (gọt vòng 2, đổi tên mục).
4. Chốt nội dung + văn phong → code bước Gemini → dựng Word một lần vào `build/`; từ đó chỉ sửa trong Word.

Word chỉ dựng ở bản nội dung cuối đã chốt (người dùng xác nhận 25/11: tới lúc chốt sửa trên md nguồn, dựng Word một lần,
sau đó Word là nguồn duy nhất). Dựng thử để đếm trang: `python scripts/build_thesis_docx.py --out <scratchpad>`. Người
dùng: khảo sát, không viết lê thê. Phương án tổng thể + từng mục + phản biện "không có tính mới":
`docs/khoa_luan/phuong_an_chot_noi_dung_2026-11-25.md`.
- [x] Người dùng chốt 25/11: Q1 tách hai bảng · Q2 (i) Gemini là tính năng demo, quyển 2–3 câu, không số · Q3 đúng (Word
      chỉ dựng một lần khi chốt, sau đó Word là nguồn duy nhất) · Q4 đồng ý ba đóng góp.
- [x] 25/11 AI gọt trên md nguồn (phương án mục 7): Bảng 3.2 tách → Bảng 3.2 + Bảng 3.4 mới, bảng cũ 3.4–3.7 → 3.5–3.8;
      Mở đầu 6–7, 2.3 → Phụ lục A, 2.6, 3.3.2 → Phụ lục B, 3.3.4, 3.7, 4.1.1, 4.1.3, 4.3.4 (Gemini), Kết luận 2–3; trích
      dẫn nhiều khoá đã ra số. Dựng thử (scratchpad): **thân văn 59–60 trang**, chỉ −195 chữ (ước −1.000 sai, lý do ở mục 7).
- [x] (28/11, xong qua lượt cắt gọt hậu trường + nén phụ lục) ⛔ Người dùng: có gọt vòng 2 không (AI đề xuất danh sách trong câu trả lời 25/11, ~600 chữ, chuyển chi tiết đo sang
      phụ lục) hay giữ 59–60 trang.
- [ ] ⛔ Người dùng (còn mở): ba đổi tên mục tuỳ chọn (1.3.3, 3.4.3, 4.1.1).
- [x] (27/11) AI: code bước Gemini trong demo (`src/demo/llm_fix.py` + UI duyệt từng đề xuất) trước khi dựng Word chốt; người dùng
      tự đặt `GEMINI_API_KEY` ở biến môi trường để chạy thử (không dán khoá vào chat, không commit).
- [ ] Phiên sau: chốt văn phong + hành văn cùng người dùng (bước 1–2 ở trên), rồi mới chốt nội dung → dựng Word một lần
      vào `build/`.

## ▷ (14/11) rà quyển từng chút một từ trên xuống (bìa → Phụ lục) và đóng gói bản nộp

Đối chiếu review Fable 15/10 + Argon xong 14/11: người dùng "đã đầy đủ, không cần thêm" (ba câu đề xuất — Parakeet từ Việt
thấp nhất, B1 chậm nhất câu ngắn, giữ câu chêm tiếng Anh — **không thêm**). Còn mở: slide/kịch bản theo số 3 seed 10 ms;
việc C (Gemini + giao diện demo); điền `bia.json`; ⛔ GVHD tên đề tài.

**25/11:** 15–25/11 repo không đổi. Mốc "bản chính thức trước 20/11" đã qua; lịch `Plan.md` mục 2: bản đủ 27/11, nộp
30/11–06/12. Trạng thái gọn: `Plan.md` mục 3 (viết lại 25/11).

## ▷ 2026-11-12 — góp ý GVHD buổi gặp 07/11 (`docs/notes/trao_doi/gap_thay_2026-11-07.md`)

- [ ] ⛔ Người dùng: Bảng 3.2 tách thế nào để không bị đọc "so theo cột" giữa các nhóm khác điều kiện (phương án A
      trong ghi chú gặp thầy).
- [ ] **Người dùng chốt 12/11: thêm seed 43, 44 cho 10 ms** (B1, ConExtBiMamba, Conformer PE; không chạy Conformer
      không PE; 40 ms giữ nguyên). Mở lại quyết định 16/10 + đóng băng GPU 25/10. ≈ 107 GPU-h, 1,5–2 ngày.
      Commit `0090bd75` (cùng đợt seed 40 ms), `launch.py --from_scratch` (mới: bỏ rẽ nhánh v1). Phân bổ đề xuất:
      A B1 s43 · B B1 s44 · C Conformer PE s43 · D Conformer PE s44 · E ConExt s43 + s44. Quota đặt lại 14/11 07:00.
  - [x] Kiểm 12/11: lần 1 (21:21) lộ hai lỗi — D, E chưa được chia sẻ dataset (người dùng đã chia sẻ); image mặc định
        lên torch cu130 → wheel mamba không import → `launch.py` ghim `PINNED_IMAGE`. Lần 2 (21:31–22:16) cả 5 đạt;
        log `reports/results/probe_10ms_seed_2026-11-12/`.
  - [x] Quy tắc chốt trước: `docs/notes/ket_qua/seed_10ms_quy_tac_2026-11-12.md` (mốc dừng hết 17/11, chỉ dùng khi đủ 6 run).
  - [x] Phiên 1 cả 6 đạt (rc 0, 0 step loss không hữu hạn): B1 s43 15 ep, s44 14 ep; Conformer PE s43 16, s44 17;
        ConExt s43 25, s44 24. **Phiên 2 đẩy 07:16–07:17 13/11** (người dùng duyệt). Ước: ConExt xong trong phiên 2
        (~11:45); B1 cần phiên 3 ~4–4,5 h; Conformer PE phiên 3 ~1,5 h. Output nhỏ: `reports/results/seed_10ms_2026-11-12/`.
  - [ ] **▶ PHIÊN SAU BẮT ĐẦU TỪ ĐÂY (ghi 13/11 07:30):** 6 phiên 2 RUNNING (đã kiểm: quota tăng đều ~0,2 h/12′ mỗi
        kernel). Việc tiếp theo:
        1. `kaggle kernels status` 6 kernel `train-full-seed{43,44}-v2a-{mamba,conformer-relpos,conextbimamba}-s2`
           (tài khoản A, B, C, D, E, E). ConExt (E) dự kiến **xong hẳn trong phiên 2 ~11:30–11:45** (`finished: true`,
           38 epoch); A–D xong phiên 2 ~16:15–16:20.
        2. Tải output nhỏ **chỉ** `--file-pattern "(session_summary\.json|v2a_.*_s2\.log|metrics\.jsonl|config_s2\.yaml)$"`
           (đừng lấy `eval_val_epoch*.jsonl` — 3,4 MB/file, ~600 MB, không gitignore) vào
           `reports/results/seed_10ms_2026-11-12/<slug>/`, qua `accounts.mask()`.
        3. Kiểm: returncode 0, "bỏ 0 step loss không hữu hạn" mọi epoch, `latest.global_step` tăng đúng.
        4. Đạt → đẩy phiên 3 cho A–D (người dùng 13/11 đã cho "tiếp tục đẩy"):
           `python scripts/kaggle/train_full/launch.py --session 3 --from_scratch --push --model <m> --account <X>
           --tag seed<N> --extra --seed <N> --experiment_name <exp>` (tự ghim commit `0090bd75` + image). Ước phiên 3:
           B1 ~4–4,5 h, Conformer PE ~1,5 h → cả 6 xong ~21:00 13/11. Báo người dùng sau mỗi lần đẩy.
        5. Đủ 6 run ep37 → chấm theo `docs/notes/ket_qua/seed_10ms_quy_tac_2026-11-12.md` (checkpoint ep37 cần kernel
           eval GPU cho Mamba; Conformer chấm CPU được), rồi sửa Bảng 3.2/3.3/3.4, Hình 3.1, 3.3.2, 4.1, Kết luận,
           Tóm tắt, slide. Mốc dừng hết 17/11.
        **12:01 13/11:** ConExt s43, s44 XONG (phiên 2: rc 0, 38 epoch, `finished`, resume đúng, 0 step NaN; có
        `epoch37.pt` trong output kernel E). A–D phiên 2 vẫn RUNNING (quota A/B 13,77 · C 13,98 · D 13,62; E 26,56 h).
        **16:28 13/11:** A–D phiên 2 đạt (rc 0, resume đúng, 0 NaN; B1 s43 30 ep, s44 29 ep; Conformer PE s43 34, s44 33)
        → **đẩy phiên 3 lúc 16:28**. Ước xong: Conformer PE ~18:20–18:40, B1 ~21:00–21:10. Quota 16:26: A/B 17,5 · C 17,7
        · D 17,4 h. Đủ 6 run → bước 5 (chấm).
        **14/11 13:50:** cả 6 run XONG 38/38 epoch (phiên 3 A–D: rc 0, resume đúng, 0 NaN, có `epoch37.pt`).
        Chấm: `scripts/kaggle/train_full/collect_seeds_10ms.py --push` → dataset A `kltn-v2a-10ms-seeds-ep37` (6 ckpt,
        epoch 37, số tham số khớp Bảng 3.2); kernel `eval_gs2 --mode 10ms_seeds` (A, image ghim) **đẩy 13:58** → output
        về `reports/results/gs2_eval_2026-10-19/10ms_seeds/`. Rồi `python -m src.evaluation.score_clean_test` (ghi
        `clean_test_scored_2026-11-14_seed10ms/`, đối chiếu cột cũ trùng bản 16/10) và `python -m src.evaluation.score_gs2`
        (ghi `gs2_scored_2026-11-14_seed10ms/`). Kernel chạy thêm 203 câu clean-test: greedy seed 42 không có trong kernel
        này nên đối chiếu nạp đúng bằng val/val_unseen của checkpoint (`wer_val` trong ckpt).
        **14/11 ~15:00: CHẤM XONG** → `docs/notes/ket_qua/seed_10ms_ket_qua_2026-11-14.md`. Clean-test 3 seed: B1 14,71 ±
        0,36 · ConExt 17,34 ± 0,28 · Conformer PE 18,01 ± 2,06; B1 − ConExt −2,63 [−3,63; −1,70], B1 − Conformer PE −3,30
        [−6,42; −1,32] (A tốt hơn, 9/9), ConExt − Conformer PE không phân biệt được — cùng kết luận bản 1 seed.
        **14/11 chiều: ĐÃ SỬA QUYỂN** (người dùng "tiến hành sửa và viết lại quyển"): Ch3 3.2.1–3.2.3, Bảng 3.2/3.3/3.4/3.6,
        3.3.2 viết lại, 3.3.4, 3.4.1, 3.6, Tiểu kết; Hình 3.1 (hai khối cùng CI hai tầng, bỏ dòng ablation khỏi hình) và
        Hình 3.2 (thêm seed 10 ms) vẽ lại; Ch4 4.1.1, 4.1.2 ("bốn điểm" → hai điểm còn lại), 4.2, Bảng 4.1, 4.4; Mở đầu,
        Tóm tắt (VN + EN), Kết luận; Phụ lục A, B (thêm Bảng B.3, B.4); `hoi_dap_bao_ve.md` (+ câu Parakeet 80 ms CTC);
        `nguon_ch3.md`; `scripts/posthoc_10ms_seeds.py`. Build lại: 93 trang, thân văn 59. Sao lưu bản trước ở scratchpad
        phiên 14/11 (`backup_khoa_luan_2026-11-14`).
  - [ ] Người dùng: đọc đoạn AI viết lại (3.3.2 hai đoạn cuối, 4.1.1 đoạn "Một encoder có thể hơn…", 4.1.2), sửa bằng
        giọng mình, ghi `but-phap` mục 9.
  - [ ] Slide/kịch bản `docs/khoa_luan/slide/kich_ban.md` còn số 10 ms một seed (slide Chính xác, Đóng góp, Kết luận,
        "bước tiếp: seed ở 10 ms", "bốn khác biệt") → sửa + dựng lại deck, đăng cùng link.
        Quota 07:30: A 9,25 · B 9,25 · C 9,46 · D 9,11 · E 17,86 h; đặt lại 14/11 07:00. Ước cuối run: A–D ~22–23 h, E ~26 h.
  - [x] (cũ) **22:18 12/11 đẩy 6 run phiên 1** (`train-full-seed{43,44}-v2a-{mamba,conformer-relpos,conextbimamba}-s1`, 540
        phút). Phiên 1 xong ~07:30–08:00 13/11. Phiên 2/3: kiểm output (latest.pt, returncode 0, không NaN) rồi **hỏi
        người dùng** trước khi đẩy (`launch.py ... --session 2 --tag seed43 --from_scratch --account X --push`, tự ghim
        commit + image phiên 1). Ước: B1, Conformer PE 3 phiên; ConExt 2 phiên.
  - [x] Sau đó: Hình 3.1 vẽ lại hai panel ngang hàng (quyết định B kéo theo kết quả) — vẽ 14/11.
- [x] **(xong 27/11, τ = 10% từ thấp nhất theo hạng, đặt trước; không đo WER) C — người dùng chốt 12/11: phải làm, để phiên sau.** Gemini API sửa từ đánh đỏ trong tab Podcast + làm đẹp
      giao diện (thầy: "hơi đơn giản"). Thiết kế đã bàn: module `src/demo/llm_fix.py` (gửi đoạn phiên âm + tiêu đề/mô tả,
      đánh dấu từ tin cậy < τ; Gemini trả JSON {id, thay} chỉ cho từ đã đánh dấu; mốc thời gian giữ theo từ gốc); UI bảng
      đề xuất có cột "Nhận" + nút "Áp dụng" → xuất lại SRT/TXT/JSON/HTML; khoá `GEMINI_API_KEY` qua biến môi trường, không
      commit; ghi chú trên UI là văn bản được gửi tới Google. Còn chờ người dùng: τ chọn trên chuỗi val_unseen (không
      clean-test)? có đo WER trước/sau không? `pip install google-genai==3.2.0` bị ngắt giữa chừng 12/11 → kiểm lại.
- [x] `docs/notes/trao_doi/` vào `.gitignore` (12/11).
- [ ] Người dùng: hỏi lại thầy ý về hình audio dài/tốc độ (không nghe rõ).
- [x] Ôn câu trả lời Parakeet: FastConformer, **80 ms, CTC** (không phải 40 ms, encoder–decoder; encoder–decoder là
      PhoWhisper) → thêm vào `hoi_dap_bao_ve.md` (đã có 14/11; người dùng còn ôn).
- [ ] Tìm KLTN mẫu (Khoa/ngành) để đối chiếu bố cục — thầy giao tự tìm.

## ▷ 2026-11-03 — xử lý bản rà hành văn `docs/notes/review/phan_tich_hanh_van_2026-11-01.md` + thuật ngữ

Người dùng: "phần review đúng thì sửa, còn lại cái nào có lợi thì chỉnh"; **thuật ngữ không dịch tràn** ("attention",
không "tự chú ý"). Chi tiết đã sửa / không theo review: mục 5 cuối bản rà.

**Còn mở sau phiên 03/11 (phiên sau bắt đầu từ đây):** người dùng đọc–sửa bằng giọng mình các đoạn AI viết hôm nay
(4.1.1, câu đáp 3.3.2/3.4.4/3.5.2, Lời cám ơn, lời MC slide Kết luận) và ghi `but-phap` mục 9; điền nốt `bia.json`
(logo, niên khoá; tên đề tài chờ GVHD), phạm vi AI ở Lời cam đoan, liên hệ Phụ lục G, scan đề cương; quyết câu seed 42
trên slide. AI đề xuất tiếp (chưa làm): trang tự kiểm "làm chủ nội dung", soát cỡ chữ hình khi in (Hình 3.1 nhỏ).

- [x] Sửa Mở đầu, Tóm tắt, Ch1–Ch4, Kết luận, Phụ lục, danh mục ký hiệu (51 chỗ cụ thể + lượt thuật ngữ: attention,
      beam search, tokenizer, ablation, shallow fusion); Hình 4.1 vẽ lại nhãn "Beam search + LM". Luật mới ghi ở
      `van-phong-khoa-luan` mục 3, 5b và `but-phap` mục 8–9.
- [ ] Người dùng: đọc đoạn mới viết ở 4.1.1 (lối B + "Đồng ý là… Dẫu vậy…", chuyển từ 3.3.2) và câu đáp mới ở 3.3.2,
      3.4.4, 3.5.2; sửa bằng giọng mình nếu cần, ghi nhật ký `but-phap` mục 9.
- [x] Slide đồng bộ với quyển (deck bản 21, phòng tập bản 2, cùng link): thuật ngữ (attention, beam search, subsampling,
      greedy decoding) ở 14 slide chính + 3 slide dự phòng; đóng góp 3 "thứ hạng đổi theo cấu hình"; Đánh đổi bỏ "nhanh
      hơn 3–5 lần" khỏi lời nói, thẻ trên slide ghi "Parakeet đo fp32"; bìa lấy tên/MSSV/GVHD từ `bia.json`. Kết luận
      làm lại: tiêu đề trả lời câu hỏi mở đầu, độ nhạy CI 40 ms (−0,9 đến +1,3), dải "Đề xuất" (Kết luận mục 2), bước
      tiếp ở chân trang; thêm câu hỏi "đổi do độ phân giải hay do bốn khác biệt?". Tổng ước nói 13:42.
- [ ] Người dùng: đọc lời MC slide Kết luận mới (bản nháp AI) và sửa bằng giọng mình; quyết câu seed 42 ở slide
      Chính xác; điền ngày bảo vệ trên bìa.
- [x] Lượt hai (người dùng: "giải mã tham lam", "lấy mẫu xuống" cũng đổi; "đạt quyển chính thức trong hôm nay"):
      greedy decoding, subsampling (Hình 2.1, 3.5 vẽ lại); câu dẫn cho 14 bảng phụ lục; ba câu vấp ở Ch3; dấu thanh
      thống nhất kiểu cũ (33 chỗ "khóa" → "khoá"). Kiểm tự động: mọi hình/bảng/công thức/mục/trích dẫn khớp; 93 trang
      không tràn lề.
- [x] Build theo Mẫu 5 (`scripts/build_thesis_docx.py`): tên hình/bảng 11 đậm, chú thích bảng 10 nghiêng giữa, mục
      1.1.1 đậm không nghiêng, TLTK 11 trái; bìa chính + bìa phụ khung viền theo Mẫu 5 (không số trang); hai phiếu
      nhận xét theo Mẫu 6; Lời cám ơn nháp (`ket_luan/loi_cam_on.md`). Thông tin cá nhân đọc từ
      `docs/khoa_luan/bia.json` (gitignore); build in danh sách chỗ còn chờ điền (17 chỗ, tô vàng).
- [x] Rà chú thích lặp (người dùng: "Encoder (bộ mã hoá)" lặp): mỗi khái niệm chú thích một lần — ASR, CTC, WER đầy
      đủ ở Mở đầu, Ch1 bỏ ngoặc; encoder/attention không kèm bản dịch; MHSA, RTF, tên Conformer PE một lần; Tóm tắt
      đổi câu mở và câu hỏi cho khỏi trùng Mở đầu; Phụ lục C bỏ phần chép lại mục 3.1.3; sót "TỰ CHÚ Ý", "lấy mẫu
      xuống", "bộ tách token", "Điểm lưu mô hình" do ngắt dòng/chữ hoa đã sửa. Quyển: 92 trang, thân văn 59.
- [x] Rà lần hai cụm "X (chú thích)": S6 còn một lần (câu định nghĩa Ch1), câu (seed 42) trùng ở Phụ lục F bỏ,
      Danh mục chữ viết tắt thành bảng ba cột không ngoặc. Quét trên tệp Word đã dựng: 0 chú thích thuật ngữ lặp.
- [ ] **Người dùng điền nốt `docs/khoa_luan/bia.json`** (đã có họ tên, MSSV, bộ môn, GVHD; còn logo, niên khoá, học
      vị GVHD nếu có) rồi chạy lại build;
      viết phạm vi dùng AI ở Lời cam đoan, câu cám ơn riêng ở Lời cám ơn, liên hệ ở Phụ lục G; scan đề cương có chữ ký
      thay trang "Đề cương khoá luận"; kiểm tên trường chính thức trên trang Khoa.
- [ ] ⛔ GVHD: tên đề tài (hai phương án ghi trong `bia.json`), Mở đầu mục 8, dòng "KHÓA LUẬN TỐT NGHIỆP KỸ SƯ CNTT"
      có đổi cho ngành Trí tuệ Nhân tạo không.

## ▷ 2026-11-02 — slide dựng lại theo kịch bản 14 slide + phòng tập (người dùng duyệt kịch bản, cho ghi đè deck)

- [x] Deck cùng link https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ (phiên bản 18): 14 slide chính (~14 phút) theo sườn
      27/10, bản đồ 4 trạm (chính xác · chi phí · bên trong · dữ liệu), mỗi slide kết quả một câu khẳng định + biểu đồ vẽ
      lại từ `reports/results` + dải "Nghĩa là"; 8 slide dự phòng (rq1b, rq2b, mamba, kientruc, ngoaikenh, rq3, vidu,
      gioihan) đổi sang bảng màu mới; bỏ cauhoi, rq1, rq2, dongop. Ghi chú người trình bày = lời MC.
- [x] Phòng tập https://claude.ai/artifact/L64vHF56JxarhFQovnwFic: MC (lời nói mẫu) + biên tập viên (vai trò slide, phải nhớ,
      đừng nói, câu hỏi hội đồng); chế độ Nghe (đọc to, hai giọng), Tập (từ khoá + đồng hồ + bảng giờ), Hỏi đáp. Giọng
      tiếng Việt: dùng Microsoft Edge (máy này không có giọng Việt cài sẵn; Edge có 2 giọng trực tuyến).
- Nguồn: `docs/khoa_luan/slide/kich_ban.md` (lời MC/BTV/hỏi đáp) → `python docs/khoa_luan/slide/build_slides.py
  --deck-root <thư mục deck> --page-out <html>` dựng lại slide + trang; rồi đăng lại cùng link.
- [ ] Người dùng: xem deck; sửa lời MC bằng giọng mình trong `kich_ban.md` (ghi nhật ký sửa `but-phap` mục 9); tập theo
      phòng tập, canh tổng ≤ 14 phút; điền bìa (tên đề tài sau GVHD, họ tên, ngày).

## ▷ 2026-10-31 — xử lý bản thẩm định `docs/notes/review/phan_tich_kltn_theo_bieu_mau_2026-10-31.md`

Đã kiểm 31/10: đúng — demo lệch b (Tab câu ngắn dùng (iii) b = 4, Tab podcast dùng (iv) b = 2: `src/demo/app.py:150`);
Hình 4.1 còn chữ nháp ("relPE", "không đổi gì", "bổ sung A", P1–P3, "Bảng 3.4" sai số); Hình 3.5, 3.6, 4.2 lệch bảng màu
/phông/tên với Hình 3.2–3.4 và in chú thích trong ảnh; Hình 4.3 dấu chấm thập phân; danh mục ký hiệu chưa theo bảng chữ
cái (Mẫu 5 bắt buộc) và có viết tắt ít dùng (AMP 0, DDP 1, SRT 2, ZOH 2, U-WER 2 lần); TLTK [22] thiếu năm, [33] "và cộng
sự"; câu "chưa đo riêng phần đóng góp của từ ngoại" (3.3.4); tên trường mới trên web Khoa. Chưa kiểm được (PDF nhúng):
lịch bảo vệ 07–14/12, bỏ đĩa CD, vòng email GVHD → GVPB, thứ tự hồ sơ lưu chiểu. Đã cũ trong bản thẩm định: "chưa có
slide" (có từ 29/10); 11 câu trùng đã có phân tích độ nhạy + quyết định 19/10.

**Người dùng chốt 31/10:** 11 câu trùng không khai, không loại (ghi ở `data_audit_2026-10-19.md`); tên trường "Trường Đại
học Công nghệ Kỹ thuật" (TP.HCM); không UML, không sơ đồ triển khai (UML thuộc ngành Phần mềm ứng dụng); mốc nộp chưa có,
mục tiêu **bản chính thức trước 20/11**.

**AI làm, 0 GPU:**
- [x] 31/10 Bản gặp thầy `docs/notes/de_cuong_gvhd/bao_cao_gap_thay_2026-10-31.md` (bảng trong/ngoài kênh, đính chính số
      17/10, phần làm sau 17/10, 4 câu hỏi, kế hoạch) + đề cương cập nhật theo Mẫu 4 và bốn chương
      `docs/de_cuong/de_cuong_cap_nhat_2026-10-31.md` (bản 16/10 giữ làm lưu trữ).
- [x] 31/10 Demo: `app.py` dùng (iv), b đọc từ `grid_iv.json`; 25/25 đầu ra trùng `longform.Decoder` (kiểm bằng script,
      chưa mở giao diện Gradio).
- [x] 31/10 Hình: 4.1 vẽ lại; 3.5, 3.6, 4.2 đồng bộ bảng màu/phông/tên, điều kiện đo chuyển xuống tên hình; 4.3 chụp lại
      dấu phẩy; slide bản 17 thay ba ảnh.
- [x] 31/10 Danh mục ký hiệu theo bảng chữ cái, bỏ AMP, DDP, SRT, ZOH.
- [x] 31/10 TLTK: nơi, thời gian, trang theo Crossref/PMLR/MLSys; đủ 36/36 PDF; [26] năm 1/2026 (khoá `NVIDIA2026`); [25]
      bản LDC, câu 3.1.3 sửa thành "dựa trên"; 3.1.4 thêm câu GigaSpeech 2 là tập kiểm thử mù của Parakeet.
- [x] 31/10 3.3.4: thay câu "chưa đo riêng phần đóng góp của từ ngoại" bằng số đo hai tập.
- [x] 31/10 Lời cam đoan mẫu (`ket_luan/loi_cam_doan.md`) + Abstract tiếng Anh (cuối `ket_luan/tom_tat.md`).
- [x] 02/11 Bản Word nháp để ước khối lượng: `python scripts/build_thesis_docx.py` → `docs/khoa_luan/build/`
      (docx + PDF). 92 trang, thân văn (Mở đầu…Kết luận) 59 trang; 34 công thức đánh số bằng bảng 2 cột; mục lục, danh
      mục hình/bảng là trường Word; tiền văn số La Mã, thân văn từ 1. **Còn:** bìa thật (`bia.json`, logo), phiếu nhận
      xét, lời cám ơn, đề cương photo đang là trang giữ chỗ; soát định dạng theo bảng cỡ chữ Mẫu 5 (đang đặt tay: thân 13,
      chương 14, tên hình/bảng 12 đậm); bảng phụ lục, danh sách chưa soát từng trang.
- [ ] ~~ĐANG LÀM DỞ (31/10)~~ (ghi chú cũ, giữ để tra): dựng quyển Word Mẫu 5 bằng pandoc. Mới xong phần
      kiểm: Word 16 chạy qua COM, PyMuPDF, pandoc 3.8.2.1 (có `--lof/--lot`); đã trích từ Mẫu 5 bảng cỡ chữ, mẫu bìa (bảng
      có viền), phiếu nhận xét. Thử nghiệm: pandoc bỏ `\tag` → đánh số công thức bằng bảng 2 cột không viền (công thức
      hiển thị trong ô bảng chạy được); danh mục hình/bảng bằng trường `TOC \h \z \t "TenHinh,1"` (dấu phẩy; dấu chấm phẩy
      không chạy) được Word cập nhật đúng. **Chưa viết** `scripts/build_thesis_docx.py`; kế hoạch ở mục cuối nhật ký
      Plan.md. Tệp thử chỉ ở scratchpad.

**Người dùng quyết / làm:**
- [ ] ⛔ Người hiệu đính thứ hai ~30 câu (AI chuẩn bị bộ nghe–gõ mù + script chấm; AI khuyên làm).
- [ ] Sửa giọng bản gặp thầy + đề cương cập nhật, điền họ tên/MSSV/GVHD, gửi thầy.
- [ ] Lời cam đoan: điền phạm vi dùng AI thật (khớp Câu 10 `hoi_dap_bao_ve.md`), tên GVHD; Abstract: đọc lại.
- [ ] Mở PDF thông báo HKI/2026-2027 xác nhận lịch bảo vệ/nộp (AI không đọc được PDF nhúng).
- [ ] ⛔ Gặp thầy: tên đề tài (thư 08/10), đề cương nào đóng quyển + ký, rubric Mẫu 2 hay rubric Bộ môn, lịch gặp.

**Chỉ người dùng làm:** sửa văn bằng giọng mình (ghi nhật ký sửa `but-phap` mục 9), Câu 10 hỏi đáp, luyện viết tay công
thức (1.4), (1.17)–(1.20), (2.2)–(2.3), (3.1)–(3.2), quay video demo dự phòng.

## ▷ 2026-10-29 — người dùng giao AI "lọc và chọn"; nội dung quyển đã chốt

Bảng chọn lọc + mọi chỗ treo đã chốt: `docs/khoa_luan/chon_loc_noi_dung_2026-10-29.md`. Ch1–Ch4 không còn ô [CHỌN]/[HÌNH]/[VÍ DỤ].

- [ ] ⛔ GVHD: rubric Mẫu 2 hay CNPM · UML cho 4.3.1 · Mở đầu mục 8 (đề cương nào được ký).
- [ ] Người dùng: Câu 10 hỏi đáp (dùng AI tới đâu); đọc Ch1–Ch4, tự giải thích được từng đoạn (rubric Khoa).
- [x] 29/10: Mở đầu, Kết luận, Tóm tắt có nháp (`docs/khoa_luan/mo_dau/`, `ket_luan/`; nguồn + chỗ treo `mo_dau/nguon_mo_dau.md`).
- [x] 29/10: Phụ lục A–G (`docs/khoa_luan/phu_luc/phu_luc.md`), danh mục tài liệu tham khảo 36 mục theo Mẫu 5
      (`danh_muc_tai_lieu_tham_khao.md`, kèm bảng đổi khoá → số), danh mục ký hiệu và chữ viết tắt (`danh_muc_ky_hieu.md`).
- [x] 31/10 Tài liệu tham khảo: đủ 36/36 PDF, số trang/nơi đăng đã kiểm. Còn: người dùng đọc đoạn được trích từng mục; khi
      sang Word đổi khoá nháp `[Key]` → `[n]` theo bảng.
- [x] 29/10: slide dựng lại theo sườn 27/10, cùng link https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ (17 slide trình bày + 4 dự phòng; sửa #5, #6, #8, #10, #11, #16, #17).
- [ ] Người dùng: xem slide, điền bìa (tên đề tài sau GVHD, họ tên, ngày), tập nói theo ghi chú ~15 phút; chạy thử demo.
- [ ] AI tiếp: chuyển quyển sang Word theo Mẫu 5.
- [ ] ⛔ GVHD: Mở đầu mục 8 giữ/bỏ (theo đề cương được ký).

## ▷ 2026-10-28 — nháp Ch1–Ch4 đã có (`docs/khoa_luan/ch{1,2,3,4}/`), chờ người dùng đọc

- [ ] Người dùng đọc `ch1.md`–`ch4.md`; trả lời chỗ treo ở `nguon_ch{1,2,3,4}.md` mục 1 (mỗi tệp một bảng).
- [x] (chốt 29/10, AI theo ủy quyền) BPE 1.000: duyệt câu đề xuất ở Bảng 2.2 ("giá trị thử ban đầu, không dò; giữ để CTC head không đổi") hoặc cho lý do khác.
- [x] (chốt 29/10: nhận cả 10) Duyệt/bác 10 sửa chữ của bản rà 23/10 đã áp trong văn Ch3 (`ch3/nguon_ch3.md` mục 3); sửa note gốc theo đó.
- [ ] Khoá trích dẫn chưa có PDF: Dai2019, Watanabe2018, NVIDIA2025, Ma2024, VietSuperSpeech, NIST1997, Ali2025, BenKish2025,
      Alabi2026, Laptev2023, Jung2022, Le2021 (shallow fusion (1.7): [Hannun2014] có PDF 29/10).
- [ ] Viết tiếp: Mở đầu → Kết luận → Tóm tắt. Hình 1.1, 2.1–2.3, 3.1: có PNG 29/10 (`reports/figures/{kien_truc,clean_test}/`) — người dùng xem; 1.1 giữ hay bỏ.
- [x] Ch1: rà độc lập xong 29/10 (`ch1/nguon_ch1.md` "Rà soát 29/10"). ~~Kiểm ví dụ tách BPE *nghỉ ngơi*~~ xong 29/10: khớp tokenizer thật (`nguon_ch1.md` #5).
- [x] 29/10: CI Conformer PE + LM − Parakeet FT trong kênh = +1,17 [+0,27; +1,99] → văn Ch3 3.3.4, Ch4 4.2, hỏi đáp đã sửa
      thành "kém 1,2 điểm (CI…)"; Hình 3.1 forest plot `reports/figures/clean_test/fig_forest_cap_encoder.png`. Người dùng duyệt câu + hình.
- [ ] Slide (deck 20/10, giữ link): dựng lại theo sườn chốt 27/10 **sau khi** người dùng duyệt chương. Sửa: #17 "40 ms không phân
      biệt được cả ngoài kênh" (sai: ngoài kênh ConExt > B1); #16/#17 "audio dài chưa đo" (đã đo 3.4.4); #8 ghi chú quy +5,4 điểm cho
      PE (ablation khác 4 điểm); #5 tiêu đề "Ba cách đặt Mamba"; #6 lý do fp32 (NaN fp16, T4 không bf16), ký hiệu h_t → s_t; #11
      "kiểm trực tiếp Jiang" → "phù hợp", "~4 lần" → "3–4,5 lần"; #10 "ngang Parakeet"; "độ phân giải khung" → theo [CHỌN] 2.
      Thêm: ngoại suy độ dài, bên trong encoder (Δ, M3), ứng dụng + demo, ba điểm mới; forest plot → slide dự phòng.
- [ ] (Ch1–Ch4 đã rà 29/10.) Docstring lỗi thời `src/models/conformer_relpos_encoder.py` dòng 15–16 (ablation thật là torchaudio) — người dùng quyết sửa.

## ▶ PHIÊN SAU BẮT ĐẦU Ở ĐÂY (đóng phiên 2026-10-27 ~23:50)

Tổng kết phiên 26–27/10: `Plan.md` mục 7, mục cuối "2026-10-27 — TỔNG KẾT PHIÊN". Trạng thái mọi bổ sung (bảng):
`docs/notes/review/danh_gia_bo_sung_2026-10-26.md` mục 4 "Trạng thái 27/10". **Không còn thí nghiệm nào đang chạy.**
Số liệu đóng băng **08/11** (`Plan.md` mục 2).

**Kết quả phiên (đã ghi note, đủ số):**
- A ngữ cảnh tiêu đề: (iii) tên file và (iv) tiêu đề có dấu + mô tả — B-WER giảm (8/9, 9/9 run) nhưng CI chứa 0 → không phân
  biệt được; WER không đổi. `docs/notes/ket_qua/bo_sung_A_ket_qua_2026-10-27.md`.
- B hộp đen Mamba: Δ nhỏ ở khung lặng (40 ms), không reset ở ranh giới từ, Conformer nhìn 2–3 s mọi lớp, Mamba hẹp dần.
  `bo_sung_B_ket_qua_2026-10-27.md`.
- Sản phẩm phiên âm podcast dài → phụ đề: P1 tự cắt +0,20 [+0,07; +0,37]; P3 AUROC 0,940; P2 1 giờ ≈ 2,6 phút CPU.
  `san_pham_podcast_ket_qua_2026-10-27.md`; hướng dẫn `docs/huong_dan_san_pham.md`; hình `reports/figures/san_pham/`.
- Audio dài nguyên chuỗi: cả ba encoder kém đi khi cửa sổ dài (mọi CI ≠ 0); Mamba vs Conformer không phân biệt được;
  Mamba RTF/RAM không đổi, Conformer 10–13 GB ở 5,5′. `audio_dai_nguyen_chuoi_ket_qua_2026-10-27.md`.
- Bản ghi Vietcetera: không công bố (`transcriptSSR` chỉ là id). `docs/notes/du_lieu/vietcetera_transcript_2026-10-27.md`.
- Viết/bảo vệ: thông điệp mở đầu + sườn slide CHỐT (`Plan.md` mục 4); mục lục cập nhật (`docs/khoa_luan/muc_luc_de_xuat.md`
  mục 5b, ~64,5 tr); khung 3.4.4/3.6/4.3 (`docs/khoa_luan/ch3_khung_bo_sung_2026-10-27.md`, số cuối); bảng hỏi đáp 24 câu
  (`docs/khoa_luan/hoi_dap_bao_ve.md`).

**Người dùng (chặn văn xuôi / quyết định):**
- [ ] Bài tập văn phong Phần B: ~6 đề (2, 5, 8, 10, 14, 15) — `docs/khoa_luan/bai_tap_van_phong.md` từ dòng 152.
- [ ] 5 mục [CHỌN]/[GVHD] cuối `muc_luc_de_xuat.md` + chọn Hình 3.7 (`reports/figures/mamba_blackbox/fig_a_*` hay `fig_b_*`).
- [ ] Điền bảng hỏi đáp: Câu 10 (dùng AI), Câu 12 (lý do BPE1000), Câu 13 (Colab → Kaggle).
- [ ] ⛔ Duyệt **commit** (≈ 2 ngày việc chưa commit, danh sách dưới) — AI quét khoá + username Kaggle trước khi push.
- [ ] ⛔ Gặp thầy + bản 1–2 trang: sửa câu "kém 0,6B chỉ 1–3,5 điểm" (báo cáo 17/10) bằng số GS2; báo A/B/sản phẩm/audio
      dài; hỏi tên đề tài (đơn 08/10) + đề cương mới + "Con-Former"/"Conformer". AI soạn được ngay khi người dùng bảo.
- [ ] ⛔ Gộp demo (người dùng "tạm để y"): gộp trọn (AI khuyên) · chỉ gộp lõi · giữ nguyên.

**AI làm được ngay, 0 GPU (đánh giá cuối phiên: KHÔNG cần thêm thí nghiệm nào; còn thiếu là phần cho quyển + thủ tục):**
1. [x] CI chênh trong kênh Conformer PE + LM vs Parakeet tinh chỉnh — xong 29/10: +1,17 [+0,27; +1,99] (`ch3/nguon_ch3.md` #6).
       Còn: thông điệp 3 trong `Plan.md` mục 4 và slide vẫn ghi "~1,2 điểm" không CI — sửa khi dựng lại deck.
2. [x] 29/10: Hình 3.1, 2.1–2.3, 1.1 có PNG; Bảng 4.2 và dòng CPU Bảng 4.1 đã có trong nháp Ch4 (kiểm khớp note). Dòng cũ: Hình 2.1–2.3 kiến
       trúc (vẽ bản in); Hình 1.1 CTC (vẽ hoặc bỏ); dựng Bảng 4.2 (P1–P3 + A); cập nhật dòng CPU của Bảng 4.1 bằng số P2.
3. [x] 29/10 lượt 3: không thấy công bố phân tích Δ/attention ẩn trên encoder ASR Mamba; nguồn liên quan (LongMamba ICLR 2025) ở `ch3/nguon_ch3.md` mục 5. Dòng cũ: Quét nguồn thêm (~15′) trước khi viết 3.6: phân tích Δ / attention ẩn trên encoder ASR Mamba (mới 2 lượt).
4. [ ] Slide: dựng lại theo sườn đã chốt (artifact cũ 20/10, 14 slide) + hình mới — sau Ch3/Ch4 hoặc trước buổi gặp thầy.
5. [ ] Viết văn xuôi theo khung — sau bài tập văn phong.

**Tuỳ chọn (người dùng quyết, 0 GPU):** người hiệu đính thứ hai cho ~30 câu clean-test để đo độ đồng thuận (gỡ câu hỏi
"một mình em sửa nhãn"; tốn ~1–2 giờ của một người khác; vẫn chỉ để báo cáo). Không khuyên: thêm fine-tune, dấu câu phụ
đề, sửa luật tự cắt, đẩy demo công khai.

**Chưa commit (trước khi push quét khoá + username Kaggle):** code `src/evaluation/{bias_title,lm_decode,long_audio,
long_audio_score}.py`, `src/demo/{app,longform}.py`, `src/analysis/`, `scripts/fig_{mamba_m3,san_pham_quy_trinh,pareto_cpu,
audio_dai}.py`, `requirements.txt`, `ARCHITECTURE.md`, `TODO.md`, `Plan.md`; note `docs/notes/ket_qua/{bo_sung_*,san_pham_podcast_*,
audio_dai_nguyen_chuoi_*}`, `docs/notes/du_lieu/vietcetera_transcript_2026-10-27.md`, `docs/huong_dan_san_pham.md`; kết quả
`reports/results/{bias_title,mamba_blackbox,longform,long_audio}_2026-10-27/` (long_audio `hyps/` ~10 MB — xem có nên track);
hình `reports/figures/{mamba_blackbox,san_pham,audio_dai}/`. **Không commit:** `data/processed/*` (trang Vietcetera, chuỗi
audio, demo, ảnh chụp có thanh dấu trang); `docs/khoa_luan/`, `docs/notes/review/` (đã gitignore).

**Treo cũ (chưa đổi):** (C) thêm mô hình fine-tune — AI: không. Chi tiết các khối cũ dưới đây.

**(Đã xong — giữ để tra) Kế hoạch nương theo từ 26/10** (người dùng chọn A + B; 0 GPU, không train; ý tưởng + nguồn ở `Plan.md` 26/10).

1. [ ] **A — Tiêu đề tập podcast làm ngữ cảnh cho tên riêng/từ ngoại** (~1,5–2 ngày, CPU).
   - Trước khi chạy, ghi quy tắc vào note mới `docs/notes/ket_qua/`: danh sách thưởng = từ trong tiêu đề tập; điểm thưởng
     chốt trước (không chọn trên clean-test); đo WER, B-WER, U-WER (Le 2021); 9 run 40 ms, beam/LM giữ cấu hình đã khoá;
     bootstrap theo video; lợi nhỏ vẫn báo nguyên.
   - **Người dùng:** chép 29 tiêu đề có dấu của 29 video giữ riêng (~15′).
   - Code: mở rộng `src/evaluation/lm_decode.py` nhận danh sách từ theo video (thêm vào từ điển + điểm thưởng trong LM);
     log-prob 40 ms: `checkpoints/v2a_s4_seeds/logprobs/` (seed 43/44), `D:/Model/kltn_checkpoints/logprobs_v2a_s4` (seed 42).
   - Demo: thêm ô "tiêu đề tập".
2. [ ] **B — Mở hộp đen Mamba** (~1–1,5 ngày, CPU).
   - Quy tắc chốt trước: Δ trung bình quanh ranh giới từ (căn chỉnh CTC) so với giữa từ; Δ ở từ đệm/lặng so với từ thường;
     khoảng cách trung bình của attention ẩn (Ali 2025) và attention Conformer theo lớp, 10 ms và 40 ms. Câu chọn theo quy
     tắc cố định (vd. ngẫu nhiên seed 42 từ val_unseen), không chọn theo hình.
   - Code: lấy Δ, B, C từ `src/models/mamba_ref.py`; attention từ khối MHSA Conformer; hình cho Ch2 + slide.
3. [ ] **Viết (đường găng):** thứ tự khối 23/10 (bài tập văn phong → 2.2.1 → Ch2); Ch3 từ `ch3_khung.md`.

Treo, chờ người dùng (chưa làm):
- [ ] ⛔ Gặp thầy tuần này + bản 1–2 trang: bảng trong/ngoài kênh, 5 nhận xét đánh đổi, 3 điểm mới, cập nhật câu "kém 0,6B
      chỉ 1–3,5 điểm" của báo cáo 17/10 bằng số GS2 (ngoài kênh 8–16 điểm). Tác tử A khuyên làm trước mọi bổ sung.
- [ ] ⛔ (1) WER audio dài · (2) công cụ phiên âm dài + SRT · (3) tốc độ CPU/Pareto · (C) độ tin cậy + tô màu · thêm mô hình
      fine-tune.
- Tác tử B/C/D dừng 26/10 trước khi báo cáo (hết token): chưa có tổng quan audio dài, số đo CPU, phản biện.

## ▷ Khối 2026-10-23

Chi tiết: `Plan.md` mục 7, "2026-10-23".

- [ ] **Người dùng:** viết tay đề ở `docs/khoa_luan/bai_tap_van_phong.md` Phần B (≥ 5–6 đề, đủ các loại đoạn) → AI rút
      giọng, ghi skill `van-phong-khoa-luan` mục 1/10, viết lại để so → viết 2.2.1 → trọn Ch2.
- [ ] **Người dùng:** 5 mục [CHỌN]/[GVHD] cuối `docs/khoa_luan/muc_luc_de_xuat.md` → AI sửa "Phần NỘI DUNG" đề cương mới cho khớp.
- [ ] **Hỏi người dùng:** áp các sửa chữ của bản rà phương pháp 23/10 (GS2 B1 − ConExt; mô tả CI hai tầng; câu nhân quả
      "không lấy mẫu xuống"; sd seed; "kiểm trực tiếp Jiang"; khai lmw/ws dò trên val_unseen; GPU-giờ là giờ tường).
- [ ] Mẫu thử 2.2.1: kiểm ô [CẦN KIỂM] (Jiang dùng chung phép chiếu vào–ra?) bằng hình 2 bài gốc.

## ▷ Khối 2026-10-20

20/10: GS2 xong toàn bộ; khung Ch3 cập nhật + trích dẫn đã kiểm; bản tổng hợp kết quả + phân tích đánh đổi + bộ slide
phác (artifact riêng tư https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ). Chi tiết: `Plan.md` mục 7, "2026-10-20 (đóng phiên)".

- [ ] **Người dùng:** điền cột Chốt `docs/notes/ket_qua/tong_hop_ket_qua_2026-10-20.md` (6 dòng [CHỌN]) + mục 5 `danh_gia_danh_doi_2026-10-20.md`.
- [ ] **Người dùng:** giữ/bỏ giới hạn "clean-test đã được nhìn trong giai đoạn thiết kế" (`ch3_dulieu_phuongphap_nhap.md` mục 6).
- [ ] **Slide:** người dùng xem slide tham khảo (Hung-yi Lee Mamba, sigport Conformer…, `Plan.md`) rồi chốt hướng; 17 slide ~19–20′ (Mẫu 3: 15′, tối đa 20′).
- [ ] Hình 3.2 forest plot PNG cho Ch3 (0 GPU).
- [ ] ⛔ Thêm mô hình fine-tune? (AI: không; người dùng chưa chốt). GPU A khoá; đóng băng GPU 25/10.

## ▷ Khối 2026-10-17 (phần lớn đã xong)

17/10 người dùng chốt 8 mục treo (`Plan.md` mục 4, dòng 17/10); **đóng băng GPU giữ 25/10**. Đã làm: Hình 3.5 vẽ lại
(40 ms tb 3 seed), khuyến nghị Ch4 viết lại (`ket_qua_cuoi_khung` cuối mục 3), gitignore `data/Test_micro/`, ghi duyệt
quy tắc âm tiết + `sticky_words` vào note rq3. Dashboard GVHD đã có hình cho Bảng 3.1–3.3 (forest plot cặp), 3.4a/b,
3.6, 3.8 — số khớp chấm chung; **chưa cập nhật Hình 3.5 mới lên dashboard**.

- [x] **A — so với pre-train trên clean-test (19/10)**: `python -m src.evaluation.compare_pretrained`; bảng ở `docs/notes/ket_qua/so_sanh_hien_hanh_2026-10-19.md` mục A.
- [x] **B — eval GigaSpeech 2 vi test (xong 20/10):** đủ mọi hệ thống; `score_gs2` → `gs2_scored_2026-10-19/`; note `so_sanh_hien_hanh` B.3c; khung Ch3 3.3.6 + Bảng 3.5b + 3.5.2. Parakeet zs 12,66% (E). Quyết định thêm mô hình fine-tune: người dùng chờ số Parakeet (đã có) — hỏi lại.
- ⛔ **GPU tài khoản A tạm khoá (người dùng 19/10)** — không đẩy kernel GPU lên A cho tới khi người dùng mở lại.
- [x] **Trùng nội dung clean-test ↔ train (19/10)**: 11/203 câu — người dùng chốt bỏ qua, giữ 203 câu, không khai báo.
- [ ] Việc tay: gửi đề cương mới + xin lịch GVHD 19–25/10 (gấp nhất).
- [x] Hình WER val_unseen theo GPU-giờ (gộp hình 1 + 2 khung Ch3) — `scripts/fig_wer_gpu_hours.py`, note RQ2 cuối.
- [x] Kiểm định dấu theo video — `src/evaluation/video_sign_test.py`; đồng thuận bootstrap mọi cặp (note clean-test cuối).
- [x] L3 "nhại" — `src/evaluation/label_echo.py`, note rq3 mục 6 (học nhãn giả nhại 15–24% vs đối chứng 9–13%).
- [ ] Câu "lần đầu đo trên tiếng Việt" (chỉ có trong review/khung, chưa vào đề cương): khi viết Ch1/Kết luận dùng "theo phạm vi tra cứu" hoặc quét VLSP/ACL 1–2 h.
      26/10 quét nhanh (~20′, 6 lượt Anh + Việt): không thấy công bố Mamba cho ASR tiếng Việt; Zevallos 2025 (9 ngôn ngữ, kiểm
      PDF) và MLMA arXiv:2510.18684 (6 ngôn ngữ châu Âu) không có tiếng Việt; bài VietSuperSpeech arXiv:2603.01894 (HTML v1)
      không báo WER nào, kiểm nhãn tay không có cỡ mẫu/tỉ lệ lỗi. Chưa quét kỷ yếu VLSP → giữ "theo phạm vi tra cứu".
- [x] Nhận xét sd seed relPE ~3× Mamba — note clean-test bổ sung 17/10.
- [ ] Commit (chờ người dùng bảo): gồm `error_analysis/`, seed, Plan/TODO, note, script; 20/10 thêm `eval_gs2.py`, `decode_cpu.py`, `launch_cpu.py`, `score_gs2.py` + output `gs2_eval_2026-10-19/`, `gs2_scored_2026-10-19/` (rà username/dữ liệu gated trước khi add).
- [ ] **Khung Ch3 đã soạn** `docs/khoa_luan/ch3_khung.md` (17/10, gitignore): người dùng rà văn phong + 3 chỗ [CHỌN]/[CẦN KIỂM] → chuyển Word.
- [ ] Hình cho Word: hình RQ1 trên dashboard là d3 → cần bản PNG (script matplotlib từ cùng CSV, hoặc chụp màn hình).

## ▷ Khối 2026-10-16 ~18:20 (mục 2–3 đã chốt 17/10)

1. **L3 xong, đã chấm chung** (16/10 17:11–18:10): 6/6 run seed sạch; kernel `dump-seeds-v2a-s4` (A, 2,6′); beam+LM;
   `reports/results/clean_test_scored_2026-10-16_chung/`. **40 ms: cả 3 cặp "không phân biệt được ở 3 seed"** (greedy và
   beam+LM); relPE seed 42 là run tốt nhất trong 9 run. Số + nhận xét: `clean_test_results_2026-10-15.md` mục "Lần chấm
   chung 2026-10-16". **Báo người dùng/GVHD** — đổi KL1 40 ms so với bản seed 42.
2. **Cần người dùng xem lại** (không tự sửa): khuyến nghị Ch4 "câu ngắn → Conformer relPE 40 ms" (dựa WER seed 42) —
   ghi chú ở `ket_qua_cuoi_khung` KL1; đề cương mới + 4 Google Doc trên Drive còn câu "relPE 40 ms tốt hơn" nếu có.
3. **16/10 tối xong (2 agent song song, đã kiểm lại):** Bảng 3.6 (40 ms tb ± sd 3 seed + CSV từng seed) và **Hình 3.4
   1×2** (người dùng yêu cầu; `scripts/rq2_final_tables.py`, Hình 3.5 chỉ vẽ khi `--fig35`, file giữ nguyên byte — người
   dùng "tạm để"); **Bảng 3.8** phân rã lỗi (`src/evaluation/error_breakdown.py` → `reports/results/error_analysis/
   clean_test_2026-10-16/`, note `rq3_phan_ra_loi_2026-10-16.md`; khớp WER bảng chính 29/29 hệ thống, lệch 0).
   `score_clean_test.py` tách `load_hypotheses()` — kết quả trùng byte bản `_chung`. **Chờ người dùng duyệt:** (a) quy
   tắc tách âm tiết (note rq3 mục 1, có 3 chỉnh sửa phát sinh khi assert, trước khi in số); (b) số từ dính ep28: định
   nghĩa trong repo `sticky_words` cho 444/190/153/91/8, khác note `glued_words` 15/10 (387/159/137/86/5, script ngoài
   repo) — chọn bộ nào; (c) commit `reports/results/error_analysis/` không; (d) các câu agent sửa thêm trong
   `rq2_ket_qua_cuoi_2026-10-16.md` (điểm 5 "≤ 21%", dòng hạn chế).
4. **Sao lưu checkpoint:** staging `D:/Model/kltn_drive_backup/checkpoints_kltn_2026-10-16/` (39 file, 3,4 GB: Parakeet FT + 13 ep37
   bảng chính + 7 phụ lục v1 + LM + config, README, SHA256SUMS); thư mục Drive `checkpoints_kltn_2026-10-16` đã tạo —
   **người dùng kéo thả nội dung vào**, rồi kiểm đủ 39 file. Parakeet FT đã tải về 16/10 (bản gốc `D:/Model/kltn_checkpoints/parakeet_ft/`).
4b. **Demo + dashboard (16/10 tối):** demo 7 mô hình ep37 + beam+LM chạy (`python -m src.demo.app`, mở ẩn danh vì IDM);
   dashboard GVHD https://claude.ai/artifact/N9y2mpE5kgL15XNcvcAL3S (người dùng bật Share). `data/Test_micro/*.txt|md` chưa
   gitignore — hỏi người dùng trước khi commit.
5. Kế tiếp không cần GPU: L6 (RQ3, `error_analysis.py` trên bản hiệu đính, gồm 6 run seed), L7, khung Ch3. Sao lưu
   checkpoint ep37 mọi run lên Drive (seed: `checkpoints/v2a_s4_seeds/dataset/`, 6 × ~56 MB; log-prob ~130 MB/run ở
   `checkpoints/v2a_s4_seeds/logprobs/`).
6. Việc tay người dùng: đề cương mới → Word → GVHD + xin lịch 19–25/10; duyệt mục lục mới; kéo thả PDF lên Drive.
7. Chưa commit: kết quả seed (`reports/results/train_full/v2a-s4-*/seed4*/`, `decode_v2a_s4_seeds/`,
   `clean_test_scored_2026-10-16_chung/`), `score_clean_test.py` (OUT), 2 note, `Plan.md`, `TODO.md`.

## ▷ Khối cũ (ghi 2026-10-15 khuya — phần lớn đã xong 16/10)

1. Đọc cùng người dùng: `review_fable_2026-10-15.md` (phương án), `review_fable_scorecard_2026-10-15.md` (điểm +
   việc kế tiếp), `ket_qua_cuoi_khung_2026-10-15.md` (bảng/kết luận viết sẵn). 12 mục ⛔ đã chốt 16/10.
2. Sau khi chốt: L1 (tải output, 0 GPU) → L2 (kernel dump log-prob sau reset quota 17/10) → L3 (6 run seed) theo
   mục 🟡. Mỗi lần đẩy kernel: báo ngay, ghi `Plan.md`.
3. Việc tay song song (không chờ GPU): đề cương mới → Word → gửi GVHD + xin lịch tuần 19–25/10; dựng khung Ch3.
4. Chưa commit: `Plan.md`, `TODO.md`, `CLAUDE.md`, `configs/scoring/`, `src/evaluation/score_clean_test.py`,
   `src/evaluation/vi_syllable.py`, `src/data/word_tags.py`, `src/data/correct_clean_test.py`, manifest clean-test,
   `reports/results/clean_test_scored_2026-10-15/`, `scripts/kaggle/{dump_logprobs,whisper_advisor}/`, các note mới
   (`clean_test_entities`, `clean_test_results`, `de_cuong_moi_nhap`, `glued_words`, `phan_bien`, `prompt_review_fable`,
   `review_fable*`, `ket_qua_cuoi_khung`, 2 file lưu trữ). Rà repo public trước khi commit (hỏi người dùng).

## ⛔ Chờ người dùng chốt

**12 quyết định sau rà soát: ĐÃ CHỐT 2026-10-16** theo khuyến nghị review mục 4 (ghi `Plan.md` mục 4). Khác review:
tiêu chí 3 seed = bootstrap hai tầng (`conextbimamba_gap_2026-10-12.md` mục **9.6**, thay điều 4a/5 của review 2.3);
10 ms giữ 1 seed, không cổng seed. #11 chốt 16/10: `canon_tone` (vị trí dấu thanh) trong scorer, áp ở lần chấm chung.

Mục mở cũ còn giữ: ngày gặp GVHD gần nhất/kế tiếp (ghi `Plan.md` mục 6); tên đề tài trên bìa (`Conformer` hay
`Con-Former`); hình thức nộp (biểu mẫu 2018); dạng "thiết kế" Ch2; bản `.docx` đề cương nào là bản đã nộp (Q4 cũ).

## 🟡 Sẵn sàng làm ngay (theo thứ tự; chi tiết review mục 2.2)

- [x] **L1 — tải output còn thiếu (0 GPU-h).** ✅ 16/10: B relPE 10 ms s3 COMPLETE, 38/38, returncode 0, 0 nonfinite,
      19,2 GPU-h, encoder 12,73M; file nhỏ ở `reports/results/train_full/v2a-conformer-relpos/s3/`; `epoch37.pt` có trên Kaggle
      (cột size của `kaggle kernels files` sai, chưa kiểm dung lượng). **Còn:** kiểm 3 nhánh 10 ms còn `epoch37.pt`. Bản cũ: B `train-full-v2a-conformer-relpos-s3` (10 ms, đẩy 14/10 01:10): kiểm
      status, `session_summary.json` (returncode 0, `latest.epoch` = 37, `finished`), tải file nhỏ
      `kaggle kernels output <kernel> -p reports/results/train_full/v2a-conformer-relpos/s3 --file-pattern '.*\.(json|jsonl|log|csv)$'`
      (tài khoản B: đặt `KAGGLE_CONFIG_DIR` trỏ tới thư mục khoá của B, ngoài repo). Kiểm 3 nhánh 10 ms (`v2a-mamba` B, `v2a-conextbimamba` A,
      `v2a-conformer` A) còn `latest.pt`/`epochs/epoch37.pt` trong output. **Không in WER relPE** cho tới khi quyết định
      #6 chốt. Nếu output B mất → báo người dùng (review 5.2: chạy lại ~18 GPU-h chỉ nếu xong trước 25/10).
- [x] **L2 — kernel dump log-prob (~0,3 GPU-h, sau reset 17/10).** ✅ 16/10 xong (5,5′; số ở `clean_test_results` bổ sung 16/10) ▶ 16/10 08:34 đẩy A `dump-greedy-v2a-10ms`
      (`scripts/kaggle/dump_greedy_10ms/`, dataset `kltn-v2a-10ms-ep37`; chỉ greedy, không log-prob — 10 ms quá lớn) →
      tải `greedy.json` vào `reports/results/dump_greedy_10ms_2026-10-16/` → `python -m src.evaluation.score_clean_test`
      (đã thêm 5 hệ thống, ghi `clean_test_scored_2026-10-16/`). Bản cũ: Mở rộng `scripts/kaggle/dump_logprobs/` cho 4
      checkpoint ep37 10 ms (relPE, B1, ConExt, Conformer không PE) trên clean-test + nửa dev val_unseen; cùng kernel
      giải mã Parakeet fine-tune `best.pt` (2,27 GB, output `finetune-parakeet-main` A) trên clean-test. Rồi
      `python -m src.evaluation.score_clean_test` (bổ sung hệ thống mới) → cập nhật `clean_test_results_2026-10-15.md`.
- [x] **L3 — 6 run seed 40 ms (~32 GPU-h).** ✅ 16/10 xong: 6/6 sạch, GPU-h ConExt 4,93/4,88 · relPE 4,93/5,28 · B1 5,98/5,80; chấm chung 18:10. ▶ 16/10 08:36 đẩy B relPE seed43/44 + C B1 seed43/44 (`launch.py --tag
      seed<N> --commit 0090bd75 --extra --seed <N> --experiment_name v2a_s4_<model>_seed<N>`); A ConExt ×2 đẩy 08:49 → **6/6 đang chạy**. Tiêu chí đã ghi note gap 9.6. Bản cũ: Trước khi đẩy: ghi tiêu chí review 2.3 vào
      `conextbimamba_gap_2026-10-12.md` mục 9.6 (người dùng duyệt). Config `configs/v2a/model_*_sub4.yaml` y nguyên,
      chỉ `--seed 43` / `44` + `experiment_name` riêng (kiểm `launch.py --help`: `--tag`, `--extra`); ep37; cuối kernel
      dump log-prob clean-test + nửa dev. Phân bổ: A ConExt ×2 (≈4,9 h/run) · B relPE ×2 (≈5,3) · C B1 ×2 (≈6,0);
      2 kernel song song mỗi tài khoản. Theo dõi 10′ đầu; kẹt cấp máy → huỷ, đẩy lại cùng seed. Tải output nhỏ vào
      `reports/results/train_full/v2a-s4-*/seed43|44/` ngay khi xong.
- [x] **RQ2 hoàn chỉnh (16/10):** Bảng 3.6, 3.7, điểm giao, điều kiện số học, Hình 3.4, 3.5 — `scripts/rq2_final_tables.py`,
      note `docs/notes/ket_qua/rq2_ket_qua_cuoi_2026-10-16.md`. Chạy lại khi seed về (GPU-h, WER 40 ms trung bình 3 seed).
- [x] **Quy trình chấm seed** ✅ 16/10 chạy đủ 5 bước (OUT → `clean_test_scored_2026-10-16_chung/`). Bản gốc (viết sẵn 16/10):
      1. `python scripts/kaggle/train_full/collect_seeds.py` — trạng thái, tải file nhỏ, kiểm toàn vẹn (không in WER).
      2. `... collect_seeds.py --ckpt --push` — tải 6 `epoch37.pt` vào `checkpoints/v2a_s4_seeds/`, tạo dataset
         `<A>/kltn-v2a-s4-seeds-ep37` (đợi status `ready`).
      3. `kaggle kernels push -p scripts/kaggle/dump_seeds_40ms -t 3600` (A, ~10′ GPU) → tải output (npz clean-test
         ~130 MB/run) vào `checkpoints/v2a_s4_seeds/logprobs/`; đối chiếu `val_unseen_check` với eval lúc train.
      4. `python -m src.evaluation.lm_decode decode --npz v2a_<m>_seed<N>=<lp>.npz ... --out
         reports/results/decode_v2a_s4_seeds/cleantest_hyps.tsv` (LM ở `checkpoints/lm/`, dựng lại bằng `build --text`).
      5. **Lần chấm chung duy nhất:** sửa `OUT` trong `score_clean_test.py` sang thư mục ngày chấm →
         `python -m src.evaluation.score_clean_test` (áp `canon_tone`; in bootstrap hai tầng `paired_seeds`).
      Đã kiểm 16/10: `lm_decode` tái lập 203/203 câu × 6 cột của 15/10; đường hai tầng với seed giả (nhân bản seed 42)
      cho sd 0, CI trùng bootstrap cặp.
- [x] **L4 — giải mã beam + LM (CPU)** ✅ 16/10 đủ 9 run (seed 42 từ 15/10, seed 43/44 bằng `src.evaluation.lm_decode`); bảng 3.4 trong note clean-test. Bản cũ: cho 9 run 40 ms, lmw 0,8 / ws 1,0 giữ nguyên; bootstrap; bảng 3.2–3.4.
      Code: `D:/Model/kltn_decoding_2026-10-15/decoding/` (ngoài repo — cân nhắc đưa phần dùng lại vào `src/evaluation/`).
- [x] ~~**L5 — gõ mù 20 câu**~~ **BỎ (người dùng 16/10)** — chỉ khai hạn chế neo nhãn bằng số đã có (`Plan.md` mục 4). Bản cũ: (người dùng, ~1 h): chọn ngẫu nhiên seed 42 trải đều video; so với bản hiệu đính → số
      "neo nhãn" cho Bảng 3.9.
- [ ] **L6 — RQ3 (0 GPU):** chạy lại `src/evaluation/error_analysis.py` trên bản hiệu đính cho mọi hệ thống; thêm
      căn chỉnh 3 chuỗi (nhãn giả / hiệu đính / dự đoán) cho L3 "nhại"; phân rã theo âm tiết; giới hạn 3 ngày.
- [ ] **L7 — bảng điều kiện số học RQ2, tham số encoder + tổng, gọi đúng tên OOM relPE** khi viết Ch3. 20/10: phần cấu hình + tham số đã vào Bảng 3.0 `ch3_khung.md`; còn điều kiện số học RQ2.
- [x] **Chấm một lần duy nhất** ✅ 16/10 → `clean_test_scored_2026-10-16_chung/` (bảng khoá; còn sao lưu checkpoint lên Drive). Bản cũ: khi đủ 9 run 40 ms + 4 checkpoint 10 ms + Parakeet FT (và sau #11); khoá bảng; sao
      lưu checkpoint ep37 mọi run lên Drive (cần cho CD `SETUP`).

Checklist kiểm mỗi kernel vừa xong: `kaggle kernels status` → tải file nhỏ → `session_summary.json` (returncode 0,
epoch/step tăng, commit đúng) → `metrics.jsonl` (`nonfinite_loss_steps` ≈ 0, WER val giảm, `wall_seconds_total`) →
log không có `!!!`/`LỖI` → báo người dùng + quota còn. Lỗi **log rỗng, quota không tăng** → đẩy lại cùng phiên;
lỗi **sau khi đã train** → đẩy phiên kế (resume), không đẩy lại cùng phiên.

## 📘 Khóa luận (bản viết) — mốc ở `Plan.md` mục 2, quy cách mục 6

- [ ] **Đề cương mới** (`docs/notes/de_cuong_gvhd/de_cuong_moi_nhap.md` → sửa RQ theo review 2.1 sau khi chốt #1 → Word Mẫu 4) →
      gửi GVHD + xin lịch gặp tuần 19–25/10. Không chờ số seed.
- [ ] **Khung Ch3 trong Word ngay** theo `ket_qua_cuoi_khung_2026-10-15.md`: 9 bảng, 5 hình để trống có tên/cột/chú
      thích; mục Hạn chế chép danh sách sẵn.
- [ ] Ch3 viết thật từ tuần 11 (số đã khoá) → Ch2 từ `docs/khoa_luan/ch2_nhap.md` + `muc_luc_de_xuat.md` → sửa Ch1
      theo `docs/khoa_luan/ch1_kiem_trich_dan.md` ([10] ghép số hai cấu hình phải sửa) → Ch4 demo (thêm 3 mô hình
      40 ms; Conformer relPE chạy CPU, Mamba qua `mamba_ref.py`) → Mở đầu, Kết luận, TLTK (đối chiếu từng nguồn), Phụ lục.
- [ ] Mốc: nháp Ch3 15/11 · bản đủ gửi GVHD 27/11 · nộp 30/11–06/12. Gặp GVHD ≤ 2 tuần/lần, ghi bảng `Plan.md` mục 6.
- [ ] Việc tay cũ còn mở: sao lưu `docs/khoa_luan/*.docx` lên Drive; điền bìa (Bộ môn, Khóa, logo); TLTK ghi dần.

## ⚠️ Rủi ro / repo public (không phải việc làm ngay)

- `notebooks/02_dataset_eda.ipynb` nhúng audio YouTube trong repo public và lịch sử git (người dùng chọn bỏ qua
  2026-09-19); file `.docx` và file TLCN có tên+MSSV người thứ ba còn trong lịch sử git — chỉ viết lại lịch sử khi
  người dùng yêu cầu rõ.
- `docs/de_cuong/De_Cuong_Chi_Tiet_Mamba_ASR.docx` trên đĩa khác bản đã commit — không sửa, xác nhận bản nào đã nộp.
- Kernel kẹt cấp máy Kaggle đã xảy ra 3 lần (05–06/10, 12/10, 13/10): huỷ → quota hoàn.
- Dữ liệu pre-train Parakeet có thể trùng nguồn VietSuperSpeech (card không nêu) — chỉ khai, không kiểm được.

## ✅ Đã xong (mốc chính; chi tiết ở file lưu trữ và `Plan.md` mục 4)

- Dữ liệu: A1 lọc ngôn ngữ, 29 video giữ riêng, 5 Kaggle Dataset, tokenizer BPE1000, CMVN (09–10/2026).
- Pipeline DDP/AMP/resume/rẽ nhánh chạy thật trên Kaggle; khối Mamba fp32; bucketing; speed perturbation.
- Train: v1 30 epoch ×3 (+ Conformer dài 69 ep) → nhánh pha giảm 10 ms ×3 (ep37) → 40 ms ×3 seed 42 (ep37);
  Conformer relPE 10 ms (B, output chưa tải — L1). Parakeet fine-tune 7 GPU-h (val_unseen nhãn giả 12,6 → 8,0%).
- Đánh giá: zero-shot Parakeet/PhoWhisper; trung bình checkpoint v1; RQ2 pilot + RQ2 cuối (7 cấu hình + Parakeet);
  benchmark subsampling/fp16; hiệu đính clean-test 203/203 + bảng loại từ 241/241; quy tắc chấm + chấm 15/10; bảng
  giải mã beam + LM 40 ms (nửa dev + clean-test); chẩn đoán từ dính; phản biện thử 14/10; rà soát Fable 15/10.
- Demo Gradio CPU (Conformer v1 + B1 v1).
