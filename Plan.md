# Plan.md — Kế hoạch, trạng thái & quyết định

Cập nhật lần cuối: **2026-10-15** (dọn lại mục 1–6 sau bản rà soát độc lập
`docs/notes/review/review_fable_2026-10-15.md`; nhật ký trước 2026-10-11 chuyển nguyên
văn sang `docs/notes/luu_tru/plan_nhat_ky_luu_tru_den_2026-10-08.md`). Đây là nơi **nối
tiếp giữa các phiên**: kế hoạch theo tuần, trạng thái, quyết định đã chốt/đang
mở, nhật ký phiên. Việc chi tiết ở [`TODO.md`](TODO.md); kiến trúc ở
[`ARCHITECTURE.md`](ARCHITECTURE.md); luật cho AI ở [`CLAUDE.md`](CLAUDE.md).

> Đọc nhanh khi mở phiên mới: mục 3 (đang ở đâu) → mục 5 (quyết định mở) → mục 6
> (khóa luận, lịch gặp GVHD) → **mục cuối của nhật ký (mục 7)**.

## 1. Mục tiêu, đội hình, câu hỏi nghiên cứu

**Khảo sát Mamba làm encoder ASR tiếng Việt hội thoại** trên VietSuperSpeech
(sau lọc A1 + giữ riêng 29 video: train 45.442 câu / 165,18 h; val 4.824; val_unseen
3.011; clean-test 203 câu đã hiệu đính tay), nhận xét theo đánh đổi **độ chính xác
– tốc độ – tài nguyên** (GVHD lần 1, 2026-10-01). Đề cương đã nộp sẽ được thay
bằng **đề cương mới** (nháp `docs/notes/de_cuong_gvhd/de_cuong_moi_nhap.md`, chưa duyệt);
`docs/de_cuong/*.docx` cũ giữ nguyên.

**Đội hình:**

| # | Mô hình | Vai trò | Cấu hình |
|---|---|---|---|
| 1 | Mamba hai chiều B1 (ExtBiMamba chồng, 14 lớp × 2 khối) | Encoder Mamba, cách 1 | train từ đầu ~12M, 10 ms và 40 ms |
| 2 | ConExtBiMamba (khung Conformer, MHSA → ExtBiMamba) | Encoder Mamba, cách 2 (chốt 12/10 là "mô hình chính" — ⛔ #2 đề nghị bỏ nhãn này) | như trên |
| 3 | Conformer-12M PE tương đối (relPE) | Baseline chuẩn | như trên; bản **không PE** (v1) là ablation ở 10 ms |
| 4 | Parakeet-CTC-0.6B-vi | Tham chiếu pre-train (zero-shot + fine-tune 7 GPU-h) | pipeline riêng |
| 5 | PhoWhisper-small | Tham chiếu pre-train (zero-shot) | pipeline riêng |
| — | Mamba một chiều | Chỉ trích dẫn (arXiv:2405.12609) | không train |

**Hai mức so sánh — không trộn khi kết luận:** nhóm train từ đầu (#1–#3) có kiểm
soát, chỉ encoder khác; nhóm pre-train (#4–#5) chỉ dùng chung `normalize_text`
và tập đánh giá.

**Công thức chung nhóm train từ đầu (`configs/v2a/`):** CTC, BPE1000, log-mel
80 + CMVN + SpecAugment, speed perturb, AdamW LR 3e-4 warmup 1000, batch 16,
DDP 2×T4 + AMP (khối Mamba fp32), 30 epoch LR hằng + 8 epoch giảm 1-sqrt = 38
epoch; **checkpoint bảng chính = ep37**. Cấu hình 10 ms: không subsampling, rẽ
nhánh từ v1 ep29 (relPE train từ đầu). Cấu hình 40 ms: `Conv2dSubsampling4`,
train từ đầu, seed 42 (⛔ #4: thêm seed 43, 44).

**Câu hỏi nghiên cứu** — bản đề xuất của review 15/10 mục 2.1, **⛔ #1 chờ chốt**
(bản làm việc cũ 04/10 ở nhật ký lưu trữ):
- **RQ1 — Độ chính xác.** Cùng pipeline CTC, ~12M, cùng công thức: hai encoder
  Mamba đạt WER thế nào so với Conformer relPE ở hai cấu hình 10 ms và 40 ms?
  Thứ hạng có giữ nguyên giữa hai cấu hình không?
- **RQ2 — Hiệu quả.** Chi phí suy luận (độ trễ, RTF, VRAM) theo độ dài audio
  5–3.600 s (audio ghép nhân tạo) và chi phí huấn luyện (GPU-giờ); từ độ dài nào
  Mamba có lợi?
- **RQ3 — Đặc điểm lỗi và chất lượng nhãn.** Loại lỗi theo encoder (từ dính
  CTC, tiếng Anh/tên riêng, xoá/chèn, thanh điệu); nhãn giả sai bao nhiêu, mô
  hình có vượt "thầy", xếp hạng trên nhãn giả có giữ khi đo trên nhãn thật?

Bảng, hình, kết luận viết sẵn theo nhánh: `docs/notes/ket_qua/ket_qua_cuoi_khung_2026-10-15.md`.
Quy tắc phân tích chốt trước khi có số: `docs/notes/ket_qua/conextbimamba_gap_2026-10-12.md` mục 9.4.

## 2. Lộ trình còn lại (đề xuất review 15/10 mục 5.1 — ⛔ #10 mốc đóng băng GPU)

Tuần tính từ thứ Hai; "Tuần 6 ≈ 2026-10-01". Quota: 3 tài khoản A/B/C × 30 GPU-h/tuần, reset thứ Sáu (17/10, 24/10…).

| Tuần | Ngày | GPU | Viết / việc tay | GVHD |
|---|---|---|---|---|
| 8 | 16–18/10 | L1 tải output; 17/10 L2 kernel dump (~0,3 h); đẩy 6 run seed 40 ms (A/B/C) | chốt 12 ⛔; đề cương mới → Word → gửi; commit; khung Ch3 | gửi đề cương + xin lịch |
| 9 | 19–25/10 | seed xong ~20/10; dump log-prob; giải mã CPU; **chấm một lần**; **đóng băng GPU 25/10** (đề xuất) | gõ mù 20 câu; sửa Ch1 | **gặp lần 2** |
| 10 | 26/10–01/11 | (dự phòng seed lỗi; mốc cũ 01/11) | RQ3 + L1–L4; hình RQ2; Ch2 nháp | — |
| 11 | 02–08/11 | — | **đóng băng số liệu 08/11**; bảng/hình cuối; Ch3 RQ1–RQ2 | gặp lần 3 |
| 12 | 09–15/11 | — | Ch3 RQ3 + thảo luận + hạn chế; **nháp Ch3 15/11** | — |
| 13 | 16–22/11 | — | Ch1, Ch2 hoàn thiện; Ch4 demo | gặp lần 4 |
| 14 | 23–29/11 | — | Mở đầu, Kết luận, TLTK, Phụ lục; **bản đủ 27/11** | góp ý |
| 15 | 30/11–06/12 | — | sửa, slide, chạy thử demo, in, CD (sao lưu checkpoint lên Drive trước) | **nộp** |

Cắt giảm nếu chậm (theo thứ tự): L3 "nhại" (RQ3) → bảng phụ LM → phân rã theo âm tiết. Không cắt Bảng 3.1–3.3,
RQ2, mục Hạn chế.

## 3. Trạng thái hiện tại (2026-11-25)

Không còn thí nghiệm nào chạy hoặc cần chạy; mọi số trong quyển đã ở dạng cuối. Hoạt động gần nhất 14/11 (commit
`ecd74d3`); 15–25/11 không có thay đổi trong repo. Việc còn lại là văn bản, thủ tục và demo.

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Thí nghiệm (10 ms ×3 seed, 40 ms ×3 seed, ablation không PE, pre-train, GS2, RQ2, RQ3, bổ sung A/B, audio dài, sản phẩm podcast) | ✅ | Số 10 ms 3 seed: `docs/notes/ket_qua/seed_10ms_ket_qua_2026-11-14.md` |
| Quyển (Mở đầu, Ch1–Ch4, Kết luận, Tóm tắt VN/EN, Phụ lục A–G, TLTK 36, ký hiệu) | 🟡 đủ nội dung, build Mẫu 5 ngày 14/11: 93 trang, thân văn 59 | `docs/khoa_luan/build/KhoaLuan_nhap.docx`; còn rà từ trên xuống, chỗ chờ điền, Bảng 3.2 (⛔) |
| Bìa / tiền văn | 🟡 | `bia.json` thiếu logo, niên khoá, tên đề tài (⛔ GVHD); Lời cam đoan phạm vi AI, câu cám ơn riêng, Phụ lục G liên hệ, scan đề cương có chữ ký |
| Slide + phòng tập | 🟡 | `kich_ban.md` còn số 10 ms một seed (slide Chính xác, Đóng góp, Kết luận, "bước tiếp: seed ở 10 ms", "bốn khác biệt") |
| Demo | 🟡 | chạy được (b đọc từ `grid_iv.json`); việc C (Gemini sửa từ đỏ + giao diện) chốt làm, **chưa bắt đầu** (`src/demo/llm_fix.py` chưa có; `google-genai` 3.3.0 đã cài) |
| Hỏi đáp bảo vệ | 🟡 | Câu 10 (dùng AI) còn ô [NGƯỜI DÙNG ĐIỀN]; câu Parakeet 80 ms CTC đã có |

Bảng cũ (2026-10-16 tối), giữ để tra:

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Dữ liệu, pipeline, Kaggle Dataset | ✅ | 3 tài khoản A/B/C đều train được |
| v1 30 epoch ×3 + Conformer dài 69 ep | ✅ | phụ lục; avg ep20–29 là số tham chiếu |
| 10 ms ×4 ep37 (B1, ConExt, relPE, không PE) | ✅ train + chấm clean-test 16/10 | B1 0,1432 · relPE 0,1694 · ConExt 0,1705 · không PE 0,2235 (`clean_test_results` bổ sung 16/10) |
| 40 ms ×3 seed 42 (ep37) | ✅ train + chấm clean-test | relPE 0,1211 · B1 0,1264 · ConExt 0,1309 (greedy); + LM 0,1024 / 0,1115 / 0,1081 |
| Seed 43/44 ở 40 ms | ✅ 6/6 + chấm chung 16/10 | 3 seed tb: relPE 0,1264±0,0046 · B1 0,1266±0,0014 · ConExt 0,1291±0,0018 → **không phân biệt được** (cả LM); `clean_test_scored_2026-10-16_chung/` |
| Parakeet zero-shot / fine-tune | ✅ / ✅ chấm clean-test | zero-shot 0,1378; FT 0,0943 |
| PhoWhisper zero-shot | ✅ | 0,1490 |
| RQ2 cuối | ✅ 7 cấu hình + Parakeet | `reports/results/rq2_final_2026-10-13/` |
| Clean-test hiệu đính + quy tắc chấm | ✅ 203/203, chấm 15/10 | `clean_test_results_2026-10-15.md`; gõ mù 20 câu ⛔ #8 |
| RQ3 / chất lượng nhãn | 🟡 từ dính đã đếm; L1, L2, L4 có số; L3 chưa | 0 GPU |
| Đề cương mới | 🟡 soạn lại 16/10, chờ người dùng chuyển Word + gửi | `docs/de_cuong/de_cuong_moi_2026-10-16.md` |
| Khóa luận (quyển) | 🔴 Ch1 nháp; Ch2/Ch3 chỉ là note | đường găng |
| Demo | 🟡 CPU, v1 | thêm 40 ms ở Ch4 |

## 4. Quyết định đã chốt

Theo thứ tự thời gian. Quyết định bị thay thế giữ lại để truy vết, đánh dấu **(thay bởi …)**.

| Ngày | Quyết định | Lý do / nơi ghi |
|---|---|---|
| 2026-09-14 | Hạ tầng thật là **Kaggle** (2x T4), không phải Colab; giữ nguyên `.docx` đã nộp | Lệch có chủ đích. `docs/notes/ky_thuat/mamba_ssm_install_log.md` |
| 2026-09-14 | **Mamba-1/S6**, pin `mamba-ssm` `v2.3.1`; Mamba-3 chỉ nhắc như hướng phát triển | `docs/notes/khao_sat/mamba_versions.md` |
| 2026-09-14 | Tokenizer BPE `vocab_size=1000`; clean-test seed 42 | Sau A1 train lại tokenizer; clean-test đổi theo video giữ riêng (10-04) |
| 2026-09-16 | Prefetch chỉ 67.405 file cần dùng | Repo HF có 118.259 file |
| 2026-09-19 | Tài liệu nhị phân lưu Drive, không lên GitHub; khóa luận Word Mẫu 5 ở `docs/khoa_luan/` (gitignore), viết song song | `docs/CONVENTIONS.md` mục 7; mục 6 |
| 2026-09-26 | ~~Giữ không subsampling~~ **(thay bởi 10-12: hai cấu hình 10 ms / 40 ms)**; 2 tài khoản Kaggle, train nền | `training_plan_kaggle.md` |
| 2026-09-28 | Duyệt D1-D11: 4 shard theo video, val = `validation` trừ clean-test, train full lấy kết quả theo epoch, pin HF `cbf624ae9b` | `training_plan_kaggle.md` mục 5 |
| 2026-09-30 | DDP 2 GPU + SyncBN + AMP, batch 16; dataset tar; khuyến nghị tác giả Mamba (miễn wd `A_log`/`D`, `norm_f`, chia `out_proj`) | `training_plan_kaggle.md`; mã mamba-ssm |
| 2026-10-02 | Định hướng **khảo sát**; **Mamba hai chiều B1**; chuẩn hóa văn bản chung trước WER; tách nhóm zero-shot/fine-tune | `gvhd_buoi_1.md`, `mamba_bidirectional.md` |
| 2026-10-03 | **A1 lọc C ∩ L**; **RQ2 audio ghép nhân tạo**, WER chỉ trên đoạn gốc; không train Mamba một chiều; ~12M; đội hình B1 + ConExt + Conformer + Parakeet (dự bị PhoWhisper) | `survey_model_candidates.md` mục 6; `dataset_discrepancy.md`; `lineup_preparation.md` |
| 2026-10-04 | **Giữ CTC**; CMVN toàn cục + SpecAugment; dropout 0,1 Mamba; không B1 + FFN; **test độc lập theo video** (29 video, clean-test 203, val_unseen 3.011); train thử để chốt giữ 2 hay 3 (giữ cả 3) | `frontend_decoder_survey.md`; `make_heldout.py` |
| 2026-10-05 | Khối Mamba fp32; speed perturbation 0,9/1/1,1; `out_proj` chia √28; bucketing | `mamba_precision_survey.md`, `audio_preprocessing_survey.md` |
| 2026-10-06 | Không early stopping; train cố định; lưu trọng số mỗi epoch | icefall/ESPnet |
| 2026-10-11 | Chỉ fine-tune Parakeet (~7 GPU-h, LR 1e-4 theo config NeMo, fp32); PhoWhisper zero-shot; chấm clean-test sau hiệu đính | `lineup_preparation.md` mục 4 |
| 2026-10-12 | **Phạm vi "A + 40 ms"**: công thức v1 + pha giảm 1-sqrt 8 epoch (38 ep) không InterCTC; (1) avg v1, (2) pha giảm rẽ nhánh 10 ms ×3, (3) Conformer relPE từ đầu, (4) 40 ms ×3 × 1 seed, (5) RQ2 lại; đóng băng GPU 01/11; cổng seed 2 | `conextbimamba_gap_2026-10-12.md` mục 9 |
| 2026-10-12 | Checkpoint bảng chính = **ep37** cho mọi run; Conformer dài để phụ lục; quy tắc phân tích 9.4 viết trước khi có số; **mô hình chính = ConExtBiMamba** (⛔ #2 đề nghị bỏ nhãn) | Người dùng; note gap 9.4 |
| 2026-10-13 | Thêm hướng **chất lượng nhãn** (L1–L4, 0 GPU); **không đề xuất thí nghiệm GPU mới**; seed 2 không ưu tiên (xem lại ở ⛔ #4) | `label_quality_direction.md`; người dùng |
| 2026-10-14 | Hiệu đính: cố vấn Whisper large-v3 (ngoài đội hình), bảng tên chuẩn; hiện output mô hình trong công cụ từ 23:17 (mốc `OURS_VISIBLE_FROM`) | `clean_test_correction_guide.md`, `clean_test_entities.md` |
| 2026-10-15 | **Quy tắc chấm clean-test**: cách viết thay thế (`configs/scoring/alt_spellings.tsv`), bỏ từ đệm phi từ vựng cả hai phía, lặp từ chấm thường, WER tách từ Việt / từ ngoại theo bảng từ; LM giải mã chỉ từ `train_transcripts_filtered.txt` | `clean_test_results_2026-10-15.md` mục 1; `glued_words_2026-10-15.md` |
| 2026-10-16 | **12 quyết định sau rà soát Fable 15/10, chốt theo khuyến nghị** (review mục 4): (1) luận điểm + RQ như review 2.1, 10/40 ms ở RQ1; (2) **bỏ nhãn "mô hình chính"** (thay quyết định 12/10), viết thành khảo sát hai encoder Mamba; (3) vá bảng 10 ms (L1, L2) trước mọi run mới; (4) **seed 43/44 × 3 mô hình 40 ms** (~32 GPU-h), tiêu chí **9.6** (bootstrap hai tầng thay điều 4a/5 của review 2.3); (5) không CR-CTC/BPE3000, chỉ bảng phụ giải mã; (6) **trục GPU-giờ: chỉ báo cột GPU-h + đường WER theo GPU-h, không train bù** (đóng 9.4 điều 10; khai sự cố 13/10); (7) chấm Parakeet FT trên clean-test (gộp L2); (8) gõ mù ~20 câu; (9) chất lượng nhãn gộp RQ3; (10) **đóng băng GPU 25/10** (dự phòng 01/11 chỉ cho run seed lỗi); (11) kiểm `normalize_text`/`alt_spellings`, đổi thì chấm lại toàn bộ một lần; (12) commit file chưa track sau rà repo public. **10 ms: 1 seed, không cổng seed** (người dùng loại đề xuất cổng của AI) | Người dùng ~08:20, trước khi xem WER relPE 10 ms; `conextbimamba_gap_2026-10-12.md` mục 9.6 |
| 2026-10-16 | **Không gõ mù 20 câu** (thay #8 vừa chốt): mức neo nhãn không đo; khai hạn chế bằng số đã có (ô hiệu đính điền sẵn nhãn giả; 80/113 câu đầu giữ y nhãn giả; bản hiệu đính cách nhãn giả 1,5–1,8% WER; một người hiệu đính) | Người dùng ~08:45 |
| 2026-10-16 | **#11: thống nhất vị trí dấu thanh ở vần mở oa/oe/uy** (hóa→hoá, thủy→thuỷ; bỏ qua sau `q`) — quy tắc chung trong `score_clean_test.py` (`canon_tone`), **không** đổi `normalize_text`; chốt trước kết quả seed 43/44, áp ở lần chấm chung khi đủ run. Đo trên output hiện có: PhoWhisper −4 lỗi (0,1490 → 0,1486), ConExt v1 −1, còn lại 0 | Người dùng ~09:05; khai ở Ch2 (quy tắc thêm sau lần chấm 15/10) |
| 2026-10-17 | **8 mục treo sau chấm chung, chốt theo đề xuất AI:** (1) quy tắc tách âm tiết giữ nguyên như note rq3 mục 1, khai 3 chỉnh sửa lúc chạy kiểm; (2) từ dính dùng `sticky_words` cho mọi hệ thống, số note 15/10 chỉ ghi phụ lục; (3) commit `reports/results/error_analysis/`; (4) nhận câu sửa note RQ2 ("≤ 21%" theo tb 3 seed); (5) **viết lại khuyến nghị Ch4**: câu ngắn chọn theo triển khai (WER 40 ms không phân biệt được), audio dài → ConExt 40 ms; (6) "không phân biệt được" luôn kèm CI 95% của hiệu, không viết "chênh ≤ X"; (7) Hình 3.5 vẽ lại với 40 ms trung bình 3 seed; (8) gitignore `data/Test_micro/`. Thêm việc 0 GPU (giới hạn ~2 ngày): kiểm định dấu theo video (mô tả, không đổi tiêu chí 9.4/9.6); hình WER theo GPU-giờ; L3 "nhại" bản tối giản (≤ 1 ngày); hạ câu "lần đầu" thành "theo phạm vi tra cứu" hoặc quét VLSP/ACL. **Không đổi mốc đóng băng GPU: giữ 25/10** (người dùng bác đề xuất đóng 17/10) | Người dùng 17/10; đề xuất trong phiên 17/10 |
| 2026-10-19 | **So với mô hình hiện hành: A + B** (mở lại mục "eval ngoài miền" review 15/10 mục 3 vì GVHD 17/10 hỏi "so với mấy model hiện thời"). A: bảng cùng clean-test có CI hai tầng + số công bố (khác tập test); B: chỉ eval mọi checkpoint bảng chính + pre-train trên test GigaSpeech 2 vi, ước 1–3 GPU-h, trước 25/10; quy tắc chấm chốt trước khi giải mã. `docs/notes/ket_qua/so_sanh_hien_hanh_2026-10-19.md` | Người dùng 19/10 |
| 2026-10-19 | **Bỏ ràng buộc "tham số giải mã cố định / chấm một lần" cho GigaSpeech 2** (người dùng: nguyên tắc để giữ tiến độ, không để chặn tối ưu). Được tối ưu giải mã + LM rộng (văn bản GigaSpeech 2 train); giữ một điều: chỉ chỉnh trên **dev** GigaSpeech 2, test chỉ để báo; báo cả cấu hình cố định lẫn tối ưu. `so_sanh_hien_hanh` B.2 mục 4–5 | Người dùng 19/10 |
| 2026-10-19 | **11/203 câu clean-test trùng nội dung với train (tập tổng hợp/đăng lại): bỏ qua** — giữ 203 câu, không sửa, không khai báo; ảnh hưởng 0,1–0,4 điểm, thứ hạng không đổi. `data_audit_2026-10-19.md` mục 3 | Người dùng 19/10 |
| 2026-10-20 | **Không khai "thứ tự quyết định sau khi thấy v1" và "sự cố thấy WER relPE sớm 13/10"** trong khóa luận: các lần chốt với AI là để định nghĩa lệnh chạy, không phải thời điểm ra quyết định nghiên cứu. Giới hạn về thiết kế (40 ms trộn 4 biến, nhánh 10 ms rẽ từ v1, Conformer không PE phi chuẩn) vẫn giữ | Người dùng 20/10 |
| 2026-10-26 | **Bổ sung A (tiêu đề tập podcast làm ngữ cảnh khi giải mã) + B (trực quan hoá Δ và attention ẩn của Mamba)**, 0 GPU, không train, quy tắc chốt trước khi chạy; WER audio dài, công cụ SRT, tốc độ CPU, độ tin cậy, thêm fine-tune: treo | Người dùng 26/10 sau câu GVHD "chỉ có vậy thôi à?"; `TODO.md` khối ▶ |
| 2026-10-27 | **Dồn sức "giải pháp/sản phẩm"**: công cụ phiên âm podcast dài → phụ đề (`src/demo/longform.py`) + tốc độ CPU + độ tin cậy; sau đó duyệt thêm hình Pareto, kiểm bản ghi Vietcetera, **WER audio dài nguyên chuỗi** (hạn 31/10). Gộp demo: treo. Thêm mô hình fine-tune: vẫn treo | Người dùng 27/10 |
| 2026-10-27 | **Thông điệp mở đầu + sườn slide theo khung "báo cáo về AI"** (`docs/notes/review/danh_gia_bo_sung_2026-10-26.md`, mục "Khung báo cáo về Trí tuệ nhân tạo"): câu hỏi trung tâm "Mamba có thay được attention cho ASR tiếng Việt hội thoại không, trả giá gì, bên trong học khác ra sao"; slide: bài toán → hai mô hình chuỗi → thiết kế có kiểm soát → độ chính xác → chi phí + ngoại suy độ dài → bên trong mô hình (B) → nhãn nhiễu + ngoài phân bố → ứng dụng (1 slide + demo) → kết luận về AI; CI chi tiết ở slide dự phòng. Không đổi tên đề tài vì khung này (chờ GVHD trả lời đơn đổi tên 08/10) | Người dùng 27/10: "giữ thông điệp mở đầu và sườn slide" |

## 5. Quyết định đang mở / rủi ro đã biết

12 quyết định sau rà soát 15/10: **đã chốt 2026-10-16** (mục 4).

| Trạng thái | Vấn đề | Chi tiết |
|---|---|---|
| 🔴 (25/11) | Mốc "bản chính thức trước 20/11" đã qua; lịch mục 2: bản đủ 27/11, nộp 30/11–06/12; lịch bảo vệ 07–14/12 chưa xác nhận (PDF thông báo HKI) | người dùng mở PDF xác nhận |
| ⛔ GVHD | Tên đề tài (hai phương án trong `bia.json`); Mở đầu mục 8 giữ/bỏ (đề cương nào được ký); dòng "KHÓA LUẬN TỐT NGHIỆP KỸ SƯ CNTT" cho ngành TTNT | `TODO.md` ▷ 03/11 |
| ⛔ người dùng | Bảng 3.2 tách thế nào (góp ý GVHD 07/11: dễ đọc "so theo cột"; bảng hiện vẫn một khối, cột beam + LM chỉ có ở 40 ms) | phương án a/b ở `docs/notes/trao_doi/gap_thay_2026-11-07.md` mục 3 |
| ⛔ người dùng | Việc C: τ chọn trên val_unseen? có đo WER trước/sau khi Gemini sửa? | `TODO.md` ▷ 12/11 mục C |
| ✅ (12/11) | ~~Đề cương mới chưa gửi/duyệt; quá 2 tuần chưa gặp GVHD~~ — đã gặp 31/10, 07/11 | mục 6 |
| ✅ (14/11) | ~~Quyển chưa có Ch2/Ch3~~ | mục 3 |
| ✅ | Output Conformer relPE 10 ms còn đủ (38/38, returncode 0, `epoch37.pt` trên Kaggle B) — 16/10 | `reports/results/train_full/v2a-conformer-relpos/s3/` |
| ⚠️ | Kernel kẹt cấp máy Kaggle (3 lần) | huỷ → quota hoàn |
| ⚠️ | Dữ liệu pre-train Parakeet có thể trùng VietSuperSpeech; card không nêu | chỉ khai |
| ⚠️ | Notebook EDA nhúng audio; `.docx`/file TLCN trong lịch sử git | chỉ xử lý khi người dùng yêu cầu |
| ⚠️ | `docs/de_cuong/*.docx` trên đĩa khác bản commit; bản nào đã nộp (Q4 cũ) | người dùng xác nhận |

## 6. Khóa luận (bản viết) và làm việc với GVHD

Viết theo biểu mẫu khoa (Mẫu 0/3/5, 2018, `docs/bieu_mau/` trên máy + Drive). Mẫu 3 dặn *"vừa làm vừa viết"*, Mẫu 5
yêu cầu **50–100 trang** → viết song song theo chương. File Word `docs/khoa_luan/KhoaLuan_Mamba_vs_Conformer_ASR.docx`
(gitignore, sao lưu Drive) là **bản làm việc duy nhất**; script sinh đã bỏ, đừng dựng lại. Mục lục đề xuất:
`docs/khoa_luan/muc_luc_de_xuat.md` (Ch2 = vì sao thiết kế, Ch3 = đã đo gì; ~66–80 trang). Nháp hiện có:
`ch1/`, `ch1_kiem_trich_dan.md`, `ch2_nhap.md`, `ch3_dulieu_phuongphap_nhap.md`.

| Phần | Lấy từ | Trạng thái |
|---|---|---|
| Mở đầu | đề cương mới | ⬜ khung |
| Ch1 Cơ sở lý thuyết | nháp ~9 trang; sửa theo `ch1_kiem_trich_dan.md` | 🔄 |
| Ch2 Phương pháp và thiết kế | `ch2_nhap.md`, `ARCHITECTURE.md`, note gap 9.4 | ⬜ |
| Ch3 Thực nghiệm | `ket_qua_cuoi_khung_2026-10-15.md`, `reports/` | ⬜ dựng khung ngay |
| Ch4 Demo và tổng kết | `src/demo/` | ⬜ |
| Kết luận, TLTK, Phụ lục | — | ⬜; TLTK ghi dần, đối chiếu nguồn |

**Hình thức (Mẫu 5):** A4, Times New Roman, dãn 1,5; lề trên/dưới/phải 2 cm, trái 3 cm; số trang giữa dưới; chương
14 HOA đậm giữa · mục 1 13 HOA đậm · mục 2 13 đậm · mục 3 13 nghiêng · nội dung 13 · bảng 12 · tên bảng 11 đậm trên
bảng · tên hình 11 đậm dưới hình · TLTK 11. Thứ tự quyển: bìa chính → bìa phụ → nhận xét GVHD → GVPB → cám ơn →
**đề cương có chữ ký** → mục lục → danh mục → tóm tắt → Mở đầu/Nội dung/Kết luận → TLTK → Phụ lục.

**Khi nộp (Mẫu 3, 5):** GVHD duyệt trước khi in; 2 cuốn bìa mềm + 2 CD (`<Tên phần mềm>/{SETUP,SOURCE}`,
`THESIS/{DOC,PDF}`, `REF`, `SOFT` — `SETUP` cần checkpoint ep37 khớp báo cáo → sao lưu Drive trước); bảo vệ ~15′ +
demo 5′ + hỏi đáp ~10′; sau bảo vệ sửa theo hội đồng, nộp lại.

**Nhật ký gặp GVHD** (≤ 2 tuần/lần, GVHD ký logbook; người dùng cung cấp, AI không tự điền):

| Ngày gặp | Đã báo cáo | GVHD dặn | Hẹn buổi sau |
|---|---|---|---|
| Tuần 6 (≈ 2026-10-01), lần 1 | Tiến độ Tuần 4–5, câu hỏi A1–A4/B1/C1–C4 | Đổi sang khảo sát, Mamba trọng tâm, thêm mô hình pre-train + baseline, nhận xét theo đánh đổi; A1 tự quyết; **"đừng ôm đồm"**; sẽ sửa đề cương. `gvhd_buoi_1.md` | Tuần 9 (19–25/10) — chưa có ngày |
| (thư 08/10: báo cáo lần 2, xin đổi tên đề tài, xin báo cáo sớm) | người dùng tự gửi | ⛔ đã trả lời chưa? | — |

**Hỏi ở buổi tới (giới hạn 3–4 câu):** duyệt đề cương mới (RQ, đội hình, hai cấu hình); dạng "thiết kế" Ch2 cho đề tài
nghiên cứu; hình thức nộp hiện hành; tên đề tài/bìa. Trình kèm Bảng 3.1–3.2 có CI, hình RQ2, lịch viết. Không hỏi
"có nên làm thêm X".

## 7. Nhật ký phiên (chỉ thêm vào cuối, không sửa mục cũ)

Mỗi mục: làm gì · chốt gì · phiên sau bắt đầu từ đâu. Các mục từ đầu dự án tới 2026-10-08 chuyển nguyên văn sang
`docs/notes/luu_tru/plan_nhat_ky_luu_tru_den_2026-10-08.md` (2026-10-15, không sửa chữ nào); trước 2026-09-19 xem `git log`.

### 2026-10-11 — fine-tune Parakeet: chốt, code, kernel
- **Người dùng chốt (bỏ treo phần fine-tune; GVHD buổi 1 đã nêu "Conformer pre-train + fine-tune"):** chỉ fine-tune
  Parakeet (PhoWhisper giữ zero-shot); trần ~7 GPU-h cho lần chính (≈ Conformer-12M 6,6 h); chạy ngay, chấm clean-test
  lại sau hiệu đính (fine-tune trên nhãn giả → WER so nhãn giả lạc quan). Subsampling 4× / seed 2 vẫn ⏸ chờ GVHD (Q11).
- **Code:** `src/training/finetune_parakeet.py` (test CPU bằng mô hình giả + dữ liệu thật: warmup/cosine, tích lũy
  gradient, eval đầu = zero-shot, best/last, eval_*.jsonl có video) + kernel `scripts/kaggle/finetune_parakeet/` (trial:
  phủ tokenizer, khớp giải mã NeMo, probe fp32/fp16, 2 LR × 20′; main ≤ 420′). Thiết lập + nguồn:
  `lineup_preparation.md` mục 4. NeMo/DDP chưa chạy thật.
- **Khung quyết định "train tiếp" (AI đề xuất, chờ kết quả):** Parakeet-FT bỏ xa Mamba (CI không chứa 0) → kể chuyện
  đánh đổi, không train thêm để đuổi; khoảng cách nhỏ → trung bình checkpoint rồi pha decay LR (6-9 GPU-h); trung bình
  checkpoint lợi ≥ ~0,5 điểm → pha decay cho cả ba.
- **Hiệu đính:** tên riêng/tiếng Anh viết đúng chính tả thật (nhãn train viết đúng: MARKETING 585, FACEBOOK 337, GOOGLE
  148 lần; phiên âm 0 lần); mô hình đoán theo âm khi từ hiếm (Bachelor → "ba sholo"/"ba chơ dô"). Ghi chú `tên riêng`
  để tách WER (RQ3). Tiến độ 11/203.
- **Phiên sau bắt đầu từ:** push (nếu người dùng duyệt) → kernel trial A (~1,5 h, cần duyệt + xác nhận quota) → chốt
  cấu hình main; hỏi thầy Dũng đã trả lời thư chưa; đề cương mới.
- **Nhận xét chuyên môn của AI (người dùng yêu cầu ghi nhận, 2026-10-11):** điểm mạnh — thực nghiệm chặt (test giữ riêng theo
  video, bootstrap khối video, ~12M chỉ khác encoder, kernel ghim commit, quyết định có nguồn); kết quả có chuyện (Mamba B1
  12M ≈ PhoWhisper-small zero-shot 244M trên clean-test nhãn giả, nhanh hơn ~60×). Rủi ro theo thứ tự: (1) **baseline
  Conformer lệch chuẩn** (không subsampling, không PE, LR hằng) — đe dọa kết luận chính "Mamba > Conformer", quan trọng
  hơn fine-tune; (2) clean-test còn nhãn giả (11/203) — đường găng, việc tay; (3) thời gian viết (~8 tuần, mới nháp Ch1);
  (4) đề cương mới chưa có, gặp GVHD đã quá 2 tuần (Mẫu 3); (5) dàn trải. Đề xuất: đề cương + hẹn GVHD tuần này, hỏi trọng
  tâm "có cần Conformer chuẩn (subsampling 4× + PE) + Mamba cùng điều kiện" (~12-20 GPU-h); hiệu đính xong trong 7-10
  ngày; fine-tune Parakeet như đã chốt; đóng băng thực nghiệm ~đầu tháng 11; viết Ch3 ngay từ `docs/notes/`.
- Người dùng duyệt push + chạy kernel trial fine-tune Parakeet (A, ~1,5 h).

### 2026-10-11 (đóng phiên)
- **Đã làm:** fine-tune Parakeet — chốt (chỉ Parakeet, ~7 GPU-h, chấm lại sau hiệu đính), code + kernel, commit `9b1dfcb`;
  ghi nhận xét chuyên môn, commit `50b6da4` (đã push). **Đẩy kernel trial `<A>/finetune-parakeet-trial` 21:51**
  (A, quota A đã reset — 0,0 h lúc đẩy; trần 150′). Lúc đóng phiên: RUNNING, chưa có dòng log (máy vừa cấp).
- **Chốt:** "train" = lần fine-tune chính của Parakeet (không phải train lại nhóm train từ đầu — vẫn ⏸ GVHD, Q11).
- **Phiên sau bắt đầu từ:** kiểm trial (status + output) → trình người dùng số liệu (phủ tokenizer, khớp giải mã, probe
  fp32/fp16 s/step + VRAM, WER 400+400 câu trước/sau 2 LR) + **đề xuất cấu hình lần chính** → người dùng duyệt mới đẩy
  `--mode main`. Song song: hỏi thầy Dũng đã trả lời chưa; đề cương mới; hiệu đính (11/203). Ghi chú phiên này chưa commit.

### 2026-10-12 — trial fine-tune Parakeet lỗi cấp máy; chốt LR 1e-4
- **Trial `<A>/finetune-parakeet-trial` (đẩy 11/10 21:51):** RUNNING ~10,3 h, log 0 dòng (kể cả `print` đầu tiên),
  output rỗng; người dùng Cancel 08:12 → **quota A hoàn về 0,00 h**. Chẩn đoán không tốn GPU: cùng script chạy CPU
  (`finetune-parakeet-cpucheck`) → clone/import/log OK, dừng đúng chỗ thiếu CUDA; kernel GPU 16 s (`gpu-check-asr`,
  gắn 5 dataset) → 2× T4, torch 2.11+cu128 OK. Kết luận: lỗi cấp máy phía Kaggle (như 05-06/10), không phải code.
  Thêm: API stream log (`kaggle kernels logs -f`) trả 500 cho mọi kernel → khi chạy chỉ canh được status + quota;
  `kaggle kernels push -t` **không** cắt kernel.
- **Chốt (người dùng): LR fine-tune Parakeet = 1e-4** (bỏ so 1e-5/5e-5). Đối chiếu tài liệu: config fine-tune
  chính thức NeMo (1e-4, AdamW 0,9/0,98, wd 1e-3, cosine → 5e-6, batch 16/GPU), docs NeMo "1e-4 to 1e-5". Code:
  `--lr` mặc định 1e-4, `--min_lr_ratio` 0,05; trial chỉ còn 1 lần 20′ ở 1e-4. Nguồn: `lineup_preparation.md` mục 4.
  Lần chính phải tính `--total_steps` từ s/step trial (cosine của `lr_factor` theo step, không theo thời gian).
- Người dùng nêu trọng tâm là ConExtBiMamba, mục tiêu để các mô hình Mamba đuổi sát mô hình khác.
- **Trial v2 đẩy 08:37** (commit `54a3efa`, A). Commit + push được người dùng duyệt.
- **Phân tích ConExtBiMamba** (người dùng yêu cầu): `docs/notes/ket_qua/conextbimamba_gap_2026-10-12.md` — kém B1 3,2 điểm
  clean-test là underfit + chưa hội tụ (LR hằng), không phải overfit; nhanh hơn B1 1,7×/step nên 30 ep chỉ 10,0 GPU-h
  so với B1 16,8. Đề xuất (chưa chốt): P0 trung bình checkpoint cả ba; P1 train tiếp ConExt tới ~51 ep = cùng GPU-giờ
  B1 (Conformer dài 69 ep 14,8 h đã có) — mức so sánh thứ hai song song; P2 giảm LR cả ba; P3 subsampling ⏸ GVHD.
- **Trial v2 xong 09:13** (33′, 0,56 GPU-h): tokenizer phủ 100% (0 unk); giải mã khác NeMo chỉ ở khoảng trắng trước dấu
  câu; batch 8/GPU OOM → 4; probe fp32 1,08 / fp16 0,73 s/step, VRAM 12,6 GB; chạy ngắn LR 1e-4 DDP fp32 2,07 s/step,
  0 step bỏ; WER 400 câu: val 12,1 → 9,6%, val_unseen 11,0 → 7,5% sau 551 step (nhãn giả — một phần có thể là học
  cách viết của Zipformer). Output nhỏ ở scratchpad phiên (không lưu repo).
- **Lần chính đẩy 09:39** `<A>/finetune-parakeet-main` (A, commit `54a3efa`, người dùng duyệt fp32): batch 4×2×2=16,
  LR 1e-4 → 5e-6 cosine, warmup 800, total 10.000 step (~3,5 epoch, ước từ 2,07 s/step), eval đủ val+val_unseen mỗi
  2.500 step (~6′/lần). Ước xong ~16:40. Giữ `find_unused_parameters=True` (chưa sửa).
- **Phiên sau / khi xong:** tải output nhỏ (`--file-pattern '.*\.(json|jsonl|log|csv)$'`), best.pt 2,27 GB chỉ tải khi
  cần eval clean-test; chờ người dùng chốt 4 câu hỏi chuỗi v2 (`conextbimamba_gap_2026-10-12.md` mục 6).
- **Người dùng duyệt kế hoạch v2 + "mọi thay đổi có lợi triển khai hết lần này"; bỏ ràng buộc chỉ đổi encoder;
  sẽ cấp tài khoản Kaggle C.** G0 (code) xong, test CPU 10 config OK (chưa commit): `conformer_relpos_encoder.py`
  (PE tương đối qua SDPA bias, xoá padding conv, `pos_enc: none`), `subsampling.py`, InterCTC + self-conditioning
  (`ctc_model.py`, `layer_hook` trong encoder), WSD + ghi đè CLI (`train.py`), `average_checkpoints.py`,
  `configs/v2/` (7 file), launcher (v2 + C). Smoke `train.py` dữ liệu thật CPU OK (10 ms batch 4, 40 ms batch 16;
  10 ms batch 16 vượt RAM máy local). Danh sách + ngân sách ~255 GPU-h: `conextbimamba_gap_2026-10-12.md` mục 8.

### 2026-10-12 (đóng phiên ~11:55)
- **Đã làm:** chẩn đoán trial Parakeet 10 h (lỗi cấp máy Kaggle, quota hoàn) → chốt LR 1e-4 (config fine-tune NeMo) →
  trial OK → **lần chính đang chạy**; phân tích ConExtBiMamba (underfit + chưa hội tụ; cùng độ dốc học với B1 —
  ngoại suy power-law kiểm trên Conformer dài sai ≤ 0,5 điểm) → **công thức v2** (người dùng duyệt, bỏ chờ GVHD, bỏ
  ràng buộc chỉ đổi encoder, "mọi thay đổi có lợi một lần") → G0 code + test CPU, commit `1384e70`; kernel preflight
  `fcb188f`. Ghi nhận AI: hôm nay 2 lần push trước khi quét khoá (quét bù sạch; memory đã cập nhật).
- **Đang chạy lúc đóng phiên:**
  - A `<A>/finetune-parakeet-main` (đẩy 09:39, commit `54a3efa`; quota A 2,82 h lúc 11:55; ước xong ~16:40,
    tổng ~7-7,5 h). Báo động nếu quota A > 8,3 h mà chưa xong.
  - B `<B>/preflight-v2-asr` (đẩy 11:53, commit code `1384e70`; quota B 0,04 h lúc 11:55; ước 75-90′,
    trần 120′). Báo động nếu quota B > 2,5 h.
- **Phiên sau bắt đầu từ:**
  1. Kiểm 2 kernel trên (status + quota). Tải output nhỏ:
     `kaggle kernels output <kernel> -p <dir> --file-pattern '.*\.(json|jsonl|log|csv)$'` (B: `KAGGLE_CONFIG_DIR=<thư mục khoá B>`).
     Log stream (`logs -f`) đang lỗi 500 phía Kaggle → chỉ đọc được sau khi kernel xong.
  2. Preflight: đọc `preflight_v2_summary.json` — K1 (tham số, padding_diff), **Đ2 VRAM xấu nhất của conformer_relpos
     (rủi ro OOM chính)**, K3 7 pipeline, Đ4 s/step thật → **chốt lại ngân sách** (ước hiện ~213 + 20% ≈ 255 GPU-h,
     Conformer relpos/40 ms chưa đo).
  3. Parakeet: đọc `parakeet_ft/metrics.jsonl` (eval mỗi 2.500 step, đủ val + val_unseen), trình người dùng.
  4. ⛔ Chờ người dùng: username + khoá tài khoản C (điền `ACCOUNTS` ở `scripts/kaggle/train_full/launch.py`,
     chia sẻ 6 dataset A → C); chọn ngân sách (a) tài khoản 4 / (b) bỏ ConExt cùng GPU-giờ / (c) 40 ms chỉ 2 mô hình.
  5. Sau đó theo thứ tự: P1 trung bình checkpoint v1 (cần kernel eval — chưa viết) → P2 dò LR (9 lần proxy 10 epoch,
     `launch.py --model v2-... --tag p2lr<lr> --extra --lr <lr> --epochs 10 --decay_epochs 2 --experiment_name ...`)
     → P3 3 seed × 40 epoch → P4 40 ms → P5. Mỗi lần đẩy kernel GPU vẫn phải hỏi.
  6. Việc tay song song: hiệu đính clean-test (11/203 — đường găng của mọi kết luận); đề cương mới; hẹn GVHD.

### 2026-10-12 (chiều) — rà soát lộ trình, chốt phạm vi "A + 40 ms"
- **Preflight v2 (B) COMPLETE, đạt hết** (K1/K3/K5, 0 nonfinite; VRAM xấu nhất Conformer relPE 5,1 GiB). s/step (CÓ
  InterCTC): B1 0,69 · ConExt 0,81 · Conformer relPE 1,06 · không PE 0,53 · sub4 0,19/0,28/0,26. Output ở scratchpad phiên.
- **Rà soát 3 agent** (phương pháp, tiến độ, tài liệu): đường găng là hiệu đính clean-test + viết + GVHD; mục 8 v2 quá tay
  và ước thấp; InterCTC không phục vụ RQ. Đính chính nguồn + nguồn mới Miyazaki 2406.16808: note gap mục 9.3.
- **Chốt (người dùng): phạm vi "A + 40 ms"** — Plan mục 4, note gap mục 9. Người dùng yêu cầu chia việc cho agent; sau khi
  phương án chạy sẽ dọn lại các file hướng dẫn (CLAUDE/Plan/TODO/notes).
- **Đang làm (agent, chưa commit):** config công thức chung + rẽ nhánh từ checkpoint v1 + launcher; trung bình checkpoint +
  kernel eval; công cụ + kernel RQ2 cuối; nháp đề cương mới `docs/notes/de_cuong_gvhd/de_cuong_moi_nhap.md`.
- **Phiên sau:** đọc báo cáo agent → test lại → xin duyệt đẩy kernel (bước 1 trước, rẻ); Parakeet main xong ~16:40 → tải
  output nhỏ; hiệu đính clean-test (mục tiêu ≥ 80/203 trước 18/10); gửi đề cương + hẹn GVHD trước ~17/10.
- **Người dùng chốt: mô hình chính = ConExtBiMamba** (Plan mục 1, 4; nháp đề cương đã sửa).

### 2026-10-12 (tối) — Parakeet fine-tune xong; agent bị ngắt vì hạn mức API
- **Parakeet main COMPLETE** (397′ train, returncode 0; dừng ở step 9.379/10.000 do trần thời gian, LR đã ~6e-6):
  WER val 12,1 → 8,2% · val_unseen 12,6 → 8,0% (0 → 2.500 → 5.000 → 7.500 → 9.379: val_unseen 12,6 / 9,0 / 8,4 / 8,1 /
  8,0); 0 step không hữu hạn; 2,46 s/step; VRAM 12,6 GB. **Đo trên nhãn giả Zipformer** → một phần cải thiện có thể là học
  cách viết của nhãn; chấm clean-test sau hiệu đính mới kết luận. Quota A 7,33 h. Output nhỏ ở scratchpad phiên; best.pt chưa tải.
- **Agent:** xong — nháp đề cương, RQ2 cuối (`rtf.py`, `concat_audio.py`, `scripts/kaggle/rq2_final/`), công cụ RQ3
  (`error_analysis.py`), kiểm trích dẫn Ch1 (`docs/khoa_luan/ch1_kiem_trich_dan.md`: [10] ghép số hai cấu hình — phải sửa),
  nháp Ch2, Ch3 (dữ liệu + phương pháp) trong `docs/khoa_luan/`. Ba agent bị ngắt 429 (hạn mức phiên) → nháp Ch3 đã đủ;
  agent công thức chung (`configs/v2a/`, rẽ nhánh v1) và trung bình checkpoint được cho làm tiếp.
- **Bài học quản lý agent:** tối đa ~2-3 agent song song, phạm vi hẹp, báo cáo ngắn; agent bị ngắt thì làm tiếp bằng chính
  agent đó (giữ ngữ cảnh), không giao lại từ đầu.
- **Chờ người dùng:** commit + push để đẩy kernel; sửa `normalize_text` thống nhất dấu thanh (hóa/hoá); N trung bình pha
  giảm (AI nghiêng: cả 8 epoch); 4 chỗ đề cương; lý do thật chọn ConExt làm mô hình chính (ghi vào Ch2).
- **Đẩy kernel (AI, theo quyền người dùng giao):** commit `cf1c3ec` (trung bình checkpoint, RQ2, RQ3, tài liệu) và
  `edd7dd4` (configs/v2a + rẽ nhánh v1) đã push. Dataset riêng tư `<A>/kltn-v1-avg20-29` (3 file trung bình ep20-29).
  **Đang chạy:** A `<A>/avg-eval-v1-asr` (đẩy 19:01, ước 25-35′); B `<B>/train-full-v2a-mamba-s1` (đẩy 19:10,
  nhánh pha giảm B1 từ `train-full-mamba-s2` ep29, ước ~4,5 GPU-h). Sau avg_eval: A đẩy nhánh ConExt (~2,7 h) rồi
  Conformer v1 (~1,8 h); relPE 38 epoch và nhánh 40 ms xếp sau.
- **Chờ người dùng:** quy tắc chọn checkpoint bảng chính (AI đề xuất: trung bình cả 8 epoch pha giảm ep30-37, áp
  y hệt mọi run kể cả relPE và 40 ms — không dùng best.pt vì nhánh rẽ chỉ chọn trong ep30-37 còn run từ đầu chọn
  trong ep0-37). Segfault relPE 10 ms ở CPU local (nghi hết RAM; preflight GPU đã qua) — theo dõi ở run GPU.
- **Người dùng chốt: Conformer dài (69 ep, LR hằng) để ở phụ lục**, không train thêm (tạm thời).
- **Người dùng chốt: checkpoint bảng chính = cuối pha giảm (ep37)** cho mọi run (note gap 9.4 mục 9). Người dùng muốn báo cáo tốc độ Conformer PE và, nếu Conformer nhanh hơn, train thêm cho cùng GPU-giờ — AI đề xuất quy tắc ngân sách định trước (note 9.4 mục 10).

### 2026-10-12 (đóng phiên ~21:50)
- **Đã làm trong phiên:** rà soát lộ trình 3 góc → chốt phạm vi **"A + 40 ms"**; mô hình chính = **ConExtBiMamba**; quy
  tắc phân tích chốt trước (note gap 9.4); checkpoint bảng chính = **cuối pha giảm (ep37)**; Conformer dài để phụ lục.
  Code (commit `cf1c3ec`, `edd7dd4`, đã push): `configs/v2a/`, rẽ nhánh từ v1 (`--branch_from`), trung bình checkpoint +
  kernel `avg_eval`, `rtf.py` + `concat_audio.py` + kernel `rq2_final`, `error_analysis.py`. Tra cứu cải tiến ConExt (9.5):
  code tác giả dùng subsampling 4×; 4 lệch bài không phải lỗi. Nháp: đề cương (`docs/notes/de_cuong_gvhd/de_cuong_moi_nhap.md`, chưa
  commit — chờ người dùng quyết có đưa lên repo public không), `docs/khoa_luan/` (gitignore): `ch1_kiem_trich_dan.md`
  ([10] ghép số hai cấu hình — phải sửa trong Word), `ch2_nhap.md`, `ch3_dulieu_phuongphap_nhap.md`, **`muc_luc_de_xuat.md`**.
- **Kernel lúc đóng phiên:**
  - B `<B>/train-full-v2a-mamba-s1` RUNNING (đẩy 19:10; xong ~23:45). WER val/val_unseen theo epoch pha giảm:
    ep30 0,1445/0,1427 · ep31 0,1421/0,1398 · ep32 0,1378/0,1350 · ep33 0,1343/0,1322 (v1 best 0,1562/0,1547; nhãn giả;
    số chính thức = ep37). Quota B 3,75 h.
  - A `<A>/avg-eval-v1-asr` **version 3 QUEUED** từ 20:57 (chưa cấp máy, quota A 7,33 h không đổi). Version 1 chạy
    81′ không 0 dòng log (sự cố cấp máy Kaggle, người dùng cancel, quota hoàn); version 2 QUEUED rồi cancel.
- **Phiên sau bắt đầu từ:**
  1. **Nhắc người dùng review `docs/khoa_luan/muc_luc_de_xuat.md`** (2 chỗ chọn: tên Ch2; Bảng 2 10/40 ms ở RQ1 hay RQ4).
  2. Kiểm B1: COMPLETE? tải output nhỏ (`fetch.py --model v2a-mamba --session 1 --account B` hoặc
     `kaggle kernels output ... --file-pattern '.*\.(json|jsonl|log|csv)$'`), lấy WER ep37 val/val_unseen.
  3. Kiểm avg_eval A: nếu đã chạy → trong 10′ đầu phải có log, không thì báo người dùng cancel; nếu vẫn QUEUED → chạy trên
     B (cần người dùng share `<A>/kltn-v1-avg20-29` + `<A>/kltn-best-ckpt` cho `<B>`; sửa `id`/sources).
     Đẩy lại avg_eval: điền `COMMIT = "cf1c3ec"` tạm trong `avg_eval.py` rồi `git checkout` lại (không commit hash).
  4. Đẩy tiếp (AI có quyền quyết, báo sau): B → `v2a-conformer-relpos` (đo s/step thật 15′ đầu → báo cáo tốc độ +
     đề xuất quy tắc trục cùng GPU-giờ, người dùng chốt **trước khi xem WER**); A → `v2a-conextbimamba` rồi `v2a-conformer`
     (nguồn rẽ nhánh là output kernel A). Nhánh 40 ms (`v2a-s4-*`) sau đó. Theo dõi 10′ đầu mỗi kernel.
  5. Chờ người dùng: sửa `normalize_text` thống nhất dấu thanh (hóa/hoá) trước lần chấm cuối; 4 chỗ đề cương; lý do thật
     chọn ConExt (ghi Ch2); có đánh giá ngoài miền (VIVOS/Common Voice, chỉ eval) sau 01/11 không; tài khoản C.
  6. Việc tay song song: hiệu đính clean-test (11/203 — mục tiêu ≥ 80 trước 18/10); gửi đề cương + hẹn GVHD trước ~17/10;
     sửa Ch1 theo `ch1_kiem_trich_dan.md`.
- **Quản lý agent:** ≤ 2-3 agent song song, phạm vi hẹp, báo cáo ngắn; agent bị ngắt → làm tiếp bằng chính agent đó.

### 2026-10-13 (sáng ~04:20) — B1 pha giảm xong; huỷ avg_eval kẹt
- **B `train-full-v2a-mamba-s1` COMPLETE** (279′, commit `edd7dd4`, rẽ nhánh từ `train-full-mamba-s2` ep29): **ep37 WER
  val 0,1271 / val_unseen 0,1252** (v1 best 0,1562/0,1547; nhãn giả). Giảm đều ep30→37; 0 step không hữu hạn; 0,69 s/step;
  VRAM đỉnh 3,6 GiB. Output nhỏ ở scratchpad phiên (`b1_v2a/`). Quota B 5,70 h.
- **A `avg-eval-v1-asr` v3 kẹt** (RUNNING ~5,9 h, 0 log, output 0 B; quota A lên 13,22 h) → người dùng cho huỷ, AI bấm
  Stop Session qua Chrome → `CANCEL_ACKNOWLEDGED`, **quota A hoàn về 7,33 h**. Lần thứ 2 kernel này kẹt ở cấp máy A.
- **Đẩy lại (người dùng duyệt "chạy lại và đẩy tiếp theo kế hoạch"):** A `avg-eval-v1-asr` v4 (04:20, `cf1c3ec`) **COMPLETE
  ~14′**; B `train-full-v2a-conformer-relpos-s1` (04:20, `edd7dd4`, phiên 1/≈5); A `train-full-v2a-conextbimamba-s1` (04:38).
- **Trung bình checkpoint v1 (ep20-29, LR hằng) — số tham chiếu, nhãn giả** (best.pt chấm lại khớp số cũ → cùng đường đo):

  | | clean_test | val | val_unseen |
  |---|---|---|---|
  | B1 best ep28 → avg20-29 | 0,1711 → 0,1556 | 0,1562 → 0,1388 | 0,1547 → 0,1361 |
  | ConExt best ep28 → avg | 0,2028 → 0,1833 | 0,1875 → 0,1671 | 0,1845 → 0,1635 |
  | Conformer best ep28 → avg | 0,2646 → 0,2392 | 0,2519 → 0,2285 | 0,2481 → 0,2250 |

  Output nhỏ ở scratchpad phiên (`avg_eval/`). Thứ hạng không đổi; khoảng B1–ConExt ~2,7 điểm (best: 3,0).
- **relPE s/step:** 1,42 ở step 100 là trung bình cộng dồn gồm khởi động — **đính chính:** nhịp ổn định step 750→850 ~0,57 s/step (50 step / ~28,5 s; cộng dồn 0,79 và đang giảm) → ước ~17-18 GPU-h / 38 epoch, **nhanh hơn B1 (0,69) ~15-20%**. Chốt số sau epoch 0 (`s_per_step` trong metrics). Quy tắc trục cùng GPU-giờ: chờ người dùng, chốt trước khi xem WER relPE.
- **Đính chính tốc độ:** ConExt v1 train 0,40 s/step (log train full), không phải 0,81 (đó là preflight có InterCTC).
  Nhánh ConExt v2a nhịp ổn định ~0,40; relPE ~0,57-0,60 (cộng dồn epoch 1: 0,566). Thứ tự train: Conformer v1 0,26 <
  ConExt 0,40 < relPE ~0,58 < B1 0,69. Giải thích + lập luận cho ConExt (Pareto WER–tốc độ audio dài; rủi ro: Conformer
  v1 không PE nên khoảng WER có thể co lại với relPE) đã trình người dùng — dựa trên `rq2_pilot_2026-10-05.md`,
  `subsample_speed_2026-10-08.md`. Người dùng hỏi vì sao giữ v1: v1 = 30 epoch đầu (pha hằng) của run 38 epoch; chỉ
  relPE và 40 ms train từ đầu (kiến trúc/front-end khác).

### 2026-10-13 (đóng phiên ~05:10)
- **Đã làm:** B1 v2a xong (ep37 0,1271/0,1252); huỷ avg_eval kẹt (quota hoàn); avg_eval v4 xong (bảng ở trên); đẩy relPE
  (B) + nhánh ConExt (A). AI chưa xem WER relPE (giữ đến khi chốt quy tắc cùng GPU-giờ).
- **Kernel lúc đóng phiên (05:08):**
  - A `<A>/train-full-v2a-conextbimamba-s1` RUNNING (đẩy 04:38), ep30 step 2450, 0 step lỗi, VRAM 3,2 GiB → xong
    ~07:50-08:20. Quota A 8,06 h.
  - B `<B>/train-full-v2a-conformer-relpos-s1` RUNNING (đẩy 04:20), ep1 step 850 → hết trần 540′ ~13:20 (~16-17
    epoch). Quota B 6,49 h.
- **Phiên sau bắt đầu từ:**
  1. **Nhắc người dùng review `docs/khoa_luan/muc_luc_de_xuat.md`** (tên Ch2; Bảng 2 10/40 ms ở RQ1 hay RQ4) — đã nhắc 13/10, chưa trả lời.
  2. Kiểm ConExt: COMPLETE → tải output nhỏ (`kaggle kernels output ... --file-pattern '.*\.(json|jsonl|log|csv)$'`), WER ep37
     → A đẩy `v2a-conformer` (`launch.py --model v2a-conformer --session 1 --account A --push`) → rồi `v2a-s4-conextbimamba`
     → `v2a-s4-mamba` → `v2a-s4-conformer-relpos` (thứ tự AI đề xuất, ConExt trước vì là mô hình chính).
  3. relPE: hết phiên 1 (~13:20) → đẩy phiên 2 (`--session 2 --account B`), rồi phiên 3. Lọc dòng WER khi đọc log relPE.
  4. ⛔ Chờ người dùng: (a) quy tắc trục cùng GPU-giờ — AI đề xuất bảng chính cùng 38 epoch + cột GPU-h + đường WER theo
     GPU-h từ điểm eval mỗi epoch, không train bù; (b) có cho AI tự huỷ kernel kẹt (RUNNING, quota tăng, 0 log mới > 15′)
     khi vắng không; (c) muốn chạy tự động thì người dùng gõ `/loop ...` (AI không tự thức được); (d) các mục chờ cũ:
     `normalize_text` hóa/hoá, 4 chỗ đề cương, lý do chọn ConExt (Ch2), eval ngoài miền, tài khoản C, commit nháp đề cương.
  5. Việc tay: hiệu đính clean-test (11/203, mục tiêu ≥ 80 trước 18/10); gửi đề cương + hẹn GVHD trước ~17/10; sửa Ch1.

### 2026-10-13 (trưa ~11:50) — ConExt v2a xong; đẩy Conformer v2a
- **A `train-full-v2a-conextbimamba-s1` COMPLETE** (170′, `edd7dd4`, rẽ nhánh `conextbimamba_ctc` ep29): **ep37 WER val
  0,1525 / val_unseen 0,1506** (v1 best 0,1875/0,1845; nhãn giả). Giảm đều ep30→37; 0 step không hữu hạn (amp bỏ ≤ 2
  step/epoch); 0,40 s/step; VRAM đỉnh 3,2 GiB. Khoảng B1–ConExt sau pha giảm: ~2,5 điểm (val_unseen 0,1252 vs 0,1506).
  Output nhỏ ở scratchpad phiên (`conext_v2a/`).
- **Đẩy A `train-full-v2a-conformer-s1`** (11:40, `edd7dd4`, rẽ nhánh `<A>/train-full-conformer-s1` latest ep29 —
  launcher chọn đúng `latest.pt`, bỏ `best.pt` ep28). Theo dõi 7′: cài wheel OK, đang giải nén audio, không lỗi khởi động.
  Quota A 10,52 h lúc đó. Ước ~8 epoch × 2841 step × ~0,26 s ≈ 1,7 h.
- B relPE s1 vẫn RUNNING (hết trần ~13:20). Chưa xem WER relPE.
- **Phiên sau bắt đầu từ:** kiểm Conformer v2a (COMPLETE → tải output nhỏ, WER ep37) → A đẩy `v2a-s4-conextbimamba` →
  `v2a-s4-mamba` → `v2a-s4-conformer-relpos`; B relPE hết phiên 1 → đẩy `--session 2 --account B`. Các mục ⛔ chờ người
  dùng giữ nguyên như mục đóng phiên 05:10.
- **Tài khoản C** (12:40): CLI OK, launcher đọc username từ `kaggle.json` (không ghi tên vào repo public; commit `0090bd7`).
  Kernel `gpu-check-asr` trên C: **2x T4 được cấp**, torch 2.11+cu128 thấy 2 GPU, matmul fp16 60 s/GPU hữu hạn
  (23,5 / 19,5 TFLOPS), GPU CHECK OK, tốn 0,04 h. Còn chờ: người dùng chia sẻ 6 dataset A → C; chốt job nào chạy trên C.
- **B relPE phiên 1 COMPLETE** (511′, dừng epoch 17 step 833/2841, `latest.pt` có, 0 nonfinite, 0,568 s/step, 5,1 GiB).
  **Sự cố minh bạch:** khi đọc `session_summary.json` AI in cả `best_wer` (val, tới ep16) → **AI đã thấy 1 số WER relPE
  lúc 12:58, TRƯỚC khi chốt quy tắc trục cùng GPU-giờ**. Ghi để khai đúng thứ tự thời gian quyết định; từ nay lọc trường này.
- **Đẩy B `train-full-v2a-conformer-relpos-s2`** (12:58, `edd7dd4`): resume đúng epoch 17 step 833 (13:08). Ước hết trần
  ~22:00 ở ~ep34-35; phiên 3 ~2 h. Quota B 14,37 h đã dùng.
- A Conformer v2a ep34 lúc 12:57, 0,259 s/step (chậm ep30 chỉ là khởi động) → xong ~13:45. Ước nhánh 40 ms ~20-22 GPU-h
  (ngoại suy preflight có InterCTC) > A còn ~17,5 h → cần C.
- **A `train-full-v2a-conformer-s1` COMPLETE** (117′): **ep37 WER val 0,2094 / val_unseen 0,2068** (v1 best ep28
  0,2519/0,2481; avg20-29 0,2285/0,2250); giảm đều ep30→37, 0 nonfinite, 0,259 s/step (ep30 0,334 = khởi động), 2,9 GiB.
  Nhóm rẽ nhánh ep37 val_unseen: B1 0,1252 · ConExt 0,1506 · Conformer 0,2068 (1 seed, nhãn giả). Output: scratchpad `conformer_v2a/`.
- **C:** 8 dataset A đọc được từ C (6 bắt buộc + 2 eval). Kernel kiểm môi trường `train-full-envc-v2a-s4-conextbimamba-s1`
  (pipeline thật, `--limit_train 1024 --limit_eval 64`, phiên 50′, tag `envc`) đẩy ~13:30.
- **Đẩy A `train-full-v2a-s4-conextbimamba-s1`** (13:46, `0090bd7` — chỉ khác `edd7dd4` ở launcher/tài liệu). Quota A 12,37 h.
- **C kiểm môi trường COMPLETE (14:07):** pipeline thật chạy hết 38 epoch trên 1024 câu (returncode 0, `finished`, lưu
  checkpoint ep37, 0 nonfinite, lịch WSD về lr 0, DDP 2x T4, mamba-ssm 2.3.1). Tốn 0,60 h. **Chép audio chậm: 20′**
  (A/B ~4-5′; mỗi shard 214-328 s) — có thể do lần đầu gắn dataset trên C; theo dõi lần sau. → **C sẵn sàng train.**
- 14:02: A s4-ConExt ep0 0,22 s/step, 1,2 GiB (ước 38 epoch ~7,3 h, có thể vừa 1 phiên); B relPE s2 ep18, 0,61 s/step.
- **Người dùng: "chia bớt việc cho C"** → đẩy C `train-full-v2a-s4-mamba-s1` + `train-full-v2a-s4-conformer-relpos-s1`
  (~14:15, `0090bd7`), **chạy song song** — Kaggle nhận 2 phiên GPU cùng lúc trên C (cả hai RUNNING). Nhánh 40 ms giờ đủ
  3 mô hình: ConExt (A), B1 + relPE (C).
- 15:03: C s4-mamba ep2, 0,187 s/step · C s4-relPE ep2, 0,154 s/step; cả hai 1,3 GiB, 0 nonfinite; chép audio lần này
  nhanh (đã vào ep2 sau ~25′ phiên). Ước ~6 h / ~5 h → **mỗi run vừa 1 phiên**, xong ~20:00-21:00. Quota C 1,80 h.
- Trong lúc chờ (người dùng: "việc gì giúp được thì cứ làm"): chép output v2a + avg_eval vào `reports/results/`;
  `scripts/plot_v2a_branch.py` → `reports/results/v2a_branch_2026-10-13/` (hình WER theo epoch + bảng); sửa nháp Ch3
  cho khớp quy tắc 9 (bảng chính = ep37, không trung bình pha giảm), điền trạng thái Bảng 3.9, tài khoản thứ ba.

### 2026-10-13 (đóng phiên ~15:10)
- **Đã làm:** ConExt v2a + Conformer v2a xong → nhóm rẽ nhánh đủ 3 mô hình (ep37 val_unseen B1 0,1252 · ConExt 0,1506 ·
  Conformer 0,2068); tài khoản C kết nối + kiểm môi trường OK (commit `0090bd7` đã push); đẩy relPE phiên 2 (B), s4-ConExt
  (A), s4-mamba + s4-relPE (C, song song); gom output vào `reports/results/`; script + hình nhóm rẽ nhánh; sửa nháp Ch3.
- **Sự cố minh bạch:** AI đã thấy 1 số WER relPE (val best tới ep16) lúc 12:58, trước khi chốt quy tắc GPU-giờ.
- **Chưa commit:** `Plan.md`, `TODO.md`, `scripts/plot_v2a_branch.py`, `reports/results/{train_full/v2a-*, avg_eval_v1_2026-10-13,
  v2a_branch_2026-10-13}`. Vẫn không track: `docs/notes/de_cuong_gvhd/de_cuong_moi_nhap.md`, `reports/results/error_analysis/` (chưa kiểm).
- **Kernel lúc đóng phiên (15:05):**
  - A `<A>/train-full-v2a-s4-conextbimamba-s1` (đẩy 13:46): 0,22 s/step → xong ~21:30-22:00 (1 phiên). Quota A ~13 h.
  - B `<B>/train-full-v2a-conformer-relpos-s2` (đẩy 12:58, resume ep17 step 833): ~0,6 s/step → hết trần ~22:00 ở
    ~ep34. Quota B ~15,5 h.
  - C `<C>/train-full-v2a-s4-conformer-relpos-s1` (~19:30) + `train-full-v2a-s4-mamba-s1` (~20:30), 1 phiên mỗi run.
- **Phiên sau bắt đầu từ:**
  1. Kiểm 3 run 40 ms (A, C×2): COMPLETE → tải output nhỏ (`--file-pattern '.*\.(json|jsonl|log|csv)$'`), chép vào
     `reports/results/train_full/v2a-s4-*/s1/`. **WER 40 ms là khám phá** (Plan 3.2.4).
  2. B relPE hết phiên 2 → kiểm `latest.pt` + returncode → đẩy `--model v2a-conformer-relpos --session 3 --account B`.
     **Không in `best_wer`/WER relPE** khi kiểm (lọc `session_summary.json`, log).
  3. Sau khi relPE + 40 ms xong: chấm clean-test checkpoint ep37 cả nhóm (kernel eval) → RQ2 cuối (`rq2_final`).
  4. ⛔ Chờ người dùng: quy tắc trục GPU-giờ (giờ cần ghi kèm sự cố đã thấy số relPE); review `muc_luc_de_xuat.md`;
     xác nhận sửa Ch3 theo quy tắc 9 (ep37, không trung bình pha giảm); commit các file trên; các mục cũ (normalize_text
     hóa/hoá, 4 chỗ đề cương, lý do chọn ConExt, eval ngoài miền, commit nháp đề cương, `<B>` trong launch.py public).
  5. Việc tay: hiệu đính clean-test (11/203), gửi đề cương + hẹn GVHD trước ~17/10.

### 2026-10-13 (tối ~19:25) — ConExt 40 ms xong; đẩy RQ2 cuối (A)
- A s4-ConExt COMPLETE 38/38: ep37 WER val 0,1128 / val_unseen 0,1115 (nhãn giả, khám phá). Output → reports.
- Đẩy A `rq2-final-asr` 19:12 (`0090bd7`, trọng số ngẫu nhiên); 10′ đầu chạy bình thường (đang đo ConExt tới 1.800 s).
- B relPE s2 + C×2 vẫn RUNNING. **Phiên sau:** kiểm RQ2; C xong → tải output; B s2 hết trần → đẩy s3; hỏi người dùng về
  cổng seed 2 trước khi giao việc mới cho C.

### 2026-10-13 (đóng phiên ~21:00) — 40 ms xong cả ba; RQ2 cuối; chốt hướng chất lượng nhãn
- **Kernel:** C s4-relPE COMPLETE (38/38, 330′) · C s4-mamba COMPLETE (38/38, 369′, ep37 val 0,1128 / val_unseen
  0,1134) · A `rq2-final-asr` COMPLETE (50′, nhóm train từ đầu + Parakeet returncode 0). Output chép vào `reports/`.
  B relPE s2 RUNNING tới ~22:10.
- **Thảo luận phạm vi với người dùng:** seed 2 (~50 GPU-h) không ưu tiên; "train dài 40 ms" người dùng thiên về, chưa chốt
  epoch; dashboard mô phỏng chương 3 (số giả) https://claude.ai/artifact/BjsgBGGfZyamnsw9RBXx8y; AI đề xuất đặc trưng pitch
  → người dùng bác (thêm run + bảng). Người dùng nhắc: AI đổi đề xuất liên tục, tốn thời gian → từ nay không đề xuất thêm
  thí nghiệm GPU; độ sâu đến từ nhận xét.
- **Chốt (người dùng):** thêm hướng **chất lượng nhãn VietSuperSpeech** (nhãn Zipformer, không kiểm tay) — L1-L4 ở
  `docs/notes/du_lieu/label_quality_direction.md`; 0 GPU-h, dựa trên bộ hiệu đính clean-test.
- Đã che username tài khoản C trong Plan/TODO trước khi commit (repo public).
- **Phiên sau bắt đầu từ:** TODO khối "▶▶▶▶" (kiểm B relPE s3 đã đẩy chưa; chờ người dùng số epoch train dài 40 ms).


### 2026-10-14 (tối ~18:40) — công cụ hiệu đính: tô chữ theo audio
- Người dùng thấy công cụ khó dùng, muốn chữ được tô theo audio. Đã thêm vào `src/data/correct_clean_test.py`: forced
  alignment CTC (Viterbi tự viết, khớp hệt `torchaudio.forced_align` trên 8 câu; hàm torchaudio bị gỡ từ 2.9) cho
  **bản hiệu đính đang gõ**, dựa trên log-prob Conformer v1 avg20-29 chạy CPU (~0,7 s/câu lần đầu, ~50 ms mỗi lần căn
  lại); trình phát `<audio>` riêng + JS tô chữ, bấm chữ để nhảy tới. Kiểm trong Chrome: tự phát, tô đúng, cập nhật khi
  gõ; không bấm Lưu nên manifest không đổi. Hướng dẫn mục 1, 2, 5, 8 đã cập nhật (ghi phương pháp: model chỉ cấp
  thời gian, không cấp chữ).
- **Phiên sau bắt đầu từ:** như mục trước; người dùng dùng thử công cụ mới khi hiệu đính tiếp (11/203).

### 2026-10-14 (khuya ~23:30) — kiểm bản hiệu đính, cố vấn Whisper, bảng tên riêng
- Người dùng hỏi cách kiểm 113/203 câu đã hiệu đính (tiếng Anh, tên công ty, nói vấp). Đã thử chấm bằng Conformer v1
  (CTC NLL + bỏ từng từ): không phân biệt được ở tiếng Anh/tên riêng (model muốn bỏ cả *singapore*), nhiễu ở tiếng Việt.
  Thêm nữa, model nằm trong đội hình → **bỏ** cách này. Quét chữ: 80/113 câu giữ y nhãn giả, còn sót garble Zipformer.
- **Người dùng chốt:** không chờ GVHD cho phần này. Không chép lại mù (tốn thời gian). Muốn đối chiếu với model khác,
  nhưng tự mình hiệu đính.
- Kernel `whisper-advisor-asr` (A, 1×T4, 16′): Whisper large-v3 beam 5 cho đủ 203 câu → `data/processed/whisper_advisor.json`
  (gitignore). Whisper vs nhãn giả WER 0,156. Bản hiệu đính vs nhãn giả **0,015**, vs Whisper 0,099. Whisper **bịa 6 câu**
  ("subscribe kênh Ghiền Mì Gõ"), viết sai OPEX/Curious/Micah, bỏ lặp từ, ra chữ số.
- Công cụ: thêm ô Whisper, khung đối chiếu (tô chữ theo việc Zipformer/Whisper có cùng chữ đó không), chặn câu bịa (trùng
  < 0,3). Hướng dẫn mục 2a. Bảng tên chuẩn có nguồn: `docs/notes/du_lieu/clean_test_entities.md`.
- Phương pháp khai trong khóa luận: cố vấn chỉ dùng model ngoài đội hình (tiền lệ Faria et al. 2022, arXiv 2206.06192
  mục 2.1). PhoWhisper (dự bị) fine-tune từ Whisper → có thể hưởng lợi. Bản hiệu đính rất gần Zipformer (0,015) → neo
  nhãn có lợi cho Zipformer ở câu hỏi L2 ("học trò vượt thầy").
- Chưa chốt (người dùng): cách chấm từ đệm/lặp từ/cách viết thay thế; tách N-WER/CS-WER (ViMedCSS, PIER).
- **Phiên sau bắt đầu từ:** người dùng mở lại công cụ (khởi động lại để nạp ô Whisper), sửa các câu ở
  `clean_test_entities.md` mục 1, 3 và danh sách garble ở TODO, rồi làm tiếp 90 câu.
- (23:17) **Người dùng chốt, dù đã được báo rủi ro:** hiện output 5 mô hình đang so sánh trong công cụ (khung gập,
  `predictions.tsv` 08/10). Mỗi lần lưu ghi `corrected_at`; mốc `OURS_VISIBLE_FROM` = 2026-10-14T23:17. Lúc chấm, báo
  thêm WER trên các câu làm trước mốc (113 câu) để đo ảnh hưởng. Đã khởi động lại công cụ.
- (~23:50) Bố trí lại công cụ (người dùng thấy phải cuộn nhiều): 2 cột, trái dính màn hình (audio, theo dõi lời, ô
  hiệu đính, ghi chú + Lưu), phải chia tab (Đối chiếu / Zipformer / Whisper / Mô hình đề tài / Hướng dẫn); Ctrl+Enter =
  Lưu & tiếp. Đã kiểm khởi động + config; **chưa xem giao diện thật trong trình duyệt** (Chrome mất kết nối).
- Người dùng thấy mô hình đề tài sai 7–10 từ/câu. Đã giải thích: câu TB 51 từ; ep28 WER(nhãn giả) Parakeet 0,140 ·
  PhoWhisper 0,155 · B1 0,171 · ConExt 0,203 · Conformer 0,265; bản 40 ms tốt hơn (val_unseen ~0,11) nhưng chưa có
  output clean-test từng câu.

### 2026-10-14 (đóng phiên ~23:55)
- Chưa commit: công cụ (`correct_clean_test.py`), kernel `scripts/kaggle/whisper_advisor/`, `clean_test_entities.md`,
  hướng dẫn hiệu đính, manifest (113/203), TODO/Plan, cùng 2 file nháp có từ trước (`de_cuong_moi_nhap.md`,
  `phan_bien_2026-10-14.md`).
- **Phiên sau bắt đầu từ:** (1) hỏi người dùng có commit không; (2) người dùng góp ý giao diện mới; (3) người dùng
  hiệu đính tiếp, trước hết là các lỗi khách quan + garble ở TODO và `clean_test_entities.md`; (4) quyết định còn mở:
  cách chấm từ đệm/lặp từ/cách viết thay thế, tách N-WER/CS-WER, có chấm clean-test bản 40 ms để xem output không
  (tốn GPU, hỏi trước).


### 2026-10-15 — quy ước tiếng Anh/ghi chú, từ ghép, lỗi "từ dính", giải mã beam + LM (dừng vì hết token)
- Trả lời người dùng: cách viết tiếng Anh/tên riêng + từ khóa ô Ghi chú (hướng dẫn mục 2a, 3, 4). Phát hiện *make up* /
  *makeup*: nhãn train tự mâu thuẫn (MAKE UP 80 / MAKEUP 11…) → ứng viên danh sách cách viết thay thế lúc chấm (TODO).
- Người dùng phát hiện ConExt ra "từ dính" (*nghỉơi*), muốn kết quả tốt nhất, **sẵn sàng train lại/tiếp nếu đáng**,
  giao quyền đẩy Kaggle "nếu cần thiết". 3 agent: chẩn đoán, huấn luyện (xong), giải mã (đang chạy khi dừng phiên).
  Toàn bộ kết quả + số: **`docs/notes/ket_qua/glued_words_2026-10-15.md`**; file agent: `D:/Model/kltn_decoding_2026-10-15/`.
- Kaggle (A): dataset `<A>/kltn-v2a-s4-ep37` (3 checkpoint ep37 40 ms + `sets.json`), kernel
  `dump-logprobs-v2a-s4` 4′ GPU → `D:/Model/kltn_checkpoints/logprobs_v2a_s4/`. Kernel `scripts/kaggle/dump_logprobs/`.
- Phát hiện rò rỉ: `train_transcripts.txt` chứa 179/203 câu clean-test → LM chỉ train từ `train_transcripts_filtered.txt`.
- Người dùng hỏi "beam + LM có làm mô hình tốt hơn thật không" → đã giải thích (note mục 4).
- **Phiên sau bắt đầu từ:** (1) đọc `glued_words_2026-10-15.md`; agent giải mã có thể đã dừng theo phiên → kiểm
  `D:/Model/kltn_decoding_2026-10-15/decoding/` (chép lúc ~17:00; bản mới hơn có thể còn ở scratchpad phiên cũ
  `C:/Users/Dell/AppData/Local/Temp/claude/d--workspaces-specialized-thesis/7b468c40-7e92-4585-8ab2-e1b492d53849/scratchpad/decoding/`);
  nếu chưa có bảng 3 mô hình 40 ms trên dev thì chạy `run_exp.py` với log-prob 40 ms (lex + lm3c, lmw 0,8, ws 1,0,
  beam 10; chỉnh chỉ trên nửa tune); (2) trình bảng greedy / beam+từ điển / +LM cho 3 mô hình → người dùng chọn: chỉ
  bảng phụ giải mã, hay thêm train BPE3000 (~4,5 GPU-h), hay CR-CTC (~18–36 GPU-h) — GPU đóng băng 01/11, quota reset
  17/10; (3) bật lại trang hiệu đính; chưa commit gì.

### 2026-10-15 (tối ~19:50) — hoàn tất bảng giải mã 40 ms
- Phiên trước đã chạy 16/20 dòng (bản mới ở scratchpad cũ) → chép hết về `D:/Model/kltn_decoding_2026-10-15/decoding/`
  (kể cả log-prob Conformer v1 1,9 GB); chạy nốt 4 dòng beam 30 (CPU). Bootstrap theo video (14 video).
- Kết quả: note `glued_words_2026-10-15.md` mục 3.1. Thứ hạng relPE < ConExt < B1 giữ nguyên, khoảng cách giãn sau LM;
  LM lợi 1,4–1,8 điểm, xoá từ dính. Lmw/ws chọn theo trung bình 3 mô hình trên nửa tune.
- Bật lại trang hiệu đính (cổng 7861). Chưa commit.
- **Phiên sau bắt đầu từ:** người dùng chọn (a)/(b)/(c) ở TODO khối 19:50; quy tắc trục GPU-giờ (relPE) vẫn mở.
- Người dùng hỏi chi tiết (c): đã kiểm bảng bài CR-CTC (v3) — nửa batch + nửa epoch = cùng chi phí; Aishell-1 S −22%,
  GigaSpeech S −3%; ghi note mục 3.2 + TODO. Đếm tiếng Anh clean-test: 3,4% số từ; nhãn giả lệch bản hiệu đính 2,1% WER.
- Người dùng báo hiệu đính xong 203/203, nhiều câu quên tag `tiếng Anh` → 33 câu thiếu tag (phát hiện tự động).
- Bảng loại từ clean-test xong 241/241 (`src/data/word_tags.py` → `data/processed/clean_test_word_tags.tsv`; nhãn: tiếng
  anh 188 · tên riêng 31 · viết tắt 19 · tiếng việt 2 · từ đệm 1). Manifest sửa theo lời người dùng: #11 u penn, #86 mad /
  visual artist và creative director / suboi, #99 nft. **Phiên sau:** chốt quy tắc chấm (cách viết thay thế, từ đệm) →
  tính lại WER 5 mô hình trên bản hiệu đính + WER tách nhóm từ; quyết (c) CR-CTC; gitignore bảng từ; commit (hỏi).

### 2026-10-15 (tối ~21:00) — chấm lại clean-test đã hiệu đính
- Quy tắc chốt trước khi chấm (người dùng: được viết thay thế, WER chia 2 nhóm; từ đệm/lặp từ giao AI theo chuẩn):
  `configs/scoring/alt_spellings.tsv` (13 dòng, lấy từ nhãn train); từ đệm phi từ vựng bỏ cả hai phía (Hub-5NE 1997
  + chuẩn hoá Whisper), lặp từ chấm như thường, từ vấp dở tuỳ chọn (#153 *in*). Script `src/evaluation/score_clean_test.py`
  → `reports/results/clean_test_scored_2026-10-15/`. Giải mã clean-test 40 ms: `D:/Model/kltn_decoding_2026-10-15/decoding/cleantest_decode.py`.
- WER (203 câu, 29 video): 40 ms greedy relPE 0,1211 · B1 0,1264 · ConExt 0,1309; + beam/LM 0,1024 · 0,1115 · 0,1081;
  v1 10 ms B1 0,1704 · ConExt 0,2019 · Conformer 0,2648; zero-shot Parakeet 0,1378 · PhoWhisper 0,1490; nhãn giả 0,0177.
- **Phiên sau:** trang báo cáo; Parakeet fine-tune trên clean-test (cần GPU — hỏi); quyết (c) CR-CTC; gitignore bảng từ; commit (hỏi).
- 21:30 Ghi nhận xét clean-test vào `docs/notes/ket_qua/clean_test_results_2026-10-15.md`. Người dùng: **có thể thêm tài khoản
  Kaggle, tối đa 10**; **ý nghĩa khóa luận phải thật**; sẽ nhờ Fable 5.1 rà soát toàn dự án và đề xuất phương án cuối —
  prompt `docs/notes/review/prompt_review_fable_2026-10-15.md` (đầu ra dự kiến `docs/notes/review/review_fable_2026-10-15.md`).
  **Phiên sau:** đọc bản rà soát của Fable (nếu có) cùng người dùng trước khi làm bất cứ việc GPU nào.

### 2026-10-15 (khuya) — rà soát độc lập toàn dự án (Fable 5.1, chỉ đọc)
- **Làm:** đọc CLAUDE/TODO/Plan/ARCHITECTURE, 9 note, `reports/results/` (clean-test đã chấm, RQ2 cuối, metrics mọi
  run), tra 10 nguồn → **`docs/notes/review/review_fable_2026-10-15.md`**. Không chạy GPU, không sửa code.
- **Phát hiện cần xử lý trước mọi run mới (0 GPU-h):** (1) run **Conformer relPE 10 ms** (B, s3 đẩy 14/10) **không có
  trong `reports/`**, chưa chấm → bảng 10 ms đang thiếu baseline chuẩn; (2) nhóm 10 ms chấm clean-test bằng **ep28 v1**
  trong khi quy tắc 9.4 chốt **ep37** — 3 checkpoint ep37 10 ms chưa chấm; (3) ở 40 ms GPU-h đo được relPE 5,28 h ·
  ConExt 4,86 h · B1 6,00 h → trục GPU-giờ không đe doạ thứ hạng, chỉ cần báo cột.
- **Khuyến nghị (chưa chốt):** thí nghiệm GPU duy nhất = 2 seed thêm × 3 mô hình 40 ms (~32 GPU-h, 3 tài khoản đủ,
  17–20/10, tiêu chí viết trước ở note mục 2.3); không CR-CTC/BPE3000/train dài/dò LR/train bù; đóng băng GPU 25/10;
  12 quyết định ở note mục 4; lịch tới nộp ở mục 5.
- **Phiên sau bắt đầu từ:** người dùng đọc note, chốt mục 4 → L1 (tải output B s3 + checkpoint ep37 10 ms) → L2 kernel
  dump log-prob sau reset 17/10 → đẩy 6 run seed (sau khi duyệt tiêu chí 2.3).

### 2026-10-15 (khuya, tiếp) — chấm điểm, khung kết quả cuối, dọn file hướng dẫn
- **Làm:** `docs/notes/review/review_fable_scorecard_2026-10-15.md` (62/100 hôm nay → 84/100 nếu làm đúng phương án; việc 72 giờ
  tới); `docs/notes/ket_qua/ket_qua_cuoi_khung_2026-10-15.md` (9 bảng, 5 hình, 5 kết luận viết sẵn theo nhánh). **Dọn file hướng
  dẫn** (người dùng yêu cầu, đã ghi TODO từ 12/10): `CLAUDE.md` viết lại theo hiện trạng (hai cấu hình 10/40 ms, luật
  clean-test chỉ để báo cáo + ep37, không đề xuất GPU mới, tải output kernel ngay, cạm bẫy `python -I`); `TODO.md` viết
  lại gọn (bản cũ nguyên văn `docs/notes/luu_tru/todo_luu_tru_2026-10-15.md`); `Plan.md` mục 1–6 viết lại, nhật ký trước
  2026-10-11 chuyển nguyên văn sang `docs/notes/luu_tru/plan_nhat_ky_luu_tru_den_2026-10-08.md`.
- **Không chốt gì mới:** 12 quyết định ⛔ vẫn mở (TODO mục ⛔). Không chạy GPU, không sửa code, chưa commit.
- **Phiên sau bắt đầu từ:** TODO khối ▶ (chốt ⛔ → L1 → L2 → L3; đề cương + khung Ch3 song song).

### 2026-10-16 (sáng ~08:30) — đọc rà soát Fable, chốt 12 quyết định, L1 relPE 10 ms
- **Đọc cùng người dùng** review + scorecard Fable 15/10. AI nêu: điều 4a (ghép seed i–i) và điều 5 (2 × sd) của tiêu chí
  2.3 tùy ý/không nguồn; "gõ mù" do chính người hiệu đính gõ không thật sự mù; tóm tắt review ghi "3–9 điểm" (đúng là 6–9).
- **Chốt (người dùng):** cả 12 mục theo khuyến nghị (`Plan.md` mục 4); tiêu chí 3 seed = **bootstrap hai tầng** (note gap
  **9.6**); **10 ms 1 seed, không cổng seed** (AI đề xuất cổng "|B1 − relPE| < 2 điểm → thêm seed", người dùng loại). Chốt
  ~08:20, **trước** khi xem WER relPE 10 ms; lúc kiểm toàn vẹn AI đã thấy `loss_val` 0,5647 (khai ở 9.6 điều 8).
- **L1:** B `train-full-v2a-conformer-relpos-s3` COMPLETE, 38/38, returncode 0, 0 nonfinite, 19,2 GPU-h, encoder **12,73M**
  (lớn hơn ~4% so với 12,20–12,29M — khai); file nhỏ → `reports/results/train_full/v2a-conformer-relpos/s3/`.
- **Số khám phá (nhãn giả, val_unseen, ep37, bootstrap cặp 29 video):** B1 0,1252 · ConExt 0,1506 · relPE 0,1501 ·
  không PE 0,2068. B1 − relPE −2,49 [−2,73; −2,27] điểm; ConExt − relPE +0,05 [−0,15; +0,25] (chứa 0); relPE − không PE
  −5,68. Ngược thứ hạng 40 ms (relPE dẫn). Số chính thức chờ clean-test ep37 (L2).
- **Phiên sau bắt đầu từ:** kiểm 3 nhánh 10 ms còn `epoch37.pt` → L2 (mở rộng `scripts/kaggle/dump_logprobs/` cho 4
  checkpoint 10 ms + Parakeet FT, đẩy kernel, báo) → L3 6 run seed 40 ms (cần code bootstrap hai tầng trước khi chấm, CPU).

### 2026-10-16 (sáng ~09:00) — L2 xong, 6 run seed đã đẩy, commit, đề cương mới
- **Commit `e4c30b8`** (người dùng yêu cầu; chưa push): rà repo public — không khoá/token/username C/tên người thứ ba;
  username A/B trong 6 file mới thay bằng `<A>`/`<B>` (còn trong `launch.py` và note cũ đã commit).
- **Người dùng chốt: không gõ mù** (thay #8) → khai hạn chế neo nhãn bằng số đã có.
- **L2** (A `dump-greedy-v2a-10ms`, 5,5′): clean-test 10 ms ep37 B1 0,1432 · relPE 0,1694 · ConExt 0,1705 · không PE
  0,2235; Parakeet FT 0,0943. B1 − relPE −2,62 [−3,25; −1,99] → B1 tốt hơn (9.6 điều 6); ConExt ≈ relPE (CI chứa 0).
  **Thứ hạng đảo giữa 10 ms và 40 ms.** Chi tiết: `clean_test_results_2026-10-15.md` mục bổ sung 16/10. Hai lỗ hổng
  review #1 đóng.
- **L3:** 6/6 run seed 43/44 đã đẩy (B relPE, C B1 08:36; A ConExt 08:49), commit `0090bd75` như seed 42; B/C qua 7′
  đầu RUNNING. Ước xong ~14:00–15:00.
- **#11:** `normalize_text` không thống nhất vị trí dấu thanh; trên clean-test chỉ 3 cặp (hoá/hóa, thoả/thỏa, khoá/khóa),
  phạt oan PhoWhisper 4 từ, ConExt v1 1 từ (< 0,05% WER) — chờ người dùng: (a) giữ quy tắc + khai, (b) thêm vào
  `alt_spellings` rồi chấm lại một lần khi đủ run.
- Code: `two_level_bootstrap` (`src/evaluation/bootstrap.py`, khớp bootstrap cặp khi 1 seed); scorer thêm 5 hệ thống.
- **Đề cương mới** `docs/de_cuong/de_cuong_moi_2026-10-16.md` viết lại toàn bộ (thay nháp 12/10), đã có số 10 ms.
- **Phiên sau bắt đầu từ:** tải output 6 run seed khi xong (file nhỏ → `reports/results/train_full/v2a-s4-*/seed43|44/`),
  dump log-prob/greedy clean-test (mở rộng `dump_logprobs/`), chấm bằng `two_level_bootstrap`, giải mã beam + LM CPU;
  người dùng chuyển đề cương sang Word, gửi GVHD; khung Ch3.
- **(~10:30) RQ2 hoàn chỉnh** (0 GPU): `scripts/rq2_final_tables.py` → Bảng 3.6/3.7, điểm giao, `numerics.md`, Hình 3.4/3.5;
  note `rq2_ket_qua_cuoi_2026-10-16.md` (thay KL3). Đính chính: điểm giao "~45 s" cũ là chỗ đường cong tách — cùng
  cấu hình 40 ms ConExt nhanh hơn relPE ở mọi độ dài nhưng chỉ 1–2 ms tới 45 s, ≥ 1,5× từ 60 s; B1 từ ~53 s (≥ 1,5× từ
  90 s). Phát hiện: VRAM 1 giờ audio Mamba 40 ms 8,7 GiB > 10 ms 5,7–6,0 GiB (suy luận: Conv2d subsampling).
  Pipeline chấm seed viết sẵn (`collect_seeds.py`, `dump_seeds_40ms/`, `lm_decode.py`, scorer hai tầng) — `lm_decode`
  tái lập 203/203 câu × 6 cột của 15/10. Chưa commit.

### 2026-10-16 (đóng phiên ~10:50)
- **Đã làm thêm sau 09:00:** pipeline chấm seed (`collect_seeds.py`, kernel `dump_seeds_40ms/`, `lm_decode.py` đưa giải
  mã beam + LM vào repo — tái lập 203/203 × 6 cột của 15/10; scorer đọc seed + bootstrap hai tầng, kiểm bằng seed
  giả); RQ2 hoàn chỉnh (`scripts/rq2_final_tables.py`, note `rq2_ket_qua_cuoi_2026-10-16.md`); mục lục đề xuất viết
  lại + nhận định Ch1 (`docs/khoa_luan/muc_luc_de_xuat.md`, Drive); 3 agent phản biện RQ2 (thiết kế hình, phương pháp,
  VRAM) → kết luận RQ2 thu hẹp phạm vi; VRAM 40 ms > 10 ms giải thích bằng activation Conv2d subsampling (đếm numel).
- **Người dùng chốt:** quy tắc `canon_tone` (#11); **bác Hình 3.4 dạng 2×2**; Hình 3.5 sẽ hỏi lại.
- **Xếp hạng clean-test (16/10, greedy, 40 ms mới seed 42):** Parakeet FT 9,4 › Conformer PE 40 ms 12,1 › B1 40 ms 12,6
  ≈ ConExt 40 ms 13,1 ≈ Parakeet zero-shot 13,8 › B1 10 ms 14,3 ≈ PhoWhisper 14,9 › Conformer PE 10 ms 16,9 ≈ ConExt
  10 ms 17,1 › không PE 22,4 (nhóm theo bootstrap cặp theo video). Parakeet FT − Conformer PE 40 ms −2,7 [−3,5; −1,9].
- **Người dùng phản hồi:** bị rối vì AI liệt kê quá nhiều giới hạn mà không nói rõ cái đã có → trả lời bằng bảng
  "câu hỏi → trả lời", giới hạn tách riêng và ngắn.
- **Kernel:** 6 run seed RUNNING lúc 10:48; ước xong ~13:50–14:45.
- **Phiên sau bắt đầu từ:** TODO khối ▶ (16/10 ~10:50).

### 2026-10-16 (đóng phiên ~11:10)
- **Đã làm:** commit + push `e81ee17..ecb3d2d` (quét khoá sạch trước khi push); tạo thư mục Drive `2026-10-16` với 4
  Google Doc (đề cương điều chỉnh, mục lục + nhận định Ch1, danh mục TLTK 26 mục, tóm tắt kết quả); tải 23 PDF tham
  khảo vào `docs/khoa_luan/tai_lieu_tham_khao/` (gitignore), kiểm tên bài/tác giả qua trang đầu → sửa tác giả trong
  đề cương local; chọn 4 bài gần đề tài nhất (Zhang 2024, Miyazaki 2024, Jiang 2024, Zevallos 2025) vào `4_bai_gan_nhat/`.
- **Chưa xong:** PDF chưa lên Drive (connector cần nội dung trong lệnh gọi) → người dùng kéo thả. Doc đề cương trên
  Drive còn dấu [đối chiếu] (không sửa được Doc sau khi tạo).
- **Kernel:** 11:10 cả 6 run seed RUNNING; ước xong ~13:50–14:45.
- **Phiên sau bắt đầu từ:** TODO khối ▶ (16/10 ~11:10) — chấm seed khi xong; Hình 3.4/3.5 chờ người dùng.

### 2026-10-16 (phiên chiều–tối, đóng ~18:20)
- **Đã làm:** gom 6 run seed 40 ms (`collect_seeds.py`): cả 6 returncode 0, 38/38 epoch, 0 nonfinite, commit `0090bd75`,
  log sạch; file nhỏ vào `reports/results/train_full/v2a-s4-*/seed43|44/`. Tải 6 `epoch37.pt` → dataset A
  `kltn-v2a-s4-seeds-ep37`; **đẩy kernel `dump-seeds-v2a-s4` (A) 17:44**, xong 17:48 (2,6′ GPU, 0 lỗi); greedy val_unseen
  khớp eval lúc train 593/600 câu (lệch 1 từ/câu, sai số fp16/padding). Giải mã beam+LM CPU (7,5′) → greedy khớp kernel
  203/203 × 6. **Lần chấm chung duy nhất** (áp `canon_tone`) → `reports/results/clean_test_scored_2026-10-16_chung/`
  (`OUT` mới trong `score_clean_test.py`, giữ thư mục sáng 16/10).
- **Kết quả (theo tiêu chí chốt trước, note gap 9.6):** 40 ms 3 seed — cả 3 cặp, greedy và beam+LM, CI hai tầng chứa 0 →
  "không phân biệt được ở 3 seed". relPE seed 42 (0,1211) là run tốt nhất trong 9 run; sd seed relPE 0,46 điểm, gấp ~3
  lần Mamba. Kết luận "relPE tốt hơn ở 40 ms" của seed 42 **không đứng vững**. Ghi ở `clean_test_results_2026-10-15.md`
  mục "Lần chấm chung" và nhánh đã xảy ra ở `ket_qua_cuoi_khung` KL1 (gồm nhánh 10 ms: B1 > relPE, ConExt ≈ relPE).
- **Không làm:** chưa chạy lại `rq2_final_tables.py` (sẽ vẽ lại Hình 3.4/3.5 đang chờ người dùng); không sửa khuyến nghị
  Ch4 — đánh dấu để người dùng xem.
- **Quota:** A dùng thêm ~0,1 GPU-h (kernel dump).
- **Phiên sau bắt đầu từ:** TODO khối ▶ (16/10 ~18:20).

### 2026-10-16 (tối, ~19:00–20:00)
- **Đã làm:** tải Parakeet FT `best.pt` (step 9379) về `D:/Model/kltn_checkpoints/parakeet_ft/`; dựng bản sao lưu
  `D:/Model/kltn_drive_backup/checkpoints_kltn_2026-10-16/` (39 file, 3,4 GB, README + SHA256SUMS khớp); tạo thư mục Drive
  `checkpoints_kltn_2026-10-16` — người dùng kéo thả (Chrome giới hạn 10 MB/lần, máy không có Drive for Desktop).
  Theo yêu cầu người dùng, 2 agent song song: Bảng 3.6 (3 seed) + Hình 3.4 lưới 1×2 (Hình 3.5 giữ nguyên); Bảng 3.8
  (`error_breakdown.py`, khớp WER bảng chính 29/29). Đã tự chạy lại: phân rã trùng ngoài cột CI, scorer trùng byte.
- **Chờ người dùng:** 4 điểm ở TODO ▶ mục 3; Hình 3.5; khuyến nghị Ch4.
- **Phiên sau bắt đầu từ:** TODO khối ▶.

### 2026-10-16 (tối muộn, ~19:30–22:30)
- **Demo (`src/demo/app.py`):** nạp 7 checkpoint ep37 từ `checkpoints/final/` (hard link tới bản sao lưu; 13/13 sha256 khớp
  bản sao lưu + file gốc Kaggle; greedy trùng chấm chính thức 21/21); giải mã beam + LM (mặc định, trùng chính thức 15/15);
  mặc định 3 mô hình 40 ms, "Xem thêm" 10 ms, "Hiện lỗi" tắt; dòng tham chiếu đọc từ lần chấm chung; câu ngẫu nhiên + độ khó;
  thu âm sửa (bỏ `format="wav"`, đọc webm qua ffmpeg). Lỗi mất bản thu phía người dùng do extension IDM (Chrome sạch chạy đúng).
- **Thử audio ngoài bộ kiểm tra** (`data/Test_micro/`, 2 câu, chưa gitignore phần txt/md): cùng kênh 19–26% (LM), kênh khác
  28–39%; gộp log-prob nhiều checkpoint (150 câu val_unseen) chỉ giúp greedy, làm beam + LM tệ đi → không dùng.
- **Dashboard cho GVHD** https://claude.ai/artifact/N9y2mpE5kgL15XNcvcAL3S (riêng tư — người dùng tự bật chia sẻ): bảng bối
  cảnh, Bảng 3.1–3.3 (3.3 chỉ greedy + nhóm pre-train), Hình 3.4a toàn chiều rộng cắt 20 ph + điểm giao, 3.6–3.7, 3.8; mỗi
  hình: giả thuyết + nhãn + mã nguồn [Miy24]… (đọc abstract PDF local) + căn cứ + câu viết được; bảng số liệu luôn mở;
  khung "Khuyến nghị" 6 ý; danh mục 8 tài liệu. Dữ liệu dựng bằng script scratchpad `dash/build_data.py` (ngoài repo).
- `ket_qua_cuoi_khung` Bảng 3.3 thay số cuối. Bản sao lưu checkpoint + Parakeet FT: 39 file, chờ người dùng kéo thả Drive.
- **Chờ người dùng:** gitignore `data/Test_micro/`; câu chữ "chênh ≤ X điểm"; bộ số từ dính; quy tắc âm tiết; Hình 3.5;
  khuyến nghị Ch4; commit.
- **Phiên sau bắt đầu từ:** TODO khối ▶.

### 2026-10-17
- **Đã làm:** rà lại dự án + review Fable (bản rà soát + bảng điểm); người dùng chốt 8 mục treo theo đề xuất, **bác đóng
  băng GPU sớm (giữ 25/10)** — `Plan.md` mục 4 dòng 17/10. Hình 3.5 vẽ lại (40 ms tb 3 seed, chấm từng seed); khuyến nghị
  Ch4 viết lại; gitignore `data/Test_micro/`. Kiểm dashboard GVHD: số khớp chấm chung, đã có forest plot cặp, 3.4a/b, 3.6,
  3.8 — chỉ thiếu hình WER theo GPU-giờ → `scripts/fig_wer_gpu_hours.py` (`fig_wer_gpu_hours.png`, GPU-h/WER ep37 khớp
  Bảng 3.6). Kiểm định dấu theo video (`src/evaluation/video_sign_test.py`): đồng thuận bootstrap mọi cặp; 10 ms B1 <
  relPE ở 26/29 video; 40 ms không cặp nào p < 0,05. L3 "nhại" (`src/evaluation/label_echo.py`, quy tắc ghi note rq3 mục
  6 trước khi tính): 162 vị trí lỗi nhãn; hệ học nhãn giả nhại 15–24% so với đối chứng zero-shot 9–13%, phần lớn là cùng
  xoá hư từ; không khác biệt giữa encoder.
- **Chưa làm:** hình RQ1 dạng PNG cho Word (dashboard là d3); cập nhật Hình 3.5 / hình GPU-giờ lên dashboard; commit.
- **Khung Ch3** (người dùng yêu cầu, văn phong bài báo — thiết kế cuối, hạn chế viết thành phạm vi, không kể lịch sử
  các lần chạy): `docs/khoa_luan/ch3_khung.md`, đủ 9 bảng + 4 hình, số từ lần chấm chung. Thêm L4 vào `label_echo.py`
  (Spearman thứ hạng nhãn giả vs hiệu đính 0,99; chỉ B1/relPE 40 ms đổi chỗ, chênh 0,05 điểm).
- **Phiên sau bắt đầu từ:** TODO khối ▶ (17/10) — còn lại chủ yếu là viết (khung Ch3) + việc tay đề cương/GVHD.

### 2026-10-19
- **Đã làm:** rà code + hướng đi, kiểm tính đúng của xử lý dữ liệu bằng dữ liệu thật → `docs/notes/du_lieu/data_audit_2026-10-19.md`.
  Sạch: split không giao nhau, video giữ riêng không lọt train/val, manifest khớp HF, tokenizer 0 unk/khứ hồi đúng,
  CTC khả thi mọi câu ở 10/40 ms × speed, duration khớp file. **Mới:** vài video giữ riêng là tập tổng hợp/đặc biệt dùng
  lại audio tập thường trong train → 11/203 câu clean-test trùng nội dung (8-gram ≥ 50%); bỏ 11 câu đổi WER +0,1–0,4
  điểm, thứ hạng không đổi, nhóm train từ đầu được lợi nhiều hơn pre-train.
- **Không làm:** không đổi tập chính thức, không chạy lại bootstrap 192 câu, không commit.
- **Tiếng Anh "dịch mù" (đối chiếu `Argon_feedback.md`):** A1 không xoá câu chêm (48,2/50,3 h loại là cả video khách nước ngoài; 40,9% câu train còn từ tiếng Anh); Zipformer viết đúng từ phổ biến, sai ở tiếng Anh hiếm (8.223 loại ≤ 2 lần) — lỗi nhãn, không phải pipeline. Không đổi pipeline; note mục 4.
- **So với mô hình hiện hành (nhận xét GVHD 17/10):** đưa phương án A (0 GPU, bảng cùng clean-test + số công bố) / B (+ eval test GigaSpeech 2 vi, ~1–3 GPU-h ước) / C (VIVOS) — **chờ người dùng chốt**, review 15/10 từng loại eval ngoài miền. Kiểm thêm: VietSuperSpeech train **100% một kênh Vietcetera** (60.656/60.656 đoạn) — chưa ghi thành hạn chế ở đâu; GigaSpeech 2 tách test theo kênh, 19 chủ đề/8 định dạng (không có mục "phỏng vấn/podcast" riêng) → đo khả năng ra ngoài kênh, không phải cùng miền. "Trà tắc": từng âm tiết có trong nhãn train (trà 238, tắc 122), cụm 0 lần; Test_micro sai cả từ phổ biến (hồng 182 lần → "học") → chủ yếu lệch kênh/giọng, không chỉ thiếu từ vựng.
- **Chốt A + B.** A xong: `src/evaluation/compare_pretrained.py` → `reports/results/compare_pretrained_2026-10-19/` (40 ms greedy không phân biệt được với Parakeet zero-shot, thấp hơn PhoWhisper-small; + LM thấp hơn cả hai; Parakeet FT tốt nhất). B chờ người dùng mở quyền GigaSpeech 2 trên HF (máy chưa có token).
- **B (GigaSpeech 2) 19/10 chiều:** 4 kernel (A 40 ms + Parakeet FT, A 10 ms — B tạo dataset 403 do cache upload dùng chung giữa tài khoản; C PhoWhisper — bản 1 kẹt cấp máy 0 log, người dùng huỷ, đẩy lại 16:45; D Parakeet zero-shot). Kết quả tạm `so_sanh_hien_hanh` B.3: train từ đầu sụt ~15 điểm ngoài kênh, Parakeet FT 2,7; thứ hạng encoder giữ như clean-test. Quy tắc B.2 khoá khi người dùng xem số.
- **Phiên sau bắt đầu từ:** B bước 1–2 (note `so_sanh_hien_hanh` mục B) nếu người dùng đã đăng nhập HF; song song: người dùng chốt cách báo cáo trùng nội dung (`data_audit` mục 3).
- **B tối 19/10:** beam+LM cố định (local, LM Vietcetera) trên test GS2: relPE/ConExt/B1 40 ms tb 3 seed 22,5/23,3/23,8% (greedy 27,8/27,9/28,3%), xoá gần hết từ dính; LM ngoài kênh perplexity 234 vs 74 → chưa tới ~20%. Người dùng **bỏ quy tắc hạn chế**, giữ "chỉ chỉnh trên dev" (Plan mục 4). Dựng pipeline CPU Kaggle B/C/D (trừ A): `scripts/kaggle/decode_gs2_cpu/` (KenLM + flashlight trên venv uv py3.12, cổng kiểm khớp LM Python, LM rộng = LM Vietcetera + văn bản train GS2 trừ câu dev/test, lưới LMW × WS trên 2.000 câu dev). Thêm tài khoản D, E (GPU kiểm OK). `score_gs2` đọc thêm cột `_lmtuned` (`40ms_tuned/<enc>/test_hyps.tsv`).
- **Đang chạy khi đóng phiên (18:45):** A `eval-gs2-40ms-dev` (RUNNING — top-k dev 3 encoder seed 42); D `eval-gs2-parakeet-zs`, D `eval-gs2-phowhisper` (QUEUED).
- **Phiên sau bắt đầu từ:** kiểm 3 kernel trên → tải output (`gs2_eval_2026-10-19/<mode>/`, `tk_*_gs2_dev.npz` → `checkpoints/gs2_topk/`) → `score_gs2` → `launch_cpu.py bundle/upload/push --stage tune` → chọn cấu hình chung theo WER dev tb → `push --stage final` → chấm. Quyết định chờ người dùng: thêm 1–2 mô hình fine-tune (gợi ý chờ số GS2). (11 câu trùng nội dung: đã chốt bỏ qua.)
- **Cuối phiên 19/10 (sau 19:00):** kernel A `eval-gs2-40ms-dev` COMPLETE (30 phút, không lỗi) → `reports/results/gs2_eval_2026-10-19/40ms_dev/` + 9 file `tk_*_gs2_dev.npz` trong `checkpoints/gs2_topk/`. D `eval-gs2-parakeet-zs`, `eval-gs2-phowhisper` vẫn QUEUED. Người dùng: bỏ qua 11 câu trùng nội dung; chờ số GS2 rồi mới chọn mô hình fine-tune thêm (đã kiểm dữ liệu train pre-train, `so_sanh_hien_hanh` mục C). Gỡ username Kaggle khỏi file track (`scripts/kaggle/accounts.py` + `accounts.local.json` gitignore; lịch sử git cũ giữ nguyên). Sắp `docs/notes/` vào thư mục con; `review/`, `luu_tru/`, `de_cuong_gvhd/`, `Argon_feedback.md` chỉ giữ local. Commit `426d2f9`, `cd89d96`, `95f2840`.
- **Phiên sau bắt đầu từ:** kiểm 2 kernel D (QUEUED lâu → cân nhắc chuyển sang E, cần upload `gs2-vi-test` cho E) → `launch_cpu.py bundle` → `upload` → `push --stage tune` (B/C/D CPU) → chọn cấu hình chung theo WER dev → `push --stage final` → tải `test_hyps.tsv` vào `gs2_eval_2026-10-19/40ms_tuned/<enc>/` → `score_gs2`.
- **Phiên 19/10 (tối, tiếp):** D `eval-gs2-parakeet-zs`, `eval-gs2-phowhisper` vẫn QUEUED. `launch_cpu.py bundle` xong (B/C/D mỗi bên 6 file, 0,70 GB) → `upload` lần lượt. **Người dùng: tạm khoá GPU tài khoản A** (không đẩy kernel GPU lên A tới khi mở lại).
- **22:51:** người dùng huỷ 2 kernel D (CANCEL_ACKNOWLEDGED) → đẩy lại trên D: `eval-gs2-parakeet-zs` v3, `eval-gs2-phowhisper` v2 (`launch_gs2.py --mode phowhisper --account D`); `watch_kernel.py` canh. Đã dựng `kaggle_ds/E/` (`gs2-vi-test`, hard link) — tải lên sau khi upload B/C/D xong (cache upload dùng chung).
- **22:54:** `eval-gs2-parakeet-zs` v3 ERROR sau 1,6′: `install_nemo` (zero_shot.py) pip-cài giữa tiến trình đã nạp numpy → `import nemo` gãy ở `numpy.ma`. Sửa trong file kernel: `preinstall_nemo()` đầu `main()` (chỉ `parakeet_zs`), không đổi commit ghim. Đẩy lại v4 22:56.
- **23:04:** upload `gs2-cpu-*` B/C/D xong (D báo 403 lúc kiểm status ngay sau upload — Kaggle đang xử lý; sau đó `ready`, đủ file; `bundle.tar.gz` bị Kaggle tự giải nén, `decode_cpu.py` đã xử lý). Đẩy `push --stage tune`: B `gs2-cpu-tune-conformer-relpos`, C `gs2-cpu-tune-conextbimamba`, D `gs2-cpu-tune-mamba` (CPU, 0 GPU-h). Đang tải `gs2-vi-test` lên E (dự phòng).
- **23:10–23:26:** tune B, D v1 ERROR (C v1 cùng lỗi): cổng KenLM 200/200 qua, LM rộng dựng xong (GS2 train 4.996.366 câu, bỏ 156 trùng dev/test; 58.138 từ, ARPA 374 MB), gãy ở chấm điểm — `score_clean_test` import `correct_clean_test` (gradio/torch). Sửa `decode_cpu.py`: bước dựng WORK thay file đó bằng file chỉ mang hằng `OURS_VISIBLE_FROM` (không tải lại dataset); mô phỏng local chặn gradio/torch, WER trùng bản đầy đủ. Đẩy lại v2 cả 3 (23:26). E `gs2-vi-test` ready. Parakeet zs v4 QUEUED trên D (PhoWhisper D RUNNING 32′).
- **23:40 tune xong (B/C/D v2 COMPLETE, ~11′ mỗi kernel, CPU):** output `reports/results/gs2_eval_2026-10-19/40ms_tune/<enc>/tune.json` + log. Cổng 200/200 cả 3; 2.010 câu dev (seed 42). WER dev tb 3 encoder: tốt nhất LM rộng lmw 1,0 ws 2,0 = 14,21% (relPE 13,23 / ConExt 14,34 / B1 15,05); LM Vietcetera tốt nhất 15,88% (lmw 0,6 ws 1,0); cấu hình cố định cũ (vss 0,8/1,0) 15,04/15,95/16,69. **ws 2,0 là mép lưới** → hỏi người dùng: mở rộng ws (CPU ~11′) hay chốt (broad,1,0,2,0) cho final.
- **23:46:** người dùng chọn mở rộng ws. `launch_cpu.py push --grid` (mới; bước dựng WORK sửa 2 dòng `LMW`/`WS` của bản `decode_cpu.py` trong bundle) → đẩy tune v3 B/C/D, lưới LMW [0,8; 1,0; 1,3] × WS [2,5; 3,0; 4,0] × 2 LM. Chọn cấu hình chung trên hợp hai lưới (cùng 2.010 câu dev). Cron kiểm 5′ (job phiên). PhoWhisper D RUNNING ~55′; Parakeet zs D QUEUED.
- **23:57–00:05 (20/10):** tune lưới mở rộng xong (B/C/D v3, `40ms_tune_ext/`). Hợp 58 cấu hình: tốt nhất vẫn **LM rộng lmw 1,0 ws 2,0** (dev tb 14,21%; ws 2,5 → 14,23%, lmw 1,3/ws 3,0 → 14,29%) — nay nằm trong lưới → chốt theo quy tắc. Đẩy `push --stage final --final '{"lm":"broad","lmw":1.0,"ws":2.0}'` B/C/D lúc 00:00. PhoWhisper D COMPLETE (61′ GPU, không lỗi) → `gs2_eval_2026-10-19/phowhisper/`; clean-test kèm trùng `final_compare_2026-10-08` 203/203. `score_gs2`: PhoWhisper-small zero-shot GS2 test **12,63%** [12,31; 12,94] (Parakeet FT 12,15%). Parakeet zs D vẫn QUEUED.
- **00:05–00:15:** final B/C/D COMPLETE (5–10′ CPU, 4.422 câu × 3 seed, rc 0) → `40ms_tuned/<enc>/test_hyps.tsv`. `score_gs2` **chưa có** đọc `_lmtuned` (nhật ký 19/10 ghi nhầm) → thêm nạp `40ms_tuned/*/test_hyps.tsv` + chế độ `lmtuned` vào bootstrap hai tầng. Kết quả test GS2 (tb 3 seed): relPE 20,50% / ConExt 21,39% / B1 22,01% (LM cố định 22,46/23,25/23,81; greedy 27,77/27,90/28,27). Cặp hai tầng lmtuned: B1 > ConExt [+0,36; +0,88], B1 > relPE [+0,70; +2,18], ConExt > relPE [+0,05; +1,58] (sát 0). Mọi hệ train từ đầu vẫn kém PhoWhisper zs 12,63 / Parakeet FT 12,15 ~8–10 điểm. Còn: Parakeet zs D QUEUED; cập nhật note `so_sanh_hien_hanh` mục B.
- **Đóng phiên 20/10 ~00:35.** Chốt: cấu hình giải mã GS2 = LM rộng lmw 1,0 ws 2,0 (dev tb, hợp 58 cấu hình). Đã có đủ số test GS2 trừ Parakeet zero-shot. Code đổi (chưa commit): `scripts/kaggle/eval_gs2/eval_gs2.py` (`preinstall_nemo`), `scripts/kaggle/decode_gs2_cpu/decode_cpu.py` (file thay `correct_clean_test`, `GRID`), `launch_cpu.py` (`--grid`), `src/evaluation/score_gs2.py` (`_lmtuned`). Output mới: `gs2_eval_2026-10-19/{phowhisper,40ms_tune,40ms_tune_ext,40ms_tuned}/`, `gs2_scored_2026-10-19/` chấm lại.
- **Phiên sau bắt đầu từ:** (1) kiểm D `eval-gs2-parakeet-zs` v4 (QUEUED từ 22:56; chạy ~15′ khi có máy). Còn QUEUED → hỏi người dùng huỷ trên UI rồi đẩy `launch_gs2.py --mode parakeet_zs --account E --push` (E đã có `gs2-vi-test` ready). Xong → tải vào `gs2_eval_2026-10-19/parakeet_zs/` (qua `accounts.mask`), đối chiếu clean-test kèm với `final_compare_2026-10-08` cột `raw_parakeet_fp32`, `python -m src.evaluation.score_gs2`. (2) Cập nhật note `so_sanh_hien_hanh_2026-10-19.md` mục B (bảng greedy / LM cố định / LM dò dev, cặp hai tầng, PhoWhisper 12,63%; ghi ConExt vs relPE: lmtuned CI [+0,05; +1,58] sát 0, LM cố định "không phân biệt được" → nhạy cấu hình giải mã). (3) Hỏi người dùng: thêm 1–2 mô hình fine-tune? (4) Commit khi người dùng bảo. GPU A vẫn khoá.

### 2026-10-20 (sáng)
- **Parakeet zs D v4 ERROR** (chạy lúc nào đó trong đêm, vài phút): `preinstall_nemo` chạy được, nhưng wheel `nemo_toolkit` 2.6.2 cài kèm package `scripts/` (có `__init__.py`) vào site-packages → đè namespace `scripts/` của repo → `No module named 'scripts.kaggle'`. Sửa `eval_gs2.py`: gắn `sys.modules["scripts"]` vào `REPO_DIR/scripts` sau checkout (tái hiện + kiểm local với site-packages giả). Đẩy lên **E** 08:59 (`--account E`; D từng QUEUED 1,5 h).
- **Khung Ch3 (người dùng duyệt hướng 20/10: chỉ thêm thứ trả lời RQ, 0 GPU):** `docs/khoa_luan/ch3_khung.md` thêm Bảng 3.0 (cấu hình kiểu Bảng 1 Jiang 2024 — gộp L7), mục 3.3.6 + Bảng 3.5b (GS2: RQ1 thứ hạng ngoài kênh, Spearman 7 cấu hình 0,93; sd seed relPE 0,77 vs Mamba 0,10–0,16), đoạn GS2 ở 3.5.2 (RQ3, chờ Parakeet zs), 3.6 viết lại đối chiếu Jiang (**sửa lỗi bản 17/10**: nhận định độ phân giải của Jiang là về hiệu quả, không về WER; ngưỡng 1,5× lùi 60–90 s → ~20 s khi token 40 → 10 ms, ≈ tỉ lệ chuỗi), 3.7 thêm "một kênh nguồn" + nguồn dữ liệu pre-train. Bỏ: WER theo 30 nhóm GS2 (không thuộc RQ); WER theo độ dài câu GS2 chỉ làm nếu thừa thời gian. Bản note `so_sanh_hien_hanh` thêm mục B.3c.
- **09:25 Parakeet zs E COMPLETE** (22,9′ GPU E, không lỗi) → `gs2_eval_2026-10-19/parakeet_zs/`; clean-test kèm 203/203; GS2 12,66%. **B (GS2) hoàn tất.** FT − zs ngoài kênh −0,51 [−0,68; −0,33] (trong kênh −4,35); từ Việt FT **kém hơn** +0,53 [+0,35; +0,69], lợi chỉ ở từ ngoại → vào Ch3 3.5.2 + 3.6 (RQ3: nhãn giả một kênh dạy quy ước chép, không chuyển thích nghi âm học). Người dùng: chưa chuyển Word — tiếp tục viết sườn, dành riêng 1 tuần cho văn phong + Word sau.
- **Tổng hợp kết quả (người dùng 20/10: chốt trình bày gì trước khi viết sườn tiếp):** `docs/notes/ket_qua/tong_hop_ket_qua_2026-10-20.md` — câu trả lời 3 RQ một đoạn + bảng kiểm kê 40 kết quả (ID, nguồn, đề xuất vị trí Ch2/Ch3/PL/Ch4/Bỏ, cột Chốt để trống). Chờ người dùng duyệt; 6 dòng [CHỌN].
- **Kiểm trích dẫn Ch3 (20/10):** 8 khoá đều khớp (đọc PDF local + trang công bố): Zhang (B1 = ExtBiMamba dùng độc lập, Alg. 2 — gỡ [CẦN KIỂM], viết lại câu), Jiang (ICASSP 2025 theo DBLP), Miyazaki (Interspeech 2024), Zevallos ("≤ 10 s", sửa), Liu & Peng (Interspeech 2020 → khoá [LiuPeng2020]), Bouthillier (MLSys 2021 — chỉ nguyên tắc, không phải thủ tục hai tầng; note gap 9.6 cập nhật), Hägele (NeurIPS 2024), Yang GS2 (ACL 2025). Bảng trích dẫn cuối `ch3_khung.md`.
- **Phân tích đánh đổi (bản xem trước):** `docs/notes/ket_qua/danh_gia_danh_doi_2026-10-20.md` — bảng chi phí mọi hệ thống, 5 nhận xét (10 ms bị lấn át mọi trục; 40 ms chọn theo chi phí, ConExt lấn át B1; LM là đòn bẩy rẻ nhất; nhỏ vs pre-train: nhường 1,2 điểm trong kênh / 8,4 ngoài kênh; Mamba chỉ có giá trị ở audio dài), bảng khuyến nghị theo tình huống. Chờ người dùng duyệt.
- **Bộ slide bảo vệ (bản phác, người dùng muốn hình dung):** artifact https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ (riêng tư), 14 slide ~15′ theo Mẫu 3 (trình bày 15′ tối đa 20′, demo 5′, hỏi đáp ~10′; Rubric Mẫu 2: thuyết trình 10%, trả lời hội đồng 20%, phương pháp 40%). Số lấy từ lần chấm đã khoá; ghi chú lời nói + thời lượng mỗi slide. Chỗ trống: tên đề tài chính thức, họ tên/GVHD/ngày.
- **Slide (tiếp):** người dùng: slide thiếu cơ chế, không có điểm để hội đồng hỏi → thêm 3 slide (kiến trúc ba encoder kiểu Hình 3 Jiang; bên trong khối Mamba + đảo chuỗi theo độ dài thật; ví dụ thật train:944 "silicon valley…" qua 6 hệ thống + train:13537 "ready"→"rady" nhại lỗi nhãn) → 17 slide ~19–20′. Người dùng vẫn chưa ưng, chưa thấy slide đề tài tương tự → tìm tham khảo (đã kiểm link sống): Hung-yi Lee ML2025 Mamba (pdf/pptx), NeurIPS 2024 "Demystify Mamba in Vision" (slides), sigport ICASSP 2021 "A Better and Faster E2E Model for Streaming ASR" (Conformer), sigport ICASSP 2022 Conformer hybrid ASR Switchboard, Edinburgh ASR lecture CTC, UBC CPSC503 intro E2E ASR. Không tìm thấy slide công khai cho Mamba-ASR (ConMamba/Zhang/Miyazaki) hay bảo vệ luận văn ASR tiếng Việt.

### 2026-10-20 (đóng phiên)
- **Đã làm:** GS2 xong toàn bộ (Parakeet zs E 12,66% sau 2 lần sửa kernel: numpy, package `scripts` của NeMo); `score_gs2` thêm `_lmtuned`; khung Ch3 thêm Bảng 3.0, 3.3.6 + Bảng 3.5b, đoạn GS2 ở 3.5.2, viết lại đối chiếu Jiang (sửa lỗi gán nhận định hiệu quả cho độ chính xác); kiểm 8 trích dẫn Ch3 (bảng cuối `ch3_khung.md`); note tổng hợp kết quả (`tong_hop_ket_qua_2026-10-20.md`, cột Chốt trống) và phân tích đánh đổi (`danh_gia_danh_doi_2026-10-20.md`); bộ slide bản phác (artifact riêng tư https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ). Chốt: không khai "thứ tự quyết định sau v1"/"sự cố 13/10"; chưa chuyển Word (1 tuần riêng cho văn phong + Word sau).
- **Chưa commit** (chờ người dùng): `eval_gs2.py`, `decode_cpu.py`, `launch_cpu.py`, `score_gs2.py`, output `gs2_eval_2026-10-19/` + `gs2_scored_2026-10-19/`, các note mới/sửa, Plan, TODO (rà username/dữ liệu gated trước khi add).
- **Phiên sau bắt đầu từ:** (1) người dùng điền cột Chốt `tong_hop_ket_qua` (6 dòng [CHỌN]) + trả lời mục 5 `danh_gia_danh_doi`; (2) hỏi: giữ hay bỏ giới hạn số 6 "clean-test đã được nhìn trong giai đoạn thiết kế"; (3) slide: người dùng xem tham khảo rồi quyết hướng (bố cục, mức chi tiết cơ chế; 17 slide → chuyển 2 slide sang dự phòng?); (4) Hình 3.2 forest plot PNG (0 GPU); (5) thêm mô hình fine-tune — AI nghiêng không, người dùng chưa chốt; (6) commit khi được bảo. GPU A vẫn khoá; đóng băng GPU 25/10.

### 2026-10-23 — rà phương pháp; mục lục mới theo Jiang 2024; dựng văn phong khóa luận
- **Rà phương pháp** (chỉ đọc + script scratchpad đọc `per_sentence.tsv`, 0 GPU): lõi đúng — không rò rỉ (tokenizer,
  CMVN tính lại sau tách 29 video `f102ee9`; LM lọc trùng val/val_unseen/clean-test; Parakeet FT chỉ train trên manifest
  đã bỏ video giữ riêng); 0 chữ số trong output pre-train trên clean-test; code chấm tái lập đúng mọi CI hai tầng đã
  công bố. **Cần sửa chữ (chưa sửa, chờ người dùng):** (1) GS2 greedy B1 − ConExt +0,36 [+0,02; +0,72] → theo luật là
  "ConExt tốt hơn B1 ngoài kênh"; `tong_hop_ket_qua` mục 0, `danh_gia_danh_doi` N2, `ch3_khung` 3.3.6 đang ghi "giữ
  nguyên"/"không phân biệt được"; với LM ngoài kênh relPE tốt hơn ConExt và B1. (2) CI hai tầng là khoảng của hiệu giữa
  hai lần train đơn lẻ, không phải CI của trung bình 3 seed (độ nhạy trung bình-seed: chỉ cặp LM B1 − relPE đổi, [+0,06;
  +1,10]) — giữ luật, sửa câu mô tả. (3) "lợi thế B1 chỉ khi không lấy mẫu xuống" → "chỉ thấy ở cấu hình 10 ms"; tương
  tác (B1 − relPE) 10 ms − 40 ms = −2,64 [−3,82; −1,57] (mô tả, tính sau khi có số). (4) 10 ms − 40 ms cùng encoder:
  B1 +1,66 [+1,04; +2,31] · ConExt +4,14 [+3,26; +5,12] · relPE +4,30 [+3,36; +5,48]. (5) tỉ lệ sd seed relPE/Mamba: F
  p một phía 0,08/0,14; "nhất quán trên hai tập độc lập" sai (cùng 3 lần train). (6) "kiểm trực tiếp Jiang" → "phù
  hợp". (7) Khai: lmw/ws dò trên nửa val_unseen (cùng 29 video với clean-test). (8) So sánh A thiên lệch có lợi cho nhóm
  train từ đầu (cùng kênh, neo nhãn, 11 câu trùng, LM cùng kênh). (9) Giả định 30 nhóm GS2 = bản ghi chưa kiểm. (10)
  "GPU-giờ" = giờ tường kernel 2×T4. Nêu hệ quả, không đổi quyết định: 11/203 không khai; không khai thứ tự quyết định
  (mâu thuẫn note gap 9.4 điều 1); giới hạn #6.
- **Mục lục mới** `docs/khoa_luan/muc_luc_de_xuat.md` theo trình tự Jiang 2024 + Mẫu 5: ~59 tr (Mở đầu 5 · Ch1 lý thuyết
  11 · **Ch2 kiến trúc mô hình** 10, từ dưới lên · Ch3 thực nghiệm và kết quả 24 · Ch4 thảo luận và ứng dụng 7 · KL 2);
  bản 16/10 lưu `muc_luc_de_xuat_luu_2026-10-16.md`. Người dùng "được rồi" (duyệt hướng); 5 mục [CHỌN]/[GVHD] chưa trả
  lời. Mẫu 5: TLTK đánh số theo thứ tự chữ cái tác giả.
- **Văn phong:** skill `.claude/skills/van-phong-khoa-luan/SKILL.md` (gitignore). Chốt: đoạn kết quả "đặt câu hỏi rồi trả
  lời"; xưng "chúng tôi"; Việt kèm Anh lần đầu; người đọc là hội đồng CNTT; có công thức, không chứng minh; vài ví dụ đắt
  giá; giới hạn nói thẳng rồi chuyển hướng phát triển; chú thích đọc độc lập; tiểu kết ngắn; chỉ giải thích nguyên nhân
  khi có nguồn; tên mục danh từ; câu mời "Hãy xét…"; ký tự (– khoảng, − trừ, không —, _ chỉ trong mã); "điểm phần trăm"
  định nghĩa một lần rồi luân phiên cách nói. Đoạn giải thích chuẩn = đoạn S4/Δ người dùng gửi (từ quen "Cách mà",
  "song", "Lưu ý rằng"). **Chưa chốt:** nét riêng (câu đùa bị bác: cố gây cười, sai chỗ), cách mở chương, câu hỏi tu từ.
  Đoạn nghị luận seed 42: bản dài bị chê (dài + câu CI), bản ≤ 80 chữ người dùng vẫn "chưa ưng bụng".
- Mẫu thử `docs/khoa_luan/ch2_mau_thu.md` (2.2.1; ô [CẦN KIỂM]: Jiang dùng chung phép chiếu vào–ra?). Bài tập
  `docs/khoa_luan/bai_tap_van_phong.md`: người dùng chọn **Phần B — 15 đề ngoài dự án**, viết tay.
- Không chạy GPU, không sửa code, không commit.
- **Phiên sau bắt đầu từ:** (1) nhận bài viết tay → rút nét lặp → ghi skill mục 1/10 → viết lại 1–2 đề theo giọng khóa
  luận để so → viết 2.2.1 rồi trọn Ch2 (nhịp: một mục thử rồi cả chương); (2) hỏi 5 mục [CHỌN]/[GVHD] của mục lục, rồi sửa
  "Phần NỘI DUNG" đề cương mới cho khớp; (3) hỏi có áp các sửa chữ của bản rà phương pháp không; (4) việc cũ ở TODO.

### 2026-10-26 — GVHD hỏi "chỉ có vậy thôi à?": chấm lại theo Mẫu 2, đề xuất bổ sung (chưa làm)
- **Bối cảnh:** người dùng báo thầy hỏi "chỉ có vậy thôi à?"; hỏi khóa luận đủ chưa (thang 100), cần thêm gì.
- **Đã làm (0 GPU, chỉ đọc + script scratchpad):** đọc `docs/bieu_mau/Mau-2-Rubric-KLTN-Edit.docx` — 7 tiêu chí: thực tiễn +
  hiểu biết 10 · phương pháp/thiết kế/**giải pháp**/**sản phẩm**/khối lượng 40 · thuyết trình 10 · đọc tài liệu ngoại ngữ 5 ·
  tổng hợp + viết 10 · hình thức 5 · hỏi đáp 20; mỗi tiêu chí 5 mức 0/20/50/70/100%. Bảng điểm 15/10 chia theo cấu trúc tự
  đặt (không có tiêu chí thực tiễn, hỏi đáp 10). AI ước: nội dung hiện có + viết tốt ~78 (72–84); hụt ở tiêu chí 1 và phần
  giải pháp/sản phẩm của tiêu chí 2 (khớp ý thầy 17/10 "có giải pháp rõ ràng"); thêm (1) + (2) dưới đây ~86.
- **Kiểm dữ liệu:** 29 video giữ riêng (val_unseen + clean-test) = 11,7 h; theo số seg liền nhau: 81 chuỗi ≥ 1′, 26 ≥ 5′,
  22 ≥ 10′, dài nhất 38,5′ (câu train 10–15 s). Lý do 03/10 không đo WER audio dài ("validation gần như không có chuỗi seg
  liên tiếp dài") hết đúng từ khi tách video 04/10.
- **Nguồn đã kiểm:** Miyazaki 2024 mục 3.3, Hình 2 (PDF local: TEDLIUM2, ghép 3 đoạn liên tiếp; Conformer-Transformer AED suy
  giảm từ > 25 s, thêm Mamba giảm suy giảm); Alabi và cs. arXiv:2607.01502 (preprint 07/2026; CTC ký tự, ConMamba vs
  Conformer, ghép 60–240 s: cả hai suy giảm, ConMamba hơi ít hơn); DeciMamba arXiv:2406.14528 và Chiu 2019 arXiv:1911.02242
  (mức tóm tắt).
- **Đề xuất, chờ người dùng chốt (chưa chạy gì):** (1) WER audio dài trên 29 video giữ riêng: 9 checkpoint 40 ms ep37, nguyên
  chuỗi L ∈ {1, 5, 10′, cả chuỗi} vs đoạn gốc vs chia đoạn 15 s chồng lấn; greedy, bootstrap theo video, quy tắc chốt trước;
  CPU qua `mamba_ref.py` (0 GPU-h; kiểm khớp output GPU đã lưu trước) hoặc ~0,5–1 GPU-h nếu mở GPU sau mốc 25/10; ~2–3 ngày.
  (2) Công cụ phiên âm audio dài (mở rộng demo: mốc thời gian CTC, xuất SRT), ~1–2 ngày. (3) Tuỳ chọn: tốc độ CPU Conformer
  PE 40 ms (± int8), hình Pareto. Không đề xuất train/seed/LR mới; thêm mô hình fine-tune vẫn là ⛔ của người dùng (AI: không).
- **Người dùng: "để những người bạn cùng nghiên cứu"** → 4 tác tử chạy nền (chấm bịt mắt theo Mẫu 2; tổng quan tài liệu audio
  dài; fork đo khả thi CPU, không tạo WER; phản biện đề xuất). Kết quả tổng hợp ghi vào mục sau.
- **Tính mới (người dùng hỏi):** quét nhanh nguồn — không thấy công bố Mamba cho ASR tiếng Việt (Zevallos 2025 và MLMA không có
  tiếng Việt); bài VietSuperSpeech không báo WER, không định lượng nhãn. Ba điểm mới đứng được: so sánh có kiểm soát trên tiếng
  Việt hội thoại (theo phạm vi tra cứu); thứ hạng đổi theo độ phân giải token (tương tác −2,64 [−3,82; −1,57], mô tả, cấu
  hình 40 ms trộn 4 khác biệt); bộ đánh giá cho VietSuperSpeech (tách theo video, clean-test hiệu đính, đo nhãn giả, split
  gốc trùng video, bản phát hành khác bài báo).
- **Ý tưởng "hay ho" (người dùng hỏi; 0 GPU, không train, chờ chốt):** (A) tiêu đề tập podcast làm ngữ cảnh cho beam search
  (thêm từ vào từ điển + điểm thưởng; đo B-WER/U-WER theo Le 2021; Jung 2022 "Spell my name") — nhắm từ ngoại/tên riêng
  (3,1% số từ, ~21% số lỗi, WER 88–100%); (B) mở hộp đen Mamba: Δ theo thời gian (Gu & Dao 2023 mục 3.5.2, PDF local) +
  attention ẩn (Ali và cs., ACL 2025) cạnh attention Conformer; (C) độ tin cậy từ theo entropy (Laptev & Ginsburg
  arXiv:2212.08703) + transcript tô màu. Loại: nhầm hỏi/ngã (lỗi chỉ sai thanh 0,17–0,28% số từ — rq3 mục 4).
- **Tác tử A (chấm bịt mắt theo Mẫu 2) xong:** viết tốt 85 (8,5) · viết vội 59; GVHD chấm tiêu chí 2 mức Khá → trung bình
  ~8,1 → "Giỏi chưa chắc" (khớp AI). Đủ tốt nghiệp; rủi ro thật là thủ tục (Plan chỉ ghi 1 lần gặp trực tiếp 01/10; đề
  cương mới chưa gửi/duyệt). "Chỉ có vậy" có thể nhắm: độ rộng "loại" mô hình (thầy buổi 1: "ASR và fine-tune"), thiếu
  "giải pháp rõ ràng", thầy chưa thấy phần sau 17/10. **Báo cáo gửi thầy 17/10 ghi "kém mô hình 0,6B chỉ 1–3,5 điểm"**
  (đúng trên clean-test lúc đó; GS2 sau đó: ngoài kênh chênh 8–16 điểm) → cần cập nhật cho thầy. Câu hỏi mới phải chuẩn bị:
  FastConformer attention cục bộ chạy tới 11 h (Rekesh 2023) → "Mamba chạy được 1 giờ" phải nói rõ là so với attention toàn
  cục; câu hỏi "dùng AI tới đâu". A khuyên gặp thầy tuần này với 1–2 trang + thực đơn, trước khi làm bổ sung nào.
- **Chốt cuối phiên (người dùng):** làm **A** (tiêu đề tập làm ngữ cảnh) và **B** (mở hộp đen Mamba) — 0 GPU, không train;
  các đề xuất còn lại treo. Dừng tác tử B/C/D trước khi báo cáo (token ~90%). **Từ nay nương theo khối ▶ của `TODO.md`.**
- **Ghi đủ để không nhắc lại:** `docs/notes/review/danh_gia_bo_sung_2026-10-26.md` (đánh giá, điểm mới, đề xuất, các bước A/B).
- **Phiên sau bắt đầu từ:** `TODO.md` khối ▶ 26/10 — quy tắc phân tích A → người dùng chép 29 tiêu đề → code A → B.

### 2026-10-27 — triển khai A + B (dừng giữa chừng vì hết token)
- **Đã làm:** chốt quy tắc A/B trước khi chạy (`docs/notes/ket_qua/bo_sung_AB_quy_tac_2026-10-27.md`; A dùng danh sách tự
  động từ tên file video, chọn b trên `val_unseen_subset` seed 42; B dùng 30 câu val_unseen seed 42). Giao 2 tác tử song
  song (A: tiêu đề tập làm ngữ cảnh; B: hộp đen Mamba), CPU local, không GPU, không đẩy kernel (theo chỉ dẫn).
- **Khi đóng (token 94%):** hai tác tử còn chạy nền, chưa báo cáo; chưa kiểm kết quả, chưa commit.
- **Phiên sau bắt đầu từ:** `TODO.md` khối ▶ dòng "27/10" — kiểm đầu ra trên đĩa, đối chiếu quy tắc + mục "Sửa đổi", làm
  tiếp phần thiếu, tổng hợp số cho người dùng.
- **Phiên tiếp (27/10, sau khi mở lại):** hai tác tử đã ghi gần đủ trước khi phiên cũ đóng. AI kiểm và làm nốt: note kết quả A
  (`bo_sung_A_ket_qua_2026-10-27.md`), điền phần kiểm + kết quả của note B, vẽ hình (c) (`scripts/fig_mamba_m3.py`). Kiểm: (i)
  tái lập 203/203 câu × 9 run; hook B không đổi đầu ra; attention ẩn khớp bản tính thẳng. **A:** b = 4 (nửa tune 441 câu);
  (ii) trùng (i); (iii) B-WER −9 đến −12 điểm (8/9 run giảm) nhưng CI chứa 0, độ phủ 29 từ → không phân biệt được; WER,
  U-WER không đổi; b ≥ 8 hại (overbiasing). **B:** M2 < 1 ở 40 ms (mọi khối ConExt, nửa khối B1), ngược/lẫn ở 10 ms; M1 ≈ 1;
  M3 Conformer ~2–3 s mọi lớp, Mamba 2 s → 0,2–1 s theo độ sâu, 10 ms còn ~một nửa (theo giây). Chưa commit.
- **Phiên sau bắt đầu từ:** người dùng xem hình B + quyết chạy lại A với tiêu đề/mô tả có dấu; rồi viết (khối 23/10).

### 2026-10-27 (chiều) — A điều kiện riêng (iv): tiêu đề có dấu + mô tả tập, lấy tự động
- Người dùng: "đọc note 26–27 và tiếp tục theo hướng đó" → làm bước tiếp của A (note kết quả A mục 3.5), 0 GPU.
- **Chốt trước khi tải/tính:** quy tắc A8 (`bo_sung_AB_quy_tac_2026-10-27.md`) + "Sửa đổi" 27/10 chiều. Không cần người dùng
  chép tay: trang podcast vietcetera.com mang tiêu đề + mô tả YouTube của tập (`episode.video.snippet`); **không dùng
  `transcriptSSR`** (tưởng là bản ghi lời tập; kiểm sau: chỉ chứa id tập, bản ghi nếu có nằm sau API nội bộ — note
  `docs/notes/du_lieu/vietcetera_transcript_2026-10-27.md`). Sitemap không có trang video → 22 video ghép trang podcast theo Jaccard, 6 tìm
  tay, 1 (Yêu Lành SS5 EP4, tiêu đề trên trang đã đổi) giữ danh sách A2.
- Code: `bias_title.py` thêm `fetch-pages`, `lists-iv`, cờ `--variant iv` cho `grid`/`decode`/`score` (mặc định giữ hành vi
  cũ; demo không đổi). Nguyên văn trang ở `data/processed/bias_title/` (gitignore).
- **Kết quả (iv):** độ phủ 56 từ; b = 2; B-WER −4,8 đến −7,7 điểm, 9/9 run giảm, CI chứa 0 → không phân biệt được; WER/U-WER
  không đổi. Sửa `lexicon_with` (Windows: hai tiến trình cùng ghi một file từ điển tạm).
- Người dùng hỏi "giữ được mấy điểm mới" → giữ cả 3, không thêm (ghi mục 3 `danh_gia_bo_sung`); quét nguồn B: chưa thấy phân
  tích attention ẩn trên encoder ASR (2 lượt). Người dùng hỏi theo bảng Mẫu 2 làm gì thêm → AI xếp: tiêu chí 2 (+12) sản phẩm,
  tiêu chí 7 (+6) bảng trả lời 10 câu hỏi; gặp thầy trước.

### 2026-10-27 (tối) — SẢN PHẨM: phiên âm podcast dài → phụ đề
- **Người dùng chốt:** "tập trung hết mức cho phần Giải pháp/sản phẩm" → gộp việc treo (2) công cụ dài + SRT, (3) tốc độ
  CPU, (C) độ tin cậy; 0 GPU. Quy tắc chốt trước: `docs/notes/ket_qua/san_pham_podcast_quy_tac_2026-10-27.md`.
- **Đã làm:** `src/demo/longform.py` (cắt chỗ lặng 10–15 s → beam + LM đã khoá + ngữ cảnh A + mốc thời gian + độ tin cậy
  entropy → SRT/TXT/JSON/HTML); tab Gradio; chữ trùng `lm_hyp` 24/24; 17,8′ chạy 41 s CPU (RTF 0,038). Sửa lệch timestep
  flashlight (T + 2 vị trí).
- **Đo (val_unseen, nhãn giả, 38 chuỗi / 7 video / 3,01 h):** P1 tự cắt 8,22% vs đoạn gốc 8,02%, hiệu +0,20 [+0,07; +0,37] →
  tự cắt kém hơn, nhỏ (báo nguyên); P3 AUROC entropy 0,940 / max-prob 0,937, hiệu +0,003 [+0,002; +0,004]; P2 RTF CPU
  Conformer 0,044 · ConExt 0,067 · B1 0,109 (Mamba bản tham chiếu). Note `san_pham_podcast_ket_qua_2026-10-27.md`.
- **Sau đó:** sửa lọc ngữ cảnh của sản phẩm (hàm chung `context_words`; danh sách (iv) tạo lại trùng từng byte); hình Ch4
  `reports/figures/san_pham/` (ảnh HTML chụp bằng Chrome headless — ảnh người dùng chụp có thanh dấu trang/tab cá nhân, giữ
  local; sơ đồ quy trình đọc số từ file); hướng dẫn `docs/huong_dan_san_pham.md`; `requirements.txt` + `flashlight-text`,
  `scipy`. Người dùng hỏi gộp demo → AI nêu 3 mức; người dùng: **tạm để y, chưa quyết** (⛔ trong TODO).
- **Khuya:** người dùng hỏi còn làm gì + vì sao không 100 (Mẫu 2 chỉ 5 nấc, 100 = cả 3 người chấm Giỏi cả 7 tiêu chí; 83–88
  là kỳ vọng, không phải trần). Người dùng duyệt (2) + (4), 2 tác tử: `transcriptSSR` **chỉ là id tập** (AI ghi sai trước
  đó là "bản ghi lời" — đã đính chính ở mọi note); hình `fig_pareto_cpu.png`. (1) WER audio dài nguyên chuỗi: AI khuyên,
  chưa có lệnh.
- **27/10 18:17 — (1) WER audio dài nguyên chuỗi:** người dùng "chạy việc 1, chia nhỏ cho các bạn phối hợp". Quy tắc chốt
  trước (`audio_dai_nguyen_chuoi_quy_tac_2026-10-27.md`); 2 tác tử viết chạy/chấm (kiểm trên dữ liệu giả + chạy thử 2 chuỗi);
  Conformer chạy được tới 8.279 khung (11,3 GB), 8.918 khung chết → 10/38 cửa sổ "cả chuỗi" bỏ. Đang chạy 9 checkpoint
  tuần tự (~9–10 h).
- **19:16:** xong 2/9 (Conformer s42 18:45, 1.130 ok + 10 skip_mem; ConExt s42 19:13, 1.140 ok), B1 s42 đang chạy; ước xong
  cả 9 ~00:00–00:30 28/10. Người dùng hỏi đẩy Kaggle → AI khuyên không (lợi ~3–4 h rơi vào ban đêm; tốn công đóng gói ~800 MB,
  quota GPU, trộn thiết bị CPU/GPU); người dùng chưa yêu cầu lại. Đã bật theo dõi báo mỗi checkpoint xong (chỉ sống trong phiên).
- **Sau 19:16:** người dùng duyệt thông điệp mở đầu + sườn slide (mục 4) và "cập nhật mục lục và khung" (mục lục 5b; khung
  `docs/khoa_luan/ch3_khung_bo_sung_2026-10-27.md`); bảng hỏi đáp 24 câu `docs/khoa_luan/hoi_dap_bao_ve.md` (tác tử soạn, AI
  rà). **23:36 (1) xong:** cả ba encoder kém đi khi cửa sổ dài (1′ +0,3–0,4; 5′ +0,6–1,5; cả chuỗi B1 +0,96, ConExt +0,65,
  Conformer +1,27 trên 28 chuỗi); Mamba vs Conformer không phân biệt được ở mọi độ dài; B1 − ConExt cả chuỗi +0,31 [+0,01;
  +0,72]; Mamba RTF/RAM không đổi (17,8′ ≤ 7,1 GB), Conformer 9,6–12,9 GB ở 5,5′. Số sơ bộ seed 42 ("Mamba kém đi hơn ở 1′")
  không giữ. Đính chính: RAM B1 11,2 GB lúc kiểm là RSS cộng dồn (thật 5,9 GB).
- **Phiên sau bắt đầu từ (cập nhật 23:45):** chờ người dùng viết bài tập văn phong Phần B (~6 đề) + chọn 5 mục mục lục + Hình
  3.7 → viết văn xuôi theo khung; gộp demo (⛔); gặp thầy + bản 1–2 trang (⛔). Chưa commit gì từ 26/10.
- **(cũ, đã xong) Phiên sau bắt đầu từ:** (1) kiểm `reports/results/long_audio_2026-10-27/hyps/` đủ 9 file × 1.140 dòng (Conformer có
  10 `skip_mem`); thiếu → chạy lại vòng lệnh trong `TODO.md` (tự chạy tiếp). (2) `python -m src.evaluation.long_audio_score`
  → `python scripts/fig_audio_dai.py` → viết `docs/notes/ket_qua/audio_dai_nguyen_chuoi_ket_qua_2026-10-28.md` theo đúng mục 3
  quy tắc (Δ từng encoder × L, CI; so encoder; RAM/thời gian mô tả; kết quả bất lợi báo nguyên) → cập nhật bảng trạng thái
  `danh_gia_bo_sung` mục 4. (3) Còn treo: gộp demo (⛔), bảng trả lời 10 câu hỏi hội đồng, viết Ch4 phần sản phẩm, gặp thầy.
  Chưa commit gì từ 26/10 (danh sách file: `git status`).

### 2026-10-27 — TỔNG KẾT PHIÊN (26–27/10, đóng ~23:50)
- **Bối cảnh:** GVHD hỏi "chỉ có vậy thôi à?" → chấm lại theo Mẫu 2 (~78/100 nếu viết tốt; đòn bẩy: tiêu chí 2 "giải
  pháp/sản phẩm" +12, tiêu chí 7 hỏi đáp +6) → người dùng chọn A + B, rồi "dồn sức giải pháp/sản phẩm", rồi (1)(2)(4).
- **Đã làm + kết quả (mọi quy tắc chốt trước khi đo; sửa đổi ghi trong từng note quy tắc):**
  - A ngữ cảnh tiêu đề (iii) + (iv): B-WER giảm 8/9 và 9/9 run, CI chứa 0 → không phân biệt được; WER không đổi.
  - B hộp đen Mamba: Δ nhỏ ở khung lặng (40 ms); không reset ở ranh giới từ; Conformer 2–3 s mọi lớp, Mamba hẹp dần.
  - Sản phẩm `src/demo/longform.py` + tab Gradio + hướng dẫn: P1 +0,20 [+0,07; +0,37]; P3 AUROC 0,940/0,937; P2 RTF CPU
    0,044/0,067/0,109; hình quy trình, ảnh HTML (headless), Pareto.
  - Audio dài nguyên chuỗi (9 checkpoint, 18:17–23:36): ΔWER 1′ +0,34–0,38, 5′ +0,59–1,50, cả chuỗi +0,65–1,27 (mọi CI ≠ 0);
    Mamba vs Conformer không phân biệt được; B1 − ConExt cả chuỗi +0,31 [+0,01; +0,72]; Mamba RTF/RAM phẳng (17,8′ ≤ 7,1 GB),
    Conformer 9,6–12,9 GB ở 5,5′, dừng ở đó.
  - Bản ghi Vietcetera: không công bố. Bảng hỏi đáp 24 câu. Thông điệp mở đầu + sườn slide chốt; mục lục ~64,5 tr + khung.
- **Đính chính trong phiên (đã sửa mọi note):** (a) `transcriptSSR` không phải bản ghi lời (AI suy từ tên trường); (b) RAM
  B1 11,2 GB lúc kiểm là RSS cộng dồn (thật 5,9 GB); (c) số sơ bộ seed 42 "Mamba kém đi hơn ở 1′" không giữ với 3 seed;
  (d) giờ bắt đầu chạy ghi nhầm "28/10 00:30" (thật 27/10 18:17). Lỗi kỹ thuật đã sửa: lệch timestep flashlight (T + 2),
  tranh ghi file từ điển trên Windows, ngữ cảnh sản phẩm chưa lọc URL.
- **Đánh giá cuối phiên (người dùng hỏi "cần thêm gì"):** không cần thêm thí nghiệm. Còn: commit (⛔ người dùng duyệt), gặp
  thầy + bản 1–2 trang (⛔), CI cho chênh 1,2 điểm trong kênh, hình còn thiếu (3.1, 2.1–2.3, 1.1), Bảng 4.1/4.2, quét nguồn
  thêm cho 3.6, slide theo sườn mới, viết (sau bài tập văn phong). Tuỳ chọn: người hiệu đính thứ hai ~30 câu.
- **Phiên sau bắt đầu từ:** `TODO.md` khối ▶ (đóng phiên 27/10): hỏi người dùng duyệt commit + soạn bản gặp thầy; làm mục
  "AI làm được ngay" 1–3; chờ bài tập văn phong để viết.

### 2026-10-28 — viết nháp Ch1–Ch4 (0 GPU, không commit)
- **Đã làm:** nạp skill `but-phap` + `van-phong-khoa-luan`; viết nháp theo `muc_luc_de_xuat.md` 28/10, mỗi chương một thư mục
  `docs/khoa_luan/chN/` gồm `chN.md` (văn) + `nguon_chN.md` (nguồn từng số, chỗ treo). Ch2 ~2.950 chữ (rà bởi 2 tác tử:
  văn phong; công thức + code — số tham số đếm lại khớp từng tham số; sửa 2 chỗ sai: ablation khác Conformer PE ở **4** điểm,
  ConExt và Conformer PE không "chỉ khác khối trộn chuỗi"). Ch3 ~6.500 chữ (7 bảng; thảo luận/giới hạn cũ chuyển Ch4). Ch4
  ~2.800 chữ (Bảng 4.1 cập nhật hai ô "[chưa đo]"). Ch1 ~3.400 chữ (tác tử fork; công thức 1.1–1.23; trạng thái SSM đổi h → s,
  Ch3 (3.1)–(3.2) đổi chỉ số khung s → j cho khớp). Mở chương: Ch1 (c), Ch2 (d), Ch3 (a), Ch4 (d).
- **Phát hiện khi đối chiếu:** Jiang 2024 dùng chung phép chiếu vào–ra + lấy trung bình (giải ô [CẦN KIỂM] mẫu thử 23/10);
  câu "README mamba-ssm khuyên SSM fp32" trong mẫu thử sai nguồn → thay bằng sự cố NaN; BPE 1.000 **không có lý do ghi lúc
  chọn** (commit `7891303` 14/09 "bắt đầu thử 1000"; lý do giữ 03/10: CTC head không đổi).
- **AI đã áp vào văn Ch3/Ch4 (chưa sửa note gốc) các sửa chữ của bản rà phương pháp 23/10** — đáng chú ý: GS2 tham lam 40 ms
  ConExt tốt hơn B1 (+0,36 [+0,02; +0,72]) theo luật CI; mô tả CI hai tầng; khai LM dò trên nửa val_unseen. Danh sách:
  `docs/khoa_luan/ch3/nguon_ch3.md` mục 3. Người dùng chưa duyệt.
- **Phiên sau bắt đầu từ:** người dùng đọc Ch1–Ch4; trả lời các chỗ treo trong 4 tệp `nguon_chN.md` (BPE, sửa chữ 23/10,
  [CHỌN] Hình 3.4/3.7, [GVHD] UML, khoá trích dẫn mới); mỗi lần người dùng sửa → ghi `but-phap` mục 9. Sau đó: Mở đầu →
  Kết luận → Tóm tắt; hình còn thiếu (1.1, 2.1–2.3, 3.1).
- **Rà cuối phiên (người dùng hỏi "đã đúng đắn chưa"):** nội dung Ch1–Ch4 đúng về số/luật ở phần đã kiểm; chưa chắc: 10 sửa chữ
  23/10 (chờ duyệt), Ch1 chưa rà độc lập (ví dụ tách BPE *nghỉ ngơi* → ▁NGH, Ỉ, ▁NG, ƠI ở `ch1.md:110` chưa kiểm bằng tokenizer
  thật), 12 khoá trích dẫn chưa có PDF, CI Conformer PE + LM vs Parakeet FT. **Slide 20/10 lỗi thời** (7 chỗ, ghi ở TODO ▶) và
  không theo sườn chốt 27/10 (thiếu ngoại suy độ dài, bên trong encoder, ứng dụng, ba điểm mới; CI nên ở slide dự phòng).
- **Đóng phiên 28/10.** Phiên sau: người dùng duyệt chương (ưu tiên 10 sửa chữ 23/10, BPE) → AI dựng lại deck theo sườn chốt,
  giữ link cũ `https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ`.

### 2026-10-29 — ba việc 0 GPU không cần quyết định (không commit)
- **Đã làm:** (1) Kiểm ví dụ BPE `ch1.md:110` bằng `configs/tokenizer.model`: `NGHỈ NGƠI` → `▁NGH Ỉ ▁NG ƠI`, khớp (văn bản
  huấn luyện viết hoa). (2) CI chênh trong kênh Conformer PE 40 ms + LM − Parakeet tinh chỉnh: **+1,17 [+0,27; +1,99]**
  (hai tầng video × seed, 3 seed vs 1 run; từng seed +0,81/+1,20/+1,49); tham lam +3,21 [+2,06; +4,35]. Tính từ
  `clean_test_scored_2026-10-16_chung/per_sentence.tsv` + `bootstrap.two_level_bootstrap` (script một lần, không lưu repo).
  Văn Ch3 3.3.4, Ch4 4.2, `hoi_dap_bao_ve.md` sửa "chỉ cách ~1,2 điểm, chưa có CI" → "kém 1,2 điểm (CI…)", kèm giới hạn
  Parakeet một lần chạy. (3) Hình 3.1 forest plot: `scripts/fig_forest_cleantest.py` →
  `reports/figures/clean_test/fig_forest_cap_encoder.png` (7 hàng khớp Bảng 3.3; đơn sắc; điểm đặc = CI ≠ 0).
- **Chưa đổi:** thông điệp 3 ở mục 4 và slide 20/10 vẫn "~1,2 điểm" — sửa khi dựng lại deck.
- **Tiếp (người dùng "tiếp tục"):** Hình 1.1, 2.1–2.3 (`scripts/fig_kien_truc.py` → `reports/figures/kien_truc/`; Hình 2.1 đặt
  đổi tốc độ **trước** log-mel theo code, lệch mô tả nháp cũ); Bảng 4.2 đã có trong nháp, kiểm khớp note; quét nguồn 3.6
  lượt 3: không có công bố phân tích Δ/attention ẩn trên encoder ASR Mamba, thêm LongMamba (ICLR 2025) làm nguồn "phù hợp
  với" (`ch3/nguon_ch3.md` mục 5). Sau đó commit + push theo yêu cầu, **không đẩy `docs/`** (người dùng: "các file doc không đẩy").
- **Phiên sau bắt đầu từ:** người dùng duyệt chương + hình mới, BPE, 10 sửa chữ 23/10, gặp thầy; dựng lại deck theo sườn chốt.

### 2026-10-29 (tiếp) — người dùng giao AI "lọc và chọn những thứ tốt nhất để đóng vào khóa luận"
- **Ủy quyền:** người dùng: "Hãy thực hiện luôn giúp chúng ta… lọc và chọn những thứ tốt nhất". AI chốt các mục [CHỌN]
  và chỗ treo của nháp; mục [GVHD] giữ chờ thầy. Bảng chọn lọc (chính văn / phụ lục / bỏ + cột slide):
  `docs/khoa_luan/chon_loc_noi_dung_2026-10-29.md`.
- **Chốt:** bốn chương; "độ phân giải token"; giữ Hình 3.4; Hình 3.7 = `fig_b` (attention lớp giữa), `fig_a` → Phụ lục F
  mới (chi tiết 3.6); bỏ Phụ lục F cũ (LR hằng); BPE theo lịch sử commit; nhận 10 sửa chữ 23/10; giữ Hình 1.1.
- **Áp vào văn:** Ch3 bỏ đoạn "số sơ bộ seed 42", chuyển chi tiết GS2 + LM dò dev → Phụ lục D, số kiểm tra 3.6 → Phụ lục F,
  thêm 3 câu ví dụ thật ở 3.5.1 (quy tắc: câu đầu tiên thoả điều kiện), câu "107 câu" tính lại (Spearman 0,99 trên 23
  lần chấm), gắn mọi hình; Ch4 thay ẩn dụ thầy–trò, rút 4.3.2; hỏi đáp Câu 12, 13 điền theo tài liệu. Kiểm lại: F một phía
  p = 0,084 / 0,135 (khớp "p ≥ 0,08").
- **Độ dài:** ~75 trang cả Mở đầu/Kết luận, trong khung Mẫu 5 (50–100), vượt trần tự đặt 70; rút ở lượt sửa của người dùng.
- **Phiên sau bắt đầu từ:** AI viết Mở đầu → Kết luận → Tóm tắt, dựng lại slide theo cột "Slide"; gặp thầy (3 câu [GVHD]).

### 2026-10-29 (tiếp) — rà soát toàn bộ Ch1
- Đối chiếu từng công thức (1.1)–(1.23) với nguồn; tokenizer đúng BPE. Sửa: ký hiệu một nghĩa ($T'$ định nghĩa sớm; bỏ $K$
  chùm; $t, j$ cho khung khớp Ch3; head_g; $m$ cho chiều PE; đầu vào SSM $u$; Ch3 (3.2) τ → ρ); (1.7) có nguồn
  [Hannun2014] (đọc PDF, tr. 4); bỏ một câu giải thích nguyên nhân không nguồn ở 1.4; câu tách BPE bớt tính luật; bỏ đoạn
  lặp Ch2 2.2.3; hỏi đáp Câu 17 theo ký hiệu mới. Chi tiết: `ch1/nguon_ch1.md` "Rà soát 29/10".

### 2026-10-29 (tiếp) — rà soát toàn bộ Ch2
- Kiểm từng mô tả cài đặt với code/config (danh sách ở `ch2/nguon_ch2.md` "Rà soát 29/10"). Sửa: khai thêm dropout đầu vào của
  Conformer PE; điều kiện đo 0,47/0,73 s; nguồn dòng BPE ở Bảng 2.2 (bỏ số 12–14% không có trong quyển); ký hiệu khớp Ch1
  ((2.2) đánh số từ 1; (2.3) $t, j$, $\eta$, $\mu, \nu$); bỏ chú thích tiếng Anh lặp; 2.4 không định nghĩa lại độ phân giải token.

### 2026-10-29 (tiếp) — rà soát toàn bộ Ch3
- Đối chiếu mọi số với tệp kết quả (danh sách ở `ch3/nguon_ch3.md` "Rà soát 29/10"); phần lớn khớp. Sửa: seed 44 PE 12,9%;
  từ ngoại 21–22% số lỗi (Ch4 theo); bỏ quy nguyên nhân ở 3.3.3; ngưỡng 40 ms "60–90 s" thay "khoảng một phút"; độ trễ phẳng
  tới 45 s chỉ ở 40 ms (10 ms: ~20 s); chênh độ trễ 10/40 ms ≤ 9 ms thay "vài mili giây"; số khối M1/M2 ghi rõ là đếm theo
  CI; tiểu kết "B1 vẫn dẫn đầu ở 10 ms trên GS2"; Hình 3.5, 3.6 được nhắc trước.

### 2026-10-29 (tiếp) — rà soát toàn bộ Ch4
- Sửa: 4.1.1 "không phân biệt được cả trong lẫn ngoài kênh" (sai: ngoài kênh ConExt > B1); 4.1.3 "mất một nửa độ chính xác"
  → "WER tăng gấp đôi"; 4.2 "40 ms không chậm hơn" (sai với B1) → "chênh ≤ 9 ms", LM ngoài kênh 6,3–7,3, "dưới 1 điểm" giới hạn
  trên clean-test, CI cho khoảng cách ngoài kênh 8,4 [7,6; 9,2]; 4.3.3 bỏ so sánh với Laptev chưa kiểm nguồn. Chi tiết:
  `ch4/nguon_ch4.md` "Rà soát 29/10". Bốn chương đã rà xong; phiên sau: Mở đầu → Kết luận → Tóm tắt, slide.

### 2026-10-29 (tiếp) — thống nhất toàn bài Ch1–Ch4
- Script kiểm tham chiếu chéo (mục, công thức, Bảng, Hình) sạch. Sửa: định nghĩa trước khi dùng (tên ba encoder ở đầu 2.2,
  encoder/LM/seed/checkpoint/GS2), "nhãn tự động" → "nhãn giả", định nghĩa "trong/ngoài kênh" ở 3.1.4, Hình 3.4 vẽ lại nhãn
  tiếng Việt, Ch1 thêm đoạn mở, Ch4 thêm 4.5 Tiểu kết, mục lục đồng bộ. Chi tiết: `chon_loc_noi_dung_2026-10-29.md` mục 6.
- **Phiên sau:** Mở đầu → Kết luận → Tóm tắt (dùng đúng tên thống nhất); slide theo cột "Slide"; commit khi người dùng bảo.

### 2026-10-29 (tiếp) — viết Mở đầu, Kết luận, Tóm tắt
- Nháp `docs/khoa_luan/mo_dau/mo_dau.md` (9 mục theo Mẫu 4; ~1.900 chữ), `ket_luan/ket_luan.md` (4 mục Mẫu 5; ~740),
  `ket_luan/tom_tat.md` (~350, một trang). Số lấy từ Ch3/Ch4 đã rà; ba đóng góp theo `danh_gia_bo_sung_2026-10-26.md` mục 3.
  Tự kiểm: sửa 5 chỗ nói rộng (dải M3 chỉ ở 40 ms; "< 1 điểm" chỉ clean-test; "theo phạm vi tra cứu"; Conformer PE; encoder
  40 ms). Chỗ treo: Mở đầu mục 8 [GVHD]; khoá [VietSuperSpeech] nên trích bài arXiv:2603.01894. Chi tiết: `mo_dau/nguon_mo_dau.md`.
- **Phiên sau:** slide theo cột "Slide"; danh mục tài liệu tham khảo; người dùng đọc toàn quyển (rubric: tự giải thích từng đoạn).

### 2026-10-29 (tiếp) — Phụ lục, tài liệu tham khảo, ký hiệu
- `docs/khoa_luan/phu_luc/phu_luc.md`: A cấu hình (3 bảng), B từng seed (WER clean-test/GS2, chi phí), C quy tắc chấm + hiệu
  đính, D giải mã (lưới dò val_unseen, GS2 dò dev, cặp GS2 theo 3 cấu hình, ngữ cảnh ii/iii/iv), E hiệu quả (điều kiện đo,
  độ trễ/VRAM theo độ dài, 12 cặp ngưỡng), F kiểm tra cài đặt 3.6 + Hình F.1 (`fig_a`), G cài đặt + cấu trúc đĩa (Mẫu 5:
  SETUP có sơ đồ triển khai). Mọi số chép từ tệp kết quả, ghi nguồn dưới bảng.
- `danh_muc_tai_lieu_tham_khao.md`: 36 mục đúng các khoá đang trích, thứ tự từ điển, định dạng Mẫu 5; tra arXiv cho Alabi2026,
  bài VietSuperSpeech (Do và cs., arXiv:2603.01894: tóm tắt 52.023 cặp / 267,39 giờ, không báo WER), đọc trang đầu PDF
  Mamba-3, Zevallos, Zhang, Jiang. Số trang chỉ ghi khi chắc; 13 mục chưa có PDF.
- `danh_muc_ky_hieu.md`: ~30 ký hiệu, 27 chữ viết tắt. Sửa trùng ký hiệu: hạng thấp $R \to R_\Delta$ (1.19) vì $R(\cdot)$ là phép đảo (2.2).
- Ch3 3.6.1 thêm: M3 ở 10 ms tính trên 128/512 kênh chọn ngẫu nhiên (seed 42) — trước đó văn chưa khai.

### 2026-10-29 (tiếp) — slide bảo vệ cuối
- Deck cũ 20/10 dựng lại trên cùng link theo sườn chốt 27/10: bài toán → hai mô hình chuỗi → thiết kế → độ chính xác → chi
  phí → audio dài (mới) → bên trong encoder (mới) → nhãn → ngoài kênh → đánh đổi → ứng dụng (mới) → đóng góp (mới, ba
  điểm mới) → kết luận (viết lại) → demo; dự phòng: CI từng cặp, chi phí huấn luyện, ví dụ, giới hạn. Sửa các lỗi ghi ở TODO
  (#17 "không phân biệt được cả ngoài kênh", #16 "audio dài chưa đo", #8 PE 4 điểm, #5 tiêu đề, #6 fp32 + ký hiệu s/u, #11
  "phù hợp" + 3–4,5 lần, #10 "ngang Parakeet"), "khung" → "token", 21–22%, CI cho 1,2 và 8,4 điểm. 4 hình tải lên deck.

### 2026-10-31 — đọc bản thẩm định theo biểu mẫu, kiểm và lập phương án
- Bản thẩm định `docs/notes/review/phan_tich_kltn_theo_bieu_mau_2026-10-31.md`: chấm thử ~58–65/100 nếu nộp ngay, điểm mất
  nằm ở hồ sơ, quyển Word, hình/demo, làm chủ phản biện; khuyên dừng GPU (khớp CLAUDE.md).
- AI kiểm từng nhận định kiểm được (chi tiết ở TODO khối ▶ 31/10): phần lớn đúng; tên trường mới xác nhận trên web Khoa;
  các chi tiết trong PDF thông báo (lịch, CD, email, lưu chiểu) chưa kiểm được; vài điểm đã cũ (slide, 11 câu).
- Phương án: AI làm 0 GPU tuần 02–08/11 (bản gặp thầy, demo, hình, danh mục, TLTK, số từ ngoại, sơ đồ triển khai, cam
  đoan + abstract), tuần 09–15/11 dựng Word bằng pandoc; người dùng quyết người hiệu đính thứ hai và 11 câu trùng; gặp thầy.

### 2026-10-31 (tiếp) — thực hiện phương án sau thẩm định
- **Người dùng chốt:** 11 câu trùng nội dung không khai, không loại (câu mở đầu chương trình của các MC khác nhau, câu hỏi
  nhắc lại; ghi ở `data_audit_2026-10-19.md`); tên trường "Trường Đại học Công nghệ Kỹ thuật" (TP.HCM); UML thuộc ngành
  Phần mềm ứng dụng, đề tài không làm ứng dụng nên bỏ cả sơ đồ triển khai; mốc nộp trường chưa có, mục tiêu bản chính thức
  trước 20/11 (vẫn sửa được sau phản biện).
- **Demo:** Tab câu ngắn dùng (iv) như Tab podcast, b đọc từ `grid_iv.json` (`app.py` `title_bonus`); 25/25 đầu ra trùng
  `longform.Decoder`, b = 2 ở cả hai. HTML nghe–đọc dùng dấu phẩy thập phân.
- **Hình:** 4.1 vẽ lại (bỏ P1–P3, chữ nháp; b đọc từ grid); 3.5, 3.6, 4.2 theo bảng màu, phông, tên của 3.2–3.4, điều kiện
  đo chuyển xuống tên hình; 4.3 chụp lại; slide thay ba ảnh (bản 17).
- **Danh mục:** ký hiệu theo bảng chữ cái, bỏ AMP, DDP, SRT, ZOH. TLTK: nơi, tháng/năm, trang theo Crossref/PMLR/MLSys; bốn
  tiền ấn phẩm đổi sang bản đăng chính thức; đủ 36/36 PDF (11 bài arXiv; [25] bản LDC; [26] bản in thẻ mô hình).
- **Sửa theo nguồn gốc:** [26] tạo 15/01/2026 (API Hugging Face) nên năm 2025 → 1/2026, khoá `NVIDIA2025` → `NVIDIA2026`;
  thẻ xếp GigaSpeech 2 vào tập kiểm thử mù → thêm một câu ở 3.1.4 (PhoWhisper có 586 giờ dữ liệu riêng, chưa kiểm được).
  [25] quy tắc gốc là "bỏ từ đệm của tham chiếu không tính lỗi", không phải bỏ hai phía → câu 3.1.3 sửa thành "dựa trên".
- **Ch3 3.3.4:** thay câu "chưa đo riêng phần đóng góp của từ ngoại" bằng số đo: trên từ Việt hai mô hình dùng trực tiếp kém
  hơn một chút ngoài kênh (Parakeet 8,8% → 10,0%, PhoWhisper 10,1% → 10,6%); từ ngoại GS2 ít hơn (2,0% so với 3,1% số từ)
  và bị nhận sai ít hơn.
- **Mới:** Lời cam đoan mẫu (`ket_luan/loi_cam_doan.md`, người dùng điền phạm vi dùng AI); Abstract tiếng Anh (cuối
  `ket_luan/tom_tat.md`); bản gặp thầy `docs/notes/de_cuong_gvhd/bao_cao_gap_thay_2026-10-31.md` (4 câu hỏi: tên đề tài,
  đề cương nào ký, rubric, lịch gặp; có đính chính số 17/10); đề cương cập nhật theo Mẫu 4 và bốn chương
  `docs/de_cuong/de_cuong_cap_nhat_2026-10-31.md` (bản 16/10 giữ làm lưu trữ).
- **Phiên sau:** người dùng sửa giọng bản gặp thầy và đề cương, gửi thầy; AI dựng quyển Word Mẫu 5 bằng pandoc (tuần
  09–15/11). Còn treo: người hiệu đính thứ hai (~30 câu). Chưa commit.

### 2026-10-31 (cuối) — dừng giữa chừng việc dựng quyển Word
- Người dùng dừng phiên khi AI vừa kiểm xong công cụ, **chưa viết script**. Đã kiểm: Word 16 qua COM, PyMuPDF, pandoc
  3.8.2.1; pandoc bỏ `\tag` (texmath) nên số công thức phải tự đặt; công thức hiển thị nằm được trong ô bảng; trường
  `TOC \h \z \t "TenHinh,1"` cho danh mục hình đúng trên máy này (dấu phân cách danh sách là dấu phẩy).
- Kế hoạch `scripts/build_thesis_docx.py`: ghép md theo thứ tự Mẫu 5 (bìa chính, bìa phụ → phiếu nhận xét GVHD, GVPB →
  lời cam đoan → lời cám ơn [người dùng viết] → trang đề cương có chữ ký [bản photo] → mục lục → danh mục hình, bảng, ký
  hiệu → tóm tắt, abstract → Mở đầu … Kết luận → TLTK → Phụ lục). Tiền xử lý: khoá → `[n]` (nhiều khoá thành `[a], [b]`
  tăng dần; giữ ", mục 3.3"), tên bảng/hình và chú thích bảng thành kiểu đoạn riêng, công thức có nhãn → bảng 2 cột không
  viền, đường dẫn hình tuyệt đối + độ rộng theo tỉ lệ ảnh, chỗ treo `[GVHD…]`/`[người dùng điền]` tô vàng, bỏ phần sau
  `---` của TLTK, đổi `<p align="right">` của lời cam đoan. Mẫu định dạng dựng bằng python-docx (Times 13, 1,5 dòng, lề
  2/2/3/2, cỡ theo bảng Mẫu 5; ô bảng 12 đơn; không dùng chung kiểu "Compact" của pandoc cho bảng và danh sách). Hậu xử
  lý: ba section (bìa không số + viền trang; tiền văn i, ii…; thân văn từ 1), bảng có viền, hàng tiêu đề đậm; Word COM cập
  nhật trường, lưu, xuất PDF; PyMuPDF chụp vài trang để soát; đếm trang thân văn (Mẫu 5: 50–100).
- Cần người dùng khi dựng: `docs/khoa_luan/bia.json` (họ tên, MSSV, GVHD, khoá; thư mục gitignore); logo; dòng "KHÓA LUẬN
  TỐT NGHIỆP KỸ SƯ CNTT" của mẫu có đổi cho ngành Trí tuệ Nhân tạo không; vị trí Lời cam đoan (Mẫu 5 không ghi).
- **Phiên sau bắt đầu từ:** viết script theo kế hoạch trên. Chưa commit.

### 2026-11-02 — bản Word nháp; slide dựng lại theo kịch bản; phòng tập MC + biên tập viên
- **Word nháp:** `scripts/build_thesis_docx.py` (pandoc → python-docx → Word COM) → `docs/khoa_luan/build/` (docx + PDF).
  92 trang; thân văn (Mở đầu…Kết luận) 59 trang (Mẫu 5: 50–100); Ch3 21 trang, gấp đôi các chương khác. Công thức có nhãn
  thành bảng 2 cột (34 công thức); mục lục, danh mục hình/bảng là trường Word; tiền văn số La Mã. Chưa có bìa thật, phiếu
  nhận xét, lời cám ơn (trang giữ chỗ); cỡ chữ đặt tay, chưa đối chiếu từng mục với bảng Mẫu 5.
- **Slide:** người dùng thấy deck cũ "khá chán", không đánh giá được kiến trúc. Chẩn đoán: quá giờ (~16:50 theo ghi chú),
  một khuôn cho mọi slide, nhiều số mỗi slide, không có bản đồ, hình in đặt thẳng lên slide. Kịch bản 14 slide (người
  dùng duyệt): một câu hỏi → bốn trạm → một sản phẩm; luật mỗi slide: tiêu đề là câu khẳng định, bằng chứng bằng hình, dải
  "Nghĩa là" (cách khẳng định–bằng chứng, Garner & Alley 2013, IJEE 29(6)). Ghi đè deck cùng link (phiên bản 18); biểu đồ
  vẽ lại bằng SVG từ `reports/results` (độ trễ, ΔWER audio dài, M3) và từ Bảng 3.2/3.3/3.6/3.7; soát bằng ảnh chụp Edge
  không giao diện. Sửa theo quyển: chồng Mamba thuần của Zhang 2024 kém xa Transformer (không phải Conformer).
- **Phòng tập** (artifact riêng): MC = lời nói mẫu (xưng "em"), biên tập viên = nói riêng với người tập; nguồn
  `docs/khoa_luan/slide/kich_ban.md`, dựng bằng `build_slides.py` cùng mẫu `phong_tap_template.html`. Ước nói 13:41 ở 145
  tiếng/phút. Giọng đọc qua Web Speech; máy này chỉ có giọng Anh cài sẵn, Edge có 2 giọng Việt trực tuyến.
- **Phiên sau bắt đầu từ:** người dùng xem deck + tập; sửa lời MC bằng giọng mình rồi dựng lại; hoàn thiện quyển Word
  (bìa từ `bia.json`, soát định dạng Mẫu 5). Chưa commit.

### 2026-11-03 — xử lý bản rà hành văn 01/11; chốt thuật ngữ không dịch tràn
- **Kiểm bản rà** `docs/notes/review/phan_tich_hanh_van_2026-11-01.md` với bản thảo (sửa lần cuối 31/10, số dòng còn khớp):
  phần lớn nhận định đúng. Sai: đếm "song" 20 lần (lẫn thuật ngữ "song song"; liên từ thật 8 lần, Ch1 và Phụ lục 0), ước
  76–82 trang (bản Word 02/11: thân văn 59 trang). Mẫu sửa 1 bỏ câu "không phải hai bằng chứng độc lập" và nhồi kiểm định F
  vào câu nghị luận; Mẫu 3 thêm nhận định "tốc độ Mamba tối ưu" chưa đo. Lỗi nặng nhất review bắt đúng: Mở đầu/Ch4 viết
  "kém đi, ở mức không phân biệt được" dễ hiểu thành không kém đi (thật ra mọi CI ΔWER khác 0; chỉ hiệu giữa hai bên chứa 0).
- **Người dùng chốt:** sửa phần review đúng, còn lại có lợi thì chỉnh; **không lạm dụng dịch thuật ngữ** ("attention" thay
  "tự chú ý"). AI áp: 51 sửa cụ thể (script khớp chính xác từng chuỗi, sao lưu ở scratchpad phiên) + lượt thuật ngữ
  (attention 67 chỗ, beam search, tokenizer, ablation, shallow fusion); đoạn lối B + "Đồng ý là… Dẫu vậy…" chuyển từ 3.3.2
  sang 4.1.1, 3.3.2 thành hỏi–đáp; Hình 4.1 vẽ lại. Giữ: "attention ẩn", "beam + LM", `val_unseen` (tên tập Bảng 3.1),
  "giải mã tham lam", "lấy mẫu xuống", ví dụ 3.5.1 trong văn (chốt 29/10).
- **Phiên sau bắt đầu từ:** người dùng đọc đoạn 4.1.1 mới và các câu đáp mới (3.3.2, 3.4.4, 3.5.2); đổi "tự chú ý" trong
  `slide/kich_ban.md` khi dựng lại deck. Chưa commit.

### 2026-11-03 (tiếp) — thuật ngữ lượt hai; dựng quyển theo Mẫu 5
- **Người dùng:** "giải mã tham lam", "lấy mẫu xuống" cũng đổi sang thuật ngữ; "dùng thêm tài của bạn để đạt quyển chính
  thức trong hôm nay". AI áp: greedy decoding, subsampling (văn, bảng, Hình 2.1, 3.5); câu dẫn cho 14 bảng phụ lục (luật
  mọi bảng được nhắc trong văn); ba câu vấp ở Ch3 ("chạy được được tìm", hai chỗ "đến từ từ ngoại"); dấu thanh vần mở
  thống nhất kiểu cũ (chỉ "khóa luận" lệch, 33 chỗ). Chữ bìa giữ nguyên Mẫu 5.
- **Kiểm tự động** (script ở scratchpad phiên): mọi tham chiếu hình/bảng/công thức/mục tồn tại và được nhắc trước khi
  xuất hiện; 36 TLTK liên tục, không khoá thiếu; PDF 93 trang không tràn lề (độ "vượt" 1,1 mm đều nhau là dấu cách cuối
  dòng căn đều, không phải tràn).
- **Build** (`scripts/build_thesis_docx.py`) đối chiếu bảng cỡ chữ trong `Mau-5-TrinhBay-KLTN.docx`: sửa tên hình/bảng
  12 → 11, chú thích bảng 12 thường → 10 nghiêng giữa (nhận đoạn in nghiêng ngay sau bảng), Heading 3 bỏ nghiêng, TLTK
  11 trái thụt treo, bảng căn giữa; bảng phụ lục vào danh mục bảng. Bìa chính + bìa phụ theo bảng 1 của Mẫu 5 (section
  riêng, không số trang), hai phiếu nhận xét theo Mẫu 6. Bảng tự dựng phải ghi rõ `tblLook` tắt, nếu không Word gán lại
  kiểu "Table" của pandoc (kẻ đường dưới hàng đầu, căn giữa dọc). Thông tin cá nhân ở `docs/khoa_luan/bia.json`
  (gitignore); thiếu thì tô vàng và in danh sách cuối lần chạy. Thân văn 59 trang, tổng 93.
- **Phiên sau bắt đầu từ:** người dùng điền `bia.json` + logo, viết phạm vi AI (Lời cam đoan), câu cám ơn riêng, liên hệ
  Phụ lục G, scan đề cương; GVHD chốt tên đề tài, Mở đầu mục 8, dòng loại khoá luận. Rồi chạy lại build là ra bản in.
  Chưa commit.

### 2026-11-03 (cuối) — gỡ chú thích lặp
- **Người dùng:** "Encoder (bộ mã hoá)…" và "…đầu ra của bộ mã hoá (encoder)" lặp; rà để bài sạch. Nguyên nhân chính do AI
  sáng 03/11 thêm chú thích lần đầu vào Tóm tắt, Mở đầu mà không xoá chú thích sẵn có ở Ch1.
- **Đã làm:** quét theo khái niệm (không theo chữ): encoder ×3, self-attention "(gọi tắt…)" ×3, ASR/CTC/WER ×2, MHSA ×2,
  RTF ×2, tên Conformer PE ×2 → còn một lần mỗi khái niệm (chữ viết tắt đầy đủ ở Mở đầu; encoder/attention không kèm bản
  dịch). Tóm tắt viết lại câu mở và câu hỏi (trước đó trùng Mở đầu 0,90). Phụ lục C chỉ giữ Bảng C.1 và quy tắc nhỏ, bỏ
  phần chép lại mục 3.1.3 (hiệu đính, chuẩn hoá, dấu thanh, kiểm 107 câu). Sót từ lượt thuật ngữ do ngắt dòng/chữ hoa
  ("TỰ CHÚ Ý", "Tự chú / ý", "lấy / mẫu xuống", "bộ tách / token", "Điểm lưu mô hình") đã sửa; quét lại bằng văn bản đã
  gộp khoảng trắng, không phân biệt hoa thường.
- Build tự ghi tên khác khi `KhoaLuan_nhap.docx` đang mở trong Word (bản mới: `build/KhoaLuan_nhap_1346.*`, 92 trang, thân
  văn 59, còn 9 chỗ chờ điền). Luật "chú thích một lần" ghi ở `van-phong-khoa-luan` mục 3. Chưa commit.
- (tiếp) Người dùng vẫn thấy "(gọi tắt là attention)" ≥ 2 lần: do đang mở `KhoaLuan_nhap.docx` dựng 13:30 (trước khi sửa;
  nguồn và bản dựng mới đều 0). Rà thêm toàn bộ cụm "X (chú thích)": bỏ "(S6)" ở Mở đầu, tiêu đề 1.3.2 và Bảng 2.2 (giữ
  "(selective SSM, S6)" ở câu định nghĩa); bỏ câu "(seed 42)" chép lại ở Phụ lục F; Danh mục chữ viết tắt đổi sang bảng ba
  cột (Viết tắt · Tiếng Anh · Nghĩa), bỏ cách dịch tràn CTC. Quét trên tệp Word đã dựng: 0 chú thích thuật ngữ lặp (phần
  còn ×2 là tên hình/bảng hiện lại ở danh mục, đơn vị cột bảng, số liệu). Bản dựng: `build/KhoaLuan_nhap.*`, 92 trang.

### 2026-11-03 (tối) — đồng bộ slide với quyển; làm lại slide Kết luận
- **Người dùng:** đồng bộ slide; kết luận "e là chưa đạt". Chẩn đoán: kết luận cũ chỉ kể lại bốn trạm, không trả lời
  thẳng câu hỏi ba vế ở slide bìa, không có ý mang về (đề xuất), đóng góp 3 nói mạnh hơn quyển ("theo độ phân giải").
- **Đã làm** (`slide/kich_ban.md`, `slide/build_slides.py`, cả hai gitignore, sao lưu ở scratchpad phiên): thuật ngữ khớp
  quyển ở 14 slide chính + 3 slide dự phòng; Kết luận mới: tiêu đề "Thay attention bằng Mamba: độ chính xác không phân
  biệt được, đổi lại chạy được audio dài", trạm Chính xác kèm dải CI 40 ms (−0,86 đến +1,26, Bảng 3.3), đóng góp 3 "thứ
  hạng đổi theo cấu hình", dải "Đề xuất" lấy từ Kết luận mục 2 / Bảng 4.1, chân trang phạm vi + bước tiếp (mục 4.4); lời MC
  169 tiếng mở bằng "Quay lại câu hỏi ban đầu". Đánh đổi: lời nói bỏ "nhanh hơn 3–5 lần" (quyển không có, Parakeet đo fp32),
  thẻ slide ghi điều kiện. Bìa đọc `bia.json`. Soát bằng ảnh chụp Edge không giao diện: vừa khung 1920×1080.
- **Đăng:** deck bản 21 (https://claude.ai/artifact/XTrMQr4CvYq1WDVwDYUmcQ), phòng tập bản 2
  (https://claude.ai/artifact/L64vHF56JxarhFQovnwFic). Ước nói 13:42.
- **Phiên sau:** người dùng sửa lời MC Kết luận bằng giọng mình, quyết câu seed 42, điền ngày bảo vệ. Chưa commit.

### 2026-11-03 (đóng phiên)
- **Trong ngày:** xử lý bản rà hành văn 01/11 (sửa phần đúng, bác phần sai có lý do); chốt thuật ngữ không dịch tràn
  (attention, beam search, greedy decoding, subsampling, tokenizer…); mỗi khái niệm chú thích một lần, danh mục chữ viết
  tắt ba cột; dấu thanh thống nhất kiểu cũ; build Word theo Mẫu 5 (cỡ chữ, bìa, phiếu nhận xét, `bia.json`); slide và
  phòng tập đồng bộ, Kết luận làm lại. Quyển `build/KhoaLuan_nhap.*` 92 trang, thân văn 59, còn 9 chỗ tô vàng.
- **Luật mới đã ghi:** `van-phong-khoa-luan` mục 3 (thuật ngữ, chú thích một lần, danh mục ba cột, kiểm trên tệp Word),
  5b (tên tập là tên riêng, dấu thanh); `but-phap` mục 8 và nhật ký mục 9 (ba dòng 03/11).
- **Tệp ngoài git đã đổi** (sao lưu trong scratchpad phiên): bản thảo `docs/khoa_luan/**`, `bia.json`,
  `ket_luan/loi_cam_on.md`, `slide/kich_ban.md`, `slide/build_slides.py`. **Tệp tracked đã đổi:** `scripts/build_thesis_docx.py`
  (mới), `scripts/fig_kien_truc.py`, `fig_audio_dai.py`, `fig_forest_cleantest.py`, `fig_san_pham_quy_trinh.py`, các hình
  `reports/figures/{kien_truc,audio_dai,san_pham}`, `.claude/skills/van-phong-khoa-luan/SKILL.md`, `TODO.md`, `Plan.md`.
- **Phiên sau bắt đầu từ:** khối "Còn mở" đầu `TODO.md` ▶ 03/11. Chưa commit (người dùng chưa yêu cầu).

### 2026-11-12 — ghi lại buổi gặp GVHD 07/11
- **Đã làm:** biên bản `docs/notes/trao_doi/gap_thay_2026-11-07.md` (local, không commit), đối chiếu từng ý với quyển.
  Thầy: Bảng 3.2 dễ bị đọc như so theo cột (cột beam + LM chỉ có ở 40 ms); Hình 3.1 panel 10 ms một seed "chỉ là một
  số"; gợi ý LLM sửa từ đánh đỏ trong demo; bố cục tự tìm mẫu; nhìn chung "làm cũng nhiều, được rồi". Phát hiện: câu trả
  lời tại buổi gặp về Parakeet (40 ms, encoder–decoder) sai so với Ch2 (80 ms, CTC).
- **Chốt:** chưa chốt gì; ba quyết định A/B/C chờ người dùng (`TODO.md` ▶ 12/11).
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ 12/11.

### 2026-11-12 (tối) — seed 43/44 cấu hình 10 ms
- **Người dùng chốt:** thêm seed 43, 44 cho B1, ConExtBiMamba, Conformer PE ở 10 ms (40 ms giữ nguyên; không chạy Conformer
  không PE) — mở lại quyết định 16/10 và đóng băng GPU 25/10, lý do: góp ý GVHD 07/11 về Hình 3.1. Hướng C (Gemini sửa từ
  đỏ, làm đẹp giao diện demo) chốt làm, để phiên sau. `docs/notes/trao_doi/` vào `.gitignore`.
- **Đã làm:** `launch.py` thêm `--from_scratch` (bỏ rẽ nhánh v1) và ghim image (`PINNED_IMAGE`; image mặc định 12/11 lên
  cu130 làm hỏng wheel mamba). Kiểm 2 lượt trên 5 tài khoản (A–E) → đạt. Quy tắc chấm chốt trước:
  `docs/notes/ket_qua/seed_10ms_quy_tac_2026-11-12.md`. Đẩy 6 run phiên 1 lúc 22:18 (A B1 s43, B B1 s44, C/D Conformer PE
  s43/s44, E ConExt s43+s44).
- **Phiên sau bắt đầu từ:** kiểm output phiên 1 (~08:00 13/11), hỏi người dùng rồi đẩy phiên 2; `TODO.md` ▶ 12/11.

### 2026-11-13 (sáng) — phiên 1 seed 10 ms xong, đẩy phiên 2
- **Đã làm:** phiên 1 cả 6 run đạt (rc 0, 0 step loss không hữu hạn; B1 14–15 ep, Conformer PE 16–17, ConExt 24–25; tốc độ
  khớp seed 42: 0,67–0,70 / 0,58 / 0,42 s/bước). Người dùng duyệt "tiếp tục đẩy" → phiên 2 đẩy 07:16–07:17, cả 6 đã cấp
  máy. Output nhỏ ở `reports/results/seed_10ms_2026-11-12/` (đã xoá 222 file `eval_val_epoch*.jsonl` ~600 MB tải nhầm —
  không gitignore). Đã thấy WER val epoch tốt nhất giữa run trong `session_summary` (sau khi chốt quy tắc; không dùng).
- **Chưa commit:** `scripts/kaggle/train_full/launch.py` (`--from_scratch`, `PINNED_IMAGE`), `.gitignore`, file quy tắc.
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ 12/11, mục "PHIÊN SAU BẮT ĐẦU TỪ ĐÂY".

### 2026-11-14 — seed 10 ms: train xong, chấm xong
- **Đã làm:** phiên 3 A–D đạt → 6/6 run 38 epoch. `collect_seeds_10ms.py` (mới) dựng dataset A; `eval_gs2` thêm chế độ
  `10ms_seeds` + `launch_gs2.py` ghim image; `score_clean_test.py` / `score_gs2.py` thêm cột seed 10 ms + bootstrap hai tầng,
  ghi thư mục mới (cột cũ trùng tuyệt đối bản 16/10 và 19/10).
- **Kết quả:** `docs/notes/ket_qua/seed_10ms_ket_qua_2026-11-14.md` — 3 cặp 10 ms giữ nguyên kết luận (B1 tốt hơn ConExt và
  Conformer PE, 9/9 cặp seed; ConExt − Conformer PE không phân biệt được). Conformer PE sd 2,06 (seed 43 yếu ở mọi tập).
- **Phiên sau bắt đầu từ:** người dùng duyệt hướng sửa quyển (`TODO.md` ▶ 12/11). Chưa commit.

### 2026-11-14 (chiều) — viết lại quyển theo kết quả 3 seed 10 ms
- **Người dùng:** "Tiến hành sửa và viết lại quyển".
- **Đã làm:** mọi chỗ dùng số 10 ms một seed đổi sang trung bình ± sd 3 seed và bootstrap hai tầng (Ch3, Ch4, Mở đầu, Tóm
  tắt, Kết luận, Phụ lục, hỏi đáp); hạn chế "10 ms một seed" bỏ, "bốn khác biệt" còn hai (độ dài chuỗi, subsampling) vì seed
  43/44 đi từ đầu mà thứ hạng giữ; thêm nhận xét Conformer PE dao động seed lớn ở cả hai cấu hình (F 10 ms p 0,02–0,03, chọn
  sau khi thấy số → quan sát). Hình 3.1 bỏ dòng ablation (một seed, khác kiểu CI; vẫn ở Bảng 3.3). Phân rã lỗi 10 ms tb 3
  seed (`error_breakdown.py` thư mục mới). Build Word lại.
- **Phiên sau bắt đầu từ:** người dùng đọc–sửa đoạn AI viết; sửa slide/kịch bản; việc C (Gemini). Chưa commit.

### 2026-11-14 (đóng phiên) — đối chiếu review Fable/Argon, commit
- Đối chiếu quyển với `review_fable_2026-10-15.md` (+ scorecard) và `Argon_feedback.md`: mọi đe doạ #1–#11 đã xử lý hoặc
  khai; sửa thêm 3.1.3 (Spearman 107/203 câu: 28 lần chấm, 0,99). Người dùng: đủ, không thêm ba câu đề xuất. Lệch review
  có chủ đích giữ nguyên (không khai thứ tự quyết định/sự cố 13/10; không gõ mù).
- **Phiên sau bắt đầu từ:** rà quyển từ trên xuống và đóng gói (`TODO.md` ▶ đầu file).

### 2026-11-25 — cập nhật tình hình (0 GPU, không commit)
- **Đã làm:** đối chiếu TODO/Plan/quyển với repo: 15–25/11 không có thay đổi nào sau commit `ecd74d3`. Viết lại mục 3
  (trạng thái 25/11) và mục 5 (mốc 20/11 đã qua; ⛔ GVHD tên đề tài, Mở đầu mục 8; ⛔ người dùng Bảng 3.2, việc C).
  `TODO.md`: tick câu Parakeet 80 ms (đã có trong `hoi_dap_bao_ve.md`), Hình 3.1 hai panel (vẽ 14/11); `google-genai`
  đã cài bản 3.3.0.
- **Chốt:** không chốt gì.
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ đầu file.

### 2026-11-25 (tiếp) — phương án chốt nội dung + mục lục trong 2 ngày
- **Người dùng:** mục tiêu sửa và chốt nội dung + mục lục trong 2 ngày, chưa đóng quyển; Word chỉ ở bản nội dung đã chốt;
  khảo sát, không muốn viết lê thê; yêu cầu phản biện quan điểm "không có tính mới".
- **Đã làm:** đọc lại toàn văn bản ghép 14/11 + Mẫu 2, Mẫu 5; viết `docs/khoa_luan/phuong_an_chot_noi_dung_2026-11-25.md`
  (phản biện, 5 nguyên tắc, mục lục, bảng từng mục ≈ −1.000 chữ, Q1–Q4, lịch). Phát hiện: Mẫu 5 yêu cầu nội dung ≥ 50
  trang và Kết luận phải có "đóng góp mới"; rubric Mẫu 2 không có tiêu chí tính mới riêng; hai trích dẫn nhiều khoá chưa
  đổi số; bản Word 14/11 chậm hơn `ch3.md`.
- **Chốt:** chưa; chờ Q1–Q4.
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ đầu file (MỤC TIÊU 25–27/11).

### 2026-11-25 (tiếp) — gọt nội dung theo Q1–Q4
- **Người dùng chốt:** Q1 tách Bảng 3.2 thành hai bảng; Q2 (i) Gemini là tính năng demo, quyển 2–3 câu không số; Q3 Word chỉ
  dựng một lần ở bản chốt; Q4 ba đóng góp mới.
- **Đã làm:** sửa md nguồn Mở đầu, Ch2, Ch3, Ch4, Kết luận, Phụ lục A/B (danh sách: `docs/khoa_luan/phuong_an_chot_noi_dung_2026-11-25.md`
  mục 7); Bảng 3.4 mới, bảng cũ 3.4–3.7 → 3.5–3.8; `build_thesis_docx.py` sửa tách khoá `[A; B]`, thêm `--out`. Dựng thử
  ra scratchpad: thân văn 59–60 trang (giảm 195 chữ, không đạt ước 55–56; nguyên nhân ghi ở mục 7).
- **Chốt:** chưa chốt nội dung; chờ người dùng đọc các đoạn đổi, quyết gọt vòng 2.
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ đầu file; code bước Gemini trước khi dựng Word chốt.

### 2026-11-25 (đóng phiên) — chưa chốt; văn phong và hành văn để phiên sau
- **Người dùng:** "chúng ta vẫn chưa chốt, văn phong và cách hành văn chưa chốt" → ghi lại để phiên sau làm.
- **Trạng thái:** nội dung đã gọt trên md nguồn theo Q1–Q4 (mục trước), chưa phải bản chốt; chưa dựng Word vào `build/`
  (chỉ dựng thử ở scratchpad). Còn treo: gọt vòng 2 hay giữ 59–60 trang, ba đổi tên mục tuỳ chọn, code bước Gemini.
  Chưa commit (thay đổi tracked: `TODO.md`, `Plan.md`, `scripts/build_thesis_docx.py`; còn lại trong `docs/khoa_luan/`
  đã gitignore).
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ "PHIÊN SAU BẮT ĐẦU TỪ ĐÂY": nạp hai skill văn phong, đọc danh sách đoạn đổi (mục 7
  phương án), hỏi người dùng cách chốt văn phong rồi mới sửa.

### 2026-11-27 — văn phong: nhập humanizer; tập hỏi đáp; sửa phát biểu và đóng góp
- **Đã làm:** đọc skill humanizer v4 (blader/humanizer, MIT), chuyển §1–§26 thành `but-phap` mục 7 (quy trình rà bốn
  bước, nhóm A–E; cụm tiếng Việt là suy luận), lưu bản gốc `~/.claude/skills/but-phap/references/humanizer_v4_en.md`;
  `van-phong-khoa-luan` Tự kiểm 3 gọi quy trình mới. Quét cả quyển: mức chữ đã sạch. Tập hỏi đáp (người dùng đóng vai
  giảng viên): 10 câu mới ngoài 24 câu của `hoi_dap_bao_ve.md`, trả lời 4 lượt; tra cứu chỗ Mamba được dùng (Nemotron-H,
  Granite 4.0, Waleffe 2024; ASR 2024–2026), chỉ đọc qua tóm tắt tìm kiếm, chưa đọc bài gốc.
- **Chốt (người dùng):** bốn luật văn phong theo đề xuất: bỏ khuôn "không phải… mà là…"; "hỏi rồi đáp" ≤ 1–2 lần/mục cấp
  2; "Đồng ý là…" chỉ với phản bác có thật; bỏ "hoàn toàn có thể". Đóng góp viết theo dạng "tính chất + cách hỏng".
- **Sửa md nguồn:** Kết luận mục 2 (ba đóng góp viết lại: bỏ "một seed đủ để đảo thứ hạng" vì là phương pháp, không
  phải phát hiện; "đổi theo độ phân giải token" → "đổi theo cấu hình" vì còn lẫn khối subsampling; thêm "nhãn một kênh
  dạy quy ước chép"; đóng góp 3 thành "chi phí tuyến tính không kéo theo tổng quát theo độ dài", đối chiếu Miyazaki);
  Mở đầu mục 7 (bỏ khuôn "không phải độ chính xác", thêm điều kiện "ở quy mô của đề tài"); chú thích "nhãn giả" chuyển
  về lần đầu ở Mở đầu mục 2, bỏ hai chú thích lặp ở Ch3; Ch3 bỏ hai "hỏi rồi đáp" (3.3.2, 3.4.1), "hoàn toàn mới" →
  "chưa xuất hiện trong tập huấn luyện". Ch4 4.1.2 giữ câu "khả năng chạy, không phải độ chính xác" làm nơi duy nhất.
- **Chưa làm / treo:** slide `kich_ban.md` và `hoi_dap_bao_ve.md` chưa theo đóng góp mới; câu "Conformer gốc dùng
  decoder LSTM/transducer" chưa kiểm trong [Gulati2020] nên chưa thêm vào 1.2.3; mô hình lai Mamba–attention chỉ có thể
  là một câu ở Hướng phát triển (không chạy thí nghiệm).
- **Phiên sau bắt đầu từ:** người dùng đọc Kết luận mục 2 mới và sửa bằng giọng mình (ghi `but-phap` mục 9); rồi đọc Ch3
  theo thứ tự đã đề xuất (Ch3 → Ch4 → Ch2 → Ch1 → Mở đầu/Kết luận), mỗi chương rà + soạn câu hỏi hội đồng.

### 2026-11-27 (tiếp) — rà bố cục toàn quyển; cài Vale
- **Đã làm:** đọc lại Mở đầu–Kết luận (chưa đọc Phụ lục); trả lời "giá trị trích dẫn" (mạnh nhất: bộ đánh giá
  VietSuperSpeech + số đo nhãn giả, rồi mới tới so sánh Mamba). Cài Vale 3.29.0 (`~/.local/bin/vale.exe`, checksum khớp
  release) + `.vale.ini`, `.vale/styles/VanMay/` (7 luật từ `but-phap` mục 7); skill khoá luận Tự kiểm 3 gọi Vale.
  Sửa theo phương án (b), giữ số mục: Mở đầu 1 (bỏ kể lại công bố), Mở đầu 5 (gộp đoạn phạm vi), Mở đầu 6 (đoạn
  tiếng Việt đưa lên trước "ba chỗ trống"); Ch2 2.1 (tokenizer, fp32 về đoạn 1), 2.2 mở, 2.6 đoạn cuối; Ch3 3.1.2 (192 câu
  → chú thích Bảng 3.1), giả định nhóm GS2 → 3.2.3, thủ tục seed 43/44 → 3.2.1, lời dẫn Hình 3.6 tách đoạn, bỏ "thực sự";
  Ch4 4.1.1 đoạn 1 gọn, 4.2 tách đoạn + bỏ khuôn "không nằm ở… mà ở", 4.3.3 tách đoạn + nhận đoạn tổng kết công cụ từ
  4.3.4, 4.4 bỏ câu tự mô tả; Kết luận 1 bỏ kể lại mục lục. Dựng thử Word ra scratchpad: thân văn 59 trang (không đổi;
  tổng chữ +33 vì đóng góp dài hơn).
- **Chưa làm:** B2 (đổi thứ tự 3.4.2/3.4.3, cần sửa tham chiếu) chưa làm theo phương án (b); slide, `hoi_dap_bao_ve.md`
  chưa cập nhật; Vale và `.vale/` chưa commit.
- **(tiếp) Giọng văn:** người dùng hỏi bút pháp còn không. Đếm nét riêng theo chương: Ch2–Ch4 còn đủ; lượt rà bố cục đã
  gỡ nhầm "Chưa kể…" (Mở đầu 5) và "sòng phẳng" (2.6) → khôi phục; 4.1.2 thay khuôn "không phải độ chính xác" bằng
  "ngỡ… hoá ra…". `but-phap` mục 7 thêm luật không gỡ nét riêng khi rà, mục 9 ghi bài học. **Phiên sau:** người dùng đọc
  từng chương (Ch3 → Ch4 → Ch2 → Ch1 → Mở đầu/Kết luận).
- **(tiếp) Thuật ngữ lượt hai:** 47 phép thay có kiểm số khớp (script scratchpad `fix_terms.py`). Sang tiếng Anh: LayerNorm,
  BatchNorm, GLU, depthwise/pointwise, zero-order hold, pre-norm, mixed precision, warmup–stable–decay (bỏ "WSD"), bước
  warmup. Thống nhất: "kết nối tắt" (bỏ "nhánh tắt", "nối tắt"), "hệ giải mã" (bỏ "bộ giải mã", tránh lẫn decoder). Dời
  chú thích về lần đầu ở Mở đầu: SSM, LM, token resolution, pre-training, hidden attention; bỏ chú thích lặp ở Ch1–Ch3
  (kể cả "(LN, …)", "(front-end)", "(log-mel spectrogram)", "Conformer PE, tức…"). Mỗi chú thích tiếng Anh giờ xuất hiện
  đúng một lần. Thêm Vale `ThuatNgu.yml`. Slide, `hoi_dap_bao_ve.md`, file nháp `ch1_A/B`, `nguon_*` chưa đổi.
- **(tiếp) Rà Ch3 What/How/Where** (`docs/khoa_luan/ra_soat_ch3_2026-11-27.md`, 18 nhận định đối chiếu file kết quả).
  Sửa: seed 42 ở 40 ms đạt tiêu chí "tốt hơn" (thêm CI, 3.3.2); 3.4.4 nêu độ nhạy thấp (7 video), ước lượng cùng chiều
  Miyazaki → đóng góp 3 bỏ "khác với Miyazaki"; M3 Conformer "2–3 s mọi lớp" → "trên 1 s mọi lớp, tb 2,7–2,9 s"; "một,
  hai âm tiết" thêm căn cứ tốc độ nói; chú thích Bảng 3.8 (L3, L4 tính với 10 ms seed 42). Lan sang Tóm tắt, Mở đầu 7,
  3.7, Kết luận 1–2, Ch4 4.1.2. Tính lại Parakeet từ Việt +0,53 [+0,35; +0,69] khớp, lưu `reports/results/recheck_2026-11-27/`.
  Còn treo: 561/562 chỉ có trong ghi chú; Spearman 0,96 (3.3.4) chưa đối chiếu; cột 29/0 video chưa đếm lại.
- **(tiếp) Ch3 xong lượt rà:** kiểm lại 561/562 từ cache HF (`reports/results/recheck_2026-11-27/validation_trung_video_train.json`),
  Spearman 0,964, cột video Bảng 3.3 (7/7 khớp); 3.6.2 thêm giới hạn ranh giới lấy từ căn chỉnh greedy của chính mô hình.
  B2 (đổi thứ tự 3.4.2/3.4.3) vẫn chưa làm. **Phiên sau:** người dùng đọc Ch3 với biên bản rà bên cạnh; rồi Ch4.
- **(tiếp) Rà Ch4 What/How/Where** (`docs/khoa_luan/ra_soat_ch4_2026-11-27.md`, 21 nhận định). Sửa: 4.1.1 lập luận một
  seed dựa trên seed 42 đạt tiêu chí rồi mất (bỏ "theo suy luận"); 4.1.2 audio dài cùng chiều Miyazaki, chưa đủ nhạy; 4.2
  LM ngoài kênh có điều kiện (học văn bản kênh đích, dò dev); 4.3.3 38% (không 40%); 4.4 thêm ranh giới tự đặt và 7 video.
  **Phát hiện:** bước Gemini 4.3.4 chưa có mã → gắn [CHỜ CODE], ⛔ trong TODO. Trích dẫn BenKish/Alabi/Laptev/Jung/Le chưa đọc PDF.

### 2026-11-27 (đóng phiên)
- **Đã làm trong phiên:** nhập humanizer vào `but-phap` mục 7 + 4 luật giọng; tập hỏi đáp bảo vệ; tra cứu Mamba trong ngành;
  viết lại đóng góp (Kết luận mục 2); rà bố cục toàn quyển (phương án b); khôi phục nét riêng bị gỡ; thuật ngữ lượt hai
  (47 chỗ, mỗi chú thích một lần); cài Vale + 8 luật `.vale/styles/VanMay/`; rà Ch3 (18 nhận định) và Ch4 (21 nhận định)
  bằng What/How/Where, đối chiếu file kết quả, lưu `reports/results/recheck_2026-11-27/`.
- **Chốt:** đóng góp theo dạng tính chất + cách hỏng; 4 luật giọng 27/11; tiêu chí dịch thuật ngữ; Ch3, Ch4 qua lượt rà số liệu.
- **Chưa commit** (tracked đổi: `Plan.md`, `TODO.md`, `scripts/build_thesis_docx.py`; mới: `.vale.ini`, `.vale/`,
  `reports/results/recheck_2026-11-27/`).
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ đầu file — tổng thể rồi đọc chốt Ch3 cùng người dùng.

### 2026-11-27 (chiều, phiên mới)
- **Rà toàn quyển song song** (2 tác tử + luồng chính) sau khi người dùng viết lại các chương: `docs/khoa_luan/ra_soat_toan_quyen_2026-11-27.md`.
  Người dùng tự sửa 7 lỗi nặng (Kết luận "thay ngang", Ch3 "thứ hạng không đổi" khi có LM, "tỉ lệ nghịch" → "tỉ lệ thuận
  với khoảng thời gian mỗi token", Ch1 k = 31 mỗi phía 0,15/0,6 s, Ch2 NaN, Mở đầu "đảo chiều", số giờ VietSuperSpeech);
  bỏ ý seed 42 khỏi đóng góp 2. Các lỗi vừa/nhẹ còn lại người dùng quyết không sửa ("không ảnh hưởng mấy").
- **Gemini 4.3.4 xong** (người dùng giao toàn quyền, quyển chỉ vài câu): `src/demo/llm_fix.py` (τ = 10% từ thấp nhất theo
  hạng, đặt trước; ràng buộc kiểm trong mã) + giao diện mới (`app.py`: thẻ podcast làm thẻ chính, trình phát nghe–đọc
  trong trang, bảng duyệt + nghe 4 s quanh từ; `longform.py`: trang HTML mới, `progress`, `write_outputs(stem=)`). Chạy
  thật trên Chrome (phiên âm 4,7′, bấm từ nhảy đúng, luồng duyệt với client giả, áp 7/8). Bỏ [CHỜ CODE]; đoạn 4.3.4 còn 3
  câu; Hình 4.3 chụp lại. **Chưa gọi API thật** (chưa có khoá) → ▶ TODO.
- **(tiếp) Demo cho buổi trình bày** (người dùng: không có thời gian chạy thử lúc thuyết trình): `src/demo/examples.py` dựng sẵn 2 tập dài tiếng Việt mới nhất của Vietcetera (10.000 hours EP17 24/11, EP16 17/11; các mục mới hơn là clip < 2′ hoặc tiếng Anh), người dùng đồng ý tải; giao diện tự mở tập mới nhất, mở tập không cần mạng; Gemini bật mặc định (tự gửi sau khi phiên âm, thiếu khoá/mạng thì bỏ qua); `scripts/chay_demo.bat`. Ch4 4.3.4 bỏ "mặc định tắt".
- **Phiên sau bắt đầu từ:** người dùng đặt `GEMINI_API_KEY`, chạy `python -m src.demo.examples gemini` (API thật + lưu đề xuất 2 tập); rồi các việc ▶ còn lại trong `TODO.md`.

### 2026-11-28 — cắt gọt hậu trường, nén phụ lục, sửa demo Gemini
- **Đã làm:** đánh giá `ghi_chu_cat_got_2026-11-27.md` (Gemini viết) → `docs/khoa_luan/tra_loi_ghi_chu_cat_got_2026-11-28.md`
  (local). Người dùng chốt: chính văn chỉ ghi phương pháp cuối, không kể lịch sử sửa lỗi hay thứ tự chạy; A1.3 (seed 42
  rẽ nhánh ep29, không đổi kết luận) bỏ khỏi quyển, giữ ở `hoi_dap_bao_ve.md`; A1.2 (quy tắc dấu thanh thêm sau lần chấm
  đầu) ghi một dòng ở Phụ lục C. Người dùng tự sửa A1–A3, B, tóm tắt lặp (Mở đầu 7, 3.7, 4.5), phụ lục (bỏ A.2/E.1/E.3, gộp
  bảng, rút bảng nhỏ thành văn); AI rà lại 4 lượt bằng dựng thử + diff `khoa_luan_ghep.md`. AI sửa: Ch2 0,73 s (thêm điều
  kiện đo), Ch4 "cách thứ nhất", chú thích Bảng 3.7, câu trỏ Bảng E.1, G.1 (lệnh pip không kéo `mamba-ssm`), D.2 nửa độ
  rộng 0,81, √28 ghi là suy luận; 5 chỗ còn sót: "nghiêng về" khi CI chứa 0 (Kết luận đóng góp 3, Ch4 4.1.2), dự đoán
  không nguồn Ch4 4.4, Ch3 3.4.4 "không ngăn được", Kết luận "chủ yếu vì"; Ch1 1.2.3 thêm câu transducer + LSTM (đã kiểm
  PDF [Gulati2020] mục 3.2). So với Word 14/11: cùng mục lục/hình/công thức/trích dẫn, Bảng 3.2 tách (3.4 mới).
- **Demo Gemini:** khoá AI Studio nay có dạng `AQ.…` (hợp lệ); lỗi thật là `gemini-2.5-*` đóng với khoá mới (404).
  `llm_fix.py`: mặc định `gemini-3.5-flash-lite` (~1,5 s/khối; `3.8-flash` 504 quá 45 s), timeout 90 s mỗi khối. Chạy
  thật `examples gemini`: EP17 42 đề xuất, EP16 150 đề xuất, 0 khối lỗi.
- **Dựng thử:** 90 trang (thân văn 59, phụ lục 8; trước 94/59/11). Vale 0 lỗi.
- **Chốt:** nguyên tắc "phương pháp, không lịch sử"; giữ B2 (ablation) và thứ tự 3.4.2/3.4.3; đóng ⛔ gọt vòng 2.
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ 28/11 — người dùng đọc 5 trích dẫn Ch4, điền 9 chỗ tô vàng, duyệt thử demo, hẹn
  GVHD (lần cuối 07/11; hỏi tên đề tài + đề cương điều chỉnh → Mở đầu mục 8); rồi lượt đọc chốt văn phong và dựng Word một lần.

### 2026-11-28 (chiều) — điền chỗ trống, đề cương điều chỉnh, rà Mẫu 5, đóng quyển chính thức
- **Đã làm:** điền 7/9 chỗ tô vàng (logo `docs/khoa_luan/logo.png`, niên khóa, tên đề tài "Khảo sát kiến trúc Mamba làm
  encoder cho nhận dạng tiếng nói trong hội thoại tiếng Việt" do người dùng giao đặt, phạm vi AI phương án A, Lời cảm ơn
  người dùng tự viết, Phụ lục G.2 bỏ ô liên hệ); đề cương điều chỉnh theo Mẫu 4 (số 3 seed 10 ms, mục lục hiện hành, 11
  TLTK, kế hoạch thật) ở `docs/de_cuong/`; đổi toàn quyển sang dấu kiểu mới + "cảm ơn" (131 chỗ), xưng "Em" ở tiền văn.
- **Rà Mẫu 5:** đạt khổ/lề/font/dãn dòng/số trang, cỡ tiêu đề, tên bảng–hình–chú thích, TLTK, thứ tự phần. Sửa: tiêu đề
  cấp 1 ở Mở đầu/Kết luận/Danh mục in hoa; ký hiệu toán rơi khỏi tên Bảng 1.1, Hình F.1 (thay T′, Δ Unicode); bìa tràn
  (giảm khoảng cách trong `cover_table`); danh sách ngoài bảng cỡ 13, dãn 1,5.
- **Chốt:** người dùng yêu cầu đóng quyển bản nộp chính thức → `build/KhoaLuan_chinh_thuc_2026-11-28.docx/.pdf` (91 trang,
  thân văn 60); **từ đây Word là nguồn duy nhất**. Dấu thanh kiểu mới thay quyết định 03/11.
- **Phiên sau bắt đầu từ:** `TODO.md` ▶ — gửi đề cương điều chỉnh cho GVHD; theo câu trả lời xử lý Mở đầu mục 8 và trang
  đề cương có chữ ký trong Word; CD, demo, đọc 5 trích dẫn.
- **(tiếp, 17:15)** Người dùng: không scan, in đề cương thẳng vào quyển để thầy ký trên bản photo. Đề cương điều chỉnh vào
  quyển (tr. 7–14, khối ký không kẻ khung); Mở đầu mục 8 bỏ (đã có trong đề cương). Chép lại 3 chỗ người dùng sửa trong Word
  lúc 17:04 (cam đoan, cảm ơn) về md trước khi dựng lại; bản 17:04 lưu `build/luu_2026-11-14/`. Quyển 98 trang, 0 tô vàng.

- **(tiếp, 17:40)** Đề cương viết lại thành bản chính thức (bỏ mọi chữ "điều chỉnh", tên đã đăng ký, bảng điểm khác; kết quả
  dự kiến không số), kế hoạch 15 dòng theo tuần (Tuần 1 = 24/08), ô "Công việc" gộp dọc khi cùng việc (`merge_same_rows`).
  Sửa theo: Ch3 3.1.1 "đề cương đã nộp" → "bài công bố"; Kết luận mục 1 bỏ "Ngoài đề cương". Quyển 96 trang, đề cương tr. 7–12.
- **(tiếp, tối)** Người dùng: Word chưa chốt, sửa vẫn ở md. Sửa lỗi dựng: bảng công thức thiếu lưới cột (ô chỉ ~8 cm →
  công thức bẻ dòng, chữ chồng) và mang kiểu "Table" (đường kẻ dưới công thức) → dùng `_plain_table` (lỗi có từ bản 14/11).
  Đề cương bỏ danh sách TLTK riêng (trùng), trích theo số danh mục quyển. TLTK 36 → 30: người dùng bỏ DaoGu2024, Lahoti2026,
  Yao2024, Ma2024, BenKish2025, Alabi2026 (sửa câu/dòng bảng ở Ch2 2.2.1, Bảng 2.2, Ch4 4.1.2). Quyển 94 trang.

### 2026-11-28 (đóng phiên tối)
- **Đã làm cả phiên:** 9 chỗ tô vàng → 0; tên đề tài đề xuất; dấu kiểu mới + "cảm ơn" toàn quyển; rà Mẫu 5 và sửa trình bày
  (tiêu đề cấp 1 in hoa, bìa tràn, danh sách 13/1,5, công thức bẻ dòng + đường kẻ thừa); đề cương chính thức Mẫu 4 in thẳng
  vào quyển (tr. 7–11, kế hoạch 15 tuần, ô ký sẵn), Mở đầu mục 8 bỏ; TLTK 36 → 30. Bản dựng:
  `docs/khoa_luan/build/KhoaLuan_chinh_thuc_2026-11-28.{docx,pdf}` (94 trang).
- **Chốt:** Word CHƯA chốt, sửa ở md; đề cương là bản chính thức (không "điều chỉnh"); xưng "Em" ở tiền văn; GVHD PGS.TS.
- **Chưa commit** (tracked đổi: `Plan.md`, `TODO.md`, `scripts/build_thesis_docx.py`, `.vale/styles/VanMay/ThuatNgu.yml`,
  `.claude/skills/van-phong-khoa-luan/SKILL.md`; `docs/khoa_luan/`, `docs/de_cuong/` gitignore).
- **Phiên sau bắt đầu từ:** người dùng tự đọc lại toàn bộ nội dung bản dựng 94 trang; ghi chỗ cần sửa → AI sửa trên md rồi
  dựng lại. Sau đó: photo quyển để thầy ký đề cương (tr. 11), đĩa CD, demo.

### 2026-12-13 — rà và gọn Chương 3 theo trọng tâm
- **Đã làm:** rà Ch3 (văn phong, luật phát biểu, mâu thuẫn nội bộ; số đã kiểm 27/11). Sửa: ví dụ dấu thanh 3.1.3 hỏng do
  lượt đổi dấu 28/11 (*hóa*/*hóa* → *hoá*/*hóa*); bỏ "nghiêng về Mamba" ở 3.4.4 (CI chứa 0); thêm CI B1 − ConExt ngoài kênh
  10 ms (−4,29 [−5,88; −2,63], `gs2_scored_2026-11-14_seed10ms`, mode `10ms_3seed`); 3.4.3 và Tiểu kết hết mâu thuẫn với
  3.4.1 (lợi thế chi phí không "chỉ trên audio dài": ở 10 ms ConExt huấn luyện rẻ hơn ~1,5 lần). Người dùng duyệt: đoạn mở
  kiểu (d) với câu hỏi trọng tâm; gọn 3.6 (Hình 3.7 → Hình F.2); chuyển ngưỡng lọc tiếng Việt sang Phụ lục C (đổi tên mục C);
  bỏ đoạn Parakeet/PhoWhisper "ngoài kênh thấp hơn trong kênh" và đoạn loại thay thế ở 3.5.1; đoạn so Jiang ở 3.4.2 chuyển
  hẳn sang Ch4 4.1.2; Tiểu kết viết lại 5 câu. Ch3 8.650 → ~8.000 từ, 21 → 20 trang; quyển dựng lại 90 trang (thân văn 54).
- **Chốt:** Ch3 = kết quả + lý luận trong dữ liệu (CI, seed, phân rã); câu đối chiếu công bố khác để ở Ch4.
- **Bản lưu trước khi gọn:** `docs/khoa_luan/build/luu_2026-12-13/` (ch3.md, phu_luc.md).
- **Phiên sau bắt đầu từ:** người dùng đọc `build/KhoaLuan_nhap.pdf` phần Ch3 + Phụ lục C, F; cân nhắc gọn Ch4 4.1.1 (chuyện
  seed 42 nay lặp ở 3.3.2, Tiểu kết Ch3, 4.1.1, Kết luận).
- **(tiếp) Ch4 viết lại theo trọng tâm** (người dùng duyệt cả, yêu cầu giọng sinh viên, rà 3 lượt): đoạn mở hỏi "khi
  40 ms không phân biệt được, điều gì quyết định chọn mô hình"; bỏ phần nhắc lại số Ch3 (4.1.1, 4.1.2, 4.1.3), câu phản bác
  không ai nêu, dòng ngữ cảnh trùng ở Bảng 4.2, chú thích trùng; rút đoạn Gemini và 4.4. Sửa nói quá: "hư từ nói lướt" (mất chỗ
  đỡ sau khi cắt 3.5.1), "độc lập với kiến trúc encoder", ConExt "nhẹ hơn B1 lẫn bộ nhớ", "bốn điểm chính". Rà: số/trích
  dẫn khớp bản cũ (script), Vale sạch. Ch4 3.780 → 3.400 từ, vẫn 9 trang. Bản cũ: `build/luu_2026-12-13/ch4.md`.
- **(tối) Đóng quyển 13/12:** người dùng gửi TB Khoa 08/12 (gửi GVHD → GVPB 21–24/12; nộp 02 quyển có chữ ký GVHD trước
  28/12; bảo vệ TTNT 7g30 29/12/2026). "Đĩa" thực ra là video thuyết trình, không nhắc trong quyển: bỏ ở Ch4 4.3.4, Phụ lục G
  (bỏ G.2, đổi tên), đề cương Tuần 15 bỏ "cùng đĩa CD" (người dùng chọn, giữ ngày). Rà lại Ch3/Ch4: 3.5.2 câu cơ chế Parakeet
  ("học quy ước của nhãn", chỉ là suy luận trong ghi chú 19/10) hạ thành mô tả; Mở đầu mục 7 thêm "ở 40 ms". Trang lửng: rút
  Tiểu kết Ch3, bỏ câu M3 10 ms↔40 ms ở 3.6.2, viết gọn Tiểu kết Ch1. Bản chính thức:
  `docs/khoa_luan/build/KhoaLuan_chinh_thuc_2026-12-13.{docx,pdf}` (88 trang, thân văn 52, 0 tô vàng, 0 trang lửng).
- **Phiên sau bắt đầu từ:** người dùng đọc bản 13/12, gửi GVHD trước 21/12; slide + video thuyết trình; hẹn GVPB 21–26/12.

### 2026-12-14 — phản biện gọn quyển theo bài khuôn, TLTK 30 → ~9
- **Đã làm:** chọn bài khuôn Zevallos 2025 (Interspeech, [29]: Conformer vs ConMamba cùng cấu hình, ít tài nguyên, độ
  chính xác câu ngắn → câu dài → hiệu quả); đọc Mở đầu, Ch3, Ch4, Kết luận ở vai GVHD; viết
  `docs/khoa_luan/phan_bien_gon_quyen_2026-12-14.md` (8 nhận xét GV1–GV8, khung mới ~19.500 → ~15.000 từ, Ch3 xếp lại theo
  Zevallos §5, danh mục giữ 9 mục + bảng xử lý 20 mục bỏ). Đã kiểm: [GuDao2023] có SSM/ZOH/dạng tích chập, [Gulati2020] §2.1
  có PE tương đối kiểu Transformer-XL → thay được Gu2022, Dai2019, Vaswani ở Ch1. Chưa sửa md nào.
- **Chờ người dùng:** Q1 (9 mục; Ali2025 giữ/bỏ), Q2 (nguồn công cụ: bảng Phụ lục A / chân trang / chỉ tên), Q3 (duyệt khung).
- **Phiên sau bắt đầu từ:** có trả lời Q1–Q3 → sửa Mở đầu → Ch3 → Ch4 → Kết luận → Ch1 → danh mục, dựng lại; 16/12 slide;
  17/12 báo cáo GVHD.
- **(tiếp) Người dùng chốt:** Q1 giữ Ali2025 (TLTK 10 mục); Q2 cách (a) Bảng A.2 nguồn công cụ/mô hình/dữ liệu/phương pháp
  dùng lại; Q3 duyệt khung nhưng **mục 3.6 ở lại Ch3** (không thêm phụ lục, phụ lục đã nhiều).
- **Đã sửa (bản lưu trước sửa: `docs/khoa_luan/build/luu_2026-12-14/`):** danh mục 30 → 10 (đánh số lại theo chữ cái); Bảng
  A.2 mới; Mở đầu (câu hỏi chính khớp 3 RQ, việc phụ gói một câu, mục 6 theo khuôn Zevallos + số long-context của họ, hai
  khoảng trống, mục 7 theo RQ, [Ali2025] chuyển lên mục 3); Ch1/Ch2 đổi nguồn (Vaswani/Dai/Gu2022 → Gulati §2.1, GuDao §2,
  đã kiểm PDF; bỏ vế "S4 để nhớ xa" vì GuDao không nói); 2.5 nhận đoạn tinh chỉnh Parakeet + câu độc lập GS2; Ch3: 3.1.4 gọn,
  chuỗi dài 3.4.4 → **3.3.5** (trong Độ chính xác, theo Zevallos 5.2), 3.4.3 gộp vào 3.4.2, 3.6 bỏ tiểu mục, Tiểu kết bỏ
  chuyện seed 42; hình Ch3 đánh lại (chuỗi dài = 3.2, cũ 3.2–3.4 → 3.3–3.5); Ch4: 4.1.2 bỏ câu FastConformer, thêm đối chiếu
  long-context Zevallos (không giải thích nguyên nhân), 4.3 còn ~1,5 trang (ngữ cảnh tiêu đề thành dòng P4 Bảng 4.2, bỏ đoạn
  giao diện), Tiểu kết gọn; Kết luận bỏ câu kê việc phụ và câu bên trong encoder ở đóng góp 3; tham chiếu mục ở Phụ lục
  D/F, danh mục ký hiệu, đề cương sửa theo.
- **Ràng buộc phát hiện khi dựng:** cắt xong thân văn còn 49 trang < sàn 50 của Mẫu 5 → khôi phục Hình 4.2 (WER–CPU) và
  Hình 4.3 (trang nghe–đọc). Bản dựng `build/KhoaLuan_nhap.{docx,pdf}`: 84 trang, thân văn **50** (đúng sàn), 0 khóa thiếu,
  Vale chỉ còn nhắc HoiRoiDap. Mục tiêu ~15.000 từ trong phản biện bỏ: không cắt thêm được (Ch1 chưa gọn vì lý do này).
- **Phiên sau bắt đầu từ:** người dùng đọc `build/KhoaLuan_nhap.pdf` (Mở đầu mục 6–7, Ch3 3.3.4–3.4, 3.6, Ch4 4.1.2, 4.3, Bảng
  A.2); đọc phần được trích của 10 tài liệu; 16/12 slide theo khung mới (`slide/kich_ban.md` chưa sửa), 17/12 báo cáo GVHD.
- **(tiếp) Rà dấu trên tệp Word đã dựng:** nháy đôi (28 cặp) → chữ nghiêng (trong chú thích đã nghiêng: bỏ nháy); `~` → "khoảng"
  trong văn, "≈" trong bảng; 13⅓ ms → khoảng 13,3 ms; nháy đơn sở hữu ở Abstract viết lại câu; `val_unseen` → **val-unseen**
  (cùng kiểu clean-test; sửa cả nhãn trục Hình 3.3, `scripts/fig_wer_gpu_hours.py`, vẽ lại); placeholder Phụ lục G bỏ `_`.
  Khoảng trắng lạ trong Word chỉ là chỗ công thức bị bỏ khi trích văn bản (md sạch); "....." là ô ngày ký biểu mẫu, giữ.
  **Còn lại:** 45 dấu `_` (và `*` trong `configs/v2a/*.yaml`) ở các dòng "Nguồn: <đường dẫn>" Phụ lục A–E; Phụ lục D còn trỏ
  `docs/notes/...`, thư mục chỉ có ở máy local, không nộp. Chờ người dùng quyết giữ hay bỏ các dòng nguồn này.
- **(tiếp) Người dùng chốt bỏ dòng "Nguồn:" ở phụ lục:** bỏ mọi đường dẫn tệp ở Phụ lục A–F (kể cả `docs/notes/...` ở D.1,
  `crossover.csv` ở E); câu mở phụ lục trỏ README; bảng đối chiếu bảng phụ lục → tệp kết quả thêm vào `README.md` (mục mới
  trước "Cài đặt mamba-ssm"). Quét lại Word: `_`, nháy đôi/đơn, `~`, —, →, backtick đều 0; thân văn 50 trang. Skill
  `van-phong-khoa-luan` 5b: `_` không dùng trong quyển, tên tập val-unseen.

- **14/12 (lượt 2, đọc rà toàn quyển).** Hai tác tử đọc theo chương (mạch, câu thiếu/thừa, bút pháp, câu sinh viên phải
  giải thích được) + rà toàn quyển. Đã áp sửa Mở đầu, Ch1–Ch4, Kết luận, Tóm tắt, Bảng A.2 (chi tiết:
  `docs/khoa_luan/phan_bien_gon_quyen_2026-12-14.md` mục 7). Dựng lại: 87 trang, thân văn 53; 0 ký tự cấm, Vale sạch.
  Bản dựng mới ở `build/KhoaLuan_nhap_0119.*` vì `KhoaLuan_nhap.docx` đang mở trong Word. Chờ người dùng: đọc mục 7
  (16 câu dễ hỏi), quyết nháy “ ” hay giữ chữ nghiêng. Phiên sau: slide 16/12.

- **14/12 (chốt tạm).** Người dùng: người hiệu đính viết "nhóm chúng tôi" (không "một người"); bỏ tiêu đề Tiểu kết, đoạn kết
  là đoạn cuối chương; bốn đoạn kết viết lại bằng giọng người làm (người dùng chê bản dồn số là "giọng khách viết"); không
  dùng dấu trừ `−` (U+2212), chỉ `-` (ghi `but-phap` §8b, `van-phong-khoa-luan` 5b; hai script hình tắt unicode_minus, vẽ
  lại Hình 3.1, 3.2). Quyển 86 trang, thân văn 52; đã đẩy PDF + docx lên Drive thư mục `2026-12-14`
. **Phiên sau:** sửa nốt theo ghi chú người
  dùng đọc trên Drive (gồm rà đoạn mở chương, Mở đầu mục 7, Kết luận mục 1 theo giọng đoạn kết; nháy “ ” hay nghiêng còn chờ),
  rồi làm slide (`slide/kich_ban.md`) trước 17/12.

### 2026-12-16 — slide: đề xuất nội dung, phong cách cắt giấy, giới hạn
- **Người dùng chốt:** quyển giữ như bản 14/12, sửa chữ để sau; làm slide, phong cách cắt giấy.
- **Đã làm:** repo không có mẫu cắt giấy; lấy quy tắc từ `hugohe3/ppt-master` (MIT). Viết
  `docs/khoa_luan/slide/chot_slide_2026-12-16.md` (13 slide, 14:00, ba trạm theo RQ; mục 2 kê số cũ lệch quyển) và dựng hai
  slide mẫu .pptx bằng `slide/mau_cat_giay.py`, đã kết xuất bằng PowerPoint để kiểm.
- **Sửa hướng cùng ngày:** người dùng nói rõ phong cách là **Vox** (cắt dán tư liệu), nội dung theo SCQA, trình bày phải chặt.
  Viết lại bản chốt (SCQA · Assertion–Evidence · Toulmin, câu nối, mốc giờ, bảng chỗ dễ bị bắt bẻ); ba slide mẫu mới bằng
  `slide/mau_vox.py`, thay hai mẫu cắt giấy trên. Người dùng xem xong muốn **sạch hơn, xanh dương** → `slide/mau_vox_sach.py`; rồi
  muốn giữ mép xé, nhiều lớp giấy, không băng dính → `slide/mau_vox_lop.py` (mẫu hiện hành).
- **Phiên sau bắt đầu từ:** người dùng duyệt ba điểm ở mục 8 tệp trên → viết lại `kich_ban.md` → dựng đủ deck.

### 2026-12-18 — trang tóm tắt để báo cáo cuối với GVHD (19/12)
- **Đã làm:** so quyển 14/12 với báo cáo 07/11; dựng trang chiếu `docs/notes/de_cuong_gvhd/gap_thay_2026-12-19/tom_tat_2026-12-19.html`
  (ảnh nhúng sẵn, 12 mục; bản `.pdf` 14 trang dự phòng; dựng bằng `build_tom_tat.py` cùng thư mục, chỉ local). Số lấy từ bản ghép
  14/12. Không sửa quyển.
- **Chốt:** không chốt gì. Trang nêu bốn điều xin ý kiến GVHD: tên đề tài, ký đề cương, ý về hình audio dài hôm 07/11, chỗ cần sửa.
- **Phiên sau bắt đầu từ:** ghi lại ý GVHD ngày 19/12, sửa md và dựng lại quyển, gửi file mềm trước 21/12.
- **(19/12) Sửa trang tóm tắt theo người dùng:** bỏ dòng đính chính Parakeet và trang xin ý kiến (kèm lịch); trang "Rút ra" thay
  bằng nội dung Ch4 (4.1.1–4.1.3, đánh đổi 4.2, giới hạn 4.4, đoạn kết); thêm trang "Khóa luận đã làm" (12 dòng); cuối trang kẹp
  nguyên văn 23 bảng của quyển (pandoc từ `khoa_luan_ghep.md`). PDF 29 trang.

### 2026-12-21 — sửa quyển theo góp ý GVHD
- **Góp ý:** mục lục chưa cho thấy phương pháp; nhiều công thức, phải giải thích được; có thể thiếu trang, đưa phụ lục lên
  (biên bản: `docs/notes/de_cuong_gvhd/gap_thay_2026-12-19/bien_ban_gop_y.md`). Đề cương chưa ký.
- **Người dùng chốt và đã làm:** Ch2 đổi thành "Phương pháp nghiên cứu", nhận mục 3.1, 3.2 cũ làm 2.7, 2.8, thêm Bảng 2.1 (thiết kế
  nghiên cứu); Ch3 thành "Kết quả thực nghiệm" (3.3–3.6 cũ → 3.1–3.4); công thức đánh số 29 → 15, mỗi công thức có lời đọc;
  Bảng A.1 → 2.5, E.1 → 3.6, Hình F.1/F.2 → 3.6/3.8, ngưỡng lọc → 2.7.2; Mở đầu mục 7 thêm đóng góp; tên chương trong đề
  cương khớp theo. Phụ lục còn A–F. Bản md trước khi sửa: `build/luu_2026-12-21/`.
- **Kiểm:** mọi tham chiếu mục/bảng/hình/công thức trỏ đúng; không mất hay đổi số thập phân, trích dẫn nào so với bản 14/12. Hình 2.2
  và hình quy trình công cụ vẽ lại vì có in số công thức, số mục cũ.
- **Phiên sau bắt đầu từ:** người dùng đọc lại, gửi thầy; slide theo bố cục mới.
- **(21/12, lượt 2) Rà lỗi nhỏ theo người dùng:** đổi mọi `–` thành `-` (quyển và chữ trong hình; luật ghi ở skill 5b, `but-phap` §8c).
  Lỗi thật đã sửa: Hình 3.5 vẽ 10 ms theo một seed cũ, nay trung bình ba seed khớp Bảng 3.1; độ trễ Conformer PE 10 ms ghi 31 ms, đúng là
  30 (đo 30,47); danh mục ký hiệu trỏ mục 3.6 không còn; Hình 3.7 dấu phẩy thập phân và khung chú giải che đường; dấu thanh, chữ nội bộ
  trong hình; số âm bị ngắt dòng sau dấu trừ (`keep_hyphens` trong script dựng). Tuần 15 của đề cương giữ nguyên theo người dùng.
- **(21/12, lượt 3) Rà chỗ lặp và sai ý:** sửa các câu nói quá bảng số: "lỗi phần lớn rơi vào từ ngoại" (thật ra 21-23% lỗi mô hình); "ba
  encoder không phân biệt được kể cả chuỗi dài" (D.3 có cặp B1 - ConExt phân biệt được); câu "theo đúng tiêu chí" cho seed 42 (2.8.3 đòi
  thêm hiệu > 2 điểm khi một seed); "ba encoder chỉ khác nhau ở phần trộn" (B1 còn bỏ FFN, tích chập). Bỏ ý lặp ở 2.8.1-2.8.3, 3.1.3, Bảng 3.4,
  Bảng 3.5 (đổi tên), 3.2.2, 3.3.2, 4.2, Mở đầu mục 7, Kết luận mục 3. Bản trước khi sửa: `build/luu_2026-12-21c/`.

### 2026-12-21 (lượt 4): rà ba vai, sửa theo mục người dùng duyệt
- Nhận xét: `docs/khoa_luan/ra_soat_ba_vai_2026-12-21.md` (local). Đã sửa vào quyển: A1 (bỏ câu "chốt trước khi có số" lặp ở Mở đầu 3 và
  Kết luận 3, giữ ở 2.8.3; Phụ lục C nói rõ quy tắc dấu thanh thêm sau lần chấm đầu), A2 (2.7.2: vai trò clean-test / val-unseen), B1 ở 4.1.1
  và Kết luận 2 ý 2, B2 (Kết luận 2 ý 3), B3 (3.2.1). Bản lưu trước khi sửa: `build/luu_2026-12-21d/`.
- Người dùng xác nhận: clean-test do **một nhóm** hiệu đính một lượt, giữ "nhóm chúng tôi"; ghi chú cũ trong `docs/notes` còn viết "một người".
- 22/12: người dùng duyệt và đã sửa câu cuối Ch3, A4 (CPU, Kết luận 1); **không thêm** B4 (3.3.2). Phụ lục C chỉ nêu cách làm của quy tắc dấu
  thanh, bỏ mức ảnh hưởng và mốc thêm (chi tiết ở note chấm clean-test 15/10). Bản mới nhất: `build/KhoaLuan_2026-12-22.{docx,pdf}` (82 trang).
- 22/12: người dùng chốt: có bạn giúp nghe hiệu đính nên giữ "nhóm chúng tôi"; lời cam đoan "của riêng em" giữ nguyên, **không thêm** giải thích hay lời
  cảm ơn về việc này. Đã đọc lại toàn văn; sửa câu chữ 3.2.1 và Kết luận 4.
- **Còn chờ người dùng:** câu "không có lợi trên câu ngắn, hoặc trên CPU" (Kết luận 1); câu "khoảng 30 câu là đủ để bắt đầu" (4.4); "một người hiệu
  đính" trong `docs/notes`.
- **22/12, đóng quyển:** soát chính tả từng âm tiết, đối chiếu Mẫu 5 (khổ giấy, lề, phông, cỡ chữ, thứ tự phần), mục lục khớp số trang. Sửa trình
  bày: đề mục đề cương không trơ cuối trang (`build_thesis_docx.py`), rút tên Bảng D.1, D.2. Bản nộp: `build/KhoaLuan_2026-12-22.{docx,pdf}`.
  Còn làm tay: chữ ký, ngày tháng, đĩa CD. Phiên sau: slide và `hoi_dap_bao_ve.md` theo bản này.
- **22/12 (khuya): người dùng báo đã nộp quyển.** Coi `build/KhoaLuan_2026-12-22.{docx,pdf}` là bản đã nộp, không ghi đè; sửa thêm thì ra tên mới.
  Ngày 22/12 gặp GVHD buổi cuối (chính thức). **Phiên sau (sáng 22/12):** chuẩn bị buổi gặp: kịch bản ngắn, câu thầy dễ hỏi, việc cần thầy ký/xác
  nhận; đối chiếu `hoi_dap_bao_ve.md` và slide với bản đã nộp.
- Tên tệp đã nộp (người dùng đổi tên từ `KhoaLuan_2026-12-22`, trùng từng byte bản dựng cuối): `build/<MSSV> - <họ tên> SV1.{docx,pdf}`, đã lên Drive.
- 22/12 chiều: bản nộp (PDF + docx) lên Drive thư mục khóa luận, thư mục con `2026-12-22`.

### 2026-12-22 (chiều): gặp GVHD buổi cuối
- Mở cho người dùng quyển đã nộp, tóm tắt 19/12, biên bản góp ý, `hoi_dap_bao_ve.md`; bật demo (`scripts/chay_demo.bat`, cổng 7860).
  Bảng số trang để thầy xem trên docx: số Word = số chân trang + 22 (Ch2 bắt đầu tr. 16, Hình 2.1 tr. 17, Bảng 3.1 tr. 28,
  Hình 4.1 công cụ tr. 47).
- Bản nộp (PDF + docx) lên Drive thư mục `2026-12-22`; commit `699fa58` đẩy nhánh `phien-2026-11-28` lên GitHub (chưa gộp `master`).
  Đã bỏ link thư mục Drive khỏi Plan.md trước khi commit (thư mục mở theo link, chứa quyển có họ tên, MSSV).
- **Thầy nhận xét: bài được rồi.** Thầy yêu cầu nói rõ, nói nhiều hơn phần **"của mình làm"** (đóng góp tự làm, phân biệt với
  phần dùng lại của người khác). **Hạn: 16:00 ngày 23/12/2026.**
- **Phiên sau bắt đầu từ:** hỏi người dùng phần "của mình làm" thêm vào đâu (quyển bản mới, slide, hay lời trình bày) và thầy có
  nói cụ thể chỗ nào không. Bản `SV1` đã nộp không ghi đè; sửa quyển thì ra tên mới. Nguyên liệu: Mở đầu mục 7, Kết luận mục 2,
  Bảng 2.1, mục 2.6 (lựa chọn thiết kế), 4.3 (công cụ).

### 2026-12-23: bản hoàn chỉnh (hạn 12:00 24/12)
- Thông báo GVHD: nộp bản hoàn chỉnh trước 12:00 24/12; link video demo hoặc thông tin đăng nhập web để ở trang cuối. Tiêu chí chấm: mọi câu trong báo cáo, slide, code đúng và SV giải thích được.
- Người dùng chọn: phần "của mình làm" là mục ngắn ở Mở đầu mục 7 (danh sách tự làm + đoạn dùng lại, trỏ Bảng A.1); demo lên Hugging Face Space công khai, 3 encoder 40 ms seed 42, Gemini bật bằng khoá của người dùng (Secret); rà quyển chỉ đánh dấu.
- Đã làm: Mở đầu mục 7 thêm phần tự làm/dùng lại; Bảng A.1 thêm mamba-ssm, flashlight-text; trang cuối "THÔNG TIN DEMO CHƯƠNG TRÌNH" (link Space dự kiến `VuKhanh/phien-am-tieng-viet-mamba`, GitHub). Bản dựng `build/KhoaLuan_nhap.*` 83 trang. Rà soát: `docs/khoa_luan/ra_soat_cuoi_2026-12-23.md` (4 mục nên sửa, 7 câu dễ hỏi).
- Demo: `src/demo/app.py` ẩn thẻ Clean-test khi không có audio. Thư mục Space dựng ở `D:/Model/kltn_space` (mã đã track + 3 checkpoint + LM; không có podcast mẫu, không audio clean-test), chạy thử local được. **Chưa đẩy:** token HF trên máy chỉ có quyền đọc (403).
- **Phiên sau bắt đầu từ:** người dùng `hf auth login` token Write → tạo Space, đặt Secret GEMINI_API_KEY, upload, mở thử trên trình duyệt; sửa link trang cuối nếu tên khác; người dùng chọn mục A1-A4 cần sửa; dựng bản cuối, đặt tên mới (không ghi đè bản SV1).
- 23/12 (tiếp): đổi danh sách 1-2-3 ở Kết luận mục 2 thành gạch đầu dòng (thầy góp ý); tiêu đề Kết luận mục 2 thành "ĐÓNG GÓP VÀ ĐỀ XUẤT"; GVPB "ThS. Phù Khắc Anh" (khóa `gvpb` trong `bia.json`, phiếu nhận xét PB điền tên); rà văn phong cuối: áp 4 sửa lặp/ngoặc lồng (Mở đầu 7, cuối Ch3, cuối Ch4, 4.3) được người dùng duyệt. Còn treo: A1-A4, ký hiệu đầu dòng "•"/"-", token HF.
- 23/12 (tiếp): đếm ý lặp theo dấu hiệu (18 ý; "ba encoder 40 ms không phân biệt được" 13 đoạn, "1,5 lần từ 60-90 s" 9 đoạn); lọc 4 chỗ: 3.2.2 bỏ câu nhắc lại ngưỡng 20 s (để Bảng 3.5 + mục 4.1.2), bỏ câu dẫn "khác biệt chi phí thu hẹp lại" trùng câu cuối đoạn sau Hình 3.5, bỏ số 12,6-12,9% lặp ở đoạn sau Hình 3.5; cuối Ch4 bỏ câu "chọn encoder là chuyện chi phí" trùng 4.2.
- 23/12 (tiếp): A3, A4 sửa; A1, A2 giữ (người dùng); ký hiệu đầu dòng toàn quyển "-" (`dash_bullets` trong build). Chờ token HF Write để đẩy Space rồi khóa quyển.
- 23/12: A3 viết gọn "lô 16 câu (8 câu mỗi GPU)" và bỏ "(38 epoch)" thừa ở Bảng 2.5 để Chương 2 không tràn 2 dòng sang trang riêng; quyển 83 trang, thân văn 53.
- **Đóng phiên 23/12.** Quyển: `docs/khoa_luan/build/KhoaLuan_nhap.{docx,pdf}`, 83 trang, thân văn 53, chưa đặt tên bản khóa (chờ link demo sống). Chưa commit.
- **Phiên sau, một mục tiêu duy nhất: hoàn thành demo web.** (1) Người dùng `hf auth login` token Write. (2) Tạo Space công khai `VuKhanh/phien-am-tieng-viet-mamba` từ `D:/Model/kltn_space` (đã có app.py, requirements.txt, packages.txt, README; mã đã track + 3 checkpoint 40 ms seed 42 + LM), đặt Secret GEMINI_API_KEY từ `gemini.local.env`, upload. (3) Chờ build, mở thử trên trình duyệt: phiên âm một tệp audio ngắn, thu âm, Gemini. Thư mục Space chép `src/` từ trước khi sửa văn: nếu sửa `src/demo` thì chép lại. (4) Link khác thì sửa trang cuối (`phu_luc/phu_luc.md`), dựng lại, đặt tên bản khóa (không ghi đè bản SV1), tải PDF + docx lên Drive.

### 2026-12-23 (tối): demo web chạy trong trình duyệt
- Hugging Face giờ bắt PRO cho Space Gradio/Docker (API trả 402), kể cả CPU miễn phí. Người dùng chọn: Space **tĩnh** miễn phí, mô hình ONNX chạy trong trình duyệt, Gemini gọi từ trình duyệt bằng khóa giới hạn theo tên miền (project không bật thanh toán).
- Đã làm (thư mục `web_demo/`, mô hình và `dist/` không track): `export_onnx.py` xuất 3 encoder 40 ms seed 42 ep37 sang ONNX (front-end STFT trong đồ thị; quét chọn lọc Mamba viết lại thành quét song song theo khối, đúng tới T' ≤ 1024; relPE Conformer viết lại không dùng gán theo bước). Đối chiếu PyTorch trên 3 đoạn thật: max|Δ| log-prob ≤ 4,8e-4, văn bản trùng từng chữ, 0 khung argmax khác. `site/` là trang (lib.js chuyển logic cắt đoạn, gộp CTC, độ tin cậy, phụ đề, Gemini từ Python; khớp cutPoints 71/71 và WER với jiwer). `build_dist.py` chia tệp lớn thành mảnh 9,4 MB (giới hạn upload web của HF).
- Space công khai: https://huggingface.co/spaces/VuKhanh/phien-am-tieng-viet-mamba (tải lên qua giao diện web vì token máy chỉ đọc). Thử trên Space thật: crossOriginIsolated bật cả trong khung HF; tải 3 mô hình ~1,5 phút lần đầu; câu 11,7 s ba mô hình ra đúng như bản cục bộ (Conformer 1,2 s, ConExt 2,5 s, B1 5,4 s); podcast 3 phút 12,9 s, xuất SRT/TXT/JSON/HTML.
- **Gemini chưa gắn khóa** (`config.js` để trống): người xem tự dán khóa thì chạy. Ghi khóa có sẵn vào tệp công khai bị chặn, đúng vậy: phải là khóa mới giới hạn tên miền.
- Trang cuối quyển (`phu_luc.md`, THÔNG TIN DEMO) viết lại theo bản trình duyệt; dựng `build/KhoaLuan_2026-12-23_demo.docx` (bản sao `KhoaLuan_nhap.docx`, 83 trang). Có PDF cùng tên. Chưa lên Drive, chưa commit.
- **Phiên sau bắt đầu từ:** (1) người dùng tạo khóa Gemini giới hạn tên miền, dán vào `config.js` trên Space nếu muốn bật sẵn; (2) người dùng xem PDF, đặt tên chính thức, lên Drive; (3) commit `web_demo/` (không gồm models/vendor/dist) khi người dùng đồng ý.
- 23/12 (tối, tiếp): người dùng chốt: demo là sản phẩm, không để so ba mô hình; thẻ podcast phải tốt nhất (không cần là mô hình của ta); Gemini luôn bật sẵn; số của khóa luận chỉ để báo cáo. Đã làm: thẻ mặc định "Phiên âm podcast" dùng **Zipformer-30M-RNNT-6000h fp32** (hynt, CC-BY-NC-ND 4.0, tải thẳng từ repo gốc, bản sao byte-giống-hệt trên Space làm dự phòng); `site/fbank.js` (fbank Kaldi, lệch kaldi-native-fbank ≤ 4e-4) + transducer greedy trong worker; bản JS fp32 trùng từng chữ với sherpa-onnx fp32. Không dùng int8: onnxruntime-web và ORT native cho int8 khác chữ ở đoạn khó. 3 phút audio: 20,5 s trên Space. Ba mô hình khóa luận chuyển sang thẻ "So sánh với mô hình khóa luận" cạnh Zipformer (mốc). Trang cuối quyển viết lại theo bản này; dựng lại `KhoaLuan_2026-12-23_demo.{docx,pdf}`.
- **Còn chặn:** Gemini bật sẵn cần khóa trong `config.js` (công khai) → khóa mới, giới hạn tên miền + chỉ Generative Language API, project không thanh toán; chờ người dùng.
- 23/12: trang cuối quyển rút còn tiêu đề + 3 dòng (Demo, Drive, Git) + 1 câu hướng dẫn. **Bản chính thức cuối:** `docs/khoa_luan/build/KLTN-TNTT-22110349-TranVuKhanh-SV1.{docx,pdf}` (83 trang, thân văn 53), chép từ bản dựng 23/12 11:30. Chưa lên Drive.
- 23/12 11:45: người dùng sửa chữ trực tiếp trên `KLTN-TNTT-22110349-TranVuKhanh-SV1.docx`; **từ nay quyển chỉ sửa trên docx, md không còn là nguồn** (không chạy build_thesis_docx.py để ra bản mới). PDF xuất lại từ docx bằng Word (chỉ đọc, mục lục không đổi số trang), 83 trang.
- 23/12 (trưa): demo thu gọn chữ theo yêu cầu, giữ nguyên tính năng: đầu trang một dòng; bỏ thẻ Hướng dẫn (thay bằng 4 bước có biểu tượng trong khung trống); tùy chọn (mô hình, Gemini, % đánh dấu) gom vào "⚙ Tuỳ chọn"; công tắc Gemini; thông báo một dòng; tải về thành nút SRT/TXT/JSON/HTML; ghi chú của thẻ So sánh vào "ⓘ Ghi chú". Thang màu Zipformer chỉ tô từ xác suất < 0,8. Đã đẩy lên Space và mở thử.
- 23/12: demo chuyển nền sáng, phong cách như slide 16/12 (giấy xé nhiều lớp xanh dương, mực 0F1B33, xanh 1D4FD7, chữ đậm, vệt tô CFE0FF; màu encoder như quyển); đã đẩy lên Space.
- 23/12: demo vừa một màn hình, trang không cuộn (người dùng: "không để cái gì bắt cuộn trang"). Chỉ vùng nội dung dài (bản phiên âm, bảng duyệt, kết quả so sánh, thẻ Thông tin) tự cuộn bên trong. Màn thấp ≤ 680 px (khung nhúng Hugging Face ~508 px) thu gọn đầu trang, ẩn dòng phụ và chân trang. Đã kiểm 703 px và 508 px, đã đẩy lên Space.
- 23/12: sắp lại giao diện demo cho người dùng thường (theo trang thiết kế của công cụ artifact, giữ bộ màu và đầu trang giấy xé). Thẻ Phiên âm: màn đầu chỉ có vùng thả tệp lớn và 3 bước; chọn tệp xong mới hiện cột trái đánh số (1 Tệp · 2 Ngữ cảnh · 3 Gemini, kèm liên kết lấy khóa ở AI Studio); thanh tiến độ và nút tải SRT/TXT/JSON/HTML chuyển lên vùng chính; thả tệp vào đâu trong thẻ cũng nhận. Bỏ emoji; đổi nhãn khó hiểu thành chữ ("Tự cuộn", "Tìm trong bản ghi", "đang tải 45%", "Tải trước 3 mô hình (180 MB)"); bảng duyệt Gemini bỏ cột "Gốc" trùng lặp. `style.css` viết lại một lớp (bỏ ba đợt ghi đè cũ). Đã kiểm cục bộ bản `dist/`: phiên âm 90 s thật, thẻ So sánh, Giới thiệu, 400 px, 703 px, 508 px (vừa một màn hình). **Chưa đẩy lên Space**: người dùng kéo tệp đã đổi từ `web_demo/dist/` (index.html, style.css, app.js) vào trang upload.
- 23/12 (tiếp): demo đổi nền **vàng cát** (hạt cát + gợn sóng tĩnh bằng SVG; canvas `#sand` vẽ vết lún theo con trỏ, cát lấp lại sau ~2 s, bấm chuột lún sâu hơn; tắt khi prefers-reduced-motion). Nút và vùng thả "lún" khi bấm. Thêm chức năng lấy ý từ các trình hiệu đính phụ đề có thật: phím tắt nghe/dừng, tua (Rev Shift+Space, oTranscribe Esc/Ctrl+1/2) → ta dùng Space/Esc, ←/→ 5 s; đi lần lượt qua từ cần xem (Transcript Correction Wizard của Descript) → nút/phím N; dải thời gian đánh dấu từ kém chắc chắn, đề xuất Gemini, từ đã sửa (wordbar của Descript); nhấp đúp sửa tay một từ (giữ bản gốc, tải được "bản đã sửa"); nút chép văn bản. Đã thử cục bộ trên đoạn 90 s: sửa tay, N, tải TXT đã sửa đúng. **Chưa đẩy lên Space.**
- 23/12 (tiếp): người dùng đổi ý nền: **đêm đông tối màu** thay vàng cát. Canvas `#sky`: tuyết rơi lắc nhẹ + mạng hạt nối dây kiểu nền LeetCode; con trỏ nối dây tới hạt gần và đẩy nhẹ, bấm chuột tạo sóng đẩy. Bỏ vết lún trên cát; nút và vùng thả vẫn lún khi bấm. Vùng thả thành kính mờ tối; chữ trên nền tối chuyển sáng; trang HTML tải về giữ nền sáng (`body.export`). **Đo:** vòng vẽ làm phiên âm 90 s chậm 8,9 → 16,3 s (máy 4 nhân, tranh nhân với WebAssembly) → nền đứng yên lúc mô hình chạy (`sky.hold`), đo lại 8,9 s. Chưa đẩy lên Space.
- 23/12 (tiếp): người dùng đã đẩy bản đêm đông lên Space; góp ý bố trí: nút "Bắt đầu phiên âm" phải cuộn mới thấy, các khung bên phải chồng lớp làm bản ghi hẹp và dài → đề nghị **ba cột**. Đã làm: trái = các bước 1–3 (cuộn riêng), nút chạy + "Gửi lại cho Gemini" **ghim ở đáy cột**; giữa = **tờ giấy** (nền ngà, dòng kẻ xanh, lề đỏ, chữ serif 18 px, dòng kẻ cuộn cùng chữ, mốc thời gian ở lề) chỉ chứa bản ghi; phải = trình nghe, tốc độ, tìm, dải thời gian, điều hướng, tải SRT/TXT/JSON/HTML, trạng thái Gemini, đề xuất Gemini dạng **danh sách thẻ** (thay bảng 5 cột), thống kê, chú giải, phím tắt. Trước khi có bản ghi chỉ hai cột; chưa chọn tệp thì một vùng thả. Đã thử 1536×703 và khung 1080×520; bản 400 px chưa chạy phiên âm để thử. Đã đẩy lên Space (commit 872d23f, tải qua giao diện web bằng Chrome đã đăng nhập; đối chiếu sha256 4 tệp trùng bản local).
- 23/12 (tiếp): bỏ tiêu đề lớn "Phiên âm podcast tiếng Việt" (HF đã hiện tên Space; giữ h1 ẩn cho trình đọc màn hình), ba thẻ chuyển lên dải giấy xé cạnh trạng thái mô hình → trang chính cao thêm. Đã đẩy lên Space (commit cb67a1a, sha256 3 tệp trùng local).
- 23/12 (tiếp): ba cột ngay khi chọn tệp (cột phải có trình nghe thử); tải về mỗi bản (gốc/đã sửa) đúng một hàng; chữ: bỏ "rồi bấm Gửi lại cho Gemini", "Gemini đề xuất" → "Đề xuất". Đã đẩy lên Space (commit 1340f71, sha256 trùng local).
- 23/12 (tiếp): "Bắt đầu phiên âm" + "Tuỳ chọn nâng cao" chuyển lên đầu cột phải (khung #start-box), bấm chạy thì ẩn cả khung; hiện lại khi chọn tệp khác hoặc lỗi. "Gửi lại cho Gemini" vào bước 3 cột trái. Đã đẩy lên Space (commit 762aa02, sha256 trùng local).
- 23/12 (tiếp): mục chọn mô hình thành 4 mô hình ngang hàng (bỏ nhóm "Khóa luận" và chữ "khuyên dùng"; Zipformer vẫn mặc định); bước 3 Gemini xổ xuống như Tuỳ chọn nâng cao (tự mở khi chưa có khoá); tự cuộn kiểu lật trang: khung đọc giữa tờ giấy cao 2/3 vùng nhìn, từ ra khỏi đáy khung thì cuộn đúng một khung (đo: 60 s audio, 1 lần cuộn 406/405 px). Sửa lỗi offsetTop tương đối theo đoạn làm cuộn/tìm/Từ cần xem lệch. Đã đẩy lên Space (commit 1fc18f, sha256 trùng local).
- 23/12 (tiếp): khung đọc thu cạnh dưới thêm 1/6 theo người dùng → từ 1/6 đến 4/6 vùng nhìn (cao 1/2), mỗi lần cuộn 1/2 vùng nhìn (đo 608 px → cuộn 304 px). Đã đẩy lên Space (commit 5d7f18c, sha256 trùng local).
- 23/12 (tiếp): thẻ So sánh: câu dẫn "Thu âm (hoặc tệp ngắn) để xem bốn mô hình nghe ra gì. Nhập câu đúng để tính WER"; nạp audio xong ẩn cột Thu âm/Chọn tệp, ô Câu đúng dài hết hàng, trình nghe + thông tin audio + Tô màu + Chạy lại cùng một hàng; thêm nút "Thu / chọn lại" (đề xuất của Claude, để thu câu khác). Thử đoạn 10 s, 4 mô hình ra kết quả. Đã đẩy lên Space (commit b7f9cf7, sha256 trùng local).
- 23/12 (tiếp): thẻ So sánh: câu dẫn ẩn sau khi nạp audio (hiện lại khi "Thu / chọn lại"); kết quả từ 4 cột thẻ chữ to → 4 hàng (nhãn + màu mô hình trái 210 px, văn bản 15,5 px phải, câu thẳng hàng). Chưa nhập câu đúng: tô chỗ 3 mô hình khóa luận khác Zipformer (mốc) + "khác N từ"; có câu đúng: tô lỗi + WER. Ô "Tô chỗ khác biệt" bật sẵn. Đã đẩy lên Space (commit f00839d, sha256 trùng local).
- 23/12 (tiếp): thẻ So sánh thiết kế lại: trái = 2 khung lớn (giấy ngà, chữ serif 18 px), đầu khung là ô chọn 1 trong 4 mô hình (chọn trùng khung kia thì đổi chỗ); phải = thu âm/chọn tệp, trình nghe, ô Câu đúng, Tô chỗ khác biệt, Chạy lại, chú giải. Mặc định Zipformer + mô hình khóa luận có **WER val** thấp nhất (Conformer PE 10,6%) — không chọn theo clean-test, không ghi "tốt nhất" (ba encoder không phân biệt được). Hai mô hình đang hiện chạy trước (thử 10 s: hai khung có kết quả sau 5,6 s, đủ 4 sau 19 s), đổi khung hiện ngay từ kết quả lưu sẵn. Đã đẩy lên Space (commit 0961a44, sha256 trùng local).
- 23/12 (tiếp): demo web: 3 mô hình khóa luận chuyển từ greedy sang **beam + từ điển + LM 3-gram** ngay trong trình duyệt (GVHD: demo minh họa thì dùng cái tốt nhất). `web_demo/build_lm.py` → `lm3.bin` 11,2 MB; `site/lmdecode.js` chép flashlight LexiconDecoder + `lm_hyp`/`split_sticky`, tham số chốt 15/10. Đối chiếu với `lm_decode.py` trên 147 đoạn (300 s đầu 2 podcast ví dụ × 3 mô hình): trùng 147/147, 0/6.444 từ khác. Đo thử 180 s podcast Tgi6bzeRI1Y: âm tiết không hợp lệ greedy → LM: Conformer PE 24 → 7, B1 18 → 7, ConExtBiMamba 22 → 11 (không dùng để chọn gì). Mục Giới thiệu in đậm cột clean-test beam + LM; nút tải trước 195 MB. Đẩy Space commit a2eb641, sha256 7 tệp trùng.
- 23/12 (tiếp): thu âm thẻ So sánh sửa: bỏ MediaRecorder (bản WebM/Opus có lúc decodeAudioData không đọc được → báo 'Unable to decode audio data'), thu PCM thẳng qua ScriptProcessor, resample 16 kHz bằng OfflineAudioContext, WAV 16 bit để nghe lại; thông báo lỗi micro rõ hơn. Thử với micro giả phát tệp 20 s: thu 8,0 s, Zipformer và Conformer PE ra đúng câu. Space commit 8d19a04, sha256 app.js trùng. Chế độ thu âm – phiên âm trực tiếp: đã đề xuất, chờ người dùng quyết.
- 23/12 (tiếp): thẻ So sánh thêm **chế độ Trực tiếp** (gần thời gian thực): thu PCM liên tục, mỗi ~0,6 s giải mã lại phần chưa chốt bằng 1 mô hình (mặc định Conformer PE, chọn được 4), phần chưa chốt dài quá ngưỡng thì cắt ở chỗ lặng (cut_points) và chốt; ngưỡng tự chỉnh theo tốc độ đo được (5–10 s, mục tiêu ~2 s/lượt) vì đo 23/12 cùng máy 4 nhân mô hình chạy 0,1–0,45 s/giây audio. Chữ chưa chốt in nhạt; dừng thì chốt phần cuối, nghe lại, tải SRT/TXT/JSON/WAV. Mở sẵn mô hình khi rê chuột tới nút. Thử micro giả phát 40 s: trễ hiển thị 1,0–2,5 s, 8 đoạn chốt. Mở mô hình từ cache mất 10–20 s lần đầu (audio vẫn được giữ, chữ đuổi kịp sau). Không phải số liệu khóa luận.
