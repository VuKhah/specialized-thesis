# Tổng hợp kết quả — chọn những gì trình bày (2026-10-20)

Mục đích: kiểm kê **mọi kết quả đã khoá** (không chạy gì mới) để người dùng chốt cái nào vào khóa luận, ở đâu, trước khi
viết tiếp sườn. Cột **Đề xuất** là ý AI; cột **Chốt** để người dùng điền. Vị trí: **Ch3** = thân Chương 3 · **Ch2** =
phương pháp/dữ liệu · **PL** = phụ lục · **Ch4** = ứng dụng · **Bỏ** = không trình bày (vẫn giữ trong repo).
Nguyên tắc lọc: giữ thứ **trả lời một RQ** hoặc **cần để người đọc tin kết quả**; bỏ lịch sử các lần chạy.

## 0. Câu trả lời ba RQ (bản một đoạn, từ số đã khoá)

- **RQ1 — Độ chính xác.** Ở 40 ms, ba encoder **không phân biệt được** (3 seed, CI hai tầng; 12,6–12,9% clean-test),
  giữ nguyên ngoài kênh (GS2). Ở 10 ms, **B1 tốt hơn Conformer PE 2,6 điểm** (4,9 ngoài kênh), ConExt ≈ Conformer PE.
  Thứ hạng **không** giữ giữa hai cấu hình: lợi thế của B1 chỉ có khi không lấy mẫu xuống.
- **RQ2 — Hiệu quả.** Câu hội thoại 10–15 s: độ trễ tương đương (15–30 ms), Mamba không có lợi. Mamba nhanh hơn ≥ 1,5×
  từ 60–90 s (40 ms) / ~20 s (10 ms); chạy hết 1 giờ audio, Conformer PE hết bộ nhớ từ ~656 s / ~165 s. Huấn luyện 40 ms
  chênh ≤ 21% GPU-giờ. Ngưỡng lùi ~4× khi token ngắn 4× — kiểm trực tiếp nhận định của Jiang 2024 trong cùng tác vụ.
- **RQ3 — Lỗi và nhãn.** 40 ms: hồ sơ lỗi ba encoder gần nhau; 10 ms: Conformer PE thua B1 chủ yếu ở **xoá** và **từ
  dính**. Từ ngoại 3% số từ nhưng ~21% số lỗi — cũng là nơi nhãn giả sai (37%). Nhãn giả đủ để **xếp hạng** (Spearman
  0,99) nhưng không đủ cho WER tuyệt đối trên từ ngoại; mô hình học nhãn giả "nhại" lỗi nhãn nhiều hơn (15–24% vs 9–13%).
  Ngoài kênh: tinh chỉnh trên nhãn giả một kênh làm **từ tiếng Việt kém đi** (Parakeet +0,53 điểm).

## 1. Dữ liệu và thiết lập (Ch2, một phần Ch3 3.1)

| ID | Kết quả | Nguồn | Đề xuất | Chốt |
|---|---|---|---|---|
| D1 | Số liệu thật VietSuperSpeech khác đề cương (giờ, số câu); RQ2 đổi sang audio ghép | `du_lieu/dataset_discrepancy.md` | Ch2 (một đoạn + bảng số thật) | |
| D2 | Lọc A1 (`excluded.tsv`), tách 29 video giữ riêng → val_unseen + clean-test 203 câu | `dataset_discrepancy.md`, `data_audit` mục 1 | Ch2 | |
| D3 | Clean-test hiệu đính tay: quy trình, công cụ tô chữ theo audio, cố vấn Whisper | `du_lieu/clean_test_correction_guide.md` | Ch2 (ngắn); ảnh công cụ PL | |
| D4 | Quy tắc chấm: `normalize_text` + `canon_tone` + alt_spellings + bỏ từ đệm; tách từ Việt/ngoại | `clean_test_results` mục 1 | Ch2 | |
| D5 | Rà soát pipeline sạch (0 giao nhau, CTC khả thi, tokenizer 0 unk…) | `data_audit` mục 1 | Ch2 một câu + PL bảng | |
| D6 | **100% một kênh Vietcetera** | `data_audit`, `so_sanh_hien_hanh` | Ch2 + Ch3 3.7 (đã viết) | |
| D7 | 40,9% câu train có từ tiếng Anh; Zipformer sai tiếng Anh hiếm | `data_audit` mục 4 | Ch2 (một câu) — dẫn sang RQ3 | |
| D8 | 11/203 câu clean-test trùng nội dung train (8-gram ≥ 50%) | `data_audit` mục 2 | **Bỏ** — người dùng chốt 19/10 không khai báo | ✅ đã chốt |
| D9 | Bảng 3.0 cấu hình encoder (kiểu Jiang) | `ch3_khung.md` 3.1 | Ch3 3.1 hoặc Ch2 2.3 [CHỌN] | |

## 2. RQ1 — Độ chính xác

| ID | Kết quả | Nguồn | Đề xuất | Chốt |
|---|---|---|---|---|
| A1 | Bảng 3.1: 10 ms, 4 encoder, ep37, CI | `clean_test_scored_2026-10-16_chung/` | **Ch3** | |
| A2 | Bảng 3.2: 40 ms, 3 seed, tb ± sd | như trên | **Ch3** | |
| A3 | Bảng 3.3 + Hình 3.2: so cặp (bootstrap + kiểm định dấu theo video) | + `video_sign_2026-10-17/` | **Ch3** | |
| A4 | sd seed Conformer PE ~3× (clean) / 5–8× (GS2) Mamba | `ch3_khung` 3.3.2, 3.3.6 | Ch3 (quan sát mô tả) | |
| A5 | val_unseen cho cùng bức tranh | Bảng 3.1–3.2 cột val_unseen | Ch3 (cột trong bảng) | |
| A6 | Bảng 3.4: beam + LM trên clean-test (cấu hình cố định) | `decode_v2a_s4*` | Ch3 bảng phụ | |
| A7 | Bảng giải mã đầy đủ trên nửa dev (greedy / tách từ dính / beam / beam+LM / beam 30, RTF CPU) | `glued_words` mục 3.1 | **PL** (Ch3 chỉ dẫn) | |
| A8 | Bảng 3.5: pre-train trên clean-test (Parakeet zs/FT, PhoWhisper) + so với 40 ms | `compare_pretrained_2026-10-19/` | **Ch3** | |
| A9 | Bảng 3.5b + mục 3.3.6: GS2 ngoài kênh, mọi hệ thống, Spearman 0,93 | `gs2_scored_2026-10-19/` | **Ch3** | |
| A10 | GS2 với LM chọn trên dev (LM rộng, 58 cấu hình) | `gs2_eval_2026-10-19/40ms_tune*` | Ch3 cột trong 3.5b; lưới dò → PL | |
| A11 | Số công bố của mô hình hiện hành (khác tập test) | `so_sanh_hien_hanh` mục A | Ch3 3.6 một câu hoặc **Bỏ** [CHỌN] | |
| A12 | v1 ep28, trung bình checkpoint ep20–29, Conformer 69 epoch | `avg_eval_v1_2026-10-13/`, `v2a_branch_2026-10-13/` | **PL** (khung 15/10 đã định) hoặc Bỏ [CHỌN] | |

## 3. RQ2 — Hiệu quả

| ID | Kết quả | Nguồn | Đề xuất | Chốt |
|---|---|---|---|---|
| B1 | Bảng 3.6: chi phí huấn luyện 7 cấu hình | `rq2_tables_2026-10-16/` | **Ch3** | |
| B2 | Hình 3.1: WER val_unseen theo GPU-giờ | `fig_wer_gpu_hours.png` | **Ch3** | |
| B3 | Bảng 3.7 + Hình 3.3: độ trễ, VRAM theo độ dài 5–3.600 s, OOM | `rq2_final_2026-10-13/`, `fig_3_4_latency_vram.png` | **Ch3** | |
| B4 | Điểm giao từng cặp (nội suy + ngưỡng 1,5×) | `rq2_ket_qua_cuoi` | Ch3 (trong lời) + PL bảng đủ | |
| B5 | Hình 3.4: WER – độ trễ trên câu 15 s | `fig_3_5_wer_rtf.png` | **Ch3** | |
| B6 | Đối chiếu Jiang 2024 (ngưỡng theo độ phân giải) | `ch3_khung` 3.6 | **Ch3 3.6** | |
| B7 | Bảng điều kiện số học (Mamba fp32, attention fp16, Parakeet fp32, cuDNN…) — L7 phần còn lại | `rq2_ket_qua_cuoi` | PL (Ch3 dẫn) | |
| B8 | Đo tốc độ train 08/10: lấy mẫu xuống 4× tăng tốc Mamba 4,0× / ConExt 3,5× / Conformer 2,6×; khối Mamba fp16 nhanh 1,4–1,5× | `subsample_speed_2026-10-08.md` | Ch3 3.4.1 một câu (giải thích vì sao 10 ms đắt với Mamba) + PL [CHỌN] | |
| B9 | Parakeet: chi phí suy luận (fp32, OOM ~585 s), tinh chỉnh 7 GPU-giờ | Bảng 3.7 dòng cuối | Ch3 (đã có dòng) | |
| B10 | RQ2 pilot 05/10 | `rq2_pilot_2026-10-05.md` | **Bỏ** (thay bởi B3) | |

## 4. RQ3 — Lỗi và chất lượng nhãn

| ID | Kết quả | Nguồn | Đề xuất | Chốt |
|---|---|---|---|---|
| C1 | Bảng 3.8: S/D/I, chỉ sai thanh, từ Việt/ngoại, token không phải âm tiết | `error_analysis/clean_test_2026-10-16/`, `rq3_phan_ra_loi` | **Ch3** | |
| C2 | Phân rã theo thành phần âm tiết (âm đầu/vần/thanh), cặp nhầm lẫn hư từ | `rq3_phan_ra_loi` | Ch3 (lời) + **PL** bảng đủ | |
| C3 | Từ dính: nguyên nhân tokenizer, LM xoá gần hết | `glued_words` mục 1, 3 | Ch3 (lời, trong C1) | |
| C4 | Bảng 3.9: L1 nhãn giả sai 1,77% (Việt 0,65 / ngoại 37), L2 không vượt thầy, L3 nhại 15–24% vs 9–13%, L4 Spearman 0,99 | `label_echo_2026-10-17/`, `clean_test_results` | **Ch3** | |
| C5 | Parakeet FT vs zs ngoài kênh: tổng −0,51, từ Việt **+0,53** (kém đi), lợi chỉ ở từ ngoại | `so_sanh_hien_hanh` B.3c | **Ch3 3.5.2** (đã viết) | |
| C6 | Lỗi nhãn tiếng Anh của Zipformer ("dịch mù", 8.223 từ hiếm ≤ 2 lần) | `data_audit` mục 4 | Ch3 3.5.2 một câu hoặc Ch2 (D7) [CHỌN] | |
| C7 | CR-CTC / phương án huấn luyện chữa từ dính (chưa chạy) | `glued_words` mục 2, 3.2 | **Bỏ** khỏi Ch3; 1 câu "hướng phát triển" ở Kết luận | |

## 5. Chương 4 và khác

| ID | Kết quả | Nguồn | Đề xuất | Chốt |
|---|---|---|---|---|
| E1 | Demo 7 mô hình ep37 + beam + LM (`src/demo/app.py`), thu âm trực tiếp | `Plan.md` 16/10 | **Ch4** | |
| E2 | Thử 2 câu audio ngoài bộ (`data/Test_micro/`): cùng kênh 19–26%, khác kênh 28–39% | `Plan.md` 16/10 | Ch4 minh hoạ (định tính) hoặc Bỏ [CHỌN] — GS2 đã đo việc này đúng cách | |
| E3 | Gộp log-prob nhiều checkpoint: giúp greedy, hại beam + LM | `Plan.md` 16/10 | **Bỏ** | |
| E4 | Dashboard GVHD | artifact | Không vào khóa luận; dùng khi gặp GVHD | |

## 6. Không trình bày (lịch sử — giữ ở repo, Ch3 không kể)

Trial 05/10, chẩn đoán "vì sao ConExt kém B1" (note gap mục 1–8), công thức v1 → v2a và các sự cố Kaggle, lần chấm
15/10 (40 ms 1 seed), ep28 cũ trong bảng chính. **Người dùng 20/10: không khai** "thứ tự quyết định sau khi thấy v1" và
"sự cố thấy WER relPE sớm (13/10)" — các lần chốt với AI là để định nghĩa lệnh chạy, không phải thời điểm ra quyết định
nghiên cứu. Giới hạn về **thiết kế** (40 ms trộn 4 biến, nhánh 10 ms rẽ từ v1, Conformer không PE phi chuẩn…) vẫn giữ.

## 7. Câu hỏi cần người dùng chốt

1. Duyệt cột **Chốt** (đặc biệt các dòng [CHỌN]: D9, A11, A12, B8, C6, E2).
2. Phụ lục: một phụ lục "kết quả bổ sung" gom A7, A10 (lưới), A12, B4, B7, C2 — hay tách nhiều phụ lục?
3. Thêm mô hình fine-tune: AI nghiêng **không** (C5 đã báo được từ một mô hình, ghi rõ giới hạn).
</content>
</invoke>
