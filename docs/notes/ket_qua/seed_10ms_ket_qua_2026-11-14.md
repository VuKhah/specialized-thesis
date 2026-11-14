# Seed 43, 44 cấu hình 10 ms — kết quả (2026-11-14)

Chấm theo quy tắc chốt trước `seed_10ms_quy_tac_2026-11-12.md` (viết 12/11 sau khi đẩy run, trước mọi WER seed mới).
Số: `reports/results/clean_test_scored_2026-11-14_seed10ms/`, `reports/results/gs2_scored_2026-11-14_seed10ms/`; greedy
từ kernel `eval-gs2-10ms-seeds` (`reports/results/gs2_eval_2026-10-19/10ms_seeds/`); log train
`reports/results/seed_10ms_2026-11-12/`.

## 1. Toàn vẹn

- 6 run đủ 38 epoch (B1, Conformer PE 3 phiên; ConExt 2 phiên), rc 0, resume đúng, 0 step loss không hữu hạn; checkpoint
  epoch 37, số tham số khớp Bảng 3.2. Commit `0090bd75`, image ghim (torch 2.11+cu128).
- Chấm lại toàn bộ bằng code đã sửa: 29 cột clean-test cũ, mọi cặp và CI 40 ms **trùng tuyệt đối** bản 16/10; 34 cột GS2 và
  cặp 40 ms trùng bản 19/10.

## 2. WER (%), greedy, ep37

| Encoder 10 ms | Clean-test s42 / s43 / s44 | Clean-test tb ± sd | GS2 tb ± sd | val tb ± sd | val_unseen tb ± sd |
|---|---|---|---|---|---|
| B1 | 14,32 / 15,03 / 14,79 | 14,71 ± 0,36 | 30,09 ± 0,77 | 13,06 ± 0,31 | 12,94 ± 0,36 |
| ConExtBiMamba | 17,05 / 17,38 / 17,60 | 17,34 ± 0,28 | 34,38 ± 0,81 | 15,76 ± 0,44 | 15,46 ± 0,37 |
| Conformer PE | 16,94 / 20,38 / 16,72 | 18,01 ± 2,06 | 35,93 ± 3,59 | 16,35 ± 2,16 | 16,12 ± 2,03 |

GS2 từng seed: B1 29,26 / 30,79 / 30,21; ConExt 33,49 / 35,07 / 34,59; Conformer PE 34,17 / 40,07 / 33,56.
Conformer không PE (ablation) giữ 1 seed: 22,35 clean-test, 41,64 GS2.

## 3. So cặp 10 ms — bootstrap hai tầng (quy tắc mục 2 điều 3)

| Cặp (A − B) | Clean-test [CI 95%] | cặp seed cùng dấu | GS2 [CI 95%] | Kết luận (clean-test) |
|---|---|---|---|---|
| B1 − ConExtBiMamba | −2,63 [−3,63; −1,70] | 9/9 | −4,29 [−5,88; −2,63] | A tốt hơn |
| B1 − Conformer PE | −3,30 [−6,42; −1,32] | 9/9 | −5,84 [−10,89; −2,68] | A tốt hơn |
| ConExtBiMamba − Conformer PE | −0,67 [−3,72; +1,25] | 6/9 | −1,55 [−6,66; +1,59] | không phân biệt được |

So với bản 1 seed (Bảng 3.3 hiện hành): **cùng kết luận cả ba cặp**; CI rộng hơn vì gồm dao động seed.

## 4. Nhận xét (mô tả, không thêm phép thử)

- Lợi thế độ chính xác của B1 ở 10 ms **không do một seed**: thấp hơn ở cả 9 cặp seed với ConExt và với Conformer PE.
- Đóng góp 3 ("thứ hạng đổi theo cấu hình") nay đo cùng thủ tục ở hai cấu hình (3 seed, hai tầng): 10 ms B1 tốt hơn hai
  encoder còn lại; 40 ms ba cặp không phân biệt được.
- Conformer PE dao động theo seed lớn: sd 2,06 (clean-test) / 3,59 (GS2) / 2,16 (val) so với 0,28–0,81 của hai Mamba;
  seed 43 kém ở **cả** val (18,84), val_unseen, clean-test, GS2 → run yếu thật, không phải nhiễu của một tập. Cùng chiều với
  40 ms (sd 0,46 vs 0,14–0,18). 3 seed → chỉ là quan sát, không kiểm định.
- Chưa tính: các phép so phụ 3.3.2 (hiệu-của-hiệu 10 − 40 ms, mức giảm 10 → 40 ms từng encoder) bằng hai tầng; tương quan
  hạng Spearman 3.3.4 — làm khi sửa quyển, ghi là mô tả.
