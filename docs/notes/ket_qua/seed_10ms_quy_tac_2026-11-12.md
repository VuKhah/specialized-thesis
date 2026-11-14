# Seed 43, 44 cho cấu hình 10 ms — quy tắc chốt trước (2026-11-12)

Viết 12/11, **sau khi đẩy 6 run (22:18), trước khi có bất kỳ WER nào của seed mới**. Lý do mở lại: GVHD buổi 07/11 bắt
panel 10 ms của Hình 3.1 ("một seed, đứng một mình chỉ là một số"); người dùng chốt 12/11 thêm seed, mở lại quyết định
16/10 ("10 ms 1 seed, không cổng seed") và đóng băng GPU 25/10. Ghi chú buổi gặp: `docs/notes/trao_doi/gap_thay_2026-11-07.md`
(local). Quy tắc 40 ms gốc: `conextbimamba_gap_2026-10-12.md` mục 9.6.

## 1. Run

| Encoder | Seed | Tài khoản | Experiment |
|---|---|---|---|
| B1 | 43 / 44 | A / B | `v2a_mamba_seed{43,44}` |
| Conformer PE | 43 / 44 | C / D | `v2a_conformer_relpos_seed{43,44}` |
| ConExtBiMamba | 43, 44 | E (song song) | `v2a_conextbimamba_seed{43,44}` |

- Config `configs/v2a/model_{mamba,conformer_relpos,conextbimamba}.yaml` y nguyên, chỉ đổi `--seed`; commit `0090bd75`
  (cùng đợt seed 40 ms); image Kaggle ghim `PINNED_IMAGE` trong `scripts/kaggle/train_full/launch.py` (torch 2.11+cu128,
  cùng image mọi run 10/2026 — image mặc định 12/11 đã lên cu130, wheel mamba không import được); `--from_scratch`.
- **Không chạy Conformer không PE** (ablation, hiệu −5,4 điểm đã rõ; giữ 1 seed, ghi hạn chế).
- **Khác biệt thủ tục phải khai:** seed 42 của B1/ConExtBiMamba đi 30 epoch tốc độ học hằng (commit `7660a6b`/`bb8d0eb`)
  rồi rẽ nhánh ep29 kèm trạng thái bộ tối ưu vào 8 epoch giảm; seed 43/44 chạy một mạch 38 epoch. Lịch tốc độ học theo
  bước giống hệt; code model giữa hai commit chỉ đổi cấu trúc (thêm `layer_hook`, không đổi phép tính — đã xem diff
  `mamba_encoder.py`). Conformer PE seed 42 cũng train từ đầu nên cùng thủ tục.
- Run lỗi kỹ thuật (loss không hữu hạn, không đủ 38 epoch) chạy lại **cùng seed**, khai. Không thay seed vì run "xấu".

## 2. Chấm

1. Checkpoint **ep37** mọi run. Không chọn gì trên clean-test.
2. Báo **trung bình ± độ lệch chuẩn 3 seed** (42, 43, 44) trên clean-test, val, val_unseen, GigaSpeech 2 (greedy) — như
   dòng 40 ms của Bảng 3.2; số từng seed ở phụ lục. Beam + LM ở 10 ms: không chạy (như cũ, "–").
3. **"A tốt hơn B" ở 10 ms theo đúng 9.6 điều 4** (bootstrap hai tầng: lấy lại 29 video × chọn ngẫu nhiên 1 trong 3 seed
   cho mỗi bên, 10.000 lần, seed bootstrap 42). CI chứa 0 → "không phân biệt được ở 3 seed". **Thay 9.6 điều 6** (ngưỡng
   2 điểm + CI một seed) cho bảng chính — ngưỡng đó chỉ là chỗ dựa khi thiếu seed. Kết quả 1 seed cũ giữ trong phụ lục /
   nhật ký để truy vết, không xoá.
4. Kèm, chỉ mô tả: bảng 9 hiệu theo cặp seed (3 × 3), số cặp cùng dấu (9.6 điều 5).
5. Các phép so phụ ở 3.3.2 (hiệu-của-hiệu 10 ms − 40 ms; mức giảm 10 → 40 ms từng encoder) tính lại bằng bootstrap hai
   tầng; vẫn ghi là **mô tả, tính sau khi đã thấy Bảng 3.3**.
6. GS2: cùng thủ tục điều 3 (bootstrap theo nhóm như bản 40 ms hiện hành của mục 3.3.4).
7. RQ2 (độ trễ/bộ nhớ) không đổi — không phụ thuộc trọng số.

## 3. Cách dùng kết quả

- **Báo nguyên dù bất lợi cho Mamba.** Nếu lợi thế B1 ở 10 ms không còn → viết lại đóng góp 3 ("thứ hạng đổi theo cấu
  hình"), 3.3.2, 4.1, Kết luận, Tóm tắt, slide; không giữ câu cũ.
- **Chỉ dùng khi đủ 6 run.** Không đưa một phần seed vào bảng chính (tránh chọn lọc). **Mốc dừng: hết ngày 17/11** — chưa
  đủ 6 run ep37 đã chấm → giữ bản 1 seed + hạn chế như hiện tại, seed mới (nếu xong sau) chỉ ghi vào nhật ký.
- Hình 3.1 vẽ lại sau khi có số: hai panel cùng kiểu CI (quyết định B kéo theo).

## 4. Minh bạch thứ tự

Lúc viết: đã thấy log **kernel kiểm** `train-full-probe2-*` (12/11 21:31–22:16, ~15 phút train epoch 0, seed 43/44,
experiment `probe_*`): loss train epoch 0 và s/bước — **không có WER**, không có checkpoint hết epoch. Kernel kiểm không
dùng cho kết quả. Log: `reports/results/probe_10ms_seed_2026-11-12/`.
