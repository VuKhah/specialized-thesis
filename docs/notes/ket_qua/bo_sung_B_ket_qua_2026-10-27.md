# Bổ sung B — mở hộp đen Mamba: kết quả (2026-10-27)

Quy tắc chốt trước: `bo_sung_AB_quy_tac_2026-10-27.md` mục B và mục "Sửa đổi" (27/10 10:40 — B, ghi trước khi tính).
Mô tả, không kiểm định nhân quả. Code `src/analysis/mamba_blackbox.py`; số `reports/results/mamba_blackbox_2026-10-27/`;
hình `reports/figures/mamba_blackbox/`.

## 1. Đã làm

- **Mô hình** (`checkpoints/final/`): B1, ConExtBiMamba, Conformer PE × {40 ms seed 42, 10 ms}, đều ep37. CPU fp32, 2 luồng;
  khối Mamba qua `mamba_ref.py`.
- **Câu**: 30 câu `val_unseen` (`random.Random(42).sample` trên 3.011 câu, giữ thứ tự rút; 16 video; 10,2–15,0 s; không câu
  nào thuộc clean-test) → `utterances.tsv`. Câu minh hoạ = dòng 1 (`train:56756`, 12,6 s). 19/30 file audio chưa có ở
  cache local, tải lẻ từ HF đúng revision pin.
- **Nhãn khung** theo căn chỉnh greedy CTC của chính từng mô hình: khung phát token có mảnh bắt đầu bằng "▁" = bắt đầu
  từ ("từ" = đơn vị cách nhau bởi khoảng trắng, gần như âm tiết); ranh giới = ±1 khung quanh đó; lặng = P(blank) > 0,95
  ngoài ranh giới; còn lại = trong từ.
- **M1 / M2** mỗi khối Mamba (lớp × chiều): Δ_t = trung bình 512 kênh của Δ sau softplus (khối ngược đảo về trục thời gian
  gốc); tỉ số trong từng câu → trung bình 30 câu, CI 95% bootstrap theo câu (1.000 lần). CI chứa 1 → không phân biệt được
  với Δ trong từ.
- **M3** mỗi lớp (giây): Conformer = trung bình theo 4 đầu và theo t của Σ_s a(t, s)·|t − s|, a = trọng số sau softmax của
  MHSA relPE. Mamba = cùng công thức trên attention ẩn α(t, s) = Σ_n C_t[n]·exp(A_n·Σ_{k=s+1..t} Δ_k)·Δ_s·B_s[n]
  (Ali, Zimerman, Wolf, ACL 2025, mục 3.1, pt. 14/16; rời rạc hoá pt. 7 = `selective_scan_ref`), |α| chuẩn hoá tổng hàng
  = 1, từng chiều riêng, trung bình theo kênh: 40 ms đủ 512 kênh, 10 ms 128 kênh rút một lần (seed 42). Nhân 0,04 / 0,01 s.
  Tính đúng (không cắt): tách exp theo khối 16 khung để phần ngoài khối chéo thành nhân ma trận hạng N; khớp bản tính thẳng
  tới 2e-7.

## 2. Kiểm

- Hook không đổi đầu ra: sai lệch tuyệt đối tối đa 0 ở cả 6 mô hình (câu minh hoạ `train:56756`, 12,6 s).
- Attention ẩn tính theo khối khớp bản tính thẳng (sai số tương đối ≤ 7,4e-7); attention Conformer dựng lại khớp đầu ra MHSA
  (≤ 5,6e-7), tổng hàng = 1 (≤ 4,2e-7). Chi tiết: `reports/results/mamba_blackbox_2026-10-27/checks.json`.
- Thời gian CPU (2 luồng, 30 câu): 40 ms — B1 570 s, ConExt 202 s, Conformer 34 s; 10 ms — 1.372 / 387 / 58 s.

## 3. Kết quả (chỉ mô tả; CI 95% bootstrap theo câu, 30 câu)

### M1, M2 — Δ quanh ranh giới từ và ở khung lặng (số theo từng khối: `m1_m2.csv`)

| Mô hình | Chiều | M1 tb | khối CI > 1 / < 1 | M2 tb | khối CI > 1 / < 1 |
|---|---|---|---|---|---|
| B1 40 ms | xuôi | 1,01 | 3 / 1 (của 14) | 0,97 | 1 / 7 |
| B1 40 ms | ngược | 1,00 | 3 / 3 | 0,98 | 0 / 7 |
| ConExt 40 ms | xuôi | 1,02 | 3 / 0 (của 6) | 0,90 | 0 / 6 |
| ConExt 40 ms | ngược | 1,00 | 3 / 1 | 0,93 | 0 / 6 |
| B1 10 ms | xuôi | 0,99 | 4 / 9 | 1,05 | 7 / 1 |
| B1 10 ms | ngược | 1,19 | 4 / 4 | 1,15 | 9 / 3 |
| ConExt 10 ms | xuôi | 0,97 | 2 / 3 | 0,98 | 3 / 3 |
| ConExt 10 ms | ngược | 0,96 | 1 / 5 | 1,00 | 1 / 2 |

1. **Ranh giới từ (M1):** Δ ở ranh giới gần bằng Δ trong từ (tb 0,96–1,02; riêng B1 10 ms ngược 1,19); các khối lệch khỏi 1
   chia cả hai phía → **không thấy mẫu "reset ở ranh giới từ" nhất quán**.
2. **Khung lặng (M2), 40 ms:** Δ ở khung lặng nhỏ hơn trong từ ở **mọi khối ConExt (12/12, tb 0,90–0,93)** và một nửa khối
   B1 (14/28; chỉ 1 khối lớn hơn). Theo Gu & Dao 2023 mục 3.5.2, Δ nhỏ = giữ trạng thái, bỏ qua đầu vào hiện tại → khớp với
   việc mô hình "lướt qua" đoạn lặng. **Ở 10 ms ngược lại hoặc lẫn lộn** (B1: 16/28 khối M2 > 1). Vì sao khác giữa hai cấu
   hình: chưa giải thích được.

### M3 — khoảng cách hiệu dụng (giây; theo từng lớp: `m3.csv`)

| Mô hình | Lớp đầu | Lớp giữa | Lớp cuối | Tb các lớp |
|---|---|---|---|---|
| B1 40 ms xuôi / ngược | 1,98 / 1,76 | 1,57 / 0,82 | 0,43 / 0,42 | 1,19 / 1,05 |
| ConExt 40 ms xuôi / ngược | 1,99 / 1,80 | 1,77 / 1,50 | 0,89 / 1,01 | 1,39 / 1,30 |
| Conformer PE 40 ms | 2,82 | 3,34 | 2,38 | 2,70 |
| B1 10 ms xuôi / ngược | 1,04 / 1,31 | 0,70 / 0,47 | 0,19 / 0,19 | 0,60 / 0,58 |
| ConExt 10 ms xuôi / ngược | 0,85 / 1,44 | 1,12 / 0,89 | 0,44 / 0,37 | 0,81 / 0,73 |
| Conformer PE 10 ms | 3,78 | 2,83 | 1,92 | 2,85 |

3. **Conformer nhìn rộng ~2–3 s ở mọi lớp** (tb 2,7–2,9 s, cả hai cấu hình); **Mamba hẹp dần theo độ sâu**: ~1–2 s ở lớp
   đầu xuống 0,2–0,4 s (B1) / 0,4–1,0 s (ConExt) ở lớp cuối — cỡ một hai âm tiết.
4. **Đổi 40 → 10 ms:** khoảng cách Mamba tính theo giây giảm khoảng một nửa (B1 tb ~1,1 → ~0,6 s), Conformer gần như không đổi
   (2,70 → 2,85 s). Tính theo số khung thì Mamba ở 10 ms lại nhìn xa hơn (~60 so với ~28 khung).
5. **Lưu ý khi so:** |α| chuẩn hoá của Mamba và trọng số softmax của Conformer là hai đại lượng khác bản chất → M3 chỉ so được
   hình dạng theo lớp và bậc độ lớn (suy luận). Không nối M3 với chênh WER ở 10 ms (B1 tốt hơn Conformer PE) — đó là câu hỏi
   mở, không phải kết luận.

### Hình

`reports/figures/mamba_blackbox/fig_a_delta_cau_minh_hoa.png` (Δ khối đầu/giữa/cuối + vạch bắt đầu từ),
`fig_b_attention_lop_giua_40ms.png` (attention Conformer cạnh attention ẩn B1, lớp giữa),
`fig_c_m3_theo_lop.png` (M3 theo độ sâu tương đối, 6 mô hình; vẽ bằng `scripts/fig_mamba_m3.py` từ `m3.csv`).
