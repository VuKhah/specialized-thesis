# Đánh đổi độ chính xác – chi phí: rút ra được gì cho người triển khai (bản xem trước, 2026-10-20)

Mục đích: trả lời câu "từ kết quả đó nhận xét được gì — với tài nguyên hạn chế, chấp nhận đánh đổi bao nhiêu độ chính xác
để đổi lấy tốc độ / chi phí". **Không có số mới**: mọi số lấy từ lần chấm chung clean-test 16/10, `gs2_scored_2026-10-19/`,
`rq2_tables_2026-10-16/` (Bảng 3.6, 3.7). Chỗ nào là suy luận hoặc chưa đo ghi rõ **[suy luận]** / **[chưa đo]**. Khi
viết Ch3, phần này thành mục 3.4.3 mở rộng + một đoạn trong 3.6; khuyến nghị cuối thành phần đầu Ch4.

## 1. Bảng tổng hợp các trục chi phí (một dòng một hệ thống)

WER: clean-test (trong kênh) / GS2 (ngoài kênh). 40 ms: trung bình 3 seed. Độ trễ: T4, batch 1, trung vị.

| Hệ thống | Tham số | WER greedy trong / ngoài | WER + LM trong / ngoài¹ | GPU-giờ huấn luyện (2×T4) | Độ trễ câu 15 s | 1 giờ audio | Phụ thuộc |
|---|---|---|---|---|---|---|---|
| ConExtBiMamba 40 ms | 14,4M | 12,91 / 27,90 | 10,95 / 21,39 | **4,89** | **20 ms** | **1,2 s, 8,7 GiB** | CUDA + `mamba-ssm` |
| Conformer PE 40 ms | 14,9M | 12,64 / 27,77 | **10,59 / 20,50** | 5,16 | 22 ms | hết bộ nhớ từ ~656 s | PyTorch thuần (chạy CPU được) |
| B1 Mamba 40 ms | 14,4M | 12,66 / 28,27 | 11,17 / 22,01 | 5,93 | 29 ms | 1,6 s, 8,7 GiB | CUDA + `mamba-ssm` |
| B1 Mamba 10 ms | 12,5M | 14,32 / 29,26 | — | 21,33 | 26 ms | 5,2 s, 5,7 GiB | CUDA + `mamba-ssm` |
| ConExtBiMamba 10 ms | 12,5M | 17,05 / 33,49 | — | 12,75 | 20 ms | 3,4 s, 6,0 GiB | CUDA + `mamba-ssm` |
| Conformer PE 10 ms | 13,0M | 16,94 / 34,17 | — | 19,20 | 30 ms | hết bộ nhớ từ ~165 s | PyTorch thuần |
| Parakeet-0.6B tinh chỉnh | 609M | **9,43 / 12,15** | — | ~7 (tinh chỉnh) + mô hình có sẵn | 95 ms (fp32)² | hết bộ nhớ từ ~585 s | NeMo, mô hình 2,3 GB |
| Parakeet-0.6B dùng trực tiếp | 609M | 13,78 / 12,66 | — | 0 | 95 ms (fp32)² | hết bộ nhớ từ ~585 s | NeMo |
| PhoWhisper-small dùng trực tiếp | 244M | 14,86 / 12,63 | — | 0 | [chưa đo có kiểm soát]³ | [chưa đo] | Transformers, giải mã tự hồi quy |

¹ Beam 10 + từ điển + LM 3-gram. Trong kênh: cấu hình cố định (lmw 0,8 / ws 1,0); ngoài kênh: cấu hình chọn trên dev GS2.
Giải mã chạy CPU, RTF ~0,022–0,026 mỗi luồng (nửa dev val_unseen, `glued_words` mục 3.1).
² Parakeet đo fp32 vì fp16 tràn số → "chậm hơn 3–5×" trộn cả kích thước lẫn số học.
³ Chỉ có số thô từ kernel GS2 (gồm đọc file, độ dài câu khác nhau): PhoWhisper chậm hơn Parakeet khoảng 5–6 lần trên mỗi GPU
(3.553 s trên 2 GPU so với 1.275 s trên 1 GPU cho cùng ~11,7 giờ audio). Chỉ dùng như bậc độ lớn **[suy luận]**.

## 2. Năm nhận xét đánh đổi

### N1. Cấu hình 10 ms bị lấn át ở mọi trục — không có gì để đánh đổi

Với cùng encoder, 40 ms vừa **chính xác hơn** (1,7–4,3 điểm trong kênh; 1,0–6,4 điểm ngoài kênh) vừa **rẻ hơn** khi huấn
luyện (2,6–3,7 lần ít GPU-giờ hơn: B1 21,3 → 5,9; ConExt 12,8 → 4,9; Conformer PE 19,2 → 5,2) và **không chậm hơn** trên câu
ngắn (20–30 ms ở cả hai cấu hình). Trên audio dài, 40 ms nhanh hơn 2,9–3,2 lần (1 giờ: ConExt 3,4 → 1,2 s; B1 5,2 → 1,6 s).
Điểm duy nhất 10 ms thắng là VRAM suy luận ở 1 giờ audio (5,7–6,0 so với 8,7 GiB), vì khối lấy mẫu xuống fp16 tốn bộ nhớ
hơn phần nó tiết kiệm cho khối Mamba **[suy luận từ note RQ2]**. → Với ASR câu hội thoại, **không có lý do chọn 10 ms**;
giá trị của 10 ms trong đề tài là khoa học (kiểm thứ hạng theo độ phân giải, RQ1), không phải thực dụng.

### N2. Ở 40 ms, độ chính xác không phân biệt được → chọn theo chi phí và triển khai, và ConExtBiMamba lấn át B1

Ba encoder 40 ms không phân biệt được về WER (greedy, trong lẫn ngoài kênh). Khi độ chính xác ngang nhau, quyết định nằm ở
chi phí:
- **ConExtBiMamba lấn át B1** ở mọi trục chi phí: huấn luyện rẻ hơn 18% (4,89 so với 5,93 GPU-giờ), câu ngắn nhanh hơn
  ~30% (20 so với 29 ms), audio dài nhanh hơn ~28% (1 giờ: 1,18 so với 1,65 s), cùng VRAM — trong khi WER không phân
  biệt được. Không có tình huống nào trong dữ liệu mà B1 40 ms là lựa chọn tốt hơn.
- **ConExtBiMamba vs Conformer PE** là đánh đổi thật nhưng theo *loại* tài nguyên, không theo độ chính xác: ConExt rẻ hơn
  5% GPU-giờ (nhỏ hơn dao động máy Kaggle ~7%, coi như bằng) và xử lý được audio dài; Conformer PE không cần thư viện CUDA
  riêng và chạy được trên CPU. Với giải mã có LM, Conformer PE thấp hơn 0,4 điểm trong kênh (không phân biệt được) và 0,9
  điểm ngoài kênh (CI sát 0, nhạy cấu hình giải mã) — chênh lệch nhỏ hơn mọi khác biệt chi phí ở trên.

### N3. Đòn bẩy rẻ nhất là bộ giải mã, không phải encoder

Thêm beam 10 + từ điển + LM 3-gram giảm WER **1,5–2,1 điểm trong kênh** và **6,3–7,3 điểm ngoài kênh** (greedy → LM chọn trên
dev), với chi phí chỉ là CPU (RTF ~0,025 mỗi luồng; LM dựng trong vài phút từ văn bản có sẵn), không cần GPU, không huấn
luyện lại. So sánh: mọi khác biệt giữa các encoder 40 ms đều < 1 điểm. Mở rộng beam 10 → 30 chỉ thêm ~0,2 điểm với RTF ×5 —
không đáng. → **Với ngân sách hạn chế, ưu tiên đầu tư vào giải mã (LM, từ điển) trước khi đổi kiến trúc encoder.**

### N4. Mô hình nhỏ huấn luyện từ đầu vs mô hình lớn huấn luyện trước — đánh đổi phụ thuộc kênh

Đây là câu "chấp nhận mất bao nhiêu độ chính xác" thật sự của đề tài. Lấy hệ tốt nhất mỗi nhóm (Conformer PE 40 ms + LM vs
Parakeet tinh chỉnh, greedy):

| | Trong kênh (clean-test) | Ngoài kênh (GS2) |
|---|---|---|
| WER mô hình 12M + LM | 10,59 | 20,50 |
| WER Parakeet tinh chỉnh | 9,43 | 12,15 |
| **Độ chính xác phải nhường** | **+1,2 điểm (tương đối +12%)** | **+8,4 điểm (tương đối +69%)** |
| Đổi lại | ít hơn ~41 lần tham số (14,9M so với 609M); câu ngắn nhanh hơn ~4 lần (22 so với 95 ms, Parakeet fp32); không cần mô hình huấn luyện trước 2,3 GB; huấn luyện ~5 GPU-giờ trên T4 | như bên trái |

→ **Trong kênh** (dữ liệu triển khai giống dữ liệu huấn luyện): nhường ~1,2 điểm để đổi lấy mô hình nhỏ hơn 41 lần và
nhanh hơn ~4 lần là đánh đổi hợp lý khi tài nguyên suy luận hạn chế (thiết bị biên, chi phí theo giờ GPU, nhiều luồng song
song). **Ngoài kênh**: nhường 8,4 điểm (WER tăng 69% tương đối) khó chấp nhận — nếu nguồn audio triển khai đa dạng, mô hình
huấn luyện trước (kể cả dùng trực tiếp: Parakeet 12,66%, PhoWhisper 12,63%) là lựa chọn đúng dù đắt hơn. Nói cách khác,
**điều kiện để mô hình nhỏ đáng dùng không phải là tài nguyên, mà là dữ liệu triển khai có cùng kênh với dữ liệu huấn
luyện.**

Kèm hai lưu ý: (a) tốc độ Parakeet đo ở fp32 (fp16 tràn số), nên "nhanh hơn ~4 lần" là cận trên của lợi thế do kích thước
**[suy luận]**; (b) Parakeet chưa thử giải mã với LM — khoảng cách thật có thể rộng hơn.

### N5. Lợi thế tốc độ của Mamba chỉ có giá trị khi audio dài; trên câu ngắn mọi mô hình đã "đủ nhanh"

Trên câu 15 s, độ trễ mọi mô hình 12M là 15–30 ms (RTF ≤ 0,002) — nhanh hơn thời gian thực hàng trăm lần, kể cả Parakeet
(RTF 0,006). Ở vùng này, chênh 10 ms giữa các encoder **không đổi được trải nghiệm** của người dùng **[suy luận]**; chi phí
cố định mỗi lần chạy chiếm phần lớn. Lợi thế của Mamba trở thành *khả năng* chứ không chỉ *tốc độ* khi audio dài: ConExt /
B1 40 ms xử lý trọn 1 giờ trong 1,2–1,6 s với 8,7 GiB, trong khi Conformer PE và Parakeet hết bộ nhớ T4 từ khoảng 10 phút.
Lưu ý độ chính xác trên audio dài **[chưa đo]** — đề tài chỉ đo chi phí ở vùng này.

## 3. Khuyến nghị theo tình huống (bản cho Ch4, luôn kèm điều kiện "một bộ dữ liệu, ~12M, CTC, T4, 1–3 seed")

| Tình huống / ràng buộc | Lựa chọn | Căn cứ |
|---|---|---|
| Ngân sách huấn luyện nhỏ, câu ngắn, cùng kênh | **40 ms** (bất kỳ encoder) + LM; ưu tiên ConExtBiMamba nếu có GPU CUDA | N1, N2, N3 |
| Triển khai không có GPU CUDA / không cài được `mamba-ssm` | **Conformer PE 40 ms** + LM | N2 (tốc độ CPU **[chưa đo]**) |
| Audio dài không chia đoạn (podcast, ghi âm cuộc họp) trên GPU 16 GB | **ConExtBiMamba 40 ms** | N5; độ chính xác audio dài chưa đo |
| Nguồn audio đa dạng, khác kênh huấn luyện | **Mô hình huấn luyện trước** (Parakeet / PhoWhisper) | N4 |
| Cần độ chính xác cao nhất trong kênh, chấp nhận chi phí | **Parakeet tinh chỉnh** | N4 |
| Muốn cải thiện thêm mà không có GPU | **Cải thiện giải mã** (LM, từ điển) trước khi đổi encoder | N3 |

## 4. Giới hạn của các nhận xét trên

- Độ trễ đo trên một GPU T4, batch 1; batch lớn, CUDA graph hoặc biên dịch có thể đổi thứ hạng tốc độ trên câu ngắn.
- Chưa đo tốc độ trên CPU, nên khuyến nghị "Conformer PE cho CPU" dựa trên khả năng chạy, không dựa trên số đo.
- Chi phí huấn luyện đo trên Kaggle, dao động máy ~7%; mọi chênh lệch GPU-giờ < 10% coi như bằng nhau.
- So với mô hình huấn luyện trước là khác điều kiện (quy mô, dữ liệu, độ phân giải) — đây là phép so *thực dụng*, không phải
  so kiến trúc.

## 5. Cần người dùng chốt

1. Giữ cách trình bày theo "5 nhận xét + bảng tình huống" hay gộp vào 3.4.3 / 3.6 hiện có?
2. N4 (đánh đổi phụ thuộc kênh) là nhận xét mạnh nhất — có đưa lên Kết luận / tóm tắt không?
3. Có vẽ thêm một hình Pareto (WER theo GPU-giờ huấn luyện, hoặc WER theo độ trễ có cả nhóm huấn luyện trước) không —
   0 GPU, từ số đã có.
</content>
</invoke>
