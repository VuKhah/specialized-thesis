# ARCHITECTURE.md — Sơ đồ & luồng dữ liệu

Cập nhật lần cuối: 2026-10-05 (speed perturbation + bucketing + kiểm định dạng audio); 2026-10-04 (bước 3 code dùng chung + front-end CMVN/SpecAugment,
chưa commit; trước đó đối chiếu commit `139f018`). Các
shape/số liệu dưới đây lấy từ code và từ lần chạy thử thật, không suy đoán.
Đổi luồng dữ liệu, shape hay interface thì sửa file này (xem
`docs/CONVENTIONS.md` mục 1). Trạng thái tiến độ ở `Plan.md`/`TODO.md`, không
ghi ở đây.

## 1. Bức tranh tổng thể

Một pipeline CTC duy nhất; hai thí nghiệm chỉ khác nhau ở encoder.

```mermaid
flowchart TD
    W["waveform [B, S] + waveform_lengths"] --> FE["LogMelFeatureExtractor<br/>log-mel + CMVN toàn cục + SpecAugment (train)<br/>dùng chung — [B, T, 80]"]
    FE --> ENC{{"ASREncoder<br/>điểm hoán đổi DUY NHẤT"}}
    ENC -->|"encoder.type = conformer"| C["ConformerEncoder"]
    ENC -->|"encoder.type = mamba"| M["MambaEncoder"]
    ENC -->|"encoder.type = conextbimamba"| X["ConExtBiMambaEncoder"]
    C --> H["hidden [B, T, 256]"]
    M --> H
    X --> H
    H --> HEAD["ctc_head: Linear 256 → 1001<br/>dùng chung"]
    HEAD --> LP["log_softmax → log_probs [B, T, 1001]"]
    LP --> LOSS["F.ctc_loss (blank = 0)<br/>khi train"]
    LP --> DEC["greedy_decode → BPETokenizer.decode → text<br/>khi eval/demo"]
    DEC --> WER["jiwer: WER"]
```

Phần **dùng chung** (không được lệch giữa hai thí nghiệm): front-end log-mel,
tokenizer, CTC head + loss, `train.py`, `evaluation/`, dataset/collate. Phần
**riêng**: chỉ `mamba_encoder.py`, `conformer_encoder.py` và
`conextbimamba_encoder.py` (ứng viên #5, thêm 2026-10-04).

## 2. Luồng dữ liệu: từ HF Hub đến batch

```mermaid
flowchart LR
    HF[("HF Hub<br/>thanhnew2001/VietSuperSpeech")]
    HF -->|"load_dataset: text, duration, source,<br/>audio = đường dẫn tương đối"| DS["VietSuperSpeechDataset"]
    HF -->|"prefetch_audio.py<br/>hf_hub_download song song"| CACHE[("data/raw/audio_cache/audio/...")]
    CACHE -->|"soundfile.read (kiểm 16 kHz mono)<br/>+ speed perturbation 0,9/1,0/1,1 (chỉ train)"| DS
    HF -->|"survey.py"| SV["reports/results/dataset_survey_*.json<br/>data/processed/train_transcripts.txt<br/>data/processed/clean_test_manifest.json"]
    SV -->|"BPETokenizer.train (vocab 1000)"| TOK[("configs/tokenizer.model")]
    TOK --> DS
    DS -->|"collate_fn: pad waveform,<br/>nối token_ids thành 1D"| B["batch"]
    B --> TR["train.py"]
```

Tập train (2026-10-05): hệ số tốc độ của mẫu = hàm thuần `speed_factor(seed, epoch, idx)`
→ resume giữa epoch ra đúng audio cũ. `ResumableSampler` bucketing: xếp theo độ dài
(đã chia hệ số tốc độ) trong cụm `bucket_pool_batches` = 50 batch toàn cục, xáo thứ tự
batch, rank r lấy phần tử r::world mỗi batch. Đo trên `train_shard0`: padding 17–19% → 0,5%,
chênh độ dài tối đa giữa 2 GPU cùng step 0,92 s → 0,01 s. Không SP, không bucketing ở eval.

| Bước | File | Vào → ra | Lưu ở |
|---|---|---|---|
| Khảo sát + tạo dữ liệu phụ | `src/data/survey.py` | stream 2 split → thống kê, corpus transcript, mẫu clean-test (250, seed 42, lấy từ `validation`) | `reports/results/`, `data/processed/` |
| Train tokenizer | `BPETokenizer.train` (gọi từ `filter_language.py --train-tokenizer`; bản đầu từ `survey.py`) | nhãn đúng tập train — 4 shard, bỏ A1 + video giữ riêng (`data/processed/train_transcripts_filtered.txt`, 45.442 dòng) → SentencePiece BPE | `configs/tokenizer.model` + `configs/tokenizer.vocab` (**track git**) |
| Liệt kê file cần tải | `prefetch_audio.needed_audio_paths` | 2 split → 67.405 đường dẫn | `data/processed/audio_manifest.json` (không track) |
| Tải audio | `prefetch_audio.prefetch_audio` | đường dẫn → file `.wav` (bỏ qua file đã có; lỗi từng file được gom, chạy lại là retry) | `data/raw/audio_cache/` |
| Chia shard + val (D3, D5) | `src/data/make_shards.py` | 2 split ở `HF_REVISION` + clean-test → 4 shard train (vòng tròn qua video, seed 42) + val = `validation` trừ clean-test; kiểm bất biến rồi mới ghi; `--check` đọc lại | `data/splits/*.tsv` (`index`, `audio`, `duration` theo index split) + `summary.json` (**track git**) |
| Lọc ngôn ngữ / nhãn hỏng (A1) | kernel `scripts/kaggle/lid/lid.py` → `src/data/filter_language.py` | LID Whisper-small trên audio 67.405 đoạn + tỉ lệ từ có dấu của nhãn → loại đoạn audio không phải `vi`, 149 video phỏng vấn nước ngoài, nhãn < 20% dấu. Áp ở bước đọc (`manifest_rows`, `eval_clean_test`), **không** sửa manifest/tar | `data/processed/lid.csv` (không track) → `data/splits/excluded.tsv` (`split`, `index`, `audio`, `reason`; **track git**) |
| Tạo Kaggle Dataset (D6) | `scripts/kaggle/make_dataset/make_dataset.py` | 1 phần manifest → tải HF, kiểm (đủ file, 16 kHz mono, duration) → `<part>.tar` + `<part>.tsv` | output kernel CPU |
| Giải nén tar (Kaggle) | `src/data/extract_audio.py` | `*.tar` dưới `/kaggle/input` → `/tmp/audio_cache/audio/...`, kiểm đủ file theo `<part>.tsv`, bỏ qua tar đã giải nén | `/tmp/audio_cache` (đặt `AUDIO_CACHE_DIR`) |
| Giữ riêng video test (2026-10-04) | `src/data/make_heldout.py` | câu có trong 5 dataset, bỏ A1 → 29 video ngẫu nhiên (seed 42, ≥ 20 câu, ~6% giờ) → clean-test 7 câu/video + phần còn lại val_unseen; kiểm rời nhau | `data/splits/heldout_videos.tsv`, `data/splits/val_unseen.tsv` (có cột `split`), `data/processed/clean_test_manifest.json` bản 2 (mỗi câu có `split`) — **track git** |
| Chọn mẫu | `manifest_rows(names)` | tên manifest → `[{split, index, audio, duration}]`; luôn bỏ `excluded.tsv`; manifest shard (`train_shard*`, `val`) bỏ thêm video giữ riêng: 4 shard = 45.442, `train_shard0` = 11.364, val = 4.824, `val_unseen` = 3.011 |
| Thống kê CMVN | `src/features/compute_cmvn.py` | 2000 câu ngẫu nhiên (seed 42) từ train đã lọc → mean/std 80 kênh | `configs/cmvn_stats.json` (**track git**) |
| Đọc mẫu | `VietSuperSpeechDataset(tokenizer=…, items=[(split, index)])` (vẫn nhận `split` + `indices` kiểu cũ) | vị trí → (split, index) HF, trộn được hai split → `{waveform, text, token_ids}`; HF pin `HF_REVISION`; audio đọc từ `AUDIO_CACHE_DIR` (biến môi trường, mặc định `data/raw/audio_cache`), thiếu thì tải lẻ (chậm) | — |
| Gom batch | `collate_fn` | list mẫu → `waveform [B,S]` pad 0, `waveform_lengths [B]`, `targets` 1D nối, `target_lengths [B]`, `text` | — |

Repo HF có 118.259 file trong `audio/` nhưng train+validation chỉ dùng 67.405
→ prefetch tải đúng số cần dùng (không `snapshot_download` cả thư mục).

## 3. Luồng tensor (đã đo thật)

`S` = số sample (16 kHz), `B` = batch, `V` = vocab.

| Tầng | Vào | Ra | Ghi chú |
|---|---|---|---|
| Dataset | file wav | `waveform [S]` float | 10–15 s → S = 160.000–240.000 |
| `LogMelFeatureExtractor` | `[B, S]`, `[B]` | `feats [B, T, 80]`, `feat_lengths [B]` | `T = S//160 + 1` (hop 10 ms → **100 khung/giây**): 10 s → 1001, 13,4 s → 1341, 15 s → 1501. `log(clamp(mel, 1e-5))` → CMVN toàn cục `(x − mean)/std` (buffer, lưu trong checkpoint) → SpecAugment **chỉ khi `training`**: 2 mask tần số F=27 + 10 mask thời gian ≤ 5% độ dài thật, điền 0, không time warp. Luôn fp32 kể cả dưới AMP. Cấu hình ở mục `features` của yaml (từ 2026-10-04, căn cứ `docs/notes/khao_sat/frontend_decoder_survey.md`) |
| `Conv2dSubsampling4` (chỉ config `subsampling`, nhánh 40 ms v2) | `feats [B, T, 80]` | `[B, T', 256]` | `T' = ((T-1)//2 - 1)//2` (15 s: 1501 → 374). Không có ở v1 và bảng chính v2 (10 ms) |
| `ASREncoder.forward` | `feats`, `feat_lengths`, `layer_hook=None` | `hidden [B, T', 256]`, `out_lengths [B]` | **v1 và bảng chính v2 không subsampling: `T' = T`.** `layer_hook(i, x)` gọi sau lớp i (InterCTC v2) |
| InterCTC + self-conditioning (chỉ config `interctc`, v2) | luồng residual ở lớp ⌊L/2⌋ | `inter log_probs [B, T', V]`; x += Linear(softmax) | chung `ctc_head`; B1 chuẩn hóa bằng `norm_f` trước head. Loss = 0,7·CTC + 0,3·InterCTC (`CTCASRModel.total_ctc_loss`); conditioning chạy cả lúc suy luận |
| `ctc_head` | `hidden` | `logits [B, T', V]` | `V = 1001` = 1000 piece BPE + blank (id 0) |
| `ctc_loss` (hàm, `ctc_model.py`) | `log_probs`, `out_lengths`, `targets`, lengths | scalar | ép fp32, chuyển `[T, B, V]` cho `F.ctc_loss`, `zero_infinity=True`. `train.py` gọi `model(...)` (qua DDP) rồi hàm này; `compute_loss` chỉ còn là tiện ích |
| `greedy_decode` | waveform | `list[list[int]]` | argmax → gộp lặp → bỏ blank. Không beam search, không LM. |

Tokenizer: `encode` dịch mọi id SentencePiece lên +1 để id 0 dành cho CTC blank;
`decode` bỏ blank rồi dịch ngược. `vocab_size` (thuộc tính) = `get_piece_size() + 1`.
Transcript dataset **toàn chữ HOA, không dấu câu**; tokenizer train trên chính
nó nên hypothesis cũng chữ HOA. Từ 2026-10-02 **mọi WER đi qua
`normalize_text`** (`src/evaluation/text_normalize.py`, gọi bên trong
`compute_wer`/`compute_wer_report`): NFC, chữ thường, dấu câu → khoảng trắng —
để so được với mô hình pre-train ra chữ hoa/dấu câu. Với nhãn hiện có chỉ đổi
hoa/thường (+29 dấu `-`, 5 ký tự `<` trên 60.656 câu) nên WER không đổi.

## 4. Điểm hoán đổi: `ASREncoder`

Hợp đồng (`src/models/encoder_base.py`): `forward(feats [B,T,n_mels], feat_lengths [B])`
→ `(hidden [B,T',d_model], out_lengths [B])`; thuộc tính `output_dim`;
`num_parameters()`. `train.py::build_encoder` đọc `encoder.type` trong yaml
và là chỗ *duy nhất* khác nhau giữa hai nhánh. `train.py::build_model` dựng
model đầy đủ (front-end từ mục `features` + encoder + CTC head) — dùng ở
`train.py`, `eval_clean_test.py`, kernel benchmark; đừng tự gọi `CTCASRModel(...)`
ở chỗ mới kẻo thiếu CMVN.

| | `ConformerEncoder` | `MambaEncoder` |
|---|---|---|
| Nguồn | `torchaudio.models.Conformer` | `mamba_ssm.Mamba` (Mamba-1/S6, pin tag `v2.3.1`) |
| Đầu vào | `Linear(80 → 256)` | `Linear(80 → 256)` |
| Thân | 8 lớp, 4 head, ffn 1024, conv kernel 31, dropout 0,1 | 14 lớp hai chiều B1 (yaml, từ 2026-10-02): `h = LN(x); x = x + drop(Mamba_xuôi(h)) + drop(rev(Mamba_ngược(rev(h))))`, dropout 0,1 (từ 2026-10-04), `rev` = đảo theo `feat_lengths` từng mẫu (`reverse_padded`); rồi `norm_f`. d_state 16, d_conv 4, expand 2. Cờ `bidirectional: false` → bản một chiều cũ `x + Mamba(LN(x))` |
| Ngữ cảnh | self-attention toàn chuỗi (2 chiều), chi phí O(T²) | quét **hai chiều** (2 lần quét/lớp, 28 khối), chi phí O(T) |
| Padding | torchaudio tự mask theo `feat_lengths` | không mask tường minh: nhánh ngược đảo theo độ dài thật nên padding luôn ở cuối theo chiều quét (mục 8-e); trả `feat_lengths` nguyên vẹn |
| Cần | torch, torchaudio | GPU + kernel CUDA (`mamba-ssm`, `causal-conv1d`) — chỉ có trên Kaggle |
| Tham số | 12.204.288 (theo yaml, đo bằng `param_count.py`) | 12.285.696 (+0,67%) với B1 `n_layers: 14` — đếm bằng khối giả cùng shape `mamba_ssm.Mamba` v2.3.1 (2026-10-02), **chưa đo trên Kaggle**. Bản một chiều 28 lớp: 12.292.864 (đo 12.292.352 trên T4 2026-09-24 + 512 `norm_f`) |

**`ConExtBiMambaEncoder`** (ứng viên #5, `configs/model_conextbimamba.yaml`,
thêm 2026-10-04; arXiv:2405.12609 Hình 2c, Bảng XII/XIV): khung Conformer,
MHSA → ExtBiMamba. Mỗi lớp: `x += ½·FFN₁(x)`; `h = LN(x)`,
`x += drop(Mamba_xuôi(h) + rev(Mamba_ngược(rev(h))))`; `x += Conv(x)` (xoá
padding sau GLU, trước depthwise); `x += ½·FFN₂(x)`; `x = LN(x)`. FFN/conv là
lớp `_FeedForwardModule`/`_ConvolutionModule` của torchaudio (cùng mã với
Conformer). 6 lớp, ffn **928** (hạ từ 1024 để khớp tham số), conv kernel 31,
khối Mamba như B1, dropout 0,1, không positional encoding, không `norm_f`,
không chia `out_proj`. **12.241.536 tham số (+0,31%)** — đếm bằng khối giả,
chưa đo trên Kaggle. Có BatchNorm → SyncBN khi DDP (khác B1).

## 5. Vòng đời một thí nghiệm

```mermaid
flowchart TD
    Y["configs/model_*.yaml<br/>experiment_name + encoder + features + training + data"] --> T["torchrun --nproc_per_node 2 -m src.training.train --config ...<br/>(1 tiến trình: python -m ...)"]
    T --> R{"ckpt_dir/{experiment_name}/latest.pt<br/>hoặc --resume_from / --branch_from (v2a) đã có?"}
    R -->|"có (mặc định)"| RES["resume: model + optimizer + scheduler + GradScaler<br/>epoch + step_in_epoch + global_step + best_wer"]
    R -->|"không / --no_resume"| NEW["train từ đầu (seed trong yaml)"]
    RES --> LOOP
    NEW --> LOOP["mỗi epoch: thứ tự = hoán vị(seed + epoch), bỏ step đã học<br/>train DDP + AMP → eval WER trên val (4.824 câu, chọn best.pt) + val_unseen (3.011, chỉ log), chia đều GPU"]
    LOOP -->|"mỗi --ckpt_every_minutes, hoặc hết --max_minutes (lưu rồi thoát)"| LATEST
    LOOP --> LATEST["ghi đè latest.pt (ghi file tạm rồi đổi tên)"]
    LOOP --> BEST["nếu WER thấp nhất: ghi checkpoints/{experiment_name}/best.pt"]
    LOOP --> EPW["mỗi epoch: epochs/epochXX.pt (chỉ trọng số, 2026-10-06) + metrics.jsonl (lr, wall_seconds_total cộng dồn qua phiên)"]
    LOOP --> TB["runs/{experiment_name}/ (tensorboard: train/loss, train/lr, eval/wer)"]
```

Chạy lại đúng lệnh cũ là tự tiếp tục, kể cả giữa epoch (Kaggle cắt session
~9–12 h). Checkpoint lưu `n_train`: resume với tập train khác số câu thì báo
lỗi. Đổi kiến trúc mà giữ `experiment_name` thì dùng `--no_resume`. Train thử
1 shard: `--train_manifests train_shard0 --epochs 5` với `--ckpt_dir` riêng.

## 6. Hai môi trường

```mermaid
flowchart LR
    subgraph L["Máy local — Windows, CPU"]
      L1["viết code · test nhỏ · survey · tokenizer<br/>EDA · test Conformer trên CPU"]
    end
    GH[("GitHub — PUBLIC<br/>code + config + ghi chú .md")]
    subgraph K["Kaggle — 2x T4"]
      K1["prefetch full · train · param_count (Mamba)<br/>mamba-ssm CUDA"]
    end
    L -->|"git push"| GH
    GH -->|"clone / pull"| K
    L -.->|"file .docx, biểu mẫu"| D[("Google Drive")]
```

| Thứ | Local | Kaggle | Đồng bộ? |
|---|---|---|---|
| Code, config, `docs/notes/*.md`, tokenizer, `clean_test_manifest.json` | ✔ | ✔ | qua git |
| `data/raw/audio_cache/` | tự tải | tự tải | **không** — mỗi nơi prefetch riêng |
| `checkpoints/`, `runs/` | — | ✔ | không (cần chủ động tải ra khỏi Kaggle) |
| GPU / `mamba-ssm` | không | có | — |
| File `.docx` | ✔ (bản đọc) | — | Google Drive |

Nơi chạy prefetch full và cách lưu cache trên Kaggle: **đang treo** — xem
`Plan.md` mục 5.

## 7. Bản đồ file

Ký hiệu: ✅ đã chạy thật · 🟡 chạy được một phần · ⬜ chưa có/rỗng.

| File | Vai trò | Trạng thái |
|---|---|---|
| `src/data/vietsuperspeech_dataset.py` | Dataset + `collate_fn`; `AUDIO_CACHE_DIR` | ✅ |
| `src/data/prefetch_audio.py` | Tải song song đúng 67.405 file; resume; `--verify` | 🟡 test 5 file thật + 1 lỗi cố ý; **chưa chạy full** |
| `src/data/survey.py` | Khảo sát, corpus transcript, clean-test, train tokenizer | ✅ |
| `src/data/make_shards.py` | Manifest 4 shard + val, kiểm rời nhau/đủ/không lẫn val; `--check` | ✅ 2026-09-30 chạy full dữ liệu thật |
| `src/data/extract_audio.py` | Giải nén tar dataset Kaggle vào `/tmp/audio_cache` | 🟡 viết 2026-10-04, test local bằng tar nhỏ; chưa chạy trên Kaggle |
| `src/features/log_mel.py` | Front-end log-mel + CMVN toàn cục + SpecAugment | ✅ test local 2026-10-04 (CMVN đúng công thức, mask không lọt padding, eval không mask) |
| `src/features/compute_cmvn.py` | Thống kê CMVN → `configs/cmvn_stats.json` | ✅ chạy thật 2026-10-04 (2000 câu) |
| `src/tokenizer/bpe_tokenizer.py` | BPE SentencePiece + blank id 0 | ✅ |
| `src/models/encoder_base.py` | Interface `ASREncoder` | ✅ |
| `src/models/conformer_encoder.py` | Encoder Conformer | ✅ (CPU) |
| `src/models/mamba_encoder.py` | Encoder Mamba (hai chiều B1 + cờ một chiều) | 🟡 B1 test CPU bằng khối giả (shape, padding, tham số, weight decay) 2026-10-02; **chưa** chạy với kernel CUDA thật |
| `src/models/conextbimamba_encoder.py` | Encoder ConExtBiMamba (ứng viên #5) | 🟡 test CPU bằng khối giả 2026-10-04 (tham số, bất biến padding, hai chiều, dropout, SyncBN, `train.py` với dữ liệu thật); **chưa** chạy CUDA thật |
| `src/models/ctc_model.py` | Front-end + encoder + CTC head, loss, greedy decode | ✅ (với Conformer) |
| `src/models/param_count.py` | So số tham số Conformer với các encoder Mamba (`--others`), đọc yaml qua `build_encoder` | 🟡 Conformer ✅ (12.204.288) · Mamba chưa đo (cần CUDA); xem mục 8-f |
| `src/training/train.py` | Vòng train chung: DDP `torchrun` + SyncBN + AMP, sampler resume giữa epoch, `--max_minutes`, checkpoint theo phút, eval chia GPU, tensorboard | 🟡 viết lại 2026-10-04: Conformer CPU (1 tiến trình + DDP gloo 2 tiến trình) · ⬜ GPU/NCCL/AMP · ⬜ Mamba |
| `src/evaluation/wer.py` | `compute_wer`, `compute_wer_report` (jiwer), tự chuẩn hóa ref/hyp qua `normalize_text` | ✅ (dùng trong eval loop) |
| `src/evaluation/text_normalize.py` | Chuẩn hóa văn bản dùng chung cho **mọi** mô hình trước WER; `is_vietnamese_label` (heuristic < 20% từ có dấu, **chưa kiểm chứng** — A1) | ✅ 2026-10-02 test local |
| `src/evaluation/rtf.py` | `measure_rtf` + bucket độ dài | ⬜ chưa chạy thật |
| `src/demo/app.py` | Giao diện Gradio (`python -m src.demo.app`): thẻ chính "Podcast dài → phụ đề" (gọi `longform`, trình phát nghe–đọc trong trang bằng `gr.HTML(js_on_load=…)`, audio 16 kHz phục vụ từ `%TEMP%/kltn_phien_am` qua `allowed_paths`; khung duyệt đề xuất Gemini: bảng nhận/bỏ/sửa, chọn dòng nghe 4 s quanh từ, áp → tệp `_da_sua`); thẻ "So sánh mô hình" (clean-test, micro, tải file); thẻ thông tin mô hình; nạp 7 checkpoint ep37 `checkpoints/final/`, Mamba trên CPU qua `mamba_ref` | ✅ 2026-11-27 chạy thật CPU local qua Chrome: phiên âm 4,7′, bấm từ nhảy đúng, luồng duyệt với client Gemini giả; chưa gọi API thật (chưa có khoá) |
| `src/demo/longform.py` | Sản phẩm phiên âm audio dài: cắt tại chỗ lặng thành đoạn 10–15 s (`cut_points`) → `log_probs` từng đoạn → `Decoder` (đúng beam + LM của Bảng 3.4, + ngữ cảnh tiêu đề/mô tả của bổ sung A, + mốc thời gian từ `CTCHypothesis.timesteps`, + độ tin cậy entropy) → SRT/TXT/JSON/HTML; lệnh `chains`/`p1`/`p2` đo theo `docs/notes/ket_qua/san_pham_podcast_quy_tac_2026-10-27.md` | ✅ 2026-10-27 chữ trùng `lm_hyp` 24/24 đoạn; 17,8′ audio RTF 0,038 CPU |
| `src/demo/llm_fix.py` | Bước tuỳ chọn của sản phẩm: đánh dấu 10% từ có độ tin cậy thấp nhất (theo hạng, mặc định đặt trước) → gửi văn bản + tiêu đề/mô tả cho Gemini (`google-genai`, JSON có schema, khối ≤ 1.500 từ, 4 luồng) → chỉ nhận đề xuất cho mã đã đánh dấu (lọc mã lạ, trùng, chữ số, > 4 từ) → `apply` giữ mốc thời gian, ghi `orig`; khoá đọc từ `gemini.local.env` ở gốc repo (gitignore), rồi mới tới biến môi trường `GEMINI_API_KEY` | ✅ 2026-11-27 kiểm bằng client giả (ràng buộc, mốc thời gian, bản gốc không đổi); chưa gọi API thật |
| `src/demo/examples.py` | Tập dựng sẵn cho buổi trình bày: `prepare <mã YouTube>` tải audio (yt-dlp) → 16 kHz → phiên âm (mô hình mặc định + tiêu đề/mô tả làm ngữ cảnh) → Gemini nếu có khoá; `gemini` bổ sung đề xuất sau; lưu `data/processed/demo_examples/<mã>/` (không track). Giao diện mở tập từ đĩa, không cần mạng; tự mở tập mới nhất khi tải trang. Bấm đúp `scripts/chay_demo.bat` để chạy | ✅ 2026-11-27 EP17, EP16 của Vietcetera (16,6′, 19,5′) phiên âm xong; chưa có đề xuất Gemini thật (chờ khoá) |
| `src/models/mamba_ref.py` | Khối Mamba-1 thuần PyTorch (đường chậm `mamba_simple` + `selective_scan_ref` v2.3.1, cùng tên tham số) — chỉ suy luận CPU khi không có `mamba-ssm` (demo); **không** dùng train/RQ2 | ✅ 2026-10-06: nạp strict best.pt B1; 37/40 câu val_unseen trùng tuyệt đối eval CUDA Kaggle (WER lệch 0,0015), ~3,3 s/câu |
| `src/evaluation/bootstrap.py` | Khoảng tin cậy WER bằng bootstrap theo khối video (1 mô hình / so cặp) | ✅ test CPU 2026-10-04 (WER khớp `train.py`) |
| `src/evaluation/trial_report.py` | Bảng so sánh sau train thử (chất lượng, học/ổn định, tài nguyên, Pareto) + cổng G0-G3 → `trial_report.{md,json}` | ✅ test CPU 2026-10-04 trên output train thật |
| `src/evaluation/eval_clean_test.py` | Đo WER checkpoint trên clean-test → `reports/results/<exp>_clean_test.json` (ref/hyp từng câu) | 🟡 chạy thật với dữ liệu thật (Conformer, CPU, trọng số ngẫu nhiên — chưa có checkpoint train) · Mamba ⬜ |
| *(chưa có)* | Script phân tích lỗi (error taxonomy, RQ3) | ⬜ |
| `configs/model_{conformer,mamba}.yaml` | 1 file = 1 thí nghiệm | ✅ |
| `notebooks/00_setup_environment.ipynb` | Kiểm tra/cài `mamba-ssm` trên Kaggle | ✅ |
| `notebooks/02_dataset_eda.ipynb` | EDA: waveform, spectrogram, nghe audio | ✅ |
| `scripts/kaggle/verify_mamba.py` | Kernel GPU: build wheel mamba, `param_count`, smoke test cả hai encoder | ✅ 2026-09-24 |
| `scripts/kaggle/check_env/check_env.py` | Kernel CPU (D9): đĩa, tốc độ tải HF, số file output, tốc độ tar | ✅ 2026-09-28 |
| `src/training/finetune_parakeet.py` | Fine-tune Parakeet (nhóm pre-train): pipeline/tokenizer/SpecAugment riêng của .nemo; dùng chung `manifest_rows`, `ResumableSampler`, `ctc_loss`/`greedy_collapse` (blank = chỉ số CUỐI), `compute_wer`, tập eval. Eval đầu = zero-shot; AdamW warmup + cosine; không resume (một phiên ≤ 7 h); `--probe` đo s/step + VRAM | 🟡 2026-10-11 test CPU mô hình giả + dữ liệu thật; NeMo/DDP chưa chạy thật |
| `scripts/kaggle/finetune_parakeet/` | Kernel GPU fine-tune Parakeet: `trial` (phủ tokenizer, khớp giải mã NeMo, probe fp32/fp16, 2 LR × 20′) / `main` (trần 420′). Sinh + push qua `launch.py` (`_build/` gitignore) | ⬜ chưa chạy |
| `scripts/kaggle/zero_shot/zero_shot.py` | Kernel GPU: zero-shot Parakeet-CTC-0.6B-vi + PhoWhisper-small (wav2vec2 tuỳ chọn) trên 203 câu clean-test, greedy không LM, một mức WER + RTF + VRAM → `results.json`, `predictions.tsv` (có `split`) | 🟡 2026-10-06 kernel kiểm tra 5 câu trên T4 (tài khoản B) đạt cả hai; bản 203 câu đang chạy · đối chiếu `transcribe()` chính thức của NeMo chưa làm được (lhotse) |
| `scripts/kaggle/train_trial/train_trial.py` | Kernel GPU train thử 3 mô hình (1 shard × 5 epoch): CHECK_CODE CUDA → chạy ngắn DDP + resume → 3 mô hình tuần tự → `trial_report.md` | ⬜ viết 2026-10-04, chưa chạy (chờ duyệt quota) |
| `scripts/kaggle/benchmark/benchmark.py` | Kernel GPU (D9): s/step theo `num_workers` / AMP / 2 GPU × 2 encoder; tự viết vòng step, không gọi `train.py` | ✅ 2026-09-30 chạy đủ 8 cấu hình trên Kaggle (kết quả: `docs/notes/ky_thuat/training_plan_kaggle.md` mục 5) · lần 3 (Mamba B1 + `CHECK_CODE` kiểm padding/tham số bằng kernel thật) sửa sẵn 2026-10-02, **chưa chạy** |
| `scripts/kaggle/make_dataset/make_dataset.py` | Kernel CPU (D6): tạo 1 trong 5 dataset (sửa `PART`), kiểm WAV sau tải | 🟡 test local 20 file thật · chưa chạy trên Kaggle (cần push manifest) |
| `scripts/kaggle/**/kernel-metadata.json` | Cấu hình kernel (chứa username) — **gitignore**, giữ local | — |

## 8. Điều cần biết trước khi đụng code (đã xác minh từ code)

- **a. Đường dẫn tương đối theo cwd.** `AUDIO_CACHE_DIR = "data/raw/audio_cache"`
  → luôn chạy từ gốc repo.
- **b. `vocab_size` thật là 1001.** Khoá `tokenizer.vocab_size` và
  `data.sample_rate` trong yaml **không được `train.py` đọc** (nó lấy từ
  tokenizer thật); chỉ mang tính ghi chú.
- **c. Không resample để chuẩn hoá định dạng.** `__getitem__` raise nếu file không phải
  16 kHz mono (từ 2026-10-05; dữ liệu đã đo 100% đúng). Resample duy nhất là speed
  perturbation lúc train (`speed_perturb`, = `torchaudio.functional.speed`).
- **d. Không subsampling.** `T' = T` ≈ 1000–1500 khung cho mỗi mẫu. Ảnh hưởng
  VRAM/`batch_size`, chi phí attention của Conformer, và cách đọc kết quả RQ2.
- **e. Mamba hai chiều B1, padding xử lý bằng đảo theo độ dài (2026-10-02).**
  Lý do chuyển và phương án: `docs/notes/khao_sat/mamba_bidirectional.md`. Nhánh ngược
  dùng `reverse_padded` (gather theo `feat_lengths`), **không** `torch.flip` cả
  tensor — flip đưa padding lên đầu chuỗi, lọt vào trạng thái scan (test đối
  chứng: lệch ~1e-1). Nhờ vậy với mọi khối padding luôn nằm *sau* khung thật
  theo chiều quét, conv1d + scan nhân quả → không cần mask; CTC chỉ tính trên
  `feat_lengths`. Ai sửa forward phải giữ bất biến này (vd. thêm subsampling
  thì phải tính lại `feat_lengths` *trước* khi đảo). Với cờ một chiều, lập
  luận cũ vẫn đúng.
- **e2. Theo khuyến nghị tác giả Mamba (rà 2026-09-30, mamba-ssm v2.3.1).**
  `MambaEncoder` tự thêm những gì `MixerModel` có mà khối `Mamba` lẻ không có:
  `norm_f`, chia `out_proj` cho √(số khối cộng vào residual) — B1: √(2 × 14)
  = √28, cả hai nhánh — residual fp32. `n_layers` trong yaml là số *lớp*;
  B1 mỗi lớp 2 khối nên 14 lớp = 28 khối, 56 tham số miễn weight decay. `build_optimizer`
  miễn weight decay cho tham số `_no_weight_decay` (`A_log`, `D`); Conformer
  không bị ảnh hưởng (đã kiểm: tham số giống hệt từng bit so với AdamW cũ).
  Khi thêm AMP: dùng `torch.autocast` + tham số fp32, **không** `.half()`.
  **Khối Mamba luôn chạy fp32 (2026-10-05):** mọi lời gọi khối Mamba (B1 và
  ConExtBiMamba) đi qua `mamba_encoder.mamba_fp32` (tắt autocast + ép fp32), như
  U-Mamba. Lý do: train thử B1 tràn fp16 *bên trong* khối → NaN/câu rỗng (kernel
  `diag-b1-asr`, Plan.md nhật ký 2026-10-05 tối). Thêm khối Mamba mới thì cũng gọi
  qua hàm này. Hệ quả: s/step của mô hình có Mamba gồm phần fp32 — ghi khi so tốc độ.
- **e3. ConExtBiMamba: padding (2026-10-04).** Cặp Mamba giữ bất biến như 8-e,
  nhưng depthwise conv kernel 31 không nhân quả → `ConExtBiMambaLayer._conv`
  gọi lại từng bước `_ConvolutionModule` và xoá khung padding ngay trước
  depthwise conv (test khối giả: câu riêng vs trong batch lệch 1,7e-6).
  Conformer torchaudio **không** xoá (chỉ attention có mask) — lệch nhỏ giữa hai
  encoder. BatchNorm lúc train vẫn tính cả khung padding, như Conformer. Sửa
  torchaudio phải kiểm lại chỉ số `sequential[0..1]` (pointwise + GLU).
- **f. `param_count.py` đọc yaml (sửa 2026-09-21).** Dựng encoder bằng
  `build_encoder` của `train.py` nên số đo = dòng "encoder params" của lúc
  train. Import `train.py` kéo theo tensorboard/tensorflow (~vài chục giây khởi
  động). Nhánh Mamba chỉ chạy khi có `mamba-ssm` (Kaggle); local chỉ ra số
  Conformer. Chỉ đếm encoder, không gồm CTC head.
- **g. `train.py` (viết lại 2026-10-04, bước 3 `TODO.md`).** DDP khi có
  `WORLD_SIZE` > 1 (`torchrun`), batch toàn cục = `batch_size` yaml chia đều
  GPU; SyncBN chỉ khi có CUDA; AMP fp16 (`training.amp`, CPU tự tắt) — front-end
  và CTC loss luôn fp32. Gọi `model(...)` qua wrapper DDP rồi `ctc_loss`, **không**
  `module.compute_loss` (bỏ qua đồng bộ gradient). Quyết định theo đồng hồ
  (checkpoint/dừng) do rank 0 phát cho mọi rank, nếu không DDP treo. Không
  bucketing theo độ dài. Loss in mỗi epoch là trung bình các step của phiên.
  Eval = greedy trên val (4.824 câu, chọn `best.pt`) và `extra_eval_manifests`
  (val_unseen 3.011 câu, log `eval/wer_val_unseen`).
  **Ổn định + số đo (2026-10-04):** loss không hữu hạn → mọi rank cùng bỏ step
  (`all_reduce` MIN; bỏ lệch nhau là DDP treo), step vẫn đếm để giữ lịch LR và
  thứ tự dữ liệu; step AMP bị GradScaler bỏ nhận biết qua scale giảm. Mỗi epoch
  rank 0 ghi 1 dòng `<ckpt_dir>/<exp>/metrics.jsonl` (loss, grad norm tb/max, số
  step bị bỏ, s/step, VRAM đỉnh rank 0, WER + CTC loss + thời gian eval từng tập)
  và `eval_<tập>_epoch<k>.jsonl` (split, index, video, ref, hyp) — đầu vào của
  `src/evaluation/bootstrap.py`. Eval ghép hyp với video theo `eval_rows[rank::world]`
  → loader eval **phải** giữ `shuffle=False`.
- **h. Chọn model và báo cáo tách tập (D5).** `best.pt` chọn theo WER val =
  `validation` trừ clean-test cũ, trừ video giữ riêng; clean-test (203 câu) và
  val_unseen lấy từ **29 video giữ riêng** — không video nào có trong train/val
  (từ 2026-10-04). val vẫn rải từ video train nên WER val lạc quan hơn. Số WER báo
  cáo cuối nên đo bằng `eval_clean_test.py` trên clean-test, lưu ý điều này khi
  diễn giải.
- **i. Bucket độ dài theo đề cương, không theo dữ liệu.** `rtf.py`
  (`3–30 s`) và `survey.py` chia bucket theo giả định của đề cương, trong khi
  dữ liệu thật chỉ 10–15 s. **Không sửa** khi quyết định 🔴 về RQ2 chưa có
  (`docs/notes/du_lieu/dataset_discrepancy.md`).
- **k. Bản chép `text_normalize.py` trong kernel `zero_shot`.** Kernel chỉ
  upload 1 file nên nhúng nguyên văn module dạng chuỗi; sửa module thì phải chép
  lại (kernel tự so khớp với repo local/GitHub và báo nếu lệch).
- **j. Docstring lỗi thời — đã sửa 2026-09-21** (`vietsuperspeech_dataset.py`,
  `wer.py`).

### 8-v2. Công thức v2 (2026-10-12, `configs/v2/`, `docs/notes/ket_qua/conextbimamba_gap_2026-10-12.md` mục 7-8)

- Encoder thứ tư `conformer_relpos` (`src/models/conformer_relpos_encoder.py`): PE tương đối kiểu ESPnet qua
  bias của `F.scaled_dot_product_attention` (bản tính tay tràn RAM), xoá padding trước depthwise conv (v1
  torchaudio để padding lọt: lệch 0,13-0,38 giữa câu riêng/trong batch), `pos_enc: none` cho ablation PE.
  Conformer v1 (`conformer`, torchaudio) giữ nguyên để nạp checkpoint v1; không hỗ trợ InterCTC.
- Mọi encoder v2 bất biến padding ở mức encoder (lệch ~2e-6). Front-end thì không: MelSpectrogram đệm biên
  khác nhau giữa câu riêng/có padding → vài khung cuối lệch, nhánh Mamba ngược lan ra cả câu (như nhau mọi mô hình).
- `train.py`: lịch WSD (`training.decay_epochs`, 1-sqrt về 0), ghi đè `--lr --seed --warmup_steps
  --decay_epochs --experiment_name`; metrics thêm `train_loss_ctc`/`train_loss_interctc`. `decay_epochs` thiếu
  = 0 = v1 (warmup + hằng). Vòng lặp B1 viết lại cho có hook — kiểm trên checkpoint v1 thật: lệch 0,0.
- `src/evaluation/average_checkpoints.py`: trung bình `epochs/epochNN.pt` (float trung bình, int lấy cuối).
- Số tham số (tổng, V = 1001): v1 Conformer 12,46M · B1 12,54M · ConExt 12,50M; v2 cộng conditioning 0,26M;
  `conformer_relpos` encoder 12,73M (+0,53M PE); nhánh 40 ms cộng subsampling 1,84M.

### 8-v2a. Công thức chung v2a (2026-10-12, "A + 40 ms", `configs/v2a/`, thay `configs/v2/`)

- Config = v1 y nguyên + `epochs: 38` + `decay_epochs: 8` (30 hằng + 8 giảm 1-sqrt), không `interctc`; chỉ
  encoder/subsampling khác giữa các file. `configs/v2/` giữ làm lịch sử (InterCTC, warmup 2840), không dùng.
- `train.py --branch_from <ckpt>`: rẽ nhánh từ checkpoint **đầy đủ** cuối epoch của lần chạy khác (v1 `latest.pt`
  sau epoch 29) sang thư mục `experiment_name` mới. Như resume (model/optimizer/scheduler/GradScaler/global_step →
  LR và hoán vị (seed, epoch) liền mạch) nhưng `best_wer` đặt lại; `wall_seconds_total` giữ cộng dồn từ gốc;
  `branched_from` ghi vào checkpoint + metrics.jsonl. `check_branch_point` từ chối: file chỉ trọng số
  (`epochs/epochNN.pt`), dừng giữa epoch, `global_step ≠ (epoch+1)·step/epoch` (khác dữ liệu/batch/số GPU),
  điểm rẽ ngoài pha hằng, lr/weight_decay checkpoint ≠ config (optimizer.load_state_dict sẽ ghi đè ngầm).
  Thư mục mới đã có `latest.pt` thì `--branch_from` bị bỏ qua (phiên sau resume bình thường).
- Kernel `train_full.py`: hằng `BRANCH_FROM = {"experiment", "epoch"}` (launcher điền cho `v2a-mamba`,
  `v2a-conextbimamba`, `v2a-conformer`); phiên 1 tìm `<experiment>/{latest,best}.pt` trong /kaggle/input, chọn
  bản đúng epoch + có optimizer (output chạy dài Conformer cùng tên experiment, ep68, bị loại).
- Giới hạn: RNG (dropout, SpecAugment) không lưu trong checkpoint → nhánh không trùng bit với một lần chạy
  38 epoch liền mạch (như mọi lần resume giữa phiên từ trước tới nay); thứ tự dữ liệu + speed perturb thì trùng.

