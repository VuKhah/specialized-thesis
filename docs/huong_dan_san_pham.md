# Hướng dẫn cài đặt và sử dụng — công cụ phiên âm podcast tiếng Việt thành phụ đề

Công cụ nhận một file audio dài (vd. một tập podcast 10–60 phút) và cho ra phụ đề **SRT**, văn bản có mốc thời gian, **JSON**
từng từ (mốc thời gian, độ tin cậy) và một **trang HTML nghe-đọc** (bấm vào từ để nghe đoạn đó; từ mô hình kém chắc chắn có
nền đỏ). Chạy được trên máy không có GPU. Thiết kế và số đo: `docs/notes/ket_qua/san_pham_podcast_ket_qua_2026-10-27.md`.

## 1. Cài đặt

Yêu cầu: Python 3.12, Windows hoặc Linux. Đã chạy thử: Windows 10, CPU Intel Core thế hệ 7 (2 nhân), torch/torchaudio 2.8
(CPU), gradio 6.29, flashlight-text 0.0.7, soundfile 0.13 (libsndfile 1.2).

```bash
pip install torch torchaudio soundfile sentencepiece pyyaml jiwer scipy flashlight-text gradio
```

Không cần `mamba-ssm` khi chạy trên CPU: khối Mamba tự chuyển sang bản thuần PyTorch (`src/models/mamba_ref.py`), đúng nhưng
chậm hơn. Dòng lệnh đọc wav/flac/mp3/ogg; m4a/webm chỉ đọc được qua giao diện web (cần `ffmpeg` trong PATH) — hoặc đổi
sang wav trước: `ffmpeg -i tap.m4a tap.wav`.

**Các file mô hình** (không có trong repo vì dung lượng; nằm trong thư mục `SETUP` của CD hoặc bản sao lưu Drive), đặt đúng
đường dẫn tính từ thư mục gốc:

| File | Vai trò |
|---|---|
| `checkpoints/final/conformer_relpe_40ms_seed42_ep37.pt` | encoder mặc định (nhanh nhất trên CPU) |
| `checkpoints/final/b1_mamba_40ms_seed42_ep37.pt`, `conextbimamba_40ms_seed42_ep37.pt` | encoder Mamba (tuỳ chọn) |
| `checkpoints/lm/lm3.pkl`, `checkpoints/lm/lexicon.txt` | LM 3-gram + từ điển cho giải mã beam |
| `configs/tokenizer.model` | tokenizer BPE 1000 (có trong repo) |
| `reports/results/bias_title_2026-10-27/grid_iv.json` | điểm thưởng ngữ cảnh b đã chọn (có trong repo) |

## 2. Dùng bằng dòng lệnh

Chạy **từ thư mục gốc của repo**:

```bash
python -m src.demo.longform transcribe tap_podcast.mp3 --out ket_qua/ --context-file mo_ta_tap.txt
```

- `--context-file` (tuỳ chọn): dán tiêu đề + mô tả tập (vd. chép từ YouTube) vào một file văn bản. Tên riêng, tên thương hiệu,
  từ tiếng Anh trong đó được ưu tiên khi giải mã; link, email, hashtag tự bỏ. Có thể dùng `--context "…"` thay cho file.
- `--model`: `conformer_relpe_40ms` (mặc định) · `conextbimamba_40ms` · `b1_mamba_40ms`.
- Kết quả trong `ket_qua/`: `<tên>.srt`, `<tên>.txt`, `<tên>.json`, `<tên>.html`. Mở `.html` bằng trình duyệt; giữ file audio ở
  nguyên chỗ cũ vì trang phát audio theo đường dẫn.

Thời gian tham khảo (laptop CPU 2 nhân): 1 giờ audio ≈ 2,6 phút với Conformer, ≈ 4 phút với ConExtBiMamba, ≈ 6,6 phút với B1.

## 3. Dùng bằng giao diện web

```bash
python -m src.demo.app          # mở http://127.0.0.1:7860, tab "Podcast dài → phụ đề"
```

Kéo file audio vào, chọn mô hình, dán tiêu đề + mô tả tập (tuỳ chọn), bấm **Phiên âm**; tải 4 file kết quả ở ô "Tải về". Các
tab khác của demo so 7 mô hình trên câu ngắn (clean-test, thu âm, tải file).

## 4. Giới hạn cần biết

- Mô hình học ~165 giờ audio YouTube hội thoại của **một kênh** (Vietcetera) với nhãn tự động; ngoài kênh (GigaSpeech 2) lỗi
  cao hơn rõ. Tên riêng, từ tiếng Anh, thuật ngữ là chỗ sai nhiều nhất — ngữ cảnh tiêu đề/mô tả chỉ giúp một phần.
- Văn bản ra **chữ thường, không dấu câu**, không tách người nói.
- Tự cắt đoạn tại chỗ lặng làm WER tăng nhẹ (+0,2 điểm so với cách cắt gốc của bộ dữ liệu).
- Độ tin cậy là để **gợi ý chỗ cần nghe lại**, không phải xác suất đúng chính xác.

## 5. Gỡ lỗi

- `UnicodeEncodeError` trên console Windows: đặt `PYTHONIOENCODING=utf-8` (hoặc dùng Windows Terminal).
- `FileNotFoundError … checkpoints/…`: chạy lệnh từ thư mục gốc repo và kiểm bảng file ở mục 1.
- Lỗi đọc audio (`LibsndfileError`) ở dòng lệnh: file m4a/webm → đổi sang wav bằng `ffmpeg` (mục 1).
