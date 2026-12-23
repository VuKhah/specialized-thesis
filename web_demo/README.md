# Bản web của công cụ phiên âm (Hugging Face Space tĩnh)

Ba mô hình 40 ms seed 42 (ep37) chạy trong trình duyệt bằng onnxruntime-web; không cần máy chủ Python. Lý do chọn Space
tĩnh: từ 12/2026 Hugging Face thu phí PRO cho mọi Space Gradio/Docker, còn Space tĩnh miễn phí.

```
web_demo/
  export_onnx.py        # checkpoint → site/models/*.onnx, đối chiếu với PyTorch trên audio thật
  build_site_data.py    # site/data/tokens.json + info.json (số liệu đọc từ checkpoint và reports/results)
  site/                 # thư mục đẩy lên Space
    index.html style.css app.js lib.js asr-worker.js config.js README.md (cấu hình Space)
    models/  vendor/    # không track: sinh lại bằng hai lệnh dưới
```

Dựng lại (chạy từ gốc repo, cần `checkpoints/final/*_40ms_seed42_ep37.pt`):

```
python web_demo/export_onnx.py          # ~10 phút CPU; in max|Δ| log_probs và "text TRÙNG" cho từng câu thử
python web_demo/build_site_data.py
npm pack onnxruntime-web@1.31.1         # lấy dist/ort.wasm.min.mjs, ort-wasm-simd-threaded.{wasm,mjs} vào site/vendor/
```

Chạy thử cục bộ: `python -m http.server 8000 -d web_demo/site` rồi mở http://localhost:8000.

Giải mã beam + từ điển + LM 3-gram (từ 23/12): `python web_demo/build_lm.py` đóng gói `checkpoints/lm/{lm3.pkl,lexicon.txt}`
thành `site/models/lm3.bin` (11,2 MB, float32 nguyên giá trị); `site/lmdecode.js` chép LexiconDecoder của flashlight và
luật thay `lm_hyp`/`split_sticky` của `src/evaluation/lm_decode.py`, cùng tham số chốt. Đối chiếu 23/12 trên log-prob ONNX
của 300 s đầu hai podcast ví dụ (147 đoạn × 3 mô hình): **trùng bản Python 147/147 đoạn, 0/6.444 từ khác**; giải mã
~23 ms/đoạn 12 s trên Node.

Khác bản Gradio (`src/demo/app.py`): không ngữ cảnh tiêu đề (thưởng từ trong tên tệp); vòng quét Mamba viết lại
thành quét song song Hillis–Steele để xuất ONNX độ dài động (cùng phép toán); đổi tần số lấy mẫu do trình duyệt làm.
Logic cắt đoạn, mốc thời gian, độ tin cậy, đánh dấu và lọc đề xuất Gemini chép từ `src/demo/longform.py` và
`src/demo/llm_fix.py` sang `site/lib.js`.

Gemini: `site/config.js` chứa khoá công khai, nên khoá phải **giới hạn theo tên miền** của Space và thuộc project **không bật
thanh toán**. Để trống thì người xem tự dán khoá của mình.
