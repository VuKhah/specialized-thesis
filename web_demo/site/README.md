---
title: Phiên âm hội thoại tiếng Việt - Mamba và Conformer
emoji: 🎙️
colorFrom: indigo
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: ASR tiếng Việt, Mamba và Conformer chạy trong trình duyệt
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Bản web của công cụ phiên âm trong khóa luận tốt nghiệp *Khảo sát Mamba làm encoder nhận dạng tiếng nói tiếng Việt hội
thoại*. Ba mô hình CTC huấn luyện từ đầu (~12M tham số encoder), cấu hình 40 ms, checkpoint ep37 seed 42: B1 Mamba hai
chiều, ConExtBiMamba, Conformer PE tương đối. Mô hình đã xuất sang ONNX và chạy bằng onnxruntime-web (WebAssembly) ngay
trong trình duyệt người xem: audio không rời máy.

- **So sánh 3 mô hình**: thu âm hoặc tải đoạn 5–15 s, xem kết quả ba encoder cạnh nhau, WER nếu nhập câu chuẩn.
- **Trực tiếp**: chữ hiện trong lúc nói (gần thời gian thực, trễ vài giây tuỳ máy): giải mã lại phần đang nói mỗi ~0,6 s,
  chốt đoạn ở chỗ lặng; dừng thì tải SRT/TXT/JSON/WAV.
- **Podcast dài → phụ đề**: tải audio dài, nhận SRT/TXT/JSON và trang nghe–đọc; Gemini đề xuất sửa từ kém chắc chắn,
  người dùng duyệt từng đề xuất.

Ba mô hình khóa luận giải mã beam + từ điển + LM 3-gram ngay trong trình duyệt, cùng thiết lập với bản chạy máy (LM
dựng từ nhãn huấn luyện, đã bỏ mọi câu trùng val/clean-test; tải thêm 11 MB một lần). Mô hình chỉ học khoảng 165 giờ audio hội thoại YouTube với nhãn
tự động; tên riêng và từ tiếng Anh dễ sai.

Mã nguồn: https://github.com/VuKhah/specialized-thesis (thư mục `web_demo/`). onnxruntime-web: MIT, © Microsoft.
