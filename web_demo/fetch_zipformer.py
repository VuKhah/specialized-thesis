"""Tải Zipformer-30M-RNNT-6000h (hynt, CC-BY-NC-ND 4.0) bản fp32 cho thẻ phiên âm podcast của bản web.

    python web_demo/fetch_zipformer.py

Mô hình không do khóa luận huấn luyện: đây là mô hình sinh nhãn VietSuperSpeech, dùng nguyên vẹn (giấy phép cấm sửa),
chỉ để phiên âm tốt nhất có thể trong trình duyệt. Trang tải thẳng từ repo gốc; bản sao ở Space chỉ là dự phòng
byte-giống-hệt. Không dùng bản int8: onnxruntime-web và bản native
cho kết quả int8 khác nhau, còn fp32 trong trình duyệt trùng từng token với sherpa-onnx fp32. Ghi `site/models/zf-*.onnx` (không track) và `site/data/zf-tokens.json` (id → mảnh SentencePiece).
"""

import json
import sys
import urllib.request
from pathlib import Path

import sentencepiece as spm

REPO = "https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h/resolve/main/"
FILES = {"encoder-epoch-20-avg-10.onnx": 92184132, "decoder-epoch-20-avg-10.onnx": 5165084,
         "joiner-epoch-20-avg-10.onnx": 4104465, "bpe.model": 268106}
SITE = Path(__file__).resolve().parent / "site"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    (SITE / "models").mkdir(exist_ok=True)
    for name, size in FILES.items():
        dst = SITE / "models" / f"zf-{name}"
        if not dst.exists() or dst.stat().st_size != size:
            urllib.request.urlretrieve(REPO + name, dst)
        assert dst.stat().st_size == size, f"{name}: {dst.stat().st_size} byte, cần {size}"
        print(f"{dst.name}: {size:,} byte")
    sp = spm.SentencePieceProcessor(model_file=str(SITE / "models" / "zf-bpe.model"))
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    (SITE / "data" / "zf-tokens.json").write_text(json.dumps(pieces, ensure_ascii=False), encoding="utf-8")
    print(f"zf-tokens.json: {len(pieces)} mảnh, blank = {pieces[0]!r}")


if __name__ == "__main__":
    main()
