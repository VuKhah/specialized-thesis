"""Gom `web_demo/site/` thành thư mục phẳng `web_demo/dist/` để đẩy lên Space qua giao diện web của Hugging Face.

    python web_demo/build_dist.py

Giao diện tải lên của Hugging Face không giữ thư mục con và mỗi lần tải giới hạn ~10 MB, nên: mọi tệp nằm ở gốc, tệp lớn
(mô hình ONNX, lõi WebAssembly) chia thành mảnh < PART_BYTES; `files.json` ghi danh sách mảnh và sha256 của tệp gốc,
worker tải các mảnh rồi ghép lại (asr-worker.js).
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent / "site"
DIST = Path(__file__).resolve().parent / "dist"
PART_BYTES = 9_400_000
SOURCES = ["index.html", "style.css", "app.js", "lib.js", "fbank.js", "asr-worker.js", "config.js", "README.md",
           "lmdecode.js", "data/tokens.json", "data/zf-tokens.json", "data/info.json", "vendor/ort.wasm.min.mjs", "vendor/ort-wasm-simd-threaded.mjs"]
BIG = ["vendor/ort-wasm-simd-threaded.wasm", "models/b1_mamba.onnx", "models/conextbimamba.onnx",
       "models/conformer_relpe.onnx", "models/zf-encoder-epoch-20-avg-10.onnx",
       "models/zf-decoder-epoch-20-avg-10.onnx", "models/zf-joiner-epoch-20-avg-10.onnx",
       "models/lm3.bin"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    for rel in SOURCES:
        shutil.copy2(SITE / rel, DIST / Path(rel).name)
    files = {}
    for rel in BIG:
        if not (SITE / rel).exists():
            print(f"THIẾU {rel}: chạy export_onnx.py / npm pack trước")
            continue
        data = (SITE / rel).read_bytes()
        name = Path(rel).name
        parts = []
        for k in range(0, len(data), PART_BYTES):
            part = f"{name}.{k // PART_BYTES:02d}.bin"  # đuôi .bin: .gitattributes mặc định của Hub đưa vào LFS/Xet
            (DIST / part).write_bytes(data[k:k + PART_BYTES])
            parts.append(part)
        files[name] = {"parts": parts, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        print(f"{name}: {len(data) / 1e6:.1f} MB → {len(parts)} mảnh")
    (DIST / "files.json").write_text(json.dumps(files, indent=1), encoding="utf-8")
    total = sum(f.stat().st_size for f in DIST.iterdir())
    print(f"→ {DIST} ({len(list(DIST.iterdir()))} tệp, {total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
