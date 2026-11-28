"""Ví dụ dựng sẵn cho buổi trình bày: tải audio, phiên âm, gọi Gemini một lần lúc chuẩn bị; giao diện chỉ đọc lại.

    python -m src.demo.examples prepare ij0UQ4EuIjQ Tgi6bzeRI1Y   # tải + phiên âm + Gemini (nếu có khoá)
    python -m src.demo.examples gemini                            # bổ sung đề xuất Gemini khi đã đặt khoá
    python -m src.demo.examples list

Mỗi ví dụ nằm trong `data/processed/demo_examples/<mã video>/` (không track: audio có bản quyền, repo public): audio
16 kHz, kết quả phiên âm và bốn tệp xuất, đề xuất Gemini, thông tin tập. Khi trình bày, mở một ví dụ không cần mạng:
mọi thứ đọc từ đĩa, áp đề xuất cũng chạy cục bộ.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("data/processed/demo_examples")
STEM = "audio"


def _yt_meta_and_audio(video_id: str, out: Path) -> dict:
    import yt_dlp
    opts = {"format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": str(out / "source.%(ext)s"), "quiet": True,
            "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        src = Path(ydl.prepare_filename(info))
    return {"id": video_id, "title": info.get("title", ""), "description": info.get("description", ""),
            "channel": info.get("channel", ""), "upload_date": info.get("upload_date", ""),
            "duration_s": info.get("duration"), "url": info.get("webpage_url", ""), "source_file": src.name}


def _to_wav16k(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)], check=True)


def context_of(meta: dict) -> str:
    return f"{meta['title']}\n{meta['description']}"


def run_gemini(d: Path, meta: dict, res: dict) -> dict | None:
    from src.demo import llm_fix as F
    try:
        sug = F.suggest(res, context_of(meta))
    except RuntimeError as e:  # chưa có khoá: để trống, chạy lại `gemini` sau
        print(f"  bỏ qua Gemini: {e}")
        return None
    sug["created"] = time.strftime("%Y-%m-%d %H:%M")
    (d / "gemini.json").write_text(json.dumps(sug, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  Gemini: {len(sug['proposals'])} đề xuất / {len(sug['flags'])} từ đánh dấu, {len(sug['errors'])} khối lỗi")
    return sug


def prepare(video_id: str, model_name: str | None = None) -> None:
    from src.demo import longform as LF
    d = ROOT / video_id
    d.mkdir(parents=True, exist_ok=True)
    meta_p = d / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    else:
        meta = _yt_meta_and_audio(video_id, d)
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    wav = d / f"{STEM}.wav"
    if not wav.exists():
        _to_wav16k(d / meta["source_file"], wav)
    name = model_name or LF.DEFAULT_MODEL
    model, device = LF.load_model(name)
    t0 = time.perf_counter()
    res = LF.transcribe(LF.read_audio(wav), model, device, LF.Decoder(context_of(meta)))
    res["model"], res["title"] = name, meta["title"]
    LF.write_outputs(res, wav, d)
    print(f"{video_id}: {meta['title'][:70]} · {res['duration_s'] / 60:.1f} phút · {time.perf_counter() - t0:.0f} s")
    run_gemini(d, meta, res)


def load(video_id: str) -> dict:
    """{meta, result, gemini|None, dir, audio, files} của một ví dụ đã chuẩn bị."""
    d = ROOT / video_id
    g = d / "gemini.json"
    return {"meta": json.loads((d / "meta.json").read_text(encoding="utf-8")),
            "result": json.loads((d / f"{STEM}.json").read_text(encoding="utf-8")),
            "gemini": json.loads(g.read_text(encoding="utf-8")) if g.exists() else None,
            "dir": d, "audio": d / f"{STEM}.wav",
            "files": [d / f"{STEM}.{e}" for e in ("srt", "txt", "json", "html")]}


def available() -> list[dict]:
    """Ví dụ đã chuẩn bị đủ (có kết quả phiên âm), mới nhất trước."""
    out = []
    for d in sorted(ROOT.glob("*")) if ROOT.exists() else []:
        if (d / "meta.json").exists() and (d / f"{STEM}.json").exists() and (d / f"{STEM}.wav").exists():
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            out.append(m | {"has_gemini": (d / "gemini.json").exists()})
    return sorted(out, key=lambda m: m.get("upload_date", ""), reverse=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("ids", nargs="+")
    p.add_argument("--model")
    sub.add_parser("gemini")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "prepare":
        for v in a.ids:
            prepare(v, a.model)
    elif a.cmd == "gemini":
        for m in available():
            ex = load(m["id"])
            print(m["id"], m["title"][:70])
            ex["result"]["title"] = m["title"]
            from src.demo import longform as LF
            LF.write_outputs(ex["result"], ex["audio"], ex["dir"])
            run_gemini(ex["dir"], ex["meta"], ex["result"])
    else:
        for m in available():
            print(m["id"], m["upload_date"], f"{(m['duration_s'] or 0) / 60:.1f} phút",
                  "Gemini ✓" if m["has_gemini"] else "chưa có Gemini", m["title"][:70])


if __name__ == "__main__":
    main()
