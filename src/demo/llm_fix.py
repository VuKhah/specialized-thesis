"""Bước tuỳ chọn của công cụ phiên âm (Chương 4, mục 4.3.4): Gemini đề xuất sửa những từ kém chắc chắn, người dùng duyệt.

    python -m src.demo.llm_fix suggest <kết quả .json> [--context-file f] [--top 0.10] [--out de_xuat.json]
    python -m src.demo.llm_fix apply   <kết quả .json> <de_xuat.json> --audio <audio> [--out thư mục]

Ràng buộc cài sẵn trong mã, không chỉ trong lời nhắc: Gemini chỉ thấy mã số của các từ đã đánh dấu và chỉ được trả đề
xuất cho đúng các mã đó (mã lạ bị bỏ); từ thay thế nhận nguyên mốc thời gian của từ gốc; không đề xuất nào được áp khi
người dùng chưa nhận. Khoá API đọc từ biến môi trường `GEMINI_API_KEY` (hoặc `GOOGLE_API_KEY`), không ghi ra đĩa.
Bước này gửi văn bản phiên âm (không gửi audio) tới máy chủ của Google, nên mặc định tắt.

Đánh dấu theo hạng: tỉ lệ `top` số từ có độ tin cậy thấp nhất của chính bản phiên âm. Dùng hạng thay vì ngưỡng tuyệt đối vì
thang 1 − H/ln V của ba encoder khác nhau (đa số từ trên 0,9). Mặc định 10% là số tròn đặt trước, không chỉnh theo dữ liệu
(quy tắc mục 1 của `docs/notes/ket_qua/san_pham_podcast_quy_tac_2026-10-27.md`); không đo WER của bước này.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 28/11/2026: gemini-2.5-* đóng với khoá mới (404); 3.8-flash quá 45 s mỗi khối (504), 3.5-flash-lite ~1,5 s
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODEL_CHOICES = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
TIMEOUT_MS = 90_000  # một khối treo thì báo lỗi khối đó, không giữ cả lệnh
DEFAULT_TOP = 0.10
CHUNK_WORDS = 1500  # ~10 phút hội thoại mỗi lần gọi: đủ ngữ cảnh, đầu ra JSON không quá dài
MAX_REPLACEMENT_WORDS = 4
CONTEXT_CHARS = 4000

SYSTEM = """Bạn là người hiệu đính phụ đề tiếng Việt hội thoại (podcast, phỏng vấn). Văn bản do một hệ nhận dạng tiếng nói \
sinh ra: chữ thường, không dấu câu, không chữ số; từ tiếng Anh, tên riêng thường bị nghe thành chuỗi âm tiết sai \
(ví dụ "pano" là "pain point", "odian" là "audience").

Một số từ được đánh dấu dạng ⟦mã|từ⟧ vì hệ thống kém chắc chắn. Với từng từ đánh dấu, quyết định có nên thay không, \
dựa trên câu xung quanh, tiêu đề và mô tả tập.

Luật:
- Chỉ đề xuất cho các mã có trong văn bản. Không sửa từ nào khác, không thêm hay bớt câu.
- Chỉ đề xuất khi khá chắc chắn; không chắc thì bỏ qua mã đó (không trả về).
- Từ thay thế viết chữ thường, không dấu câu, số viết bằng chữ; từ tiếng Anh viết đúng chính tả tiếng Anh.
- Từ thay thế tối đa 4 từ (một từ gốc có thể là một cụm tiếng Anh bị nghe dính, như "pain point").
- "ly_do" ngắn gọn, tiếng Việt, tối đa 12 từ.
"""

LOW = re.compile(r"[^\w\s'-]", re.UNICODE)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    return " ".join(LOW.sub(" ", s).split())


def all_words(result: dict) -> list[tuple[int, int, dict]]:
    return [(si, wi, w) for si, s in enumerate(result["segments"]) for wi, w in enumerate(s["words"])]


def flag_words(result: dict, top: float = DEFAULT_TOP) -> list[dict]:
    """Các từ thuộc nhóm `top` có độ tin cậy thấp nhất; mã = thứ tự từ trong cả bản phiên âm."""
    words = all_words(result)
    n = max(1, round(len(words) * top)) if words else 0
    order = sorted(range(len(words)), key=lambda k: words[k][2]["conf"])[:n]
    return [{"id": k, "seg": words[k][0], "idx": words[k][1], "word": words[k][2]["w"],
             "start": words[k][2]["start"], "end": words[k][2]["end"], "conf": words[k][2]["conf"]}
            for k in sorted(order)]


def _chunks(result: dict, flags: list[dict]) -> list[tuple[str, set[int]]]:
    """Cắt theo đoạn thành khối ≤ CHUNK_WORDS từ; chỉ giữ khối có từ đánh dấu."""
    flagged = {f["id"]: f for f in flags}
    out, lines, ids, n, k = [], [], set(), 0, 0
    for s in result["segments"]:
        toks = []
        for w in s["words"]:
            if k in flagged:
                toks.append(f"⟦{k}|{w['w']}⟧")
                ids.add(k)
            else:
                toks.append(w["w"])
            k += 1
        lines.append(" ".join(toks))
        n += len(s["words"])
        if n >= CHUNK_WORDS:
            out.append(("\n".join(lines), ids))
            lines, ids, n = [], set(), 0
    if lines:
        out.append(("\n".join(lines), ids))
    return [(text, ids) for text, ids in out if ids]


def _schema():
    from pydantic import BaseModel

    class Fix(BaseModel):
        ma: int
        thay_bang: str
        ly_do: str

    return list[Fix]


KEY_FILE = Path(__file__).resolve().parents[2] / "gemini.local.env"  # gốc repo, đã gitignore


def project_key() -> str | None:
    """Khoá của dự án: `gemini.local.env` (dòng GEMINI_API_KEY=...) trước, biến môi trường sau."""
    if KEY_FILE.exists():
        for line in KEY_FILE.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip().strip('"\''):
                return v.strip().strip('"\'')
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def make_client(api_key: str | None = None):
    from google import genai
    key = api_key or project_key()
    if not key:
        raise RuntimeError("Chưa có khoá API: dán khoá vào tệp gemini.local.env ở gốc repo (hoặc ô «Khoá API Gemini») "
                           "rồi chạy lại.")
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))


def _ask(client, model: str, context: str, text: str) -> list[dict]:
    from google.genai import types
    prompt = (f"Tiêu đề và mô tả tập:\n{context.strip()[:CONTEXT_CHARS] or '(không có)'}\n\n"
              f"Bản phiên âm (mỗi dòng một đoạn):\n{text}")
    resp = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2,
                                           response_mime_type="application/json", response_schema=_schema()))
    parsed = getattr(resp, "parsed", None)
    if parsed is not None:
        return [p.model_dump() if hasattr(p, "model_dump") else dict(p) for p in parsed]
    return json.loads(resp.text or "[]")


def suggest(result: dict, context: str = "", top: float = DEFAULT_TOP, model: str = DEFAULT_MODEL,
            client=None, api_key: str | None = None, workers: int = 4) -> dict:
    """Trả {"flags", "proposals", "errors", "model"}; mỗi đề xuất mang đủ thông tin để duyệt và áp."""
    flags = flag_words(result, top)
    chunks = _chunks(result, flags)
    client = client or make_client(api_key)
    by_id = {f["id"]: f for f in flags}
    proposals, errors, seen = [], [], set()

    def run(chunk):
        return _ask(client, model, context, chunk[0]), chunk[1]

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(chunks)))) as ex:
        futures = [ex.submit(run, c) for c in chunks]
        for fut in futures:
            try:
                raw, ids = fut.result()
            except Exception as e:  # một khối lỗi (mạng, hạn mức) không làm mất các khối khác
                errors.append(f"{type(e).__name__}: {e}")
                continue
            for r in raw:
                try:
                    k, new, why = int(r["ma"]), _norm(str(r["thay_bang"])), str(r.get("ly_do", "")).strip()
                except (KeyError, TypeError, ValueError):
                    continue
                f = by_id.get(k)
                if (f is None or k not in ids or k in seen or not new or new == _norm(f["word"])
                        or len(new.split()) > MAX_REPLACEMENT_WORDS or re.search(r"\d", new)):
                    continue
                seen.add(k)
                proposals.append(f | {"suggestion": new, "reason": why[:120], "accepted": True})
    proposals.sort(key=lambda p: p["id"])
    return {"model": model, "top": top, "n_words": len(all_words(result)), "flags": flags,
            "proposals": proposals, "errors": errors}


def window(result: dict, k: int, left: int = 6, right: int = 6) -> tuple[str, str]:
    ws = [w["w"] for _, _, w in all_words(result)]
    return " ".join(ws[max(0, k - left):k]), " ".join(ws[k + 1:k + 1 + right])


def apply(result: dict, proposals: list[dict]) -> dict:
    """Bản sao của kết quả với các đề xuất đã nhận; từ thay giữ mốc thời gian và độ tin cậy của từ gốc."""
    out = copy.deepcopy(result)
    n = 0
    for p in proposals:
        if not p.get("accepted"):
            continue
        w = out["segments"][p["seg"]]["words"][p["idx"]]
        if w["w"] != p["word"]:  # kết quả đã đổi so với lúc gợi ý → bỏ, không đoán vị trí
            continue
        w["orig"], w["w"] = w["w"], _norm(p["suggestion"])
        n += 1
    for s in out["segments"]:
        s["text"] = " ".join(w["w"] for w in s["words"])
    out["llm_fix"] = {"applied": n}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suggest")
    s.add_argument("result")
    s.add_argument("--context", default="")
    s.add_argument("--context-file")
    s.add_argument("--top", type=float, default=DEFAULT_TOP)
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--out")
    a_ = sub.add_parser("apply")
    a_.add_argument("result")
    a_.add_argument("proposals")
    a_.add_argument("--audio", required=True)
    a_.add_argument("--out")
    a = ap.parse_args()
    res = json.loads(Path(a.result).read_text(encoding="utf-8"))
    if a.cmd == "suggest":
        ctx = a.context + ("\n" + Path(a.context_file).read_text(encoding="utf-8") if a.context_file else "")
        sug = suggest(res, ctx, a.top, a.model)
        out = Path(a.out or Path(a.result).with_suffix(".de_xuat.json"))
        out.write_text(json.dumps(sug, ensure_ascii=False, indent=1), encoding="utf-8")
        for p in sug["proposals"]:
            l, r = window(res, p["id"], 4, 4)
            print(f"[{p['start']:7.1f} s] {l} [{p['word']} → {p['suggestion']}] {r}  · {p['reason']}")
        print(f"{len(sug['flags'])} từ đánh dấu / {sug['n_words']} · {len(sug['proposals'])} đề xuất · "
              f"{len(sug['errors'])} khối lỗi → {out}")
    else:
        from src.demo import longform as LF
        props = json.loads(Path(a.proposals).read_text(encoding="utf-8"))["proposals"]
        fixed = apply(res, props)
        audio = Path(a.audio)
        out_dir = Path(a.out or Path(a.result).parent)
        LF.write_outputs(fixed, audio, out_dir, stem=audio.stem + "_da_sua")
        print(f"Áp {fixed['llm_fix']['applied']}/{len(props)} đề xuất → {out_dir}")


if __name__ == "__main__":
    main()
