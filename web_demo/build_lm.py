"""Đóng gói LM 3-gram + từ điển của khóa luận (`checkpoints/lm/`, `src/evaluation/lm_decode.py`) thành một tệp nhị phân
cho bản web giải mã beam + LM trong trình duyệt (`site/lmdecode.js`).

    python web_demo/build_lm.py        # → web_demo/site/models/lm3.bin (không track, như các tệp ONNX)

Giữ float32 nguyên giá trị log10 của `lm3.pkl` để điểm LM trên web trùng bản Python; không cắt tỉa n-gram.
Bố cục (little-endian; mỗi khối bắt đầu ở bội của 4 byte):
  "KLM3", u32 × 8: V, B, N3, nLex, nSpell, nText, BOS, EOS, UNK
  f32 uni_logp[V], f32 uni_bow[V], u32 bi_start[V+1], u8 in_vocab[V]
  u16 bi_w[B], f32 bi_logp[B], f32 bi_bow[B], u32 tri_start[B+1]
  u16 tri_w[N3], f32 tri_logp[N3]
  u32 lex_word[nLex], u32 lex_start[nLex+1], u16 lex_tok[nSpell]   (id token như tokens.json: 0 = blank)
  utf-8 các từ của V nối bằng "\n"
Bigram nhóm theo từ đầu, trigram nhóm theo bigram ngữ cảnh, trong nhóm sắp theo id từ cuối → tra bằng tìm nhị phân.
"""

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import lm_decode as L  # noqa: E402

OUT = ROOT / "web_demo" / "site" / "models" / "lm3.bin"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import os
    os.chdir(ROOT)
    lm = L.load_lm(L.LM_DIR / "lm3.pkl")
    tok = L._Tokens()
    words = sorted({g[0] for g in lm.logp if len(g) == 1})
    wid = {w: i for i, w in enumerate(words)}
    V = len(words)
    uni_logp = np.array([lm.logp[(w,)] for w in words], np.float32)
    uni_bow = np.array([lm.bow.get((w,), 0.0) for w in words], np.float32)
    in_vocab = np.array([w in lm.vocab for w in words], np.uint8)

    bis = sorted((wid[g[0]], wid[g[1]]) for g in lm.logp if len(g) == 2)
    bi_idx = {b: i for i, b in enumerate(bis)}
    B = len(bis)
    bi_start = np.searchsorted(np.array([b[0] for b in bis]), np.arange(V + 1)).astype(np.uint32)
    bi_w = np.array([b[1] for b in bis], np.uint16)
    bi_logp = np.array([lm.logp[(words[a], words[b])] for a, b in bis], np.float32)
    bi_bow = np.array([lm.bow.get((words[a], words[b]), 0.0) for a, b in bis], np.float32)

    tris = sorted((bi_idx[(wid[g[0]], wid[g[1]])], wid[g[2]]) for g in lm.logp if len(g) == 3)
    N3 = len(tris)
    tri_start = np.searchsorted(np.array([t[0] for t in tris]), np.arange(B + 1)).astype(np.uint32)
    tri_w = np.array([t[1] for t in tris], np.uint16)
    tri_logp = np.array([lm.logp[(words[bis[c][0]], words[bis[c][1]], words[w])] for c, w in tris], np.float32)

    piece_id = {p: i + 1 for i, p in enumerate(tok.pieces)}  # cột 0 = blank, như tokens.json
    lex_word, lex_start, lex_tok = [], [0], []
    for line in (L.LM_DIR / "lexicon.txt").read_text(encoding="utf-8").splitlines():
        w, *sp = line.split()
        lex_word.append(wid[w] if w in wid else wid[L.UNK])
        lex_tok += [piece_id[p] for p in sp]
        lex_start.append(len(lex_tok))
    text = "\n".join(words).encode("utf-8")

    blocks = [uni_logp, uni_bow, bi_start, in_vocab, bi_w, bi_logp, bi_bow, tri_start, tri_w, tri_logp,
              np.array(lex_word, np.uint32), np.array(lex_start, np.uint32), np.array(lex_tok, np.uint16),
              np.frombuffer(text, np.uint8)]
    head = b"KLM3" + struct.pack("<9I", V, B, N3, len(lex_word), len(lex_tok), len(text),
                                 wid[L.BOS], wid[L.EOS], wid[L.UNK])
    with open(OUT, "wb") as f:
        f.write(head)
        for a in blocks:
            f.write(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
            f.write(b"\0" * (-f.tell() % 4))
    print(f"V={V} bigram={B} trigram={N3} từ điển={len(lex_word)} → {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
