"""Giao diện Gradio (Chương 4). Thẻ chính: podcast dài → phụ đề (`longform.py`), trình phát nghe–đọc ngay trong trang,
bước tuỳ chọn Gemini đề xuất sửa từ kém chắc chắn rồi người dùng duyệt (`llm_fix.py`). Thẻ "So sánh mô hình": chạy cùng
một audio qua các mô hình train từ đầu, so transcript cạnh nhau.

    python -m src.demo.app                     # http://127.0.0.1:7860
    python -m src.demo.app --share             # link công khai tạm thời của Gradio

Nạp 7 checkpoint ep37 của bảng chính (cập nhật 2026-10-16): 4 encoder cấu hình 10 ms + 3 encoder cấu hình 40 ms
(mặc định seed 42, đổi bằng `--seed 43|44`) từ `--ckpt_dir` (mặc định `checkpoints/final/`, tên file như bản sao lưu
Drive `checkpoints_kltn_2026-10-16`). Đổi một file bằng `--checkpoint tên_file=đường_dẫn`.
Máy không có `mamba-ssm` (Windows/CPU): khối Mamba chạy bằng `src/models/mamba_ref.py` (selective_scan_ref thuần
PyTorch, kiểm 2026-10-06: 37/40 câu val_unseen trùng tuyệt đối với eval CUDA trên Kaggle) — đúng nhưng chậm.

Cạm bẫy khi trình bày:
- WER câu ở đây chỉ qua `normalize_text` (không áp luật từ đệm / cách viết thay thế của lần chấm chính thức
  `score_clean_test`) — để minh hoạ, không thay số trong bảng.
- Thời gian đo là front-end + encoder + CTC head + giải mã greedy, batch 1, trên thiết bị đang chạy demo; số
  RQ2 chính thức đo bằng `src/evaluation/rtf.py` trên T4, không lấy từ đây.
- Mô hình chỉ train trên đoạn 10-15 s; audio dài hơn nhiều là ngoài phân bố (cảnh báo, vẫn chạy).
"""

import argparse
import csv
import hashlib
import html
import json
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import jiwer
import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

from src.data.vietsuperspeech_dataset import AUDIO_CACHE_DIR, load_excluded
from src.evaluation.text_normalize import normalize_text
from src.models import mamba_encoder
from src.models.mamba_ref import use_reference_mamba
from src.tokenizer.bpe_tokenizer import BPETokenizer
from src.training.train import CHECKPOINT_ROOT, build_model

SAMPLE_RATE = 16000
TRAIN_MAX_SECONDS = 15.0
# (tên hiển thị, config, file checkpoint trong --ckpt_dir; {seed} điền theo --seed)
MODEL_SPECS = [
    ("B1 Mamba · 40 ms", "configs/v2a/model_mamba_sub4.yaml", "b1_mamba_40ms_seed{seed}_ep37.pt"),
    ("ConExtBiMamba · 40 ms", "configs/v2a/model_conextbimamba_sub4.yaml", "conextbimamba_40ms_seed{seed}_ep37.pt"),
    ("Conformer relPE · 40 ms", "configs/v2a/model_conformer_relpos_sub4.yaml", "conformer_relpe_40ms_seed{seed}_ep37.pt"),
    ("B1 Mamba · 10 ms", "configs/v2a/model_mamba.yaml", "b1_mamba_10ms_ep37.pt"),
    ("ConExtBiMamba · 10 ms", "configs/v2a/model_conextbimamba.yaml", "conextbimamba_10ms_ep37.pt"),
    ("Conformer relPE · 10 ms", "configs/v2a/model_conformer_relpos.yaml", "conformer_relpe_10ms_ep37.pt"),
    ("Conformer không PE · 10 ms (ablation)", "configs/v2a/model_conformer.yaml", "conformer_khong_pe_10ms_ep37_ablation.pt"),
]
MAMBA_TYPES = {"mamba", "conextbimamba"}
CLEAN_TEST_MANIFEST = "data/processed/clean_test_manifest.json"


@dataclass
class LoadedModel:
    name: str
    model: torch.nn.Module | None
    device: str
    status: str
    info: dict


def load_models(tokenizer: BPETokenizer, overrides: dict[str, str], ckpt_dir: Path, seed: int) -> dict[str, LoadedModel]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference_mamba = not mamba_encoder.MAMBA_SSM_AVAILABLE
    use_reference_mamba()
    loaded = {}
    for name, cfg_path, fname in MODEL_SPECS:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        exp = cfg["experiment_name"]
        fname = fname.format(seed=seed)
        ckpt = Path(overrides.get(fname, ckpt_dir / fname))
        info = {"experiment_name": exp, "checkpoint": str(ckpt), "encoder": cfg["encoder"]["type"]}
        if not ckpt.exists():
            loaded[name] = LoadedModel(name, None, device, f"chưa có checkpoint ({ckpt})", info)
            continue
        try:
            model = build_model(cfg, tokenizer.vocab_size)
            state = torch.load(ckpt, map_location="cpu")
            model.load_state_dict(state["model"])
            model.to(device).eval()
        except Exception as e:  # demo không được sập vì một mô hình
            loaded[name] = LoadedModel(name, None, device, f"lỗi nạp: {e}", info)
            continue
        info.update(
            epoch=state.get("epoch"),
            encoder_params=sum(p.numel() for p in model.encoder.parameters()),
            metrics={k: state.get(k) for k in ("wer_val", "wer_val_unseen")},
            sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),  # đối chiếu SHA256SUMS.txt của bản sao lưu
        )
        status = "đã nạp"
        if cfg["encoder"]["type"] in MAMBA_TYPES and reference_mamba:
            status += " · khối Mamba thuần PyTorch (CPU, chậm)"
        loaded[name] = LoadedModel(name, model, device, status, info)
        print(f"[demo] {name}: {ckpt} (epoch {state.get('epoch')}, {device})", flush=True)
    return loaded


def load_clean_test() -> list[dict]:
    with open(CLEAN_TEST_MANIFEST, encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    excluded = load_excluded()
    # Bản web (Hugging Face Space) không kèm audio VietSuperSpeech: không có audio thì ẩn thẻ Clean-test.
    return [s for s in samples if (s["split"], s["index"]) not in excluded and (Path(AUDIO_CACHE_DIR) / s["audio"]).exists()]


def read_audio(path: str) -> torch.Tensor:
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:  # webm/m4a từ trình duyệt hoặc điện thoại: soundfile không đọc, nhờ ffmpeg
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
                             capture_output=True, check=True).stdout
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy())
    wav = torch.from_numpy(wav).mean(dim=1)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return wav


GREEDY, BEAM_LM = "greedy (không LM)", "beam + LM 3-gram"


class LMDecoder:
    """Beam + từ điển + LM 3-gram của Bảng 3.4 (`src.evaluation.lm_decode`, tham số chốt 15/10, không chỉnh ở demo).
    Nạp lần đầu khi cần: LM ~45 MB, dựng decoder vài giây.

    Có tiêu đề tập (tuỳ chọn) → cơ chế (iv) của bổ sung A (`src.evaluation.bias_title`), cùng b với thẻ podcast dài
    (`longform.Decoder`) để một tiêu đề cho cùng hành vi ở mọi thẻ: từ ngữ cảnh được thêm vào từ điển và cộng b (chọn
    trên nửa tune val_unseen, đọc từ `grid_iv.json`). Tiêu đề trống → đúng decoder gốc."""

    def __init__(self):
        self._parts = None
        self._biased = None

    def available(self) -> bool:
        from src.evaluation.lm_decode import LM_DIR
        return (LM_DIR / "lm3.pkl").exists() and (LM_DIR / "lexicon.txt").exists()

    @staticmethod
    def title_bonus() -> float | None:
        from src.evaluation import bias_title
        try:
            return bias_title.chosen_b("iv")
        except (OSError, KeyError, ValueError):
            return None

    @staticmethod
    def title_words(title: str) -> list[str]:
        from src.evaluation import bias_title
        from src.evaluation.score_clean_test import load_alt
        return bias_title.context_words(title, load_alt()) if title and title.strip() else []

    def __call__(self, log_probs, title: str = "") -> str:
        from src.evaluation import lm_decode as L
        if self._parts is None:
            tok = L._Tokens(); knlm = L.load_lm(L.LM_DIR / "lm3.pkl")
            self._parts = (tok, knlm, L.make_decoder(L.LM_DIR / "lexicon.txt", knlm, tok))
        tok, knlm, dec = self._parts
        words, b = self.title_words(title), self.title_bonus()
        if words and b is not None:
            if self._biased is None:
                self._biased = L.BiasedDecoders(knlm, tok, bonus=b)
            dec = self._biased(words)
        # Cùng luật với `lm_decode.decode`: beam ngắn hơn FALLBACK × greedy → greedy đã tách từ dính.
        return L.lm_hyp(dec, knlm, tok, log_probs)[1]


LM_DECODER = LMDecoder()


@torch.no_grad()
def transcribe(lm: LoadedModel, tokenizer: BPETokenizer, wav: torch.Tensor, mode: str = GREEDY,
               title: str = "") -> tuple[str, float]:
    x = wav.unsqueeze(0).to(lm.device)
    lengths = torch.tensor([wav.numel()], device=lm.device)
    if lm.device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    if mode == BEAM_LM:
        log_probs, out_lengths = lm.model(x, lengths)
        text = LM_DECODER(log_probs[0, : int(out_lengths[0])].float().cpu().numpy(), title)
    else:
        text = tokenizer.decode(lm.model.greedy_decode(x, lengths)[0])
    if lm.device == "cuda":
        torch.cuda.synchronize()
    return text, time.perf_counter() - t0


def diff_html(ref: str, hyp: str, show_errors: bool = True) -> tuple[str, dict]:
    """Căn chỉnh jiwer (cùng `normalize_text` với WER chính thức). show_errors=False: chữ sạch, chỉ trả số lỗi."""
    ref_n, hyp_n = normalize_text(ref), normalize_text(hyp)
    if not ref_n:
        return html.escape(hyp_n), {}
    out = jiwer.process_words(ref_n, hyp_n)
    stats = {"wer": out.wer, "S": out.substitutions, "D": out.deletions, "I": out.insertions, "N": len(ref_n.split())}
    if not show_errors:
        return html.escape(hyp_n), stats
    rw, hw = ref_n.split(), hyp_n.split()
    parts = []
    for ch in out.alignments[0]:
        r, h = rw[ch.ref_start_idx:ch.ref_end_idx], hw[ch.hyp_start_idx:ch.hyp_end_idx]
        if ch.type == "equal":
            parts += [html.escape(w) for w in h]
        elif ch.type == "substitute":  # từ chuẩn chỉ hiện khi rê chuột — in kèm làm dòng chữ rối gấp đôi
            parts += [f'<span class="sub" title="chuẩn: {html.escape(a)}">{html.escape(b)}</span>' for a, b in zip(r, h)]
        elif ch.type == "delete":
            parts += [f'<span class="del" title="bị bỏ sót: {html.escape(a)}">{html.escape(a)}</span>' for a in r]
        elif ch.type == "insert":
            parts += [f'<span class="ins" title="bị chèn">{html.escape(b)}</span>' for b in h]
    return " ".join(parts), stats


def result_card(name: str, lm: LoadedModel, ref: str, hyp: str | None, seconds: float | None, duration: float,
                mode: str = GREEDY, show_errors: bool = False) -> str:
    if lm.model is None:
        return f'<div class="card off"><div class="head"><b>{name}</b><span>{html.escape(lm.status)}</span></div></div>'
    body, st = diff_html(ref, hyp, show_errors)
    rtf = seconds / duration if duration else 0.0
    meta = f"{mode} · {seconds * 1000:.0f} ms · RTF {rtf:.3f} · {lm.device}"
    wer = (f'<span class="wer">WER câu {st["wer"] * 100:.1f}%</span>'
           f'<span class="sdi">thay {st["S"]} · thiếu {st["D"]} · thừa {st["I"]} / {st["N"]} từ</span>') if st else ""
    return (f'<div class="card"><div class="head"><b>{name}</b>{wer}</div>'
            f'<div class="text">{body or "<i>(rỗng)</i>"}</div><div class="meta">{meta}</div></div>')


LEGEND = ('<div class="legend"><span class="sub">từ bị thay (rê chuột xem từ chuẩn)</span>'
          '<span class="del">từ bị bỏ sót</span><span class="ins">từ bị chèn</span></div>')

CSS = """
.card{border:1px solid var(--border-color-primary);border-radius:10px;padding:12px 14px;margin:8px 0}
.card.off{opacity:.6}
.card .head{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:-12px -14px 10px;padding:10px 14px;
  background:var(--background-fill-secondary);border-bottom:1px solid var(--border-color-primary);
  border-left:4px solid var(--color-accent);border-radius:10px 10px 0 0}
.card .head b{font-size:1.15em}
.card .wer{font-weight:700;font-size:1.15em;padding:2px 12px;border-radius:999px;border:2px solid var(--color-accent);
  color:var(--body-text-color);background:var(--background-fill-primary)}
.card .sdi,.card .meta,.card.off .head span{color:var(--body-text-color-subdued);font-size:.9em}
.card .text,.ref{line-height:1.9;font-size:1.05em}
.ref{padding:10px 14px;border-radius:10px;background:var(--background-fill-secondary)}
.sub{text-decoration:underline wavy #d97706;text-decoration-thickness:1px;text-underline-offset:4px;cursor:help}
.del{color:var(--body-text-color-subdued);text-decoration:line-through;font-size:.92em;cursor:help}
.ins{text-decoration:underline dotted #2563eb;text-underline-offset:4px;cursor:help}
.legend{display:flex;gap:14px;font-size:.9em;margin:4px 0;flex-wrap:wrap}
.warn{color:#b45309}
.audio-info,.bench{color:var(--body-text-color-subdued);font-size:.92em;margin:4px 0}
.bench b{color:var(--body-text-color)}
.more-title{margin:14px 0 2px;font-weight:600;color:var(--body-text-color-subdued)}
.hero{padding:22px 26px;border-radius:18px;margin:4px 0 6px;color:#fff;
  background:radial-gradient(1200px 300px at 0% 0%,#6366f1 0%,transparent 60%),
             radial-gradient(900px 300px at 100% 100%,#f59e0b55 0%,transparent 60%),linear-gradient(135deg,#1e1b4b,#312e81)}
.hero h1{margin:0 0 6px;font-size:26px;line-height:1.25;color:#fff}
.hero p{margin:0 0 12px;opacity:.88;max-width:760px}
.hero .pill{display:inline-block;margin:0 8px 6px 0;padding:4px 12px;border-radius:999px;font-size:.88em;
  background:#ffffff1f;border:1px solid #ffffff33}
.lf .chips{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 10px}
.lf .chip{font-size:.85em;padding:3px 10px;border-radius:999px;background:var(--background-fill-secondary);
  border:1px solid var(--border-color-primary);color:var(--body-text-color-subdued)}
.lf .chip b{color:var(--body-text-color)}
.lf .bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px 12px;border-radius:12px;
  background:var(--background-fill-secondary);border:1px solid var(--border-color-primary)}
.lf .bar audio{flex:1 1 320px;height:38px}
.lf .bar select,.lf .bar input[type=search]{background:var(--background-fill-primary);color:var(--body-text-color);
  border:1px solid var(--border-color-primary);border-radius:8px;padding:4px 8px;font-size:.92em}
.lf .bar input[type=search]{width:150px}
.lf .bar label{font-size:.92em;display:flex;gap:4px;align-items:center}
.lf .legend{display:flex;gap:14px;flex-wrap:wrap;font-size:.85em;color:var(--body-text-color-subdued);margin:8px 2px}
.lf .legend i{display:inline-block;width:30px;height:11px;border-radius:3px;vertical-align:-1px;margin-right:5px}
.lf .tx{max-height:62vh;overflow:auto;padding:4px 6px 4px 2px;scroll-behavior:smooth}
.lf .tx p{margin:0 0 10px;padding:10px 14px;line-height:1.85;font-size:1.04em;border-radius:12px;
  background:var(--background-fill-primary);border:1px solid var(--border-color-primary)}
.lf .t{display:inline-block;font:12px/1 ui-monospace,Consolas,monospace;color:var(--body-text-color-subdued);
  margin-right:6px;padding:3px 6px;border-radius:6px;background:var(--background-fill-secondary);cursor:pointer}
.lf .w{cursor:pointer;border-radius:4px;padding:0 1px}
.lf .w:hover{outline:1px solid var(--color-accent)}
.lf .w.on{background:#fde68a !important;color:#1f2328;box-shadow:0 0 0 2px #e3b341}
.lf .w.ed{background:rgba(22,163,74,.18);box-shadow:inset 0 -2px rgba(22,163,74,.85)}
.lf .w.sg{text-decoration:underline dotted var(--color-accent) 2px;text-underline-offset:4px}
.lf .w.hit{box-shadow:0 0 0 2px var(--color-accent)}
.lf .empty{padding:40px 20px;text-align:center;color:var(--body-text-color-subdued);border:1px dashed
  var(--border-color-primary);border-radius:14px}
.gem-note{font-size:.9em;color:var(--body-text-color-subdued)}
.gem-status{padding:8px 12px;border-radius:10px;background:var(--background-fill-secondary);margin:4px 0}
.gem-status.err{color:#b45309}
.ex-row{align-items:stretch;gap:10px;margin:6px 0 4px}
.ex-label{font-weight:700;margin:8px 2px -4px}
.ex-label small{font-weight:400;color:var(--body-text-color-subdued)}
.ex-btn{white-space:pre-line !important;text-align:left !important;justify-content:flex-start !important;
  line-height:1.35 !important;padding:10px 14px !important;border-radius:12px !important;
  border:1px solid var(--border-color-primary) !important;background:var(--background-fill-secondary) !important}
.ex-btn:hover{border-color:var(--color-accent) !important}
"""

HERO = """<div class="hero"><h1>Phiên âm hội thoại tiếng Việt · encoder Mamba và Conformer</h1>
<p>Mô hình khoảng 12 triệu tham số, huấn luyện từ đầu trên podcast hội thoại; cùng front-end, tokenizer và đầu ra CTC,
chỉ encoder khác nhau. Chạy hoàn toàn trên máy, không cần GPU.</p>
<span class="pill">Podcast dài → phụ đề SRT</span><span class="pill">Bấm từ để nghe đúng chỗ</span>
<span class="pill">Tô màu từ kém chắc chắn</span><span class="pill">Gemini gợi ý sửa · người dùng duyệt từng từ</span></div>"""

# Trình phát nghe–đọc trong giao diện. Gắn sự kiện một lần lên phần tử gốc (ủy quyền sự kiện) vì nội dung được dựng
# lại mỗi lần có kết quả mới; timeupdate không nổi bọt nên bắt ở pha capture.
PLAYER_JS = """
let follow = true, cur = null, cache = null;
const get = () => {
  const a = element.querySelector('audio');
  if (!cache || cache.a !== a) { cache = {a, ws: [...element.querySelectorAll('.w')], box: element.querySelector('.tx')}; cur = null; }
  return cache;
};
element.addEventListener('click', e => {
  const t = e.target.closest('[data-t]'); const {a} = get();
  if (t && a) { a.currentTime = +t.dataset.t; a.play(); }
});
element.addEventListener('timeupdate', e => {
  if (e.target.tagName !== 'AUDIO') return;
  const {a, ws, box} = get(); const t = a.currentTime; let lo = 0, hi = ws.length - 1, k = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (+ws[m].dataset.t <= t) { k = m; lo = m + 1; } else hi = m - 1; }
  const w = k >= 0 ? ws[k] : null;
  if (w !== cur) {
    cur && cur.classList.remove('on'); w && w.classList.add('on'); cur = w;
    if (w && follow && box) {
      const top = w.offsetTop - box.offsetTop;
      if (top < box.scrollTop + 30 || top > box.scrollTop + box.clientHeight - 50) box.scrollTop = top - box.clientHeight / 2;
    }
  }
}, true);
element.addEventListener('change', e => {
  const {a} = get();
  if (e.target.matches('.rate') && a) a.playbackRate = +e.target.value;
  if (e.target.matches('.follow')) follow = e.target.checked;
});
element.addEventListener('input', e => {
  if (!e.target.matches('.q')) return;
  const {ws, box} = get(); const s = e.target.value.trim().toLowerCase(); let c = 0, first = null;
  ws.forEach(w => { const h = s && w.textContent.toLowerCase().includes(s); w.classList.toggle('hit', !!h); if (h) { c++; first = first || w; } });
  const n = element.querySelector('.n'); if (n) n.textContent = s ? c + ' kết quả' : '';
  if (first && box) box.scrollTop = first.offsetTop - box.offsetTop - box.clientHeight / 2;
});
"""

OUT_ROOT = Path(tempfile.gettempdir()) / "kltn_phien_am"


def player_html(res: dict, audio_url: str, proposals: dict | None = None) -> str:
    from src.demo import longform as LF
    return (f'<div class="lf"><div class="chips">{LF.page_chips(res)}</div>'
            f'<div class="bar"><audio controls preload="metadata" src="{html.escape(audio_url)}"></audio>'
            '<select class="rate" title="Tốc độ phát"><option value="1">1×</option><option value="1.25">1,25×</option>'
            '<option value="1.5">1,5×</option><option value="2">2×</option></select>'
            '<label><input type="checkbox" class="follow" checked> tự cuộn</label>'
            '<input type="search" class="q" placeholder="Tìm từ…"><small class="n"></small></div>'
            '<div class="legend"><span><i style="background:linear-gradient(90deg,rgba(220,60,40,.05),rgba(220,60,40,.45))">'
            '</i>càng đỏ càng kém chắc chắn</span><span><i style="background:#fde68a"></i>đang phát</span>'
            '<span><i style="border-bottom:2px dotted var(--color-accent)"></i>Gemini có đề xuất</span>'
            '<span><i style="background:rgba(22,163,74,.3)"></i>đã sửa</span><span>bấm một từ để nghe</span></div>'
            f'<div class="tx">{LF.transcript_spans(res, inline_color=True, proposals=proposals)}</div></div>')


EMPTY_PLAYER = ('<div class="lf"><div class="empty">Tải một tệp audio dài (podcast, phỏng vấn, bài giảng) ở bên trái rồi '
                'bấm <b>Phiên âm</b>.<br>Kết quả hiện ở đây: nghe và đọc cùng lúc, bấm một từ để nhảy tới đúng chỗ.</div></div>')

SCORED = Path("reports/results/clean_test_scored_2026-10-16_chung")
LM40 = [f"v2a_{m}_lm" for m in ("mamba", "conextbimamba", "conformer_relpos")]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%".replace(".", ",")


def benchmarks() -> tuple[str, dict]:
    """Khung tham chiếu (WER clean-test chính thức) + độ khó từng câu — đọc từ lần chấm chung, không gõ tay số."""
    try:
        res = json.loads((SCORED / "results.json").read_text(encoding="utf-8"))["systems"]
        lm40 = [res[c]["wer"] for c in LM40]
        line = (f'<p class="bench">Tham chiếu trên clean-test (203 câu): nhãn giả Zipformer <b>{_pct(res["pseudo_label"]["wer"])}</b>'
                f' · Parakeet 0,6B fine-tune <b>{_pct(res["v2a10_parakeet_ft"]["wer"])}</b>'
                f' · 3 mô hình 40 ms seed 42 + LM <b>{_pct(min(lm40))}–{_pct(max(lm40))}</b>. WER 10% ≈ cứ 10 từ sai 1.</p>')
        per = {}
        with (SCORED / "per_sentence.tsv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["system"] in LM40:
                    e, w = per.get(r["key"], (0.0, 0.0))
                    per[r["key"]] = (e + float(r["err_vi"]) + float(r["err_fx"]), w + float(r["words_vi"]) + float(r["words_fx"]))
        wer = {k: e / w for k, (e, w) in per.items() if w}
        vals = list(wer.values())
        rank = {k: sum(v > x for x in vals) / len(vals) for k, v in wer.items()}  # tỉ lệ câu dễ hơn câu này
        return line, rank
    except (OSError, KeyError, ValueError):
        return "", {}


def build_app(models: dict[str, LoadedModel], tokenizer: BPETokenizer, clean_test: list[dict]) -> gr.Blocks:
    choices = [(f"#{i + 1} · {s['duration_s']:.1f} s · {Path(s['source']).stem[:60]}", i)
               for i, s in enumerate(clean_test)]
    main_names = [n for n in models if "40 ms" in n]  # cấu hình tốt nhất hiện mặc định; 10 ms + ablation ở "Xem thêm"
    more_names = [n for n in models if n not in main_names]
    bench, difficulty = benchmarks()

    def decode(state: dict, names: list[str]) -> None:
        """Giải mã các mô hình chưa có trong state (giữ kết quả để bật/tắt hiển thị không phải chạy lại)."""
        todo = [n for n in names if n not in state["results"] and models[n].model is not None]
        if not todo:
            return
        wav = read_audio(state["path"])
        for n in todo:
            state["results"][n] = transcribe(models[n], tokenizer, wav, state["mode"], state.get("title", ""))

    def title_note(state: dict) -> str:
        words, b = LM_DECODER.title_words(state.get("title", "")), LM_DECODER.title_bonus()
        if not words or state["mode"] != BEAM_LM or b is None:
            return ""
        return (f'<p class="audio-info">Ngữ cảnh tiêu đề (bổ sung A, cơ chế (iii)): thêm vào từ điển và cộng thưởng '
                f'b = {b:g} cho <b>{html.escape(" ".join(words))}</b></p>')

    def render(state: dict | None, show_errors: bool, show_more: bool) -> str:
        if not state:
            return "<i>Chưa có audio — bấm micro để thu hoặc kéo file vào.</i>"
        decode(state, main_names + (more_names if show_more else []))
        ref, dur, mode = state["ref"], state["duration"], state["mode"]

        def cards(names):
            return "".join(result_card(n, models[n], ref, *state["results"].get(n, (None, None)), dur, mode, show_errors)
                           for n in names)

        out = (state.get("prefix", "") + title_note(state) + bench + (LEGEND if show_errors and ref.strip() else "")
               + cards(main_names))
        if show_more:
            out += '<div class="more-title">Cấu hình 10 ms và ablation</div>' + cards(more_names)
        return out

    def on_clean_test(i: int, mode: str, title: str, show_errors: bool, show_more: bool):
        s = clean_test[i]
        path = str(Path(AUDIO_CACHE_DIR) / s["audio"])
        ref = s["corrected_text"].strip() or s["pseudo_label"]
        key = f"{s['split']}:{s['index']}"
        hard = (f" · câu này khó hơn {difficulty[key] * 100:.0f}% số câu clean-test (theo WER của 3 mô hình 40 ms + LM)"
                if key in difficulty else "")
        ref_box = (f'<div class="ref"><b>Transcript chuẩn</b> <small>(bản hiệu đính tay{hard})</small><br>'
                   f'{html.escape(normalize_text(ref))}</div>')
        state = {"path": path, "ref": ref, "mode": mode, "results": {}, "duration": sf.info(path).duration,
                 "title": title or ""}
        return path, ref_box, render(state, show_errors, show_more), state

    def on_random(i: int) -> int:
        return random.choice([j for j in range(len(clean_test)) if j != i])

    def video_title(i: int) -> str:
        return Path(clean_test[i]["source"]).stem  # tên file video = nguồn danh sách của bổ sung A

    def on_upload(path: str | None, ref: str, mode: str, title: str, show_errors: bool, show_more: bool):
        if not path:
            return render(None, show_errors, show_more), None
        try:
            wav = read_audio(path)
        except Exception as e:  # định dạng lạ (webm/m4a không có bộ giải mã) → báo, không sập
            return f'<p class="warn">Không đọc được audio ({html.escape(Path(path).suffix)}): {html.escape(str(e))}</p>', None
        duration = wav.numel() / SAMPLE_RATE
        peak = float(wav.abs().max()) if wav.numel() else 0.0
        rms_db = 20 * torch.log10(wav.pow(2).mean().sqrt() + 1e-9).item()
        notes = []
        if duration < 1.0:
            notes.append("quá ngắn (< 1 s)")
        elif duration > TRAIN_MAX_SECONDS * 1.5:
            notes.append("dài hơn đoạn train (10-15 s) — kết quả ngoài phân bố")
        if rms_db < -45:
            notes.append("rất nhỏ — nói gần micro hơn")
        # opus/mp3 vượt đỉnh 1,0 khi giải mã dù không vỡ → xét tỉ lệ mẫu chạm trần thay vì chỉ đỉnh
        if wav.numel() and (wav.abs() >= 0.99).float().mean().item() > 1e-3:
            notes.append("bị vỡ tiếng (clipping) — nói nhỏ lại hoặc lùi xa micro")
        info = (f'<p class="audio-info">Audio {duration:.1f} s · mức trung bình {rms_db:.0f} dBFS · đỉnh {peak:.2f}'
                + (f' · <span class="warn">{"; ".join(notes)}</span>' if notes else "") + "</p>")
        state = {"path": path, "ref": ref or "", "mode": mode, "results": {}, "duration": duration, "prefix": info,
                 "title": title or ""}
        return render(state, show_errors, show_more), state

    long_decoders: dict = {}

    def on_longform(path: str | None, name: str, context: str, progress=gr.Progress()):
        from src.demo import longform as LF
        hide = gr.update(visible=False)
        if not path or name not in models:
            return EMPTY_PLAYER, None, None, gr.update(interactive=False), hide, "", []
        context = context or ""
        progress(0, desc="Nạp mô hình ngôn ngữ")
        if context not in long_decoders:  # nạp LM + dựng decoder mất vài giây → giữ theo ngữ cảnh
            if len(long_decoders) >= 4:
                long_decoders.pop(next(iter(long_decoders)))
            long_decoders[context] = LF.Decoder(context)
        lm = models[name]
        wav = read_audio(path).numpy()
        res = LF.transcribe(wav, lm.model, lm.device, long_decoders[context],
                            progress=lambda k, n: progress((k, n), desc="Đang phiên âm", unit="đoạn"))
        res["model"] = name
        stem = Path(path).stem
        out = Path(tempfile.mkdtemp(prefix="pa_", dir=OUT_ROOT))
        audio16 = out / f"{stem}.wav"  # bản 16 kHz cạnh trang HTML: trình duyệt phát được, cắt nghe thử nhanh
        sf.write(audio16, wav, SAMPLE_RATE)
        files = LF.write_outputs(res, audio16, out)
        url = f"/gradio_api/file={audio16.as_posix()}"
        st = {"result": res, "audio": str(audio16), "url": url, "out": str(out), "context": context, "proposals": []}
        return (player_html(res, url), [str(f) for f in files], st, gr.update(interactive=True), hide, "", [])

    def _review_rows(st: dict) -> list[list]:
        from src.demo import llm_fix as F
        rows = []
        for p in st["proposals"]:
            left, right = F.window(st["result"], p["id"])
            m, s = divmod(int(p["start"]), 60)
            rows.append([p["accepted"], f"{m // 60:d}:{m % 60:02d}:{s:02d}",
                         f"…{html.escape(left)} **{html.escape(p['word'])}** {html.escape(right)}…",
                         p["word"], p["suggestion"], p["reason"]])
        return rows

    def _gem_msg(sug: dict, prefix: str = "") -> str:
        n_fl, n_pr = len(sug["flags"]), len(sug["proposals"])
        return (f'<div class="gem-status">{prefix} <b>{n_pr}</b> đề xuất cho <b>{n_fl}</b> từ được đánh dấu '
                f'({sug["top"] * 100:.0f}% từ kém chắc chắn nhất, {sug["model"]}). Bỏ dấu ở cột <i>Nhận</i> với đề xuất '
                'không đúng; có thể sửa trực tiếp cột <i>Gemini đề xuất</i>. Từ có đề xuất được gạch chân chấm trong bản '
                'phiên âm.' + (f'<br><span class="warn">{len(sug["errors"])} khối không trả lời được: '
                               f'{html.escape(sug["errors"][0][:200])}</span>' if sug["errors"] else "") + "</div>")

    def on_gemini(st: dict | None, key: str, gem_model: str, top: float, progress=gr.Progress()):
        from src.demo import llm_fix as F
        if not st:
            return gr.update(), gr.update(visible=False), "", [], st
        progress(0.15, desc="Đang gửi các từ kém chắc chắn cho Gemini")
        try:
            sug = F.suggest(st["result"], st["context"], top / 100, gem_model or F.DEFAULT_MODEL,
                            api_key=(key or "").strip() or None)
        except Exception as e:
            msg = f'<div class="gem-status err">Không gọi được Gemini: {html.escape(str(e))}</div>'
            return gr.update(), gr.update(visible=False), msg, [], st
        st = st | {"proposals": sug["proposals"]}
        pmap = {p["id"]: p["suggestion"] for p in sug["proposals"]}
        return (player_html(st["result"], st["url"], pmap), gr.update(visible=bool(sug["proposals"])),
                _gem_msg(sug), _review_rows(st), st)

    def on_auto_gemini(st: dict | None, auto: bool, key: str, gem_model: str, top: float, progress=gr.Progress()):
        """Sau khi phiên âm: tự gửi cho Gemini nếu bật và có khoá; không có khoá thì im lặng, phụ đề vẫn dùng được."""
        from src.demo import llm_fix as F
        if not (st and auto and ((key or "").strip() or F.project_key())):
            return gr.update(), gr.update(), gr.update(), gr.update(), st
        return on_gemini(st, key, gem_model, top, progress)

    def on_example(vid: str):
        """Mở một tập dựng sẵn: mọi thứ đọc từ đĩa (phiên âm, tệp xuất, đề xuất Gemini), không cần mạng."""
        from src.demo import examples as EX
        ex = EX.load(vid)
        res, audio = ex["result"], ex["audio"].resolve()
        out = Path(tempfile.mkdtemp(prefix="pa_", dir=OUT_ROOT))  # nơi ghi bản _da_sua, đoạn nghe thử
        url = f"/gradio_api/file={audio.as_posix()}"
        sug = ex["gemini"]
        st = {"result": res, "audio": str(audio), "url": url, "out": str(out), "context": EX.context_of(ex["meta"]),
              "proposals": sug["proposals"] if sug else []}
        pmap = {p["id"]: p["suggestion"] for p in st["proposals"]}
        msg = (_gem_msg(sug, f'Tính sẵn lúc chuẩn bị ({sug.get("created", "")}).') if sug else
               '<div class="gem-status err">Tập này chưa có đề xuất Gemini (chạy <code>python -m src.demo.examples '
               'gemini</code> khi đã đặt khoá).</div>')
        return (player_html(res, url, pmap), [str(f) for f in ex["files"]], st, gr.update(interactive=True),
                gr.update(visible=bool(st["proposals"])), msg, _review_rows(st), EX.context_of(ex["meta"])[:2000],
                str(audio))

    def _table_rows(table) -> list[list]:
        return table.values.tolist() if hasattr(table, "values") else (table or [])

    def on_mark(table, value: bool):
        rows = _table_rows(table)
        return [[value] + list(r[1:]) for r in rows]

    def on_apply(st: dict | None, table):
        from src.demo import llm_fix as F
        from src.demo import longform as LF
        if not st or not st["proposals"]:
            return gr.update(), gr.update(), "", st
        rows = _table_rows(table)
        props = [p | {"accepted": bool(r[0]), "suggestion": str(r[4])} for p, r in zip(st["proposals"], rows)]
        fixed = F.apply(st["result"], props)
        audio = Path(st["audio"])
        files = LF.write_outputs(st["result"], audio, Path(st["out"])) + \
            LF.write_outputs(fixed, audio, Path(st["out"]), stem=audio.stem + "_da_sua")
        n = fixed["llm_fix"]["applied"]
        msg = (f'<div class="gem-status">Đã áp <b>{n}</b>/{len(props)} đề xuất. Tệp <code>…_da_sua</code> (SRT, TXT, '
               'JSON, HTML) nằm cạnh bản gốc; từ đã sửa giữ mốc thời gian của từ gốc và hiện nền xanh.</div>')
        return player_html(fixed, st["url"]), [str(f) for f in files], msg, st | {"proposals": props}

    def on_pick_row(st: dict | None, evt: gr.SelectData):
        """Chọn một dòng → phát 4 s quanh từ đó để nghe trước khi quyết."""
        if not st or not st["proposals"] or evt.index is None:
            return None
        p = st["proposals"][evt.index[0]]
        a, b = max(0.0, p["start"] - 1.5), p["end"] + 1.5
        clip = Path(st["out"]) / f"nghe_{p['id']}.wav"
        data, sr = sf.read(st["audio"], start=int(a * SAMPLE_RATE), stop=int(b * SAMPLE_RATE), dtype="float32")
        sf.write(clip, data, sr)
        return str(clip)

    def info_table() -> list[list]:
        rows = []
        for name, lm in models.items():
            inf, m = lm.info, lm.info.get("metrics", {})
            fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else "—"  # noqa: E731
            rows.append([name, inf["encoder"], f"{inf['encoder_params']:,}".replace(",", ".") if "encoder_params" in inf else "—",
                         inf.get("epoch", "—"), fmt(m.get("wer_val")), fmt(m.get("wer_val_unseen")), lm.status,
                         inf["checkpoint"], inf.get("sha256", "—")[:12]])
        return rows

    from src.demo import examples as EX
    from src.demo import llm_fix as F
    has_key = bool(F.project_key())
    prepared = EX.available()

    # analytics tắt: khi trình bày có thể mất mạng, không để Gradio chờ gọi ra ngoài
    with gr.Blocks(title="Phiên âm hội thoại tiếng Việt · Mamba và Conformer", analytics_enabled=False) as app:
        gr.HTML(HERO)
        with gr.Tab("Podcast dài → phụ đề"):
            lf_state = gr.State(None)
            ex_buttons = []
            if prepared:
                gr.HTML('<div class="ex-label">Tập dựng sẵn <small>· đã phiên âm'
                        + (" và có đề xuất Gemini" if all(m["has_gemini"] for m in prepared) else "")
                        + ' từ trước, mở ngay, không cần mạng</small></div>')
                with gr.Row(elem_classes="ex-row"):
                    for m in prepared:
                        d = m.get("upload_date", "")
                        label = (f"{m['title'][:72]}{'…' if len(m['title']) > 72 else ''}\n"
                                 f"{m.get('channel', '')} · {d[6:8]}/{d[4:6]}/{d[:4]} · {(m['duration_s'] or 0) / 60:.0f} phút"
                                 + (" · có đề xuất Gemini" if m["has_gemini"] else ""))
                        ex_buttons.append((m["id"], gr.Button(label, elem_classes="ex-btn", scale=1)))
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320):
                    long_in = gr.Audio(label="Audio dài (wav, mp3, m4a, flac…)", sources=["upload"], type="filepath")
                    long_model = gr.Dropdown([n for n in main_names if models[n].model is not None],
                                             value=next((n for n in main_names if "Conformer" in n), None),
                                             label="Mô hình", info="Conformer PE nhanh nhất trên CPU; ba encoder 40 ms "
                                                                   "không phân biệt được về WER")
                    long_ctx = gr.Textbox(label="Tiêu đề + mô tả tập (tuỳ chọn)", lines=4,
                                          placeholder="Dán tiêu đề và mô tả: tên khách mời, tên công ty, thuật ngữ tiếng "
                                                      "Anh trong đó được ưu tiên khi giải mã")
                    btn_long = gr.Button("Phiên âm", variant="primary", size="lg")
                    with gr.Accordion("Sửa từ kém chắc chắn bằng Gemini", open=True):
                        gr.HTML('<p class="gem-note">Gửi <b>văn bản</b> phiên âm (không gửi audio) cùng tiêu đề, mô tả tới '
                                'máy chủ của Google. Gemini chỉ được đề xuất cho các từ đã đánh dấu; bạn duyệt từng đề '
                                'xuất trước khi xuất lại phụ đề.' + ("" if has_key else
                                ' Chưa có khoá: dán vào tệp <code>gemini.local.env</code> ở gốc repo rồi chạy lại, hoặc dán '
                                'vào ô dưới (chỉ giữ trong phiên này).') + "</p>")
                        gem_key = gr.Textbox(label="Khoá API Gemini", type="password", visible=not has_key,
                                             placeholder="AIza…")
                        with gr.Row():
                            gem_model = gr.Dropdown(F.MODEL_CHOICES, value=F.DEFAULT_MODEL, allow_custom_value=True,
                                                    label="Mô hình Gemini", scale=3)
                            gem_top = gr.Slider(2, 30, value=F.DEFAULT_TOP * 100, step=1, scale=2,
                                                label="Đánh dấu (% từ kém chắc chắn nhất)")
                        gem_auto = gr.Checkbox(value=True, label="Tự gửi cho Gemini ngay sau khi phiên âm",
                                               info="không có khoá hoặc mất mạng: bỏ qua, phụ đề vẫn xuất bình thường")
                        btn_gem = gr.Button("Gợi ý sửa lại", interactive=False)
                    long_files = gr.File(label="Tải về (SRT · TXT · JSON · HTML nghe–đọc)", file_count="multiple")
                with gr.Column(scale=7, min_width=420):
                    player = gr.HTML(EMPTY_PLAYER, js_on_load=PLAYER_JS)
                    gem_status = gr.HTML()
                    with gr.Group(visible=False) as review:
                        review_tbl = gr.Dataframe(
                            headers=["Nhận", "Lúc", "Câu", "Từ gốc", "Gemini đề xuất", "Lý do"],
                            datatype=["bool", "str", "markdown", "str", "str", "str"], interactive=True,
                            static_columns=[1, 2, 3, 5], column_widths=["9%", "9%", "37%", "12%", "14%", "19%"],
                            wrap=True, max_height=380, label="Duyệt đề xuất (chọn một dòng để nghe đoạn đó)")
                        clip = gr.Audio(label="Nghe quanh từ đang chọn", type="filepath", interactive=False,
                                        autoplay=True)
                        with gr.Row():
                            btn_all = gr.Button("Nhận tất cả", size="sm")
                            btn_none = gr.Button("Bỏ tất cả", size="sm")
                            btn_apply = gr.Button("Áp dụng và xuất lại phụ đề", variant="primary", size="sm")
            btn_long.click(on_longform, [long_in, long_model, long_ctx],
                           [player, long_files, lf_state, btn_gem, review, gem_status, review_tbl]).then(
                on_auto_gemini, [lf_state, gem_auto, gem_key, gem_model, gem_top],
                [player, review, gem_status, review_tbl, lf_state])
            ex_outputs = [player, long_files, lf_state, btn_gem, review, gem_status, review_tbl, long_ctx, long_in]
            for vid, b in ex_buttons:
                b.click(lambda v=vid: on_example(v), None, ex_outputs)
            if ex_buttons:  # mở sẵn tập mới nhất khi tải trang
                app.load(lambda v=ex_buttons[0][0]: on_example(v), None, ex_outputs)
            btn_gem.click(on_gemini, [lf_state, gem_key, gem_model, gem_top],
                          [player, review, gem_status, review_tbl, lf_state])
            btn_all.click(lambda t: on_mark(t, True), review_tbl, review_tbl)
            btn_none.click(lambda t: on_mark(t, False), review_tbl, review_tbl)
            btn_apply.click(on_apply, [lf_state, review_tbl], [player, long_files, gem_status, lf_state])
            review_tbl.select(on_pick_row, lf_state, clip)

        with gr.Tab("So sánh mô hình"):
            gr.Markdown("Cùng một câu qua các mô hình huấn luyện từ đầu, đặt cạnh nhau. Checkpoint ep37; 40 ms là cấu hình "
                        "subsampling 4×, 10 ms không subsampling.")
            with gr.Row():
                modes = [BEAM_LM, GREEDY] if LM_DECODER.available() else [GREEDY]
                mode = gr.Radio(modes, value=modes[0], label="Giải mã", scale=3,
                                info="beam + LM: beam 10, từ điển + LM 3-gram học từ nhãn giả train, lmw 0,8 / ws 1,0 "
                                     "(Bảng 3.4). Đổi chế độ rồi chọn câu khác / bấm nhận dạng lại.")
                show_errors = gr.Checkbox(value=False, label="Hiện lỗi", info="đánh dấu từ sai so với transcript chuẩn",
                                          scale=1)
                show_more = gr.Checkbox(value=False, label="Xem thêm 10 ms + ablation",
                                        info="chạy thêm 4 mô hình (chậm hơn)", scale=1)
            b_title = LM_DECODER.title_bonus() if LM_DECODER.available() else None
            title = gr.Textbox(
                label="Tiêu đề tập (tuỳ chọn, chỉ dùng với beam + LM)", lines=1, visible=b_title is not None,
                info=f"Tên riêng/từ tiếng Anh trong tiêu đề được thêm vào từ điển và cộng thưởng b = {b_title:g} (bổ sung "
                     "A); để trống = như Bảng 3.4. Nhập rồi chọn câu khác / bấm nhận dạng lại."
                if b_title is not None else None)
            toggles = [show_errors, show_more]
            with gr.Tab("Clean-test", visible=bool(clean_test)):
                with gr.Row():
                    pick = gr.Dropdown(choices=choices, value=0, label=f"Chọn câu ({len(clean_test)} câu, video giữ riêng)", scale=3)
                    rand = gr.Button("Câu ngẫu nhiên", scale=1)
                    use_name = gr.Button("Lấy tên file video làm tiêu đề", scale=1, visible=b_title is not None)
                    audio_ct = gr.Audio(label="Audio", type="filepath", interactive=False, scale=2)
                ref_ct = gr.HTML()
                out_ct = gr.HTML()
                st_ct = gr.State(None)
                pick.change(on_clean_test, [pick, mode, title, *toggles], [audio_ct, ref_ct, out_ct, st_ct])
                if clean_test:
                    app.load(on_clean_test, [pick, mode, title, *toggles], [audio_ct, ref_ct, out_ct, st_ct])
                rand.click(on_random, pick, pick)
                use_name.click(video_title, pick, title).then(on_clean_test, [pick, mode, title, *toggles],
                                                              [audio_ct, ref_ct, out_ct, st_ct])
            with gr.Tab("Thu âm"):
                gr.Markdown(
                    "**Cách thử:** bấm micro → **chờ khoảng 1 giây** → nói 5-15 s giọng trò chuyện tự nhiên → bấm dừng; "
                    "kết quả hiện sau khoảng 10 s. Nên ở phòng yên tĩnh, nói gần micro.\n\n"
                    "**Điểm yếu đã biết** (Chương 3, RQ3): tên riêng, tên sản phẩm, từ tiếng Anh, từ địa phương ít gặp; "
                    "nhầm âm đầu gần nhau (m/b, x/s, gi/d); từ đầu câu nếu nói ngay khi vừa bấm thu. "
                    "Mô hình chỉ học ~165 giờ audio YouTube hội thoại với nhãn tự động.")
                with gr.Row():
                    # Giữ định dạng gốc của trình duyệt (webm): format="wav" làm Gradio ghi wav int32 mà trình phát trong
                    # trình duyệt không giải mã được → khung audio trống sau khi dừng (tái hiện bằng Chrome 16/10).
                    # Đổi sang 16 kHz mono làm ở read_audio (ffmpeg cho webm).
                    mic_in = gr.Audio(label="Thu âm", sources=["microphone"], type="filepath")
                    ref_mic = gr.Textbox(label="Câu bạn vừa nói (tuỳ chọn, để tính WER)", lines=4)
                btn_mic = gr.Button("Nhận dạng lại", variant="secondary")
                out_mic = gr.HTML()
                st_mic = gr.State(None)
                # change (giá trị đã lưu xong trên server) thay vì stop_recording (có thể chạy trước khi bản thu tải lên)
                mic_in.change(on_upload, [mic_in, ref_mic, mode, title, *toggles], [out_mic, st_mic])
                btn_mic.click(on_upload, [mic_in, ref_mic, mode, title, *toggles], [out_mic, st_mic])
            with gr.Tab("Tải file audio"):
                gr.Markdown("Kéo file **wav/flac/mp3/ogg** vào ô: tự nhận dạng khi tải xong (tự chuyển 16 kHz mono). "
                            "Hợp nhất là đoạn hội thoại 5-15 s.")
                with gr.Row():
                    file_in = gr.Audio(label="File audio", sources=["upload"], type="filepath")
                    ref_file = gr.Textbox(label="Transcript chuẩn (tuỳ chọn, để tính WER)", lines=4)
                btn_file = gr.Button("Nhận dạng lại", variant="secondary")
                out_file = gr.HTML()
                st_file = gr.State(None)
                file_in.upload(on_upload, [file_in, ref_file, mode, title, *toggles], [out_file, st_file])
                btn_file.click(on_upload, [file_in, ref_file, mode, title, *toggles], [out_file, st_file])
        # Bật/tắt hiển thị: vẽ lại từ kết quả đã có (mở "Xem thêm" chỉ chạy thêm mô hình chưa chạy).
        def rerender(state, show_errors, show_more):
            return render(state, show_errors, show_more), state

        for st, out in ((st_ct, out_ct), (st_mic, out_mic), (st_file, out_file)):
            for tg in toggles:
                tg.change(rerender, [st, *toggles], [out, st])
        with gr.Tab("Thông tin mô hình"):
            gr.Dataframe(value=info_table(), interactive=False,
                         headers=["Mô hình", "Encoder", "Tham số encoder", "Epoch",
                                  "WER val", "WER val_unseen", "Trạng thái", "Checkpoint", "sha256 (12 ký tự đầu)"])
            gr.Markdown("WER val / val_unseen: so với nhãn giả, giải mã greedy, ghi trong checkpoint ep37 lúc train. "
                        "Dữ liệu train: VietSuperSpeech (4 shard, đã bỏ `excluded.tsv` và video giữ riêng).")
    return app


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream.encoding != "utf-8":
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", default=[], metavar="FILE=PATH",
                    help="Đổi một checkpoint, vd. b1_mamba_10ms_ep37.pt=D:/khac/b1.pt")
    ap.add_argument("--ckpt_dir", type=Path, default=CHECKPOINT_ROOT / "final")
    ap.add_argument("--seed", type=int, default=42, choices=(42, 43, 44), help="seed của 3 mô hình 40 ms")
    ap.add_argument("--tokenizer_model", default="configs/tokenizer.model")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--open", action="store_true", help="tự mở trình duyệt khi sẵn sàng")
    args = ap.parse_args()

    tokenizer = BPETokenizer(args.tokenizer_model)
    models = load_models(tokenizer, dict(kv.split("=", 1) for kv in args.checkpoint), args.ckpt_dir, args.seed)
    if not any(lm.model is not None for lm in models.values()):
        sys.exit(f"Không nạp được mô hình nào — kiểm {args.ckpt_dir}")
    from src.demo.examples import ROOT as EX_ROOT
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="amber", neutral_hue="stone",
                           font=[gr.themes.GoogleFont("Be Vietnam Pro"), "system-ui", "Segoe UI", "sans-serif"])
    # allowed_paths: trình phát nghe–đọc đọc audio 16 kHz trong OUT_ROOT qua /gradio_api/file=
    build_app(models, tokenizer, load_clean_test()).launch(server_port=args.port, share=args.share, css=CSS,
                                                           inbrowser=args.open,
                                                           theme=theme,
                                                           allowed_paths=[str(OUT_ROOT), str(EX_ROOT.resolve())])


if __name__ == "__main__":
    main()
