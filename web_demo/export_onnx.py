"""Xuất 3 mô hình 40 ms seed 42 (ep37) sang ONNX cho bản web chạy trong trình duyệt (onnxruntime-web).

    python web_demo/export_onnx.py                 # xuất + đối chiếu với PyTorch trên audio thật
    python web_demo/export_onnx.py --check-only    # chỉ đối chiếu

Đồ thị nhận waveform 16 kHz [1, N] và trả log_probs [1, T', 1000]: front-end (log-mel 80 kênh + CMVN toàn cục) nằm
trong đồ thị để trình duyệt không phải cài lại phép biến đổi. Hai chỗ viết lại so với mã train, cùng phép toán:
- STFT: conv1d với cơ sở DFT nhân cửa sổ Hann (như `torchaudio.transforms.MelSpectrogram`, center + reflect) vì
  toán tử STFT của ONNX không chắc có ở onnxruntime-web.
- Quét chọn lọc của khối Mamba: thay vòng tuần tự (`mamba_ref._recurrence`) bằng quét song song Hillis–Steele theo
  khối trên phép kết hợp (a1, b1) ∘ (a2, b2) = (a1·a2, a2·b1 + b2): số bước cố định, không vòng lặp → độ dài động
  xuất được. Đúng cho T' ≤ CHUNK · 2^CROSS_STEPS = 1024 khung 40 ms; trang web cắt audio thành đoạn ≤ 15 s
  (`cut_points` của `src/demo/longform.py`) nên T' ≤ 375.
Batch 1, không padding → reverse_padded trùng phép lật, mặt nạ padding toàn False.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import mamba_encoder  # noqa: E402
from src.models import conformer_relpos_encoder, mamba_ref  # noqa: E402
from src.tokenizer.bpe_tokenizer import BPETokenizer  # noqa: E402

CHUNK, CHUNK_STEPS = 16, 4  # khối 16 khung: 4 bước Hillis–Steele trong khối
CROSS_STEPS = 6  # ≤ 64 khối × 16 = 1024 khung 40 ms ≈ 41 s
OUT_DIR = ROOT / "web_demo" / "site" / "models"
CKPT_DIR = ROOT / "checkpoints" / "final"
MODELS = {  # tên tệp onnx → (config, checkpoint)
    "b1_mamba": ("configs/v2a/model_mamba_sub4.yaml", "b1_mamba_40ms_seed42_ep37.pt"),
    "conextbimamba": ("configs/v2a/model_conextbimamba_sub4.yaml", "conextbimamba_40ms_seed42_ep37.pt"),
    "conformer_relpe": ("configs/v2a/model_conformer_relpos_sub4.yaml", "conformer_relpe_40ms_seed42_ep37.pt"),
}


def _hillis_steele(decay, acc, dim: int, steps: int):
    """Quét bao gồm theo trục `dim` (độ dài ≤ 2^steps): mỗi bước kết hợp phần tử với phần tử cách k vị trí phía trước;
    dịch bằng pad phần tử đơn vị (a = 1, b = 0) rồi cắt lại độ dài cũ."""
    length = decay.shape[dim]
    pad_at = 2 * (decay.dim() - 1 - dim)  # vị trí cặp (trái, phải) của trục dim trong tham số của F.pad
    for s in range(steps):
        k = 1 << s
        pad = [0] * (2 * (decay.dim() - dim))
        pad[pad_at] = k
        dec_prev = F.pad(decay, pad, value=1.0).narrow(dim, 0, length)
        acc_prev = F.pad(acc, pad, value=0.0).narrow(dim, 0, length)
        acc = decay * acc_prev + acc
        decay = decay * dec_prev
    return decay, acc


def parallel_scan(u, delta, a, b, c):
    """Cùng đầu vào/đầu ra với `MambaRef._scan`: u, delta [B, D, L]; a [D, N]; b, c [B, L, N] → y [B, D, L].

    Quét theo khối CHUNK khung: Hillis–Steele trong khối (log2 CHUNK bước trên tensor đầy đủ), rồi quét giữa các khối
    trên trạng thái cuối khối (tensor nhỏ hơn CHUNK lần), cuối cùng cộng trạng thái mang sang: h = acc + decay · carry.
    Ít lượt trên tensor [B, D, L, N] hơn quét Hillis–Steele cả chuỗi (log2 CHUNK + 1 so với log2 L)."""
    decay = torch.exp(delta.unsqueeze(-1) * a[:, None, :])  # [B, D, L, N]
    acc = delta.unsqueeze(-1) * b.unsqueeze(1) * u.unsqueeze(-1)  # [B, D, L, N]
    bsz, dim, length, n = decay.shape
    pad = (CHUNK - length % CHUNK) % CHUNK  # khung đệm ở cuối mang phần tử đơn vị, bị cắt bỏ sau cùng
    decay = F.pad(decay, (0, 0, 0, pad), value=1.0)
    acc = F.pad(acc, (0, 0, 0, pad), value=0.0)
    n_chunks = (length + pad) // CHUNK
    decay = decay.reshape(bsz, dim, n_chunks, CHUNK, n)
    acc = acc.reshape(bsz, dim, n_chunks, CHUNK, n)
    decay, acc = _hillis_steele(decay, acc, 3, CHUNK_STEPS)
    _, carry = _hillis_steele(decay[:, :, :, -1], acc[:, :, :, -1], 2, CROSS_STEPS)  # trạng thái cuối mỗi khối
    carry = F.pad(carry, (0, 0, 1, 0)).narrow(2, 0, n_chunks)  # trạng thái trước mỗi khối (khối đầu: 0)
    h = (acc + decay * carry.unsqueeze(3)).reshape(bsz, dim, n_chunks * CHUNK, n).narrow(2, 0, length)
    return torch.einsum("bdln,bln->bdl", h, c)


def relative_positions_export(length, d_model: int, device, dtype) -> torch.Tensor:
    """Cùng giá trị với `conformer_relpos_encoder.relative_positions` nhưng không gán theo lát cắt bước 2 (exporter
    suy sai kích thước 2T-1 của phép gán đó): xen sin/cos bằng stack rồi reshape."""
    pos = ((length - 1) - torch.arange(2 * length - 1, device=device, dtype=torch.float32))[:, None]
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * -(math.log(10000.0) / d_model))
    ang = pos * div
    return torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(-1, d_model).to(dtype)


class MambaExport(mamba_ref.MambaRef):
    @staticmethod
    def _scan(u, delta, a, b, c):
        return parallel_scan(u, delta, a, b, c)


class WebModel(torch.nn.Module):
    """waveform [1, N] → log_probs [1, T', V]; front-end viết lại bằng conv1d, phần sau gọi đúng mô hình train."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        fe = model.feature_extractor
        spec = fe.mel.spectrogram
        n_fft, self.hop = spec.n_fft, spec.hop_length
        window = spec.window.double()  # Hann tuần hoàn, dài win_length = n_fft
        n = torch.arange(n_fft, dtype=torch.float64)
        k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None]
        ang = 2 * torch.pi * k * n / n_fft
        basis = torch.cat([torch.cos(ang) * window, -torch.sin(ang) * window])  # [2·F, n_fft]
        self.register_buffer("basis", basis.float().unsqueeze(1))
        self.register_buffer("fb", fe.mel.mel_scale.fb.float())  # [F, n_mels]
        self.register_buffer("mean", fe.cmvn_mean)
        self.register_buffer("inv_std", fe.cmvn_inv_std)
        self.n_freq = n_fft // 2 + 1
        self.pad = n_fft // 2

    def forward(self, wave):
        x = F.pad(wave.unsqueeze(1), (self.pad, self.pad), mode="reflect")  # [1, 1, N + n_fft]
        spec = F.conv1d(x, self.basis, stride=self.hop)  # [1, 2F, T]
        re, im = spec[:, : self.n_freq], spec[:, self.n_freq:]
        mel = torch.matmul((re * re + im * im).transpose(1, 2), self.fb)  # [1, T, n_mels]
        feats = (torch.log(mel.clamp(min=1e-5)) - self.mean) * self.inv_std
        lengths = torch.full((1,), feats.shape[1], dtype=torch.long)
        log_probs, _ = self.model.forward_features(feats, lengths)
        return log_probs


def load(name: str, scan: str):
    from src.training.train import build_model
    mamba_encoder._MambaBlock = MambaExport if scan == "parallel" else mamba_ref.MambaRef
    mamba_encoder.MAMBA_SSM_AVAILABLE = True
    cfg_path, ckpt = MODELS[name]
    cfg = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))
    model = build_model(cfg, BPETokenizer(str(ROOT / "configs/tokenizer.model")).vocab_size)
    model.load_state_dict(torch.load(CKPT_DIR / ckpt, map_location="cpu")["model"])
    return model.eval()


def export(name: str) -> Path:
    conformer_relpos_encoder.relative_positions = relative_positions_export
    model = WebModel(load(name, "parallel")).eval()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.onnx"
    wave = torch.randn(1, 16000 * 6) * 0.1
    # AUTO: để exporter tự suy ràng buộc của độ dài (các phép chia nguyên của subsampling sinh guard dạng max(1, ·)
    # mà khai báo Dim có khoảng cố định coi là vi phạm).
    n = torch.export.Dim.AUTO
    with torch.no_grad():
        prog = torch.onnx.export(model, (wave,), dynamo=True, input_names=["wave"], output_names=["log_probs"],
                                 dynamic_shapes={"wave": {1: n}}, optimize=True, opset_version=18)
    prog.save(str(out), external_data=False)
    print(f"  {out.name}: {out.stat().st_size / 1e6:.1f} MB")
    return out


def read_wav(path: Path, seconds: float, offset: float = 0.0) -> np.ndarray:
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert sr == 16000, sr
    a = int(offset * sr)
    return wav[a: a + int(seconds * sr)].mean(axis=1)


def check(name: str, wavs: list[np.ndarray]) -> None:
    """So log_probs ONNX với mô hình gốc (front-end torchaudio + vòng quét tuần tự) trên audio thật."""
    import onnxruntime as ort
    tok = BPETokenizer(str(ROOT / "configs/tokenizer.model"))
    ref_model = load(name, "sequential")
    sess = ort.InferenceSession(str(OUT_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    for w in wavs:
        with torch.no_grad():
            x = torch.from_numpy(w)[None]
            ref, n = ref_model(x, torch.tensor([len(w)]))
        ref = ref[0, : int(n[0])].numpy()
        t0 = time.perf_counter()
        got = sess.run(None, {"wave": w[None]})[0][0]
        dt = time.perf_counter() - t0
        same_shape = got.shape == ref.shape
        diff = float(np.abs(got - ref).max()) if same_shape else float("nan")
        ids_ref, ids_got = ref.argmax(-1), got.argmax(-1)
        txt_ref = tok.decode(_collapse(ids_ref))
        txt_got = tok.decode(_collapse(ids_got))
        print(f"  {len(w) / 16000:5.1f} s  shape {got.shape} vs {ref.shape}  max|Δ| {diff:.2e}  "
              f"argmax khác {int((ids_ref != ids_got).sum()) if same_shape else -1} khung  "
              f"text {'TRÙNG' if txt_ref == txt_got else 'KHÁC'}  {dt * 1000:.0f} ms")
        if txt_ref != txt_got:
            print("    ref:", txt_ref, "\n    onnx:", txt_got)


def _collapse(ids) -> list[int]:
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    torch.set_num_threads(4)
    src = sorted((ROOT / "data/processed/longform").glob("*.wav"))
    wavs = [read_wav(src[0], 3.0), read_wav(src[0], 11.7, 20.0), read_wav(src[1], 15.0, 40.0)] if src else \
        [np.random.randn(16000 * 8).astype(np.float32) * 0.05]
    for name in a.models:
        print(name, flush=True)
        if not a.check_only:
            export(name)
        check(name, wavs)


if __name__ == "__main__":
    main()
