// Fbank kiểu Kaldi (kaldi-native-fbank với cấu hình mặc định của sherpa-onnx) cho Zipformer-30M:
// 80 mel, khung 25 ms / dịch 10 ms, snip_edges=false, dither 0, cửa sổ povey, tiền nhấn 0,97, trừ DC, phổ công suất, log(max(x, eps float)).
// Đối chiếu với kaldi_native_fbank trong web_demo/check_zipformer.mjs.

const SR = 16000, LEN = 400, SHIFT = 160, NFFT = 512, NBINS = 80, LOW = 20, HIGH = SR / 2 - 400;
const FLT_EPS = 1.1920928955078125e-7;
const mel = f => 1127 * Math.log(1 + f / 700);

const povey = new Float64Array(LEN).map((_, i) => Math.pow(0.5 - 0.5 * Math.cos(2 * Math.PI * i / (LEN - 1)), 0.85));

// Kaldi chỉ duyệt NFFT/2 bin (bỏ bin Nyquist); trọng số tam giác trên thang mel, không chuẩn hoá diện tích.
const banks = (() => {
  const lo = mel(LOW), hi = mel(HIGH), d = (hi - lo) / (NBINS + 1), w = SR / NFFT;
  const out = [];
  for (let b = 0; b < NBINS; b++) {
    const l = lo + b * d, c = l + d, r = c + d;
    let first = -1; const ws = [];
    for (let i = 0; i < NFFT / 2; i++) {
      const m = mel(i * w);
      if (m > l && m < r) {
        if (first < 0) first = i;
        ws.push(m <= c ? (m - l) / (c - l) : (r - m) / (r - c));
      }
    }
    out.push({ first, ws: Float64Array.from(ws) });
  }
  return out;
})();

const rev = (() => {
  const r = new Uint16Array(NFFT), bits = Math.log2(NFFT);
  for (let i = 0; i < NFFT; i++) { let x = i, y = 0; for (let k = 0; k < bits; k++) { y = (y << 1) | (x & 1); x >>= 1; } r[i] = y; }
  return r;
})();
const cosT = new Float64Array(NFFT / 2).map((_, i) => Math.cos(-2 * Math.PI * i / NFFT));
const sinT = new Float64Array(NFFT / 2).map((_, i) => Math.sin(-2 * Math.PI * i / NFFT));

function fftInPlace(re, im) {
  for (let i = 0; i < NFFT; i++) { const j = rev[i]; if (j > i) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let size = 2; size <= NFFT; size <<= 1) {
    const half = size >> 1, step = NFFT / size;
    for (let s = 0; s < NFFT; s += size) {
      for (let k = 0; k < half; k++) {
        const c = cosT[k * step], sn = sinT[k * step], a = s + k, b = a + half;
        const tr = re[b] * c - im[b] * sn, ti = re[b] * sn + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

/** samples: Float32Array 16 kHz trong [-1, 1]. Trả {feats: Float32Array T×80, T}. */
export function fbank(samples) {
  const n = samples.length;
  const T = Math.floor((n + SHIFT / 2) / SHIFT);
  const feats = new Float32Array(T * NBINS);
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT), frame = new Float64Array(LEN);
  for (let t = 0; t < T; t++) {
    const start = t * SHIFT + SHIFT / 2 - LEN / 2;
    let mean = 0;
    for (let i = 0; i < LEN; i++) {
      let s = start + i;
      if (s < 0) s = -s - 1; else if (s >= n) s = 2 * n - 1 - s;
      frame[i] = samples[s];
      mean += frame[i];
    }
    mean /= LEN;
    for (let i = 0; i < LEN; i++) frame[i] -= mean;
    for (let i = LEN - 1; i > 0; i--) frame[i] -= 0.97 * frame[i - 1];
    frame[0] -= 0.97 * frame[0];
    re.fill(0); im.fill(0);
    for (let i = 0; i < LEN; i++) re[i] = frame[i] * povey[i];
    fftInPlace(re, im);
    const o = t * NBINS;
    for (let b = 0; b < NBINS; b++) {
      const { first, ws } = banks[b];
      let e = 0;
      for (let k = 0; k < ws.length; k++) { const i = first + k; e += ws[k] * (re[i] * re[i] + im[i] * im[i]); }
      feats[o + b] = Math.log(Math.max(e, FLT_EPS));
    }
  }
  return { feats, T };
}
