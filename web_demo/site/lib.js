// Logic thuần (không DOM) của bản web, chép từ mã Python của repo để hai bản cho cùng kết quả:
// cắt đoạn và mốc thời gian theo src/demo/longform.py, chuẩn hoá văn bản theo src/evaluation/text_normalize.py,
// đánh dấu và lọc đề xuất Gemini theo src/demo/llm_fix.py. Mô hình khóa luận giải mã greedy (không beam + LM như bản chạy máy).

export const SAMPLE_RATE = 16000;
export const CUT_MIN_S = 10.0, CUT_MAX_S = 15.0, SMOOTH_S = 0.2;
export const CUE_MAX_S = 6.0, CUE_MAX_CHARS = 84, CUE_GAP_S = 0.8;
export const WORD_MAX_S = 0.6;

// ------------------------------------------------------------------ cắt đoạn (longform.cut_points)

/** Điểm cắt (mẫu): khung 10 ms có năng lượng trung bình trượt thấp nhất trong [minS; maxS] s sau điểm cắt trước. */
export function cutPoints(wav, minS = CUT_MIN_S, maxS = CUT_MAX_S) {
  const hop = SAMPLE_RATE / 100;
  const n = Math.floor(wav.length / hop);
  const rms = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = i * hop; j < (i + 1) * hop; j++) s += wav[j] * wav[j];
    rms[i] = Math.sqrt(s / hop + 1e-12);
  }
  // np.convolve(rms, ones(k)/k, mode="same"): tâm cửa sổ lệch như numpy với k chẵn
  const k = Math.round(SMOOTH_S * 100);
  const energy = new Float64Array(n);
  const left = Math.floor((k - 1) / 2);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = i - (k - 1 - left); j <= i + left; j++) if (j >= 0 && j < n) s += rms[j];
    energy[i] = s / k;
  }
  const cuts = [0];
  let last = 0;
  while (n - last > maxS * 100) {
    const lo = last + Math.round(minS * 100), hi = last + Math.round(maxS * 100);
    let best = lo;
    for (let i = lo + 1; i < hi; i++) if (energy[i] < energy[best]) best = i;
    last = best;
    cuts.push(last * hop);
  }
  cuts.push(wav.length);
  return cuts;
}

// ------------------------------------------------------------------ CTC greedy → từ + mốc + độ tin cậy

/** Gộp đường argmax: bỏ blank (0) và lặp liên tiếp; giữ khung phát token. */
export function collapse(path) {
  const ids = [], ts = [];
  let prev = -1;
  for (let t = 0; t < path.length; t++) {
    const i = path[t];
    if (i !== prev && i !== 0) { ids.push(i); ts.push(t); }
    prev = i;
  }
  return { ids, ts };
}

/** Văn bản như SentencePiece decode: nối mảnh, "▁" thành khoảng trắng; viết thường như bản phiên âm dài. */
export function piecesToText(pieces) {
  return pieces.join("").replaceAll("<unk>", " ⁇ ").replaceAll("▁", " ").trim().replace(/\s+/g, " ");
}

/** Từ của một đoạn: mảnh bắt đầu "▁" mở từ mới; conf = min(1 − H/ln V) trên các khung phát token của từ. */
export function segmentWords(argmax, conf, tokens) {
  const { ids, ts } = collapse(argmax);
  return tokensToWords(ids, ts, ts.map(t => conf[t]), tokens);
}

/** Gom token (id, khung phát, độ tin cậy) thành từ; dùng chung cho CTC và transducer. conf của từ = min trên các token. */
export function tokensToWords(ids, ts, cs, tokens) {
  const groups = [];
  ids.forEach((id, k) => {
    if (!groups.length || tokens[id].startsWith("▁")) groups.push({ ids: [], ts: [], cs: [] });
    groups.at(-1).ids.push(id);
    groups.at(-1).ts.push(ts[k]);
    groups.at(-1).cs.push(cs[k]);
  });
  return groups.map(g => ({
    w: piecesToText(g.ids.map(i => tokens[i])).toLowerCase(),
    f0: g.ts[0], f1: g.ts.at(-1) + 1,
    conf: Math.min(...g.cs),
  })).filter(x => x.w);
}

/** Gắn mốc thời gian (s) cho từ của đoạn [a, b) mẫu, T khung đầu ra — như longform.transcribe. */
export function placeWords(words, a, b, T) {
  const frame = (b - a) / SAMPLE_RATE / T;
  const r3 = x => Math.round(x * 1000) / 1000;
  for (const w of words) {
    w.start = r3(a / SAMPLE_RATE + w.f0 * frame);
    w.end = r3(a / SAMPLE_RATE + w.f1 * frame);
    delete w.f0; delete w.f1;
  }
  // CTC phát mỗi âm tiết ở ~1 khung → hết từ = đầu từ sau, tối đa WORD_MAX_S.
  words.forEach((w, k) => {
    const nxt = k + 1 < words.length ? words[k + 1].start : b / SAMPLE_RATE;
    w.end = r3(Math.max(w.end, Math.min(nxt, w.start + WORD_MAX_S)));
  });
  return words;
}

// ------------------------------------------------------------------ chuẩn hoá + WER (text_normalize, jiwer)

const APOS = /['’ʼ‘`]/g;
export function normalizeText(text) {
  return text.normalize("NFC").toLowerCase().replace(APOS, "").replace(/[\p{P}\p{S}]/gu, " ")
    .replace(/\s+/g, " ").trim();
}

/** Căn chỉnh Levenshtein mức từ (chi phí 1 cho thay/thiếu/thừa như jiwer); trả danh sách thao tác theo thứ tự. */
export function alignWords(ref, hyp) {
  const n = ref.length, m = hyp.length;
  const d = Array.from({ length: n + 1 }, (_, i) => Int32Array.from({ length: m + 1 }, (_, j) => (i ? (j ? 0 : i) : j)));
  for (let i = 1; i <= n; i++)
    for (let j = 1; j <= m; j++)
      d[i][j] = Math.min(d[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1), d[i - 1][j] + 1, d[i][j - 1] + 1);
  const ops = [];
  let i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && d[i][j] === d[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1)) {
      ops.push({ type: ref[i - 1] === hyp[j - 1] ? "equal" : "sub", r: ref[i - 1], h: hyp[j - 1] }); i--; j--;
    } else if (i > 0 && d[i][j] === d[i - 1][j] + 1) {
      ops.push({ type: "del", r: ref[i - 1] }); i--;
    } else {
      ops.push({ type: "ins", h: hyp[j - 1] }); j--;
    }
  }
  ops.reverse();
  const S = ops.filter(o => o.type === "sub").length, D = ops.filter(o => o.type === "del").length;
  const I = ops.filter(o => o.type === "ins").length;
  return { ops, S, D, I, N: n, wer: n ? (S + D + I) / n : 0 };
}

// ------------------------------------------------------------------ xuất phụ đề (longform.cues, write_outputs)

export function ts(s, sep = ",") {
  const ms = Math.round(s * 1000);
  const p = (x, k = 2) => String(x).padStart(k, "0");
  return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)}${sep}${p(ms % 1000, 3)}`;
}

export function cues(result) {
  const out = [];
  let cur = [];
  const join = ws => ws.map(x => x.w).join(" ");
  for (const s of result.segments) for (const w of s.words) {
    if (cur.length && (w.end - cur[0].start > CUE_MAX_S || w.start - cur.at(-1).end > CUE_GAP_S
      || join([...cur, w]).length > CUE_MAX_CHARS)) { out.push(cur); cur = []; }
    cur.push(w);
  }
  if (cur.length) out.push(cur);
  return out.map(c => {
    let text = join(c);
    if (text.length > CUE_MAX_CHARS / 2) {
      let mid = -1;
      for (let i = 0; i < text.length; i++)
        if (text[i] === " " && (mid < 0 || Math.abs(i - text.length / 2) < Math.abs(mid - text.length / 2))) mid = i;
      if (mid >= 0) text = text.slice(0, mid) + "\n" + text.slice(mid + 1);
    }
    return [c[0].start, c.at(-1).end, text];
  });
}

export const toSrt = r => cues(r).map(([a, b, t], k) => `${k + 1}\n${ts(a)} --> ${ts(b)}\n${t}\n\n`).join("");
export const toTxt = r => r.segments.map(s => `[${ts(s.start, ".").slice(0, 8)}] ${s.text}\n`).join("");

// ------------------------------------------------------------------ Gemini (llm_fix)

export const GEMINI_SYSTEM = `Bạn là người hiệu đính phụ đề tiếng Việt hội thoại (podcast, phỏng vấn). Văn bản do một hệ nhận dạng tiếng nói \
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
`;
export const CHUNK_WORDS = 1500, MAX_REPLACEMENT_WORDS = 4, CONTEXT_CHARS = 4000, DEFAULT_TOP = 0.10;

const LOW = /[^\p{L}\p{N}\p{M}_\s'-]/gu;
export const normWord = s => s.normalize("NFC").toLowerCase().replace(LOW, " ").split(/\s+/).filter(Boolean).join(" ");

export const allWords = r => r.segments.flatMap((s, si) => s.words.map((w, wi) => [si, wi, w]));

/** Nhóm `top` số từ có độ tin cậy thấp nhất; mã = thứ tự từ trong cả bản phiên âm. */
export function flagWords(result, top = DEFAULT_TOP) {
  const words = allWords(result);
  const n = words.length ? Math.max(1, Math.round(words.length * top)) : 0;
  const order = [...words.keys()].sort((a, b) => words[a][2].conf - words[b][2].conf || a - b).slice(0, n);
  return order.sort((a, b) => a - b).map(k => ({
    id: k, seg: words[k][0], idx: words[k][1], word: words[k][2].w,
    start: words[k][2].start, end: words[k][2].end, conf: words[k][2].conf,
  }));
}

export function geminiChunks(result, flags) {
  const flagged = new Set(flags.map(f => f.id));
  const out = [];
  let lines = [], ids = new Set(), n = 0, k = 0;
  for (const s of result.segments) {
    const toks = s.words.map(w => {
      const t = flagged.has(k) ? (ids.add(k), `⟦${k}|${w.w}⟧`) : w.w;
      k++;
      return t;
    });
    lines.push(toks.join(" "));
    n += s.words.length;
    if (n >= CHUNK_WORDS) { out.push([lines.join("\n"), ids]); lines = []; ids = new Set(); n = 0; }
  }
  if (lines.length) out.push([lines.join("\n"), ids]);
  return out.filter(([, ids]) => ids.size);
}

export const GEMINI_SCHEMA = {
  type: "ARRAY",
  items: { type: "OBJECT", properties: { ma: { type: "INTEGER" }, thay_bang: { type: "STRING" }, ly_do: { type: "STRING" } },
           required: ["ma", "thay_bang", "ly_do"] },
};

/** Lọc như llm_fix.suggest: mã phải được đánh dấu và thuộc khối, mỗi mã một lần, khác từ gốc, ≤ 4 từ, không chữ số. */
export function filterProposals(raw, ids, byId, seen) {
  const out = [];
  for (const r of raw || []) {
    const k = parseInt(r?.ma, 10);
    const neu = normWord(String(r?.thay_bang ?? ""));
    const why = String(r?.ly_do ?? "").trim();
    const f = byId.get(k);
    if (!f || !ids.has(k) || seen.has(k) || !neu || neu === normWord(f.word)
      || neu.split(" ").length > MAX_REPLACEMENT_WORDS || /\d/.test(neu)) continue;
    seen.add(k);
    out.push({ ...f, suggestion: neu, reason: why.slice(0, 120), accepted: true });
  }
  return out;
}

export function windowText(result, k, left = 6, right = 6) {
  const ws = allWords(result).map(x => x[2].w);
  return [ws.slice(Math.max(0, k - left), k).join(" "), ws.slice(k + 1, k + 1 + right).join(" ")];
}

/** Bản sao kết quả với các đề xuất đã nhận; từ thay giữ mốc thời gian và độ tin cậy của từ gốc. */
export function applyProposals(result, proposals) {
  const out = structuredClone(result);
  let n = 0;
  for (const p of proposals) {
    if (!p.accepted) continue;
    const w = out.segments[p.seg].words[p.idx];
    if (w.w !== p.word) continue;
    w.orig = w.w; w.w = normWord(p.suggestion); n++;
  }
  for (const s of out.segments) s.text = s.words.map(w => w.w).join(" ");
  out.llm_fix = { applied: n };
  return out;
}

// Độ đậm màu "kém chắc chắn". CTC: c = 1 - H/ln V. Transducer (Zipformer): c = xác suất token phát ra, phần lớn từ ≥ 0,9
// (trung vị 0,99 trên podcast thử) nên chỉ tô từ dưới 0,8 (~1/5 số từ), đậm hẳn ở 0,35.
export const lowAlpha = (c, model) => Math.max(0, Math.min(1, model === "zipformer" ? (0.8 - c) / 0.45 : (1 - c) * 1.6));
export const vn = (x, nd) => x.toFixed(nd).replace(".", ",");
