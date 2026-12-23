// Giải mã CTC beam + từ điển + LM 3-gram trong trình duyệt, chép từ `src/evaluation/lm_decode.py` (thiết lập chốt của
// khóa luận: beam 10, beam_size_token 20, beam_threshold 15, lm_weight 0,8, word_score 1,0; beam ngắn hơn 0,7 × số từ
// greedy thì thay bằng greedy đã tách từ dính). Bản Python gọi LexiconDecoder của flashlight; ở đây viết lại cùng các
// bước của nó (ăn token theo trie, ở lại nút, blank; điểm nhìn trước smearing MAX; gộp giả thuyết cùng trạng thái) nên
// kết quả gần chứ không chắc trùng tuyệt đối — mức trùng đo ở web_demo/README.md.
// LM đóng gói bởi web_demo/build_lm.py (lm3.bin).

export const DECODE = { beam: 10, beamToken: 20, threshold: 15, lmWeight: 0.8, wordScore: 1.0 };
export const FALLBACK = 0.7;
const NEG = -1e4; // cột SIL giả: bản Python thêm cột log-prob -1e4 vì vocab không có ký hiệu ngắt từ

// ------------------------------------------------------------------ đọc lm3.bin

export function loadLM(u8) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  if (String.fromCharCode(...u8.subarray(0, 4)) !== "KLM3") throw new Error("lm3.bin sai định dạng");
  const h = Array.from({ length: 9 }, (_, i) => dv.getUint32(4 + 4 * i, true));
  const [V, B, N3, nLex, nSpell, nText, BOS, EOS, UNK] = h;
  let off = 40;
  const take = (Ctor, n) => {
    const a = new Ctor(u8.slice(off, off + n * Ctor.BYTES_PER_ELEMENT).buffer);
    off += n * Ctor.BYTES_PER_ELEMENT;
    off += -off & 3;
    return a;
  };
  const lm = {
    V, BOS, EOS, UNK,
    uniLogp: take(Float32Array, V), uniBow: take(Float32Array, V), biStart: take(Uint32Array, V + 1),
    inVocab: take(Uint8Array, V),
    biW: take(Uint16Array, B), biLogp: take(Float32Array, B), biBow: take(Float32Array, B), triStart: take(Uint32Array, B + 1),
    triW: take(Uint16Array, N3), triLogp: take(Float32Array, N3),
  };
  const lexWord = take(Uint32Array, nLex), lexStart = take(Uint32Array, nLex + 1), lexTok = take(Uint16Array, nSpell);
  lm.words = new TextDecoder().decode(take(Uint8Array, nText)).split("\n");
  lm.id = new Map(lm.words.map((w, i) => [w, i]));
  lm.cache = new Map();
  lm.lexicon = Array.from({ length: nLex }, (_, i) => [lexWord[i], lexTok.subarray(lexStart[i], lexStart[i + 1])]);
  return lm;
}

function find(arr, lo, hi, x) {
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (arr[m] < x) lo = m + 1; else hi = m;
  }
  return lo < arr.length && arr[lo] === x ? lo : -1;
}

/** log10 p(w | c1 c2) như KNLM.score: thiếu n-gram thì cộng backoff của ngữ cảnh rồi lùi bậc. c1 = -1: ngữ cảnh 1 từ. */
export function lmScore(lm, c1, c2, w) {
  if (!lm.inVocab[w]) w = lm.UNK;
  const key = ((c1 + 1) * lm.V + c2) * lm.V + w;
  let v = lm.cache.get(key);
  if (v !== undefined) return v;
  let s = 0;
  v = null;
  const bi = find(lm.biW, lm.biStart[c2], lm.biStart[c2 + 1], w);
  if (c1 >= 0) {
    const ctx = find(lm.biW, lm.biStart[c1], lm.biStart[c1 + 1], c2);
    if (ctx >= 0) {
      const tri = find(lm.triW, lm.triStart[ctx], lm.triStart[ctx + 1], w);
      if (tri >= 0) v = lm.triLogp[tri];
      else s += lm.biBow[ctx];
    }
  }
  if (v === null) {
    if (bi >= 0) v = s + lm.biLogp[bi];
    else v = s + lm.uniBow[c2] + lm.uniLogp[w];
  }
  if (lm.cache.size > 1_000_000) lm.cache.clear();
  lm.cache.set(key, v);
  return v;
}

// ------------------------------------------------------------------ trie từ điển (flashlight Trie + smear MAX)

export function buildTrie(lm) {
  const root = { kids: new Map(), labels: [], max: -Infinity, id: 0 };
  let n = 1;
  for (const [w, sp] of lm.lexicon) {
    let node = root;
    for (const t of sp) {
      let c = node.kids.get(t);
      if (!c) node.kids.set(t, c = { kids: new Map(), labels: [], scores: [], max: -Infinity, id: n++ });
      node = c;
    }
    node.labels.push(w);
    (node.scores ??= []).push(lmScore(lm, -1, lm.BOS, w));
  }
  const smear = node => {
    let m = -Infinity;
    for (const s of node.scores || []) m = Math.max(m, s);
    for (const c of node.kids.values()) m = Math.max(m, smear(c));
    return node.max = m;
  };
  smear(root);
  return root;
}

// ------------------------------------------------------------------ beam (flashlight LexiconDecoder, CTC)

/** lp: log-prob [T × V] (cột 0 = blank). Trả danh sách từ { w: id LM, ts: các khung phát token của từ }. */
export function beamDecode(lm, root, lp, T, V, opt = DECODE) {
  const SIL = V, N = V + 1;
  const em = (t, n) => (n === SIL ? NEG : lp[t * V + n]);
  let sid = 1;
  const start = { id: 0, c1: -1, c2: lm.BOS, kids: new Map() };
  const lmNext = (st, w) => {
    let c = st.kids.get(w);
    if (!c) st.kids.set(w, c = { id: sid++, c1: st.c2, c2: w, kids: new Map() });
    return c;
  };
  let hyps = [{ score: 0, lm: start, lex: root, token: SIL, blank: false, parent: null, label: -1, eat: false }];
  const K = Math.min(opt.beamToken, N);
  for (let t = 0; t < T; t++) {
    // K token điểm cao nhất (chèn vào mảng đã sắp, rẻ hơn sắp cả N); cột SIL = -1e4 không bao giờ lọt vào.
    const top = [], tv = [];
    for (let n = 0; n < V; n++) {
      const x = lp[t * V + n];
      if (top.length === K && x <= tv[K - 1]) continue;
      let j = Math.min(top.length, K - 1);
      while (j > 0 && tv[j - 1] < x) { tv[j] = tv[j - 1]; top[j] = top[j - 1]; j--; }
      tv[j] = x; top[j] = n;
    }
    const cand = [];
    let best = -Infinity;
    const add = (score, lmSt, lex, parent, token, label, blank, eat) => {
      if (score < best - opt.threshold) return;
      if (score > best) best = score;
      cand.push({ score, lm: lmSt, lex, parent, token, label, blank, eat });
    };
    for (const p of hyps) {
      const lexMax = p.lex === root ? 0 : p.lex.max;
      for (const n of top) {
        const lex = p.lex.kids.get(n);
        if (!lex) continue;
        const score = p.score + em(t, n);
        if ((p.blank || n !== p.token) && lex.kids.size) add(score + opt.lmWeight * (lex.max - lexMax), p.lm, lex, p, n, -1, false, true);
        for (const w of lex.labels) {
          if (p.lex === root && p.token === n) continue; // CTC: hai token giống nhau liền nhau phải có blank ở giữa
          const st = lmNext(p.lm, w);
          add(score + opt.lmWeight * (lmScore(lm, p.lm.c1, p.lm.c2, w) - lexMax) + opt.wordScore, st, root, p, n, w, false, true);
        }
      }
      if (!p.blank || p.lex === root) {
        const n = p.lex === root ? SIL : p.token;
        add(p.score + em(t, n), p.lm, p.lex, p, n, -1, false, false);
      }
      add(p.score + em(t, 0), p.lm, p.lex, p, 0, -1, true, false);
    }
    hyps = store(cand, best - opt.threshold, opt.beam);
  }
  const nice = hyps.some(h => h.lex === root);
  let end = null;
  for (const h of hyps) {
    if (nice && h.lex !== root) continue;
    const s = h.score + opt.lmWeight * lmScore(lm, h.lm.c1, h.lm.c2, lm.EOS);
    if (!end || s > end.s) end = { s, h };
  }
  const path = [];
  for (let h = end?.h; h && h.parent; h = h.parent) path.push(h);
  path.reverse(); // path[t] = giả thuyết sau khung t
  const out = [];
  let ts = [];
  path.forEach((h, t) => {
    if (!h.eat) return;
    ts.push(t);
    if (h.label >= 0) { out.push({ w: h.label, ts }); ts = []; }
  });
  return out;
}

/** candidatesStore: bỏ dưới ngưỡng, gộp cùng (trạng thái LM, nút trie, token, blank) giữ điểm cao nhất, lấy beam tốt nhất. */
function store(cand, floor, beam) {
  const keep = new Map();
  for (const c of cand) {
    if (c.score < floor) continue;
    const k = `${c.lm.id}|${c.lex.id}|${c.token}|${c.blank ? 1 : 0}`;
    const o = keep.get(k);
    if (!o || c.score > o.score) keep.set(k, c);
  }
  return [...keep.values()].sort((a, b) => b.score - a.score).slice(0, beam);
}

// ------------------------------------------------------------------ tách từ dính (split_sticky, vi_syllable)

const TONES = new Set(["\u0300", "\u0301", "\u0303", "\u0309", "\u0323"]);
const ONSET_RX = "NGH|NG|NH|CH|GH|GI|KH|PH|QU|TH|TR|B|C|D|Đ|G|H|K|L|M|N|P|R|S|T|V|X";
const RHYMES = `A AC ACH AI AM AN ANG ANH AO AP AT AU AY
ĂC ĂM ĂN ĂNG ĂP ĂT ÂC ÂM ÂN ÂNG ÂP ÂT ÂU ÂY
E EC EM EN ENG EO EP ET Ê ÊCH ÊM ÊN ÊNH ÊP ÊT ÊU
YNH YT YCH YN YP I IA ICH IM IN INH IP IT IU IÊC IÊM IÊN IÊNG IÊP IÊT IÊU YÊN YÊT YÊU YÊM YÊNG Y
O OC OI OM ON ONG OP OT OONG OOC Ô ÔC ÔI ÔM ÔN ÔNG ÔP ÔT Ơ ƠI ƠM ƠN ƠP ƠT ƠNG
U UA UC UI UM UN UNG UP UT UÔC UÔI UÔM UÔN UÔNG UÔT UY UYA UYCH UYÊN UYÊT UYN UYNH UYP UYT UYU
UÂN UÂT UÂNG UÂY UÊ UÊCH UÊN UÊNH UƠ UƠN UƠI
OA OAC OACH OAI OAM OAN OANG OANH OAO OAP OAT OAU OAY OĂC OĂM OĂN OĂNG OĂT OE OEN OET OEO OEM
Ư ƯA ƯC ƯI ƯM ƯN ƯNG ƯT ƯU ƯƠC ƯƠI ƯƠM ƯƠN ƯƠNG ƯƠP ƯƠT ƯƠU`.split(/\s+/);
const SYL = new RegExp(`^(?:${ONSET_RX})?(?:${[...RHYMES].sort((a, b) => b.length - a.length).join("|")})$`);
const ONSETS = ["", "B", "C", "CH", "D", "Đ", "G", "GH", "GI", "H", "K", "KH", "L", "M", "N", "NG", "NGH", "NH", "P", "PH",
  "QU", "R", "S", "T", "TH", "TR", "V", "X"];

function stripTone(w) {
  const d = w.toUpperCase().normalize("NFD");
  let base = "", n = 0;
  for (const c of d) if (TONES.has(c)) n++; else base += c;
  return [base.normalize("NFC"), n];
}
export const isValidSyllable = w => { const [b, n] = stripTone(w); return n <= 1 && SYL.test(b); };
export const isViMarked = w => { const [b, n] = stripTone(w); return n > 0 || /[ĂÂĐÊÔƠƯ]/.test(b); };

function* splits(w, has, maxParts) {
  if (isValidSyllable(w) && has(w)) yield [w];
  if (maxParts <= 1) return;
  const ch = [...w];
  for (let i = 1; i < ch.length; i++) {
    const left = ch.slice(0, i).join(""), right = ch.slice(i).join("");
    if (!(isValidSyllable(left) && has(left))) continue;
    for (const on of ONSETS) {
      const r = on + right;
      if (isValidSyllable(r) && has(r)) yield [left, r];
    }
    if (!isValidSyllable(right)) for (const rest of splits(right, has, maxParts - 1)) if (rest.length > 1) yield [left, ...rest];
  }
}

/** Từ có dấu nhưng không phải âm tiết hợp lệ → tách, chọn bằng LM với 2 từ trước + 1 từ sau. words: chữ hoa. */
export function splitSticky(lm, words, maxParts = 3) {
  const id = w => lm.id.get(w) ?? lm.UNK;
  const has = w => { const i = lm.id.get(w); return i !== undefined && lm.inVocab[i] === 1; };
  const out = []; // [từ, chỉ số từ gốc]
  words.forEach((w, k) => {
    if (!(isViMarked(w) && !isValidSyllable(w))) { out.push([w, k]); return; }
    const nxt = k + 1 < words.length ? words[k + 1] : "</s>";
    let best = null, bestS = -1e9;
    for (const cand of splits(w, has, maxParts)) {
      const ctx = ["<s>", ...out.map(x => x[0])].slice(-2).map(id);
      let s = 0;
      for (const c of [...cand, nxt]) {
        const ci = c === "</s>" ? lm.EOS : id(c);
        s += lmScore(lm, ctx.length > 1 ? ctx[0] : -1, ctx.at(-1), ci);
        ctx.push(ci);
        if (ctx.length > 2) ctx.shift();
      }
      if (s > bestS) { best = cand; bestS = s; }
    }
    for (const c of best || [w]) out.push([c, k]);
  });
  return out;
}

// ------------------------------------------------------------------ một đoạn: beam + LM, luật thay như lm_hyp

/** Từ của một đoạn { w, f0, f1, conf } cùng dạng lib.segmentWords; conf = min độ tin cậy trên các khung phát token. */
export function decodeSegment(lm, root, lp, T, V, greedyWords, conf) {
  const toWord = (w, ts) => ({ w: w.toLowerCase(), f0: ts[0], f1: ts.at(-1) + 1, conf: Math.min(...ts.map(t => conf[t])) });
  const beam = beamDecode(lm, root, lp, T, V);
  if (beam.length >= FALLBACK * greedyWords.length) return { mode: "lm", words: beam.map(x => toWord(lm.words[x.w], x.ts)) };
  const parts = splitSticky(lm, greedyWords.map(g => g.w.toUpperCase()));
  return { mode: "greedy", words: parts.map(([w, k]) => ({ ...greedyWords[k], w: w.toLowerCase() })) };
}
