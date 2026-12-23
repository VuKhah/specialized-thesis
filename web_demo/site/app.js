// Giao diện bản web: thẻ Phiên âm podcast (Zipformer-30M + Gemini, phụ đề) và thẻ So sánh với ba mô hình của khóa luận.
import * as L from "./lib.js";

const CFG = Object.assign({ geminiKey: "", geminiModel: "gemini-3.5-flash-lite",
  geminiModels: ["gemini-3.5-flash-lite", "gemini-3.5-flash"] }, window.DEMO_CONFIG || {});
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = x => L.vn(x * 100, 1) + "%";

let TOKENS = null, ZF_TOKENS = null, INFO = null;
// Ba mô hình của khóa luận (CTC ~12M) chỉ để đối chiếu; phiên âm dùng Zipformer-30M, mô hình tốt nhất chạy được trong trình duyệt.
const MODEL_IDS = ["b1_mamba", "conextbimamba", "conformer_relpe"];
const ENGINES = ["zipformer", ...MODEL_IDS];
const LABEL = { zipformer: "Zipformer-30M", b1_mamba: "B1 Mamba · 40 ms", conextbimamba: "ConExtBiMamba · 40 ms",
  conformer_relpe: "Conformer PE · 40 ms" };
// Zipformer học trên câu dài hơn và có ngữ cảnh tốt hơn với đoạn dài; ba mô hình khóa luận giữ đoạn 10-15 s như lúc huấn luyện.
const CUT = { zipformer: [20, 30] };

// ------------------------------------------------------------------ worker + trạng thái mô hình

const worker = new Worker(new URL("./asr-worker.js", import.meta.url), { type: "module" });
const pending = new Map();
const modelState = Object.fromEntries(ENGINES.map(id => [id, { status: "idle", p: 0, promise: null }]));
let reqSeq = 0, threads = 1;

worker.onmessage = ({ data: m }) => {
  if (m.type === "progress") {
    Object.assign(modelState[m.id], { status: "loading", p: m.total ? m.loaded / m.total : 0, mb: m.loaded / 1e6, cached: m.cached });
    renderModelsBar();
  } else if (m.type === "ready") {
    threads = m.threads;
    modelState[m.id].status = "ready";
    renderModelsBar();
    pending.get(`load:${m.id}`)?.resolve();
  } else if (m.type === "result") {
    pending.get(m.req)?.resolve(m); pending.delete(m.req);
  } else if (m.type === "error") {
    const key = m.req ?? `load:${m.id}`;
    if (!m.req && m.id) { modelState[m.id].status = "err"; modelState[m.id].msg = m.message; renderModelsBar(); }
    pending.get(key)?.reject(new Error(m.message)); pending.delete(key);
  }
};
worker.onerror = e => console.error("worker", e);

function ensureModel(id) {
  const st = modelState[id];
  if (st.status === "ready") return Promise.resolve();
  if (!st.promise) {
    st.status = "loading"; renderModelsBar();
    st.promise = new Promise((resolve, reject) => {
      pending.set(`load:${id}`, { resolve, reject });
      worker.postMessage({ type: "load", id });
    }).catch(e => { st.promise = null; throw e; });
  }
  return st.promise;
}

async function runModel(id, wave) {
  await ensureModel(id);
  const req = ++reqSeq;
  return new Promise((resolve, reject) => {
    pending.set(req, { resolve, reject });
    worker.postMessage({ type: "run", id, req, wave });
  });
}

function renderModelsBar() {
  const chip = id => {
    const s = modelState[id];
    const tail = s.status === "ready" ? "sẵn sàng" : s.status === "loading" ? (s.cached ? "đang mở…" : `đang tải ${Math.round(s.p * 100)}%`)
      : s.status === "err" ? "lỗi" : "chưa tải";
    return `<span class="m ${s.status}" title="${esc(s.msg || (s.status === "ready" ? `sẵn sàng · ${threads} luồng` : ""))}"><i></i>${LABEL[id]} ${tail}</span>`;
  };
  const onCompare = !$("#tab-compare").hidden;
  const thesisUsed = MODEL_IDS.some(id => modelState[id].status !== "idle");
  const all = MODEL_IDS.every(id => modelState[id].status === "ready");
  let html = chip("zipformer");
  if (onCompare || thesisUsed) {
    html += `<span class="grp">Khóa luận</span>${MODEL_IDS.map(chip).join("")}`
      + (all ? "" : ` <button id="preload" class="btn sm">Tải trước 3 mô hình + LM (195 MB)</button>`);
  }
  $("#models-bar").innerHTML = html;
  $("#preload")?.addEventListener("click", () => MODEL_IDS.forEach(id => ensureModel(id).catch(() => {})));
}

// ------------------------------------------------------------------ audio

/** Giải mã mọi định dạng trình duyệt hỗ trợ, đổi về 16 kHz mono (trung bình các kênh như read_audio). */
async function decodeAudio(blob) {
  const buf = await blob.arrayBuffer();
  const ctx = new OfflineAudioContext(1, 1, L.SAMPLE_RATE);
  const ab = await ctx.decodeAudioData(buf);
  const out = new Float32Array(ab.length);
  for (let c = 0; c < ab.numberOfChannels; c++) {
    const ch = ab.getChannelData(c);
    for (let i = 0; i < ch.length; i++) out[i] += ch[i] / ab.numberOfChannels;
  }
  return out;
}

function audioInfo(wav) {
  const dur = wav.length / L.SAMPLE_RATE;
  let peak = 0, ss = 0, clip = 0;
  for (const x of wav) { const a = Math.abs(x); if (a > peak) peak = a; ss += x * x; if (a >= 0.99) clip++; }
  const db = 20 * Math.log10(Math.sqrt(ss / Math.max(1, wav.length)) + 1e-9);
  const notes = [];
  if (dur < 1) notes.push("quá ngắn");
  if (db < -45) notes.push("quá nhỏ");
  if (wav.length && clip / wav.length > 1e-3) notes.push("vỡ tiếng");
  return `${L.vn(dur, 1)} s · ${Math.round(db)} dBFS`
    + (notes.length ? ` · <span class="warn">${notes.join("; ")}</span>` : "");
}

/** Từ của đoạn [a, b) mẫu 16 kHz (tính từ đầu audio) kèm mốc thời gian, từ kết quả worker của mô hình id. */
const wordsOf = (id, r, a, b) => L.placeWords(id === "zipformer"
  ? L.tokensToWords([...r.ids], [...r.frames], [...r.probs], ZF_TOKENS) : r.words, a, b, r.T);

/** Phiên âm cả audio: cắt tại chỗ lặng (cut_points), mỗi đoạn chạy mô hình rồi gom từ + mốc thời gian. */
async function transcribeLong(wav, id, onProgress) {
  const t0 = performance.now();
  const cuts = L.cutPoints(wav, ...(CUT[id] || []));
  const tCut = performance.now() - t0;
  const segments = [];
  let tEnc = 0, tDec = 0, nLm = 0;
  for (let k = 0; k + 1 < cuts.length; k++) {
    onProgress?.(k, cuts.length - 1);
    const [a, b] = [cuts[k], cuts[k + 1]];
    const r = await runModel(id, wav.slice(a, b));
    tEnc += r.ms;
    tDec += r.msDecode || 0;
    if (r.mode === "lm") nLm++;
    const words = wordsOf(id, r, a, b);
    segments.push({ start: a / L.SAMPLE_RATE, end: b / L.SAMPLE_RATE, text: words.map(w => w.w).join(" "), words });
  }
  onProgress?.(cuts.length - 1, cuts.length - 1);
  const dur = wav.length / L.SAMPLE_RATE;
  const total = (performance.now() - t0) / 1000;
  return { duration_s: dur, n_segments: segments.length, model: id,
           decoder: id === "zipformer" ? "transducer greedy" : `CTC beam + LM 3-gram (${nLm}/${segments.length} đoạn; còn lại greedy tách từ dính)`,
           timing_s: { cut: tCut / 1000, encoder: tEnc / 1000, decode: tDec / 1000, total, rtf: total / dur }, segments };
}

// ------------------------------------------------------------------ thẻ So sánh

// view: hai mô hình đang hiện; khung 2 mặc định là mô hình khóa luận có WER val thấp nhất (đặt khi đọc info.json).
// Không chọn theo clean-test và không gọi là "tốt nhất": ba encoder không phân biệt được trên clean-test.
const cmp = { wav: null, results: {}, url: null, busy: false, view: ["zipformer", "conformer_relpe"] };
const TAG = { zipformer: `<span class="tag ref">mốc</span>`, b1_mamba: "", conextbimamba: "", conformer_relpe: "" };

/** Gióng hyp với base (câu đúng, hoặc bản Zipformer khi chưa nhập câu đúng) rồi tô chỗ khác. */
function diffHtml(ref, hyp, showErrors, who = "chuẩn") {
  const r = L.normalizeText(ref), h = L.normalizeText(hyp);
  if (!r) return { html: esc(h), st: null };
  const al = L.alignWords(r.split(" "), h ? h.split(" ") : []);
  if (!showErrors) return { html: esc(h), st: al };
  const html = al.ops.map(o => o.type === "equal" ? esc(o.h)
    : o.type === "sub" ? `<span class="sub" title="${who}: ${esc(o.r)}">${esc(o.h)}</span>`
    : o.type === "del" ? `<span class="del" title="${who} có, mô hình này thiếu">${esc(o.r)}</span>`
    : `<span class="ins" title="${who} không có">${esc(o.h)}</span>`).join(" ");
  return { html, st: al };
}

// Màu nhận diện từng mô hình, khớp màu encoder trong quyển.
const COLOR = { zipformer: "#0F1B33", b1_mamba: "#1F62B8", conextbimamba: "#C9501C", conformer_relpe: "#12805A" };

/** So sánh hai khung: mỗi khung hiện một mô hình (cmp.view), bấm đầu khung để đổi. Khung dựng một lần rồi chỉ
 *  cập nhật nội dung, vì renderCompare chạy 400 ms/lần lúc đang nhận dạng và dựng lại sẽ đóng ô chọn đang mở.
 *  Có câu đúng → tô lỗi + WER; chưa có → tô chỗ khác Zipformer (mốc). */
function renderCompare() {
  const out = $("#cmp-out");
  if (!out.querySelector(".cmp-panel")) {
    out.innerHTML = [0, 1].map(k => `<div class="cmp-panel" data-slot="${k}">
      <label class="ph" title="Bấm để đổi mô hình"><i class="sw"></i>
        <select class="pick" aria-label="Mô hình ở khung ${k + 1}">${ENGINES.map(id => `<option value="${id}">${LABEL[id]}</option>`).join("")}</select>
        <span class="ptag"></span></label>
      <div class="pstat"></div><div class="ptext"></div></div>`).join("");
  }
  const ref = L.normalizeText($("#cmp-ref").value), show = $("#cmp-errors").checked;
  const base = ref || cmp.results.zipformer?.text || "", who = ref ? "câu đúng" : "Zipformer";
  $("#cmp-legend").hidden = !(show && base);
  $("#cmp-legend").innerHTML = ref
    ? `<span class="sub">nghe sai</span><span class="del">bỏ sót</span><span class="ins">thừa</span>`
    : `<span>So với Zipformer:</span><span class="sub">nghe khác</span><span class="del">thiếu</span><span class="ins">thừa</span>`;
  out.querySelectorAll(".cmp-panel").forEach(pn => {
    const id = cmp.view[+pn.dataset.slot], r = cmp.results[id];
    const sel = pn.querySelector(".pick");
    if (sel.value !== id && document.activeElement !== sel) sel.value = id;
    pn.querySelector(".sw").style.background = COLOR[id];
    pn.style.setProperty("--c", COLOR[id]);
    pn.querySelector(".ptag").innerHTML = TAG[id];
    let stat = "", text;
    if (!cmp.wav) text = `<span class="pempty">Thu âm hoặc chọn tệp ở cột phải.</span>`;
    else if (!r || r.pending) {
      const st = modelState[id];
      text = `<span class="pempty">${!r ? "Đang chờ lượt…" : st.status === "loading" && !st.cached ? `Đang tải mô hình ${Math.round(st.p * 100)}%…` : "Đang nghe…"}</span>`;
    } else if (r.error) text = `<span class="warn">${esc(r.error)}</span>`;
    else {
      const isBase = !ref && id === "zipformer";
      const { html, st } = isBase ? { html: esc(L.normalizeText(r.text)), st: null } : diffHtml(base, r.text, show, who);
      text = html || "<i>(rỗng)</i>";
      stat = `<span>${L.vn(r.ms / 1000, 1)} s</span>` + (ref && st ? `<span class="wer" title="thay ${st.S} · thiếu ${st.D} · thừa ${st.I} / ${st.N} từ">WER ${pct(st.wer)}</span>`
        : !ref && st ? `<span class="nd">khác Zipformer ${st.S + st.D + st.I} từ</span>` : "");
    }
    pn.querySelector(".pstat").innerHTML = stat;
    pn.querySelector(".ptext").innerHTML = text;
  });
}

async function runCompare() {
  if (!cmp.wav || cmp.busy) return;
  cmp.busy = true; $("#cmp-rerun").disabled = true; sky.hold(true);
  cmp.results = {};
  renderCompare();
  const tick = setInterval(renderCompare, 400);
  // Hai mô hình đang hiện chạy trước; hai mô hình còn lại chạy sau, lưu sẵn để đổi khung là hiện ngay.
  for (const id of [...new Set([...cmp.view, ...ENGINES])]) {
    cmp.results[id] = { pending: true };
    renderCompare();
    try {
      const res = await transcribeLong(cmp.wav, id);
      cmp.results[id] = { text: res.segments.map(s => s.text).join(" "), ms: res.timing_s.encoder * 1000, nseg: res.n_segments };
    } catch (e) {
      cmp.results[id] = { error: `Lỗi: ${e.message}` };
    }
    renderCompare();
  }
  clearInterval(tick);
  cmp.busy = false; $("#cmp-rerun").disabled = false; sky.hold(false);
  renderCompare();
}

async function loadCompareAudio(blob) {
  showLive(false);
  try {
    cmp.wav = await decodeAudio(blob);
  } catch (e) {
    $("#cmp-info").innerHTML = `<span class="warn">Không đọc được audio này (${esc(e.message || e)}). Thử wav/mp3/m4a.</span>`;
    return;
  }
  if (cmp.url) URL.revokeObjectURL(cmp.url);
  cmp.url = URL.createObjectURL(blob);
  const a = $("#cmp-audio"); a.src = cmp.url; a.hidden = false;
  $("#cmp-meta").innerHTML = audioInfo(cmp.wav);
  $("#cmp-src").hidden = true; $("#cmp-again").hidden = false; $("#tab-compare .lead").hidden = true;
  runCompare();
}

let rec = null;
/** Đổi tần số mẫu bằng OfflineAudioContext (cùng bộ resample trình duyệt dùng khi giải mã tệp). */
async function resample(pcm, sr) {
  if (sr === L.SAMPLE_RATE || !pcm.length) return pcm;
  const ab = new AudioBuffer({ length: pcm.length, numberOfChannels: 1, sampleRate: sr });
  ab.copyToChannel(pcm, 0);
  const off = new OfflineAudioContext(1, Math.ceil(pcm.length * L.SAMPLE_RATE / sr), L.SAMPLE_RATE);
  const src = off.createBufferSource();
  src.buffer = ab; src.connect(off.destination); src.start();
  return (await off.startRendering()).getChannelData(0);
}

/** WAV 16 bit mono để nghe lại đúng đoạn đã đưa vào mô hình. */
function wavBlob(pcm) {
  const v = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const str = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, L.SAMPLE_RATE, true); v.setUint32(28, L.SAMPLE_RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, pcm.length * 2, true);
  pcm.forEach((x, i) => v.setInt16(44 + 2 * i, Math.max(-1, Math.min(1, x)) * 0x7fff, true));
  return new Blob([v], { type: "audio/wav" });
}

/** Thu PCM thẳng từ micro (không qua MediaRecorder): bản WebM/Opus của MediaRecorder có trình duyệt không giải mã lại
 *  được bằng decodeAudioData, và PCM thô là thứ chế độ trực tiếp cũng cần. */
async function toggleRecord() {
  const btn = $("#rec");
  if (rec) { rec.stop(); return; }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
  } catch (e) {
    const why = e.name === "NotAllowedError" ? "trình duyệt chưa cho phép micro — bấm biểu tượng ổ khoá cạnh thanh địa chỉ để cho phép"
      : e.name === "NotFoundError" ? "không tìm thấy micro" : esc(e.message || e.name);
    $("#cmp-info").innerHTML = `<span class="warn">Không mở được micro: ${why}.</span>`;
    return;
  }
  const ac = new AudioContext();
  await ac.resume();
  const src = ac.createMediaStreamSource(stream);
  const node = ac.createScriptProcessor(4096, 1, 1);
  const parts = [];
  node.onaudioprocess = e => parts.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(node); node.connect(ac.destination); // không nối ra đích thì Chrome không gọi onaudioprocess; đầu ra để trống = im lặng
  const t0 = Date.now();
  const timer = setInterval(() => { $("#rec-time").textContent = `đang thu ${L.vn((Date.now() - t0) / 1000, 1)} s`; }, 100);
  $("#cmp-info").textContent = "";
  rec = {
    async stop() {
      clearInterval(timer); rec = null;
      node.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop());
      const sr = ac.sampleRate;
      ac.close();
      btn.classList.remove("recording"); btn.querySelector(".lbl").textContent = "Thu âm";
      $("#rec-time").textContent = "";
      const pcm = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
      parts.reduce((o, p) => (pcm.set(p, o), o + p.length), 0);
      if (pcm.length < sr * 0.3) { $("#cmp-info").innerHTML = `<span class="warn">Đoạn thu quá ngắn, thử lại.</span>`; return; }
      loadCompareAudio(wavBlob(await resample(pcm, sr)));
    },
  };
  btn.classList.add("recording"); btn.querySelector(".lbl").textContent = "Dừng";
  ENGINES.forEach(id => ensureModel(id).catch(() => {}));
}

// ------------------------------------------------------------------ chế độ trực tiếp

/** Gần thời gian thực: cả bốn mô hình đều cần nghe hết đoạn (Mamba hai chiều, chú ý toàn câu, Zipformer bản không
 *  streaming) nên không phát từng từ được. Thay vào đó cứ có thêm ~0,6 s audio thì giải mã lại phần chưa chốt; phần
 * *  này dài quá liveMax() thì cắt ở chỗ lặng như cut_points và chốt đoạn đầu. Chữ của phần chưa chốt in nhạt vì còn
 *  đổi khi nghe thêm. */
const live = { on: false, id: "conformer_relpe", segs: [], pending: null, url: null, urls: [] };
// Mỗi lượt giải mã lại cả phần chưa chốt nên độ trễ ≈ (độ dài khung) × (thời gian mô hình / giây audio). Tốc độ đó
// khác nhiều giữa các máy và ngay trên một máy (đo 23/12, CPU 4 nhân: 0,1–0,45 s cho mỗi giây audio), nên độ dài tối đa
// của khung tự chỉnh để một lượt khoảng LIVE_TARGET_S: máy chậm chốt đoạn sớm (≥ 5 s), máy nhanh để đoạn dài tới 10 s
// cho mô hình có thêm ngữ cảnh. Khi phiên âm tệp vẫn cắt 10–15 s.
const LIVE_STEP_S = 0.6, LIVE_TARGET_S = 2, LIVE_LIMITS = [5, 10];
const liveMax = () => Math.min(LIVE_LIMITS[1], Math.max(LIVE_LIMITS[0], LIVE_TARGET_S / (live.rtf || 0.2)));

function renderLive() {
  const id = live.id, st = modelState[id];
  const pn = $("#live-out");
  pn.style.setProperty("--c", COLOR[id]);
  pn.querySelector(".sw").style.background = COLOR[id];
  const sel = $("#live-model");
  sel.value = id; sel.disabled = live.on;
  const dur = live.n ? live.n / live.sr : 0;
  const parts = [];
  if (live.on) parts.push(`<span class="rec-on">● đang nghe ${L.vn(dur, 1)} s</span>`);
  else if (live.segs.length) parts.push(`<span>${L.vn(dur, 1)} s</span>`);
  if (st && st.status !== "ready") parts.push(`<span>${st.status === "loading" && !st.cached ? `đang tải mô hình ${Math.round(st.p * 100)}%` : "đang mở mô hình…"}</span>`);
  if (live.lastMs) parts.push(`<span title="thời gian một lượt giải mã lại phần chưa chốt — chữ trễ sau lời nói khoảng chừng này; tuỳ tốc độ máy">trễ ~${L.vn(live.lastMs / 1000 + LIVE_STEP_S / 2, 1)} s</span>`);
  if (live.finishing) parts.push(`<span>đang chốt phần cuối…</span>`);
  $("#live-stat").innerHTML = parts.join("");
  const line = (seg, cls) => `<p class="${cls}"><span class="lt">${L.ts(seg.start, ".").slice(0, 8)}</span>${esc(seg.words.map(w => w.w).join(" ")) || "…"}</p>`;
  const box = $("#live-text");
  const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.innerHTML = live.segs.filter(s => s.words.length).map(s => line(s, "")).join("") + (live.pending ? line(live.pending, "pend") : "")
    || `<span class="pempty">${live.on ? "Nói đi, chữ sẽ hiện ở đây sau vài giây (tuỳ tốc độ máy)." : "Chọn mô hình rồi bấm Trực tiếp ở cột phải."}</span>`;
  if (atEnd || live.on) box.scrollTop = box.scrollHeight;
}

function showLive(on) {
  $("#live-out").hidden = !on; $("#cmp-out").hidden = on;
  $("#cmp-refcol").hidden = on; if (on) $("#cmp-legend").hidden = true;
}

function liveSlice(a, b) {
  const out = new Float32Array(b - a);
  let o = 0, pos = 0;
  for (const p of live.parts) {
    const s = Math.max(a, pos), e = Math.min(b, pos + p.length);
    if (e > s) { out.set(p.subarray(s - pos, e - pos), o); o += e - s; }
    pos += p.length;
    if (pos >= b) break;
  }
  return out;
}

/** Chốt đoạn [0, c) của w (16 kHz, bắt đầu ở live.base mẫu gốc). */
async function liveCommit(w, c) {
  const off16 = Math.round(live.base * L.SAMPLE_RATE / live.sr);
  const r = await runModel(live.id, w.slice(0, c));
  live.segs.push({ start: off16 / L.SAMPLE_RATE, end: (off16 + c) / L.SAMPLE_RATE, words: wordsOf(live.id, r, off16, off16 + c) });
  live.base += Math.round(c * live.sr / L.SAMPLE_RATE);
}

async function liveLoop() {
  let seen = 0;
  while (live.on) {
    if (modelState[live.id].status !== "ready" || live.n - seen < LIVE_STEP_S * live.sr) {
      renderLive();
      await new Promise(r => setTimeout(r, 120));
      continue;
    }
    seen = live.n;
    const t0 = performance.now();
    try {
      const w = await resample(liveSlice(live.base, seen), live.sr);
      const mx = liveMax();
      if (w.length > mx * L.SAMPLE_RATE) {
        await liveCommit(w, L.cutPoints(w, mx * 0.6, mx)[1]);
        live.pending = null;
        seen = 0; // còn tồn (ví dụ lúc chờ tải mô hình) thì chốt tiếp ngay, không đợi thêm audio
      } else {
        const off16 = Math.round(live.base * L.SAMPLE_RATE / live.sr);
        const r = await runModel(live.id, w);
        live.lastModel = r.ms + (r.msDecode || 0);
        const rtf = live.lastModel / 1000 / (w.length / L.SAMPLE_RATE);
        if (w.length > 2 * L.SAMPLE_RATE) live.rtf = live.rtf ? 0.7 * live.rtf + 0.3 * rtf : rtf;
        if (live.on) live.pending = { start: off16 / L.SAMPLE_RATE, words: wordsOf(live.id, r, off16, off16 + w.length) };
      }
      live.lastMs = performance.now() - t0;
    } catch (e) {
      $("#live-stat").innerHTML = `<span class="warn">Lỗi: ${esc(e.message || e)}</span>`;
      await new Promise(r => setTimeout(r, 1000));
    }
    renderLive();
  }
}

async function toggleLive() {
  if (live.on) return live.stop();
  if (rec || cmp.busy) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
  } catch (e) {
    const why = e.name === "NotAllowedError" ? "trình duyệt chưa cho phép micro — bấm biểu tượng ổ khoá cạnh thanh địa chỉ để cho phép"
      : e.name === "NotFoundError" ? "không tìm thấy micro" : esc(e.message || e.name);
    $("#cmp-info").innerHTML = `<span class="warn">Không mở được micro: ${why}.</span>`;
    return;
  }
  const ac = new AudioContext();
  await ac.resume();
  const src = ac.createMediaStreamSource(stream);
  const node = ac.createScriptProcessor(4096, 1, 1);
  Object.assign(live, { on: true, segs: [], pending: null, parts: [], n: 0, base: 0, sr: ac.sampleRate, lastMs: 0, lastModel: 0, finishing: false });
  node.onaudioprocess = e => { const x = new Float32Array(e.inputBuffer.getChannelData(0)); live.parts.push(x); live.n += x.length; };
  src.connect(node); node.connect(ac.destination);
  const btn = $("#live");
  btn.classList.add("recording"); btn.querySelector(".lbl").textContent = "Dừng";
  $("#rec").disabled = true; $("#file-cmp").disabled = true;
  $("#cmp-info").textContent = "";
  $("#live-foot").hidden = true;
  showLive(true); sky.hold(true);
  ensureModel(live.id).catch(e => { $("#live-stat").innerHTML = `<span class="warn">${esc(e.message || e)}</span>`; });
  const loop = liveLoop();
  // Đồng hồ chạy riêng: một lượt giải mã có thể dài hơn 1 s, không để số giây đứng yên.
  const clock = setInterval(() => { const e = $("#live-stat .rec-on"); if (e) e.textContent = `● đang nghe ${L.vn(live.n / live.sr, 1)} s`; }, 200);
  live.stop = async () => {
    live.on = false;
    clearInterval(clock);
    node.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop()); ac.close();
    btn.classList.remove("recording"); btn.querySelector(".lbl").textContent = "Trực tiếp";
    live.finishing = true; renderLive();
    await loop;
    try {
      await ensureModel(live.id);
      // Phần chưa chốt: cắt cùng luật rồi giải mã từng đoạn.
      const w = await resample(liveSlice(live.base, live.n), live.sr);
      if (w.length > 0.2 * L.SAMPLE_RATE) {
        const cuts = L.cutPoints(w, liveMax() * 0.6, liveMax());
        for (let k = 0; k + 1 < cuts.length; k++) {
          const off16 = Math.round(live.base * L.SAMPLE_RATE / live.sr);
          const a = cuts[k], b = cuts[k + 1];
          const r = await runModel(live.id, w.slice(a, b));
          live.segs.push({ start: (off16 + a) / L.SAMPLE_RATE, end: (off16 + b) / L.SAMPLE_RATE, words: wordsOf(live.id, r, off16 + a, off16 + b) });
        }
      }
    } catch (e) {
      $("#cmp-info").innerHTML = `<span class="warn">Không chốt được phần cuối: ${esc(e.message || e)}</span>`;
    }
    live.pending = null; live.finishing = false;
    $("#rec").disabled = false; $("#file-cmp").disabled = false; sky.hold(false);
    renderLive();
    liveDownloads(await resample(liveSlice(0, live.n), live.sr));
  };
  renderLive();
}

function liveDownloads(wav16) {
  live.urls.splice(0).forEach(u => URL.revokeObjectURL(u));
  for (const s of live.segs) s.text = s.words.map(w => w.w).join(" ");
  const res = { duration_s: wav16.length / L.SAMPLE_RATE, model: live.id, mode: "trực tiếp", segments: live.segs.filter(x => x.words.length) };
  const url = (data, type) => { const u = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], { type: `${type};charset=utf-8` })); live.urls.push(u); return u; };
  const stem = `truc_tiep_${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`;
  const links = [["srt", L.toSrt(res), "application/x-subrip"], ["txt", L.toTxt(res), "text/plain"], ["json", JSON.stringify(res, null, 1), "application/json"]]
    .map(([ext, d, t]) => `<a href="${url(d, t)}" download="${stem}.${ext}">${ext.toUpperCase()}</a>`).join("");
  const foot = $("#live-foot");
  foot.innerHTML = `<audio controls src="${url(wavBlob(wav16))}"></audio>
    <div class="dl-row"><span class="grp">Tải</span>${links}<a href="${url(wavBlob(wav16))}" download="${stem}.wav">WAV</a></div>`;
  foot.hidden = !live.segs.some(s => s.words.length);
}

// ------------------------------------------------------------------ thẻ Podcast

const lf = { file: null, wav: null, url: null, result: null, shown: null, proposals: [], sug: null, stem: "audio" };

function chips(res) {
  const n = res.segments.reduce((s, x) => s + x.words.length, 0);
  const c = [`<b>${L.vn(res.duration_s / 60, 1)}</b> phút audio`, `<b>${n.toLocaleString("vi-VN")}</b> từ`,
    `phiên âm trong <b>${L.vn(res.timing_s.total, 1)}</b> s`, esc(LABEL[res.model])];
  if (res.llm_fix) c.push(`<b>${(res.llm_fix.applied || 0) + (res.llm_fix.manual || 0)}</b> từ đã sửa`);
  return c.map(x => `<span class="chip">${x}</span>`).join("");
}

function spans(res, proposals) {
  const pmap = new Map((proposals || []).map(p => [p.id, p.suggestion]));
  let k = 0;
  return res.segments.map((s, si) => `<p><a class="t" data-t="${s.start.toFixed(2)}">${L.ts(s.start, ".").slice(0, 8)}</a>` + s.words.map((w, wi) => {
    const a = L.lowAlpha(w.conf, res.model);
    let cls = "w", style = `--a:${a.toFixed(2)}`, flag = a >= FLAG_ALPHA;
    let tip = `${L.ts(w.start, ".").slice(0, 8)} · tin cậy ${L.vn(w.conf, 2)}`;
    if (w.orig) { cls = "w ed"; style = ""; flag = false; tip += ` · đã sửa từ «${w.orig}»`; }
    else if (pmap.has(k)) { cls += " sg"; flag = true; tip += ` · Đề xuất «${pmap.get(k)}»`; }
    k++;
    return ` <span class="${cls}" data-t="${w.start.toFixed(2)}" data-s="${si}" data-i="${wi}"${flag ? ` data-f="1"` : ""} style="${style}" title="${esc(tip)}">${esc(w.w)}</span>`;
  }).join("") + "</p>").join("");
}

/** Cột phải trước khi có bản ghi: nghe thử tệp vừa chọn; ba cột giữ nguyên bố cục từ lúc chọn tệp. */
function previewPanel() {
  $("#panel-player").innerHTML = `<div class="card-box"><audio id="lf-audio" controls preload="metadata" src="${lf.url}"></audio>
    <p class="hint">Nghe thử trước khi phiên âm. Tìm kiếm, dải thời gian và nút tải phụ đề sẽ hiện ở đây.</p></div>`;
  $("#panel-info").innerHTML = "";
}

function renderPlayer(res, proposals) {
  lf.shown = res;
  // Cột phải: nghe, dải thời gian, điều hướng; giữa: tờ giấy chỉ có văn bản.
  $("#panel-player").innerHTML = `<div class="card-box">
    <audio id="lf-audio" controls preload="metadata" src="${lf.url}"></audio>
    <div class="bar-row"><select class="rate" aria-label="Tốc độ phát"><option value="1">1×</option><option value="1.25">1,25×</option><option value="1.5">1,5×</option><option value="2">2×</option></select>
      <label><input type="checkbox" class="follow" checked> Tự cuộn</label></div>
    <div class="bar-row"><input type="search" class="q" placeholder="Tìm trong bản ghi" aria-label="Tìm trong bản ghi"><small class="n"></small></div>
    <div class="tl" title="Bấm để nhảy tới vị trí đó">${timelineTicks(res, proposals)}<b></b></div>
    <div class="tools"><button class="btn sm nav-prev" title="Từ cần xem trước (Shift+N)" aria-label="Từ cần xem trước">‹</button>
      <button class="btn sm nav-next" title="Từ cần xem tiếp theo (phím N)">Từ cần xem ›</button>
      <button class="btn sm copy">Chép văn bản</button></div>
  </div>`;
  $("#panel-info").innerHTML = `<div class="chips">${chips(res)}</div>
  <div class="legend"><span><i style="background:linear-gradient(90deg,rgba(201,80,28,.05),rgba(201,80,28,.45))"></i>kém chắc chắn</span>
    <span><i style="background:#CFE0FF;box-shadow:0 0 0 1px #1D4FD7"></i>đang phát</span><span><i style="border-bottom:2px dotted var(--acc)"></i>Đề xuất</span>
    <span><i style="background:rgba(18,128,90,.3)"></i>đã sửa</span></div>
  <p class="keys">Bấm một từ để nghe đúng chỗ, nhấp đúp để sửa.<br><kbd>Space</kbd> nghe/dừng · <kbd>←</kbd><kbd>→</kbd> tua 5 s · <kbd>N</kbd> từ cần xem</p>`;
  $("#player").innerHTML = `<div class="paper-sheet"><div class="tx">${spans(res, proposals)}</div></div>`;
  $("#tab-podcast").classList.add("has-result");
  bindPlayer();
}

/** Vị trí đỉnh của phần tử trong vùng cuộn (offsetTop sai vì mỗi đoạn trên tờ giấy có position:relative). */
const yIn = (box, el) => el.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop;

/** Tự cuộn kiểu lật trang: khung đọc trên tờ giấy. Từ đang phát còn trong khung thì đứng yên;
 *  ra khỏi đáy khung thì cuộn đúng một khung; nhảy xa (tua, bấm từ khác) thì đặt từ lên đầu khung.
 *  Người dùng 23/12: cạnh dưới kéo lên thêm 1/6 → khung từ 1/6 đến 4/6 vùng nhìn (cao 1/2), dưới chừa 2/6 để đọc trước. */
function followWord(box, w) {
  const H = box.clientHeight, fh = H / 2, ft = box.scrollTop + H / 6, fb = ft + fh, y = yIn(box, w);
  if (y >= ft && y + w.offsetHeight <= fb) return;
  const behavior = matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
  const top = y >= fb && y < fb + fh ? box.scrollTop + fh : y - H / 6;
  box.scrollTo({ top, behavior });
}

function bindPlayer() {
  const root = $("#player"), pn = $("#panel-player"), a = pn.querySelector("audio"), box = root.querySelector(".tx");
  const ws = [...root.querySelectorAll(".w")];
  let cur = null, follow = true;
  root.onclick = e => { const t = e.target.closest("[data-t]"); if (t && !t.isContentEditable) { a.currentTime = +t.dataset.t; a.play(); } };
  a.ontimeupdate = () => {
    const t = a.currentTime; let lo = 0, hi = ws.length - 1, k = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (+ws[m].dataset.t <= t) { k = m; lo = m + 1; } else hi = m - 1; }
    const w = k >= 0 ? ws[k] : null;
    if (w !== cur) {
      cur?.classList.remove("on"); w?.classList.add("on"); cur = w;
      if (w && follow) followWord(box, w);
    }
  };
  const tl = pn.querySelector(".tl"), head = tl.querySelector("b"), dur = lf.shown.duration_s;
  tl.onclick = e => { e.stopPropagation(); const r = tl.getBoundingClientRect(); a.currentTime = dur * (e.clientX - r.left) / r.width; a.play(); };
  a.addEventListener("timeupdate", () => { head.style.left = `${100 * a.currentTime / dur}%`; });
  // Đi lần lượt qua các từ cần xem lại (kém chắc chắn hoặc có đề xuất Gemini), nghe từ 1 s trước từ đó.
  let focusW = null;
  lf.nav = dir => {
    const fs = ws.filter(w => w.dataset.f), t = a.currentTime;
    const w = dir > 0 ? fs.find(x => +x.dataset.t > t + 1.2) : fs.findLast(x => +x.dataset.t < t - 0.2);
    if (!w) return;
    focusW?.classList.remove("focus"); w.classList.add("focus"); focusW = w;
    a.currentTime = Math.max(0, +w.dataset.t - 1); a.play();
    box.scrollTop = yIn(box, w) - box.clientHeight / 2;
  };
  pn.querySelector(".nav-next").onclick = e => { e.stopPropagation(); lf.nav(1); };
  pn.querySelector(".nav-prev").onclick = e => { e.stopPropagation(); lf.nav(-1); };
  pn.querySelector(".copy").onclick = async e => {
    e.stopPropagation(); const b = e.currentTarget;
    try { await navigator.clipboard.writeText(lf.shown.segments.map(x => x.text).join("\n")); b.textContent = "Đã chép"; }
    catch { b.textContent = "Không chép được"; }
    setTimeout(() => { b.textContent = "Chép văn bản"; }, 1500);
  };
  box.ondblclick = e => { const w = e.target.closest(".w"); if (w) editWord(w, a); };
  pn.querySelector(".rate").onchange = e => { a.playbackRate = +e.target.value; };
  pn.querySelector(".follow").onchange = e => { follow = e.target.checked; };
  pn.querySelector(".q").oninput = e => {
    const s = e.target.value.trim().toLowerCase(); let c = 0, first = null;
    ws.forEach(w => { const h = s && w.textContent.toLowerCase().includes(s); w.classList.toggle("hit", !!h); if (h) { c++; first ??= w; } });
    pn.querySelector(".n").textContent = s ? `${c} kết quả` : "";
    if (first) box.scrollTop = yIn(box, first) - box.clientHeight / 2;
  };
}

function standalonePage(res, audioName) {
  const css = [...document.styleSheets].flatMap(s => { try { return [...s.cssRules].map(r => r.cssText); } catch { return []; } }).join("\n");
  return `<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(lf.stem)}</title><style>${css}</style></head><body class="export"><div class="wrap"><h1>${esc(lf.stem)}</h1>
<div id="player" class="lf"><div class="chips">${chips(res)}</div><div class="bar"><audio controls preload="metadata" src="${esc(audioName)}"></audio>
<select class="rate"><option value="1">1×</option><option value="1.25">1,25×</option><option value="1.5">1,5×</option><option value="2">2×</option></select>
<label><input type="checkbox" class="follow" checked> Tự cuộn</label><input type="search" class="q" placeholder="Tìm trong bản ghi"><small class="n"></small></div>
<p class="muted">Để <code>${esc(audioName)}</code> cùng thư mục. Bấm một từ để nghe.</p>
<div class="tx">${spans(res)}</div></div></div><script>(${bindPlayerStandalone.toString()})()</script></body></html>`;
}

// Bản rút gọn của bindPlayer cho trang HTML tải về (không phụ thuộc mô-đun).
function bindPlayerStandalone() {
  const root = document.getElementById("player"), a = root.querySelector("audio"), box = root.querySelector(".tx");
  const ws = [...root.querySelectorAll(".w")]; let cur = null, follow = true;
  root.onclick = e => { const t = e.target.closest("[data-t]"); if (t) { a.currentTime = +t.dataset.t; a.play(); } };
  a.ontimeupdate = () => { const t = a.currentTime; let lo = 0, hi = ws.length - 1, k = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (+ws[m].dataset.t <= t) { k = m; lo = m + 1; } else hi = m - 1; }
    const w = k >= 0 ? ws[k] : null; if (w !== cur) { cur && cur.classList.remove("on"); w && w.classList.add("on"); cur = w;
      if (w && follow) { const top = w.offsetTop - box.offsetTop; if (top < box.scrollTop + 30 || top > box.scrollTop + box.clientHeight - 50) box.scrollTop = top - box.clientHeight / 2; } } };
  root.querySelector(".rate").onchange = e => { a.playbackRate = +e.target.value; };
  root.querySelector(".follow").onchange = e => { follow = e.target.checked; };
  root.querySelector(".q").oninput = e => { const s = e.target.value.trim().toLowerCase(); let c = 0;
    ws.forEach(w => { const h = s && w.textContent.toLowerCase().includes(s); w.classList.toggle("hit", !!h); if (h) c++; });
    root.querySelector(".n").textContent = s ? c + " kết quả" : ""; };
}

const blobUrls = [];
function renderDownloads() {
  blobUrls.splice(0).forEach(u => URL.revokeObjectURL(u));
  const make = (res, suffix, label) => {
    const stem = lf.stem + suffix;
    const files = [[`${stem}.srt`, L.toSrt(res), "application/x-subrip"], [`${stem}.txt`, L.toTxt(res), "text/plain"],
      [`${stem}.json`, JSON.stringify(res, null, 1), "application/json"], [`${stem}.html`, standalonePage(res, lf.file.name), "text/html"]];
    const links = files.map(([name, text, type]) => {
      const u = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
      blobUrls.push(u);
      return `<a href="${u}" download="${esc(name)}" title="${esc(name)}">${name.split(".").pop().toUpperCase()}</a>`;
    }).join("");
    return `<div class="dl-row"><span class="grp">${label}</span>${links}</div>`;
  };
  const fixed = lf.shown?.llm_fix ? make(lf.shown, "_da_sua", "Đã sửa") : "";
  $("#downloads").innerHTML = lf.result ? make(lf.result, "", lf.shown?.llm_fix ? "Bản gốc" : "Tải phụ đề") + fixed : "";
}

function setProgress(k, n, label) {
  const p = $("#long-prog"); p.hidden = false;
  p.querySelector(".fill").style.width = `${n ? (100 * k / n) : 0}%`;
  p.querySelector("span").textContent = label;
}

async function runLong() {
  if (!lf.file) return;
  const id = $("#long-model").value;
  $("#btn-long").disabled = true; $("#btn-gem").disabled = true; sky.hold(true);
  $("#start-box").hidden = true;
  $("#review").hidden = true; $("#gem-status").innerHTML = ""; lf.proposals = [];
  previewPanel();
  lf.result = null; lf.shown = null; renderDownloads();
  $("#player").innerHTML = `<div class="filecard"><b>${esc(lf.file.name)}</b><span>Đang phiên âm. Bản ghi sẽ hiện ở đây khi xong.</span></div>`;
  try {
    setProgress(0, 1, "Đọc audio…");
    lf.wav ??= await decodeAudio(lf.file);
    const dur = lf.wav.length / L.SAMPLE_RATE;
    if (dur > 3600) throw new Error(`${L.vn(dur / 60, 0)} phút, quá 60 phút`);
    if (modelState[id].status !== "ready") {
      const tick = setInterval(() => { const s = modelState[id]; setProgress(s.p, 1, s.cached ? "Đang mở mô hình…" : `Đang tải mô hình ${Math.round(s.p * 100)}% (chỉ lần đầu)`); }, 200);
      try { await ensureModel(id); } finally { clearInterval(tick); }
    }
    const t0 = performance.now();
    lf.result = await transcribeLong(lf.wav, id, (k, n) => {
      const el = (performance.now() - t0) / 1000, eta = k ? el / k * (n - k) : 0;
      setProgress(k, n, `Đoạn ${Math.min(k + 1, n)}/${n}` + (k ? ` · còn ~${Math.ceil(eta)} s` : ""));
    });
    setProgress(1, 1, `Xong trong ${L.vn(lf.result.timing_s.total, 1)} s`);
    renderPlayer(lf.result);
    $("#long-prog").hidden = true;
    renderDownloads();
    $("#btn-gem").disabled = false;
    if ($("#gem-auto").checked && geminiKey()) runGemini();
    else if (!geminiKey() && ($(".step-fold").open = true)) $("#gem-status").innerHTML = `<div class="gem-status">Muốn có đề xuất sửa từ? Dán khoá Gemini ở bước 3.</div>`;
  } catch (e) {
    setProgress(0, 1, ""); $("#long-prog").hidden = true; $("#start-box").hidden = false;
    $("#player").innerHTML = `<div class="empty warn">Không phiên âm được: ${esc(e.message || e)}</div>`;
  } finally {
    $("#btn-long").disabled = false; sky.hold(false);
  }
}

// ------------------------------------------------------------------ Gemini

const geminiKey = () => ($("#gem-key").value.trim() || CFG.geminiKey || "").trim();

async function askGemini(model, key, context, text, signal) {
  const prompt = `Tiêu đề và mô tả tập:\n${context.trim().slice(0, L.CONTEXT_CHARS) || "(không có)"}\n\nBản phiên âm (mỗi dòng một đoạn):\n${text}`;
  const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
    method: "POST", signal,
    headers: { "content-type": "application/json", "x-goog-api-key": key },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: L.GEMINI_SYSTEM }] },
      contents: [{ role: "user", parts: [{ text: prompt }] }],
      generationConfig: { temperature: 0.2, responseMimeType: "application/json", responseSchema: L.GEMINI_SCHEMA },
    }),
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body?.error?.message || `HTTP ${res.status}`);
  const txt = body?.candidates?.[0]?.content?.parts?.map(p => p.text || "").join("") || "[]";
  return JSON.parse(txt);
}

async function runGemini() {
  const key = geminiKey();
  if (!lf.result) return;
  if (!key) { $("#gem-status").innerHTML = `<div class="gem-status err">Cần khoá Gemini (bước 3).</div>`; return; }
  const top = +$("#gem-top").value / 100, model = $("#gem-model").value;
  $("#btn-gem").disabled = true;
  $("#gem-status").innerHTML = `<div class="gem-status">Gemini đang đọc bản ghi…</div>`;
  const flags = L.flagWords(lf.result, top);
  const chunks = L.geminiChunks(lf.result, flags);
  const byId = new Map(flags.map(f => [f.id, f]));
  const seen = new Set(), errors = [];
  let proposals = [];
  const queue = chunks.map((c, i) => [c, i]);
  const results = new Array(chunks.length);
  async function workerLoop() {
    while (queue.length) {
      const [[text, ids], i] = queue.shift();
      const ctl = new AbortController(); const to = setTimeout(() => ctl.abort(), 90000);
      try { results[i] = [await askGemini(model, key, $("#long-ctx").value, text, ctl.signal), ids]; }
      catch (e) { errors.push(e.name === "AbortError" ? "quá 90 s không trả lời" : e.message); }
      finally { clearTimeout(to); }
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, chunks.length) }, workerLoop));
  for (const r of results) if (r) proposals.push(...L.filterProposals(r[0], r[1], byId, seen));
  proposals.sort((a, b) => a.id - b.id);
  lf.proposals = proposals;
  lf.sug = { model, top, flags, errors };
  renderPlayer(lf.shown || lf.result, proposals);
  renderReview();
  const err = errors.length ? ` <span class="err" title="${esc(errors[0].slice(0, 300))}">· ${errors.length} khối bị lỗi (rê chuột để xem)</span>` : "";
  $("#gem-status").innerHTML = `<div class="gem-status${proposals.length || !errors.length ? "" : " err"}" title="${Math.round(top * 100)}% từ kém chắc chắn nhất · ${esc(model)}">Đề xuất sửa <b>${proposals.length}</b> trong ${flags.length} từ kém chắc chắn. Duyệt ở bảng dưới rồi bấm Áp dụng.${err}</div>`;
  $("#btn-gem").disabled = false;
}

function renderReview() {
  $("#review").hidden = !lf.proposals.length;
  $("#review-body").innerHTML = lf.proposals.map((p, i) => {
    const [l, r] = L.windowText(lf.result, p.id);
    const s = Math.floor(p.start);
    const t = `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
    return `<div class="rv" data-i="${i}"><input type="checkbox" class="acc" aria-label="Dùng đề xuất này" ${p.accepted ? "checked" : ""}>
      <div><small class="rv-t">${t}</small> …${esc(l)} <b>${esc(p.word)}</b> ${esc(r)}…
        <span class="rv-fix">→ <input type="text" class="sug" value="${esc(p.suggestion)}" aria-label="Sửa thành"></span>
        <small class="rv-why">${esc(p.reason)}</small></div></div>`;
  }).join("");
}

let clipStop = null;
function playAround(i) {
  const p = lf.proposals[i], a = $("#lf-audio");
  if (!p || !a) return;
  document.querySelectorAll("#review .rv.playing").forEach(x => x.classList.remove("playing"));
  document.querySelector(`#review .rv[data-i="${i}"]`)?.classList.add("playing");
  a.currentTime = Math.max(0, p.start - 1.5); a.play();
  clearTimeout(clipStop);
  clipStop = setTimeout(() => a.pause(), (p.end + 1.5 - a.currentTime) * 1000 / (a.playbackRate || 1));
}

function syncReview() {
  document.querySelectorAll("#review-body .rv").forEach(tr => {
    const p = lf.proposals[+tr.dataset.i];
    p.accepted = tr.querySelector(".acc").checked;
    p.suggestion = tr.querySelector(".sug").value;
  });
}

function applyReview() {
  syncReview();
  const base = lf.shown || lf.result, fixed = L.applyProposals(base, lf.proposals);
  fixed.llm_fix = { applied: (base.llm_fix?.applied || 0) + fixed.llm_fix.applied, manual: base.llm_fix?.manual || 0 };
  renderPlayer(fixed);
  renderDownloads();
  $("#gem-status").innerHTML = `<div class="gem-status">Đã sửa <b>${fixed.llm_fix.applied}</b>/${lf.proposals.length} từ. Tải bản đã sửa ở cột phải.</div>`;
}

const FLAG_ALPHA = 0.35;

/** Vạch trên dải thời gian: từ kém chắc chắn (đậm), đề xuất Gemini, từ đã sửa. */
function timelineTicks(res, proposals) {
  const pids = new Set((proposals || []).map(p => p.id)), dur = res.duration_s || 1;
  let k = 0, out = "";
  for (const s of res.segments) for (const w of s.words) {
    const cls = w.orig ? "ed" : pids.has(k) ? "sg" : L.lowAlpha(w.conf, res.model) >= 0.6 ? "" : null;
    if (cls !== null) out += `<i class="${cls}" style="left:${(100 * w.start / dur).toFixed(3)}%"></i>`;
    k++;
  }
  return out;
}

/** Sửa tay một từ: nhấp đúp, Enter để lưu, Esc để bỏ. Sửa trên bản sao để bản gốc vẫn tải được. */
function editWord(span, audio) {
  if (span.isContentEditable) return;
  audio.pause();
  const before = span.textContent;
  span.contentEditable = "true"; span.focus();
  getSelection().selectAllChildren(span);
  const done = save => {
    // Gỡ handler trước: đổi contentEditable làm phát blur ngay, gọi lại done lần nữa.
    span.onkeydown = span.onblur = null; span.contentEditable = "false";
    const val = L.normWord(span.textContent);
    if (!save || !val || val === before) { span.textContent = before; return; }
    if (lf.shown === lf.result) { lf.shown = structuredClone(lf.result); lf.shown.llm_fix = { applied: 0, manual: 0 }; }
    const seg = lf.shown.segments[+span.dataset.s], w = seg.words[+span.dataset.i];
    w.orig ??= w.w; w.w = val; seg.text = seg.words.map(x => x.w).join(" ");
    lf.shown.llm_fix.manual = (lf.shown.llm_fix.manual || 0) + 1;
    span.textContent = val; span.className = "w ed"; span.style.cssText = ""; delete span.dataset.f;
    span.title = `đã sửa từ «${w.orig}»`;
    $("#panel .chips").innerHTML = chips(lf.shown);
    renderDownloads();
  };
  span.onkeydown = e => {
    if (e.key === "Enter") { e.preventDefault(); done(true); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); done(false); }
  };
  span.onblur = () => done(true);
}

/** Phím tắt kiểu trình hiệu đính phụ đề: Space/Esc nghe-dừng, ←/→ tua 5 s, N/Shift+N từ cần xem. */
function initKeys() {
  document.addEventListener("keydown", e => {
    const a = $("#lf-audio");
    if (!a || $("#tab-podcast").hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest?.("input,textarea,select,[contenteditable=true]")) return;
    const toggle = () => (a.paused ? a.play() : a.pause());
    if (e.key === " " || e.key === "Escape") toggle();
    else if (e.key === "ArrowLeft") a.currentTime = Math.max(0, a.currentTime - 5);
    else if (e.key === "ArrowRight") a.currentTime += 5;
    else if (e.key.toLowerCase() === "n") lf.nav?.(e.shiftKey ? -1 : 1);
    else return;
    e.preventDefault();
  });
}

/** Nền đêm đông trên canvas #sky: tuyết rơi lắc nhẹ + mạng hạt trôi chậm nối dây khi gần nhau (kiểu nền LeetCode).
 *  Hạt trong bán kính con trỏ nối dây tới con trỏ và bị đẩy nhẹ; bấm chuột tạo sóng đẩy cả tuyết. Số hạt theo diện tích
 *  màn hình; giảm chuyển động thì vẽ một khung tĩnh. Nhận dạng chạy trong worker nên vòng vẽ không tranh luồng. */
// Đo trên máy 4 nhân: vòng vẽ làm phiên âm 90 s chậm từ 8,9 s lên 16,3 s (tranh nhân với luồng WebAssembly),
// nên nền đứng yên trong lúc mô hình chạy: sky.hold(true) / sky.hold(false).
const sky = { hold() {} };
function initSky() {
  const cv = $("#sky"), ctx = cv.getContext("2d");
  if (!ctx) return;
  let held = 0, running = false;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const LINK = 130, MOUSE_R = 170;
  let W = 0, H = 0, dpr = 1, nodes = [], snow = [], mouse = null, last = 0;
  const rnd = (a, b) => a + Math.random() * (b - a);
  const flake = top => ({ x: rnd(0, W), y: top ? rnd(-H, 0) : rnd(0, H), r: rnd(.6, 2.6), vy: rnd(.25, 1.1), ph: rnd(0, 6.3), sw: rnd(.2, .7) });
  const size = () => {
    dpr = Math.min(2, devicePixelRatio || 1); W = innerWidth; H = innerHeight;
    cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const area = W * H;
    nodes = Array.from({ length: Math.min(80, Math.round(area / 18000)) }, () =>
      ({ x: rnd(0, W), y: rnd(0, H), vx: rnd(-.25, .25), vy: rnd(-.25, .25), r: rnd(1.2, 2.4) }));
    snow = Array.from({ length: Math.min(160, Math.round(area / 8000)) }, () => flake(false));
  };
  const frame = now => {
    const dt = Math.min(3, last ? (now - last) / 16.7 : 1); last = now;
    ctx.clearRect(0, 0, W, H);
    // mạng hạt
    for (const n of nodes) {
      if (mouse) {
        const dx = n.x - mouse.x, dy = n.y - mouse.y, d = Math.hypot(dx, dy);
        if (d < MOUSE_R && d > 1) { const f = (1 - d / MOUSE_R) * .6; n.vx += dx / d * f * .08; n.vy += dy / d * f * .08; }
      }
      n.vx *= .985; n.vy *= .985;
      const sp = Math.hypot(n.vx, n.vy); if (sp < .12) { n.vx += rnd(-.03, .03); n.vy += rnd(-.03, .03); }
      n.x += n.vx * dt; n.y += n.vy * dt;
      if (n.x < 0 || n.x > W) n.vx *= -1; if (n.y < 0 || n.y > H) n.vy *= -1;
      n.x = Math.max(0, Math.min(W, n.x)); n.y = Math.max(0, Math.min(H, n.y));
    }
    ctx.lineWidth = 1;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j], d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < LINK) { ctx.strokeStyle = `rgba(150,185,255,${(1 - d / LINK) * .28})`; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
      }
      if (mouse) {
        const d = Math.hypot(a.x - mouse.x, a.y - mouse.y);
        if (d < MOUSE_R) { ctx.strokeStyle = `rgba(190,215,255,${(1 - d / MOUSE_R) * .6})`; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(mouse.x, mouse.y); ctx.stroke(); }
      }
    }
    ctx.fillStyle = "rgba(190,212,255,.85)";
    for (const n of nodes) { ctx.beginPath(); ctx.arc(n.x, n.y, n.r, 0, 6.3); ctx.fill(); }
    // tuyết
    ctx.fillStyle = "rgba(255,255,255,.9)";
    for (const f of snow) {
      f.ph += .02 * dt; f.y += f.vy * dt; f.x += Math.sin(f.ph) * f.sw * dt;
      if (mouse) { const dx = f.x - mouse.x, dy = f.y - mouse.y, d = Math.hypot(dx, dy); if (d < 60 && d > 1) { f.x += dx / d * 1.5 * dt; f.y += dy / d * .8 * dt; } }
      if (f.y > H + 5) Object.assign(f, flake(true), { y: -5 });
      ctx.globalAlpha = .35 + f.r / 4; ctx.beginPath(); ctx.arc(f.x, f.y, f.r, 0, 6.3); ctx.fill();
    }
    ctx.globalAlpha = 1;
    running = !still && !held;
    if (running) requestAnimationFrame(frame); else last = 0;
  };
  sky.hold = on => {
    held = Math.max(0, held + (on ? 1 : -1));
    if (!held && !running && !still) { running = true; requestAnimationFrame(frame); }
  };
  size(); addEventListener("resize", () => { size(); if (!running) requestAnimationFrame(frame); });
  addEventListener("pointermove", e => { mouse = { x: e.clientX, y: e.clientY }; }, { passive: true });
  document.addEventListener("pointerleave", () => { mouse = null; });
  addEventListener("blur", () => { mouse = null; });
  addEventListener("pointerdown", e => {
    for (const p of [...nodes, ...snow]) {
      const dx = p.x - e.clientX, dy = p.y - e.clientY, d = Math.hypot(dx, dy);
      if (d < 220 && d > 1) { const f = (1 - d / 220) * 3; if ("vx" in p) { p.vx += dx / d * f; p.vy += dy / d * f; } else { p.x += dx / d * f * 8; p.y += dy / d * f * 8; } }
    }
  }, { passive: true });
  running = true; requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ thông tin mô hình

function renderInfo() {
  const dot = { b1_mamba: "#1F62B8", conextbimamba: "#C9501C", conformer_relpe: "#12805A" };
  const rows = INFO.models.map(m => `<tr title="epoch ${m.epoch} · seed ${m.seed} · ONNX ${m.onnx_bytes ? L.vn(m.onnx_bytes / 1e6, 1) + " MB" : "-"} · sha256 ${m.sha256.slice(0, 12)}">
    <td><i class="dot" style="background:${dot[m.id] || "#5B6780"}"></i>${esc(m.label)}</td>
    <td class="num">${L.vn(m.encoder_params / 1e6, 2)}M</td>
    <td class="num">${m.wer_val != null ? pct(m.wer_val) : "-"}</td>
    <td class="num">${pct(m.clean_test_greedy)}</td><td class="num"><b>${pct(m.clean_test_lm)}</b></td></tr>`).join("");
  const ref = INFO.reference;
  $("#info").innerHTML = `<div class="info-grid">
  <section class="sheet"><h2>Mô hình phiên âm: Zipformer-30M</h2>
    <p><a href="https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h" target="_blank" rel="noopener">hynt/Zipformer-30M-RNNT-6000h</a><br>
      RNN-Transducer · ~30M tham số · ~6.000 giờ · CC-BY-NC-ND 4.0<br><span class="muted">Không phải mô hình của khóa luận (mô hình sinh nhãn VietSuperSpeech).</span></p>
    <table class="info-tbl"><thead><tr><th>Tập test (thẻ mô hình)</th><th class="num">WER</th></tr></thead><tbody>
      <tr><td>VLSP2020-T1</td><td class="num">12,29%</td></tr><tr><td>VLSP2023-Private</td><td class="num">11,10%</td></tr>
      <tr><td>VLSP2025-Private</td><td class="num">8,10%</td></tr><tr><td>GigaSpeech2</td><td class="num">7,56%</td></tr></tbody></table>
    <p class="muted">Bản trình duyệt trùng từng token với sherpa-onnx.</p></section>
  <section class="sheet"><h2>Ba mô hình của khóa luận</h2>
    <p class="muted">CTC · 40 ms · ep37 · seed 42 · cùng pipeline, chỉ encoder khác. Trang này giải mã beam + từ điển + LM 3-gram
      như bản chạy máy (cột in đậm).</p>
    <table class="info-tbl"><thead><tr><th>Encoder</th><th class="num">Tham số</th><th class="num">WER val</th><th class="num">Clean-test<br>greedy</th><th class="num">Clean-test<br>beam + LM</th></tr></thead>
      <tbody>${rows}</tbody></table>
    <p class="note-strong">Ba encoder <b>không phân biệt được</b> trên clean-test (CI 95% chứa 0, Chương 3).</p>
    <p class="muted">Clean-test: 203 câu, 29 video giữ riêng, hiệu đính tay. Mốc: Parakeet-CTC 0,6B fine-tune ${pct(ref.parakeet_ft)} ·
      PhoWhisper-small ${pct(ref.phowhisper)}. Rê chuột lên một dòng để xem epoch, seed, sha256.</p></section>
  </div>`;
  const g = INFO.models.map(m => m.clean_test_lm);
  $("#bench").innerHTML = `Clean-test (203 câu): mô hình khóa luận <b>${pct(Math.min(...g))}-${pct(Math.max(...g))}</b> WER (beam + LM) · Parakeet 0,6B fine-tune <b>${pct(ref.parakeet_ft)}</b>.`;
}

// ------------------------------------------------------------------ khởi động

function initTabs() {
  const tabs = [...document.querySelectorAll(".tabs button")];
  const show = name => {
    tabs.forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    document.querySelectorAll(".tab").forEach(s => { s.hidden = s.id !== `tab-${name}`; });
    if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
    renderModelsBar();
  };
  tabs.forEach(b => b.addEventListener("click", () => show(b.dataset.tab)));
  const fromHash = () => { const h = location.hash.slice(1); if (tabs.some(b => b.dataset.tab === h)) show(h); };
  window.addEventListener("hashchange", fromHash);
  fromHash();
}

function initPodcast() {
  $("#long-model").innerHTML = ENGINES.map(id => `<option value="${id}">${LABEL[id]}</option>`).join("");
  $("#long-model").onchange = renderModelsBar;
  $("#gem-model").innerHTML = CFG.geminiModels.map(m => `<option ${m === CFG.geminiModel ? "selected" : ""}>${m}</option>`).join("");
  $("#gem-key-note").textContent = "Khoá chỉ giữ trong tab này.";
  $("#gem-key-row").hidden = !!CFG.geminiKey;
  if (CFG.geminiKey) $("#gem-key-show").hidden = false;
  $("#gem-key").value = sessionStorage.getItem("gemKey") || "";
  $("#gem-key").addEventListener("change", e => sessionStorage.setItem("gemKey", e.target.value.trim()));
  $("#gem-key-show").onclick = () => { $("#gem-key-row").hidden = false; $("#gem-key-show").hidden = true; };
  $("#gem-top").oninput = e => { $("#gem-top-v").textContent = e.target.value; };
  const pick = f => {
    if (!f) return;
    lf.file = f; lf.wav = null; lf.result = null;
    lf.stem = f.name.replace(/\.[^.]+$/, "") || "audio";
    if (lf.url) URL.revokeObjectURL(lf.url);
    lf.url = URL.createObjectURL(f);
    $("#long-name").textContent = `${f.name} · ${L.vn(f.size / 1e6, 1)} MB`;
    $("#tab-podcast").classList.remove("nofile"); $("#start-box").hidden = false;
    $("#btn-long").disabled = false;
    $("#review").hidden = true; $("#gem-status").innerHTML = ""; $("#long-prog").hidden = true; renderDownloads();
    previewPanel();
    $("#player").innerHTML = `<div class="filecard"><b>${esc(f.name)}</b><span>${L.vn(f.size / 1e6, 1)} MB · thêm ngữ cảnh nếu muốn, rồi bấm <b>Bắt đầu phiên âm</b> ở cột phải.</span></div>`;
  };
  $("#file-long").onchange = e => pick(e.target.files[0]);
  // Thả tệp vào bất kỳ chỗ nào của thẻ, kể cả khi đã có bản ghi (vùng thả lớn bị thay khi hiện kết quả).
  const drop = $("#tab-podcast");
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = e => { if (!drop.contains(e.relatedTarget)) drop.classList.remove("over"); };
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); pick(e.dataTransfer.files[0]); };
  $("#btn-long").onclick = runLong;
  $("#btn-gem").onclick = runGemini;
  $("#review-body").addEventListener("click", e => {
    if (e.target.closest("input")) return;
    const tr = e.target.closest(".rv"); if (tr) playAround(+tr.dataset.i);
  });
  $("#rv-all").onclick = () => { document.querySelectorAll("#review-body .acc").forEach(c => { c.checked = true; }); };
  $("#rv-none").onclick = () => { document.querySelectorAll("#review-body .acc").forEach(c => { c.checked = false; }); };
  $("#rv-apply").onclick = applyReview;
}

function initCompare() {
  $("#rec").onclick = toggleRecord;
  $("#file-cmp").onchange = e => e.target.files[0] && loadCompareAudio(e.target.files[0]);
  $("#cmp-errors").onchange = renderCompare;
  $("#cmp-ref").oninput = () => { if (Object.keys(cmp.results).length) renderCompare(); };
  $("#cmp-rerun").onclick = runCompare;
  $("#cmp-out").addEventListener("change", e => {
    const sel = e.target.closest(".pick"); if (!sel) return;
    const k = +sel.closest(".cmp-panel").dataset.slot, id = sel.value;
    if (cmp.view[1 - k] === id) cmp.view[1 - k] = cmp.view[k];  // chọn trùng khung kia thì đổi chỗ
    cmp.view[k] = id;
    renderCompare();
  });
  renderCompare();
  $("#live").onclick = toggleLive;
  // Mở sẵn mô hình khi con trỏ tới nút: mở từ bộ nhớ đệm vẫn mất vài giây đến ~20 s (đo 23/12).
  ["pointerenter", "focus"].forEach(ev => $("#live").addEventListener(ev, () => ensureModel(live.id).catch(() => {})));
  $("#live-model").innerHTML = ENGINES.map(id => `<option value="${id}">${LABEL[id]}</option>`).join("");
  $("#live-model").onchange = e => { live.id = e.target.value; ensureModel(live.id).catch(() => {}); renderLive(); };
  $("#cmp-again").onclick = () => {
    $("#cmp-src").hidden = false; $("#cmp-again").hidden = true; $("#tab-compare .lead").hidden = false;
    $("#cmp-info").textContent = "Bấm Thu âm, nói một câu rồi bấm Dừng.";
  };
  if (!navigator.mediaDevices?.getUserMedia) { $("#live").disabled = true; $("#live").title = "Trình duyệt không hỗ trợ thu âm"; }
  if (!navigator.mediaDevices?.getUserMedia) { $("#rec").disabled = true; $("#rec").title = "Trình duyệt không hỗ trợ thu âm"; }
}

async function main() {
  initSky(); initPodcast(); initCompare(); initTabs(); initKeys(); renderModelsBar();
  // Trong khung nhúng của huggingface.co, trang không được cách ly cross-origin → WebAssembly chỉ chạy 1 luồng.
  if (!self.crossOriginIsolated && window.top !== window.self) {
    $(".paper").insertAdjacentHTML("beforebegin", `<p class="frame-note">Trong khung nhúng này trang chỉ chạy được 1 luồng nên chậm hơn. <a class="btn sm primary" href="${esc(location.href.split("#")[0])}" target="_blank" rel="noopener">Mở trang riêng ↗</a></p>`);
  }
  [TOKENS, ZF_TOKENS, INFO] = await Promise.all(["tokens.json", "zf-tokens.json", "info.json"].map(f => fetch(f).then(r => r.json())));
  renderInfo();
  const best = INFO.models.filter(m => m.wer_val != null).sort((a, b) => a.wer_val - b.wer_val)[0];
  if (best && !cmp.wav) { cmp.view[1] = best.id; renderCompare(); }
  // Tải trước Zipformer (~100 MB) khi trang rảnh: lần bấm Phiên âm đầu tiên không phải chờ tải.
  (window.requestIdleCallback || setTimeout)(() => ensureModel("zipformer").catch(() => {}), { timeout: 3000 });
}

main().catch(e => { document.body.insertAdjacentHTML("afterbegin", `<p class="warn">Lỗi khởi động: ${esc(e.message)}</p>`); });
