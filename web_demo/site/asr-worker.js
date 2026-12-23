// Worker chạy mô hình bằng onnxruntime-web (WebAssembly) để giao diện không đứng khi phiên âm.
// Nhận waveform 16 kHz, trả đường argmax, độ tin cậy từng khung (1 − H/ln V, như longform.Decoder) và, với mô hình khóa
// luận, các từ đã giải mã beam + từ điển + LM 3-gram (lmdecode.js) như bản chạy máy.
// Zipformer-30M-RNNT-6000h (hynt, CC-BY-NC-ND 4.0): tải nguyên bản fp32 từ repo gốc trên Hugging Face, lỗi thì lấy bản sao
// nguyên vẹn trên Space; giải mã transducer greedy như sherpa-onnx (context 2, một ký hiệu mỗi khung).
// Tệp lớn (mô hình, lõi wasm) nằm thành mảnh < 10 MB theo files.json (web_demo/build_dist.py): tải từng mảnh rồi ghép.
import * as ort from "./ort.wasm.min.mjs";
import { fbank } from "./fbank.js";
import { segmentWords } from "./lib.js";
import { loadLM, buildTrie, decodeSegment } from "./lmdecode.js";

const CACHE = "kltn-onnx-v1";
const base = new URL("./", import.meta.url).href;
ort.env.wasm.wasmPaths = base;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let manifest = null;
const getManifest = () => (manifest ??= fetch(base + "files.json").then(r => r.json()));

/** Tải một tệp đã chia mảnh, báo tiến độ theo byte; bản ghép giữ trong Cache API theo sha256 để lần sau khỏi tải. */
async function fetchAsset(name, onProgress) {
  const info = (await getManifest())[name];
  const key = `${base}${name}?sha256=${info.sha256}`;
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* chế độ riêng tư: không có Cache API */ }
  const hit = cache && await cache.match(key);
  if (hit) { onProgress?.(info.bytes, info.bytes, true); return new Uint8Array(await hit.arrayBuffer()); }
  const buf = new Uint8Array(info.bytes);
  let off = 0, last = 0;
  for (const part of info.parts) {
    const res = await fetch(base + part);
    if (!res.ok) throw new Error(`Không tải được ${part} (HTTP ${res.status})`);
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf.set(value, off);
      off += value.length;
      if (performance.now() - last > 150) { onProgress?.(off, info.bytes); last = performance.now(); }
    }
  }
  if (off !== info.bytes) throw new Error(`${name}: nhận ${off} byte, cần ${info.bytes}`);
  onProgress?.(off, info.bytes);
  cache?.put(key, new Response(buf.slice())).catch(() => {});
  return buf;
}

/** Tải một URL ngoài (CORS), báo tiến độ, giữ trong Cache API theo URL. */
async function fetchUrl(url, bytes, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* không có Cache API */ }
  const hit = cache && await cache.match(url);
  if (hit) { onProgress?.(bytes, bytes, true); return new Uint8Array(await hit.arrayBuffer()); }
  const res = await fetch(url, { mode: "cors" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const buf = new Uint8Array(bytes);
  const reader = res.body.getReader();
  let off = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.length > bytes) throw new Error("kích thước khác dự kiến");
    buf.set(value, off);
    off += value.length;
    if (performance.now() - last > 150) { onProgress?.(off, bytes); last = performance.now(); }
  }
  if (off !== bytes) throw new Error(`nhận ${off} byte, cần ${bytes}`);
  cache?.put(url, new Response(buf.slice())).catch(() => {});
  return buf;
}

const ZF_REPO = "https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h/resolve/main/";
// Bản fp32: bản int8 cho kết quả khác nhau giữa onnxruntime-web và bản native (nhân int8 khác nhau); fp32 trong trình duyệt
// trùng từng token với sherpa-onnx fp32 (web_demo/README.md).
const ZF_PARTS = [["encoder", "encoder-epoch-20-avg-10.onnx", 92184132],
                  ["decoder", "decoder-epoch-20-avg-10.onnx", 5165084],
                  ["joiner", "joiner-epoch-20-avg-10.onnx", 4104465]];

let zipformer = null;
function getZipformer() {
  zipformer ??= (async () => {
    await ensureRuntime();
    const total = ZF_PARTS.reduce((a, p) => a + p[2], 0);
    const done = {};
    const report = (k, cached) => (loaded) => {
      done[k] = loaded;
      postMessage({ type: "progress", id: "zipformer", loaded: Object.values(done).reduce((a, b) => a + b, 0), total, cached });
    };
    const out = {};
    for (const [k, file, bytes] of ZF_PARTS) {
      let buf;
      try { buf = await fetchUrl(ZF_REPO + file, bytes, (l, _t, c) => report(k, c)(l)); }
      catch { buf = await fetchAsset(`zf-${file}`, (l, _t, c) => report(k, c)(l)); }
      out[k] = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
    return out;
  })().catch(e => { zipformer = null; throw e; });
  return zipformer;
}

/** Transducer greedy: mỗi khung encoder hỏi joiner một lần; token khác blank (0) thì nhận và cập nhật decoder. */
async function runZipformer(wave) {
  const zf = await getZipformer();
  const t0 = performance.now();
  const { feats, T: nIn } = fbank(wave);
  const enc = await zf.encoder.run({ x: new ort.Tensor("float32", feats, [1, nIn, 80]),
                                     x_lens: new ort.Tensor("int64", BigInt64Array.from([BigInt(nIn)]), [1]) });
  const T = Number(enc.encoder_out_lens.data[0]);
  const D = enc.encoder_out.dims[2];
  const eo = enc.encoder_out.data;
  const ids = [], frames = [], probs = [];
  const ctx = [0n, 0n];
  const decode = async () => (await zf.decoder.run({ y: new ort.Tensor("int64", BigInt64Array.from(ctx), [1, 2]) })).decoder_out;
  let dOut = await decode();
  for (let t = 0; t < T; t++) {
    const e = new ort.Tensor("float32", eo.subarray(t * D, (t + 1) * D), [1, D]);
    const lg = (await zf.joiner.run({ encoder_out: e, decoder_out: dOut })).logit.data;
    let best = 0, bv = -Infinity;
    for (let v = 0; v < lg.length; v++) if (lg[v] > bv) { bv = lg[v]; best = v; }
    if (best !== 0) {
      let z = 0;
      for (let v = 0; v < lg.length; v++) z += Math.exp(lg[v] - bv);
      ids.push(best); frames.push(t); probs.push(1 / z);
      ctx[0] = ctx[1]; ctx[1] = BigInt(best);
      dOut = await decode();
    }
  }
  return { ids: Int32Array.from(ids), frames: Int32Array.from(frames), probs: Float32Array.from(probs), T,
           ms: performance.now() - t0 };
}

let runtime = null;
const ensureRuntime = () => (runtime ??= fetchAsset("ort-wasm-simd-threaded.wasm").then(b => {
  ort.env.wasm.wasmBinary = b.buffer;
}).catch(e => { runtime = null; throw e; }));

// LM + trie dựng một lần, dùng chung cho ba mô hình khóa luận; tokens.json để đếm từ greedy cho luật thay.
let decoder = null;
const getDecoder = onProgress => (decoder ??= (async () => {
  const [buf, tokens] = await Promise.all([fetchAsset("lm3.bin", onProgress), fetch(base + "tokens.json").then(r => r.json())]);
  const lm = loadLM(buf);
  return { lm, root: buildTrie(lm), tokens };
})().catch(e => { decoder = null; throw e; }));

const sessions = new Map();
async function getSession(id) {
  if (!sessions.has(id)) {
    const p = (async () => {
      await ensureRuntime();
      // Tiến độ gộp mô hình + LM để chip trạng thái không nhảy lùi khi chuyển sang tải LM.
      const m = await getManifest();
      const mb = m[`${id}.onnx`].bytes, total = mb + m["lm3.bin"].bytes;
      let lmDone = 0, cachedAll = true;
      const buf = await fetchAsset(`${id}.onnx`, (loaded, _t, cached) => {
        cachedAll &&= !!cached;
        postMessage({ type: "progress", id, loaded, total, cached });
      });
      await getDecoder((loaded, _t, cached) => { lmDone = loaded; postMessage({ type: "progress", id, loaded: mb + lmDone, total, cached: cached && cachedAll }); });
      return ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    })();
    sessions.set(id, p);
    p.catch(() => sessions.delete(id));
  }
  return sessions.get(id);
}

async function run(id, wave) {
  const sess = await getSession(id);
  const t0 = performance.now();
  const out = await sess.run({ wave: new ort.Tensor("float32", wave, [1, wave.length]) });
  const ms = performance.now() - t0;
  const lp = out.log_probs;
  const [, T, V] = lp.dims;
  const data = lp.data;
  const argmax = new Int32Array(T), conf = new Float32Array(T);
  const lnV = Math.log(V);
  for (let t = 0; t < T; t++) {
    let best = 0, bv = -Infinity, ent = 0;
    const o = t * V;
    for (let v = 0; v < V; v++) {
      const x = data[o + v];
      if (x > bv) { bv = x; best = v; }
      ent += Math.exp(x) * x;
    }
    argmax[t] = best;
    conf[t] = 1 + ent / lnV;
  }
  const t1 = performance.now();
  const { lm, root, tokens } = await getDecoder();
  const { mode, words } = decodeSegment(lm, root, data, T, V, segmentWords(argmax, conf, tokens), conf);
  lp.dispose?.();
  return { argmax, conf, T, ms, words, mode, msDecode: performance.now() - t1 };
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      await (msg.id === "zipformer" ? getZipformer() : getSession(msg.id));
      postMessage({ type: "ready", id: msg.id, threads: ort.env.wasm.numThreads });
    } else if (msg.type === "run") {
      if (msg.id === "zipformer") {
        const r = await runZipformer(msg.wave);
        postMessage({ type: "result", req: msg.req, id: msg.id, ...r }, [r.ids.buffer, r.frames.buffer, r.probs.buffer]);
      } else {
        const r = await run(msg.id, msg.wave);
        postMessage({ type: "result", req: msg.req, id: msg.id, ...r }, [r.argmax.buffer, r.conf.buffer]);
      }
    }
  } catch (e) {
    postMessage({ type: "error", req: msg.req, id: msg.id, message: String(e?.message || e) });
  }
};
