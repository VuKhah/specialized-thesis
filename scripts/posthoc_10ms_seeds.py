"""Phép so phụ mục 3.3.2 sau khi thêm seed 43/44 cấu hình 10 ms (14/11; chỉ mô tả, tính sau khi thấy Bảng 3.3): hiệu-của-hiệu
(B1 − Conformer PE) 10 ms − 40 ms, mức giảm 10 → 40 ms từng encoder (bootstrap hai tầng: mỗi lần lặp chọn seed độc lập cho
từng encoder × cấu hình), đếm video theo lỗi trung bình seed, kiểm định F một phía, chi phí train seed mới.

    python scripts/posthoc_10ms_seeds.py
"""
import csv, json, sys, glob
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
P = "reports/results/clean_test_scored_2026-11-14_seed10ms/per_sentence.tsv"
rows = list(csv.DictReader(open(P, encoding="utf-8"), delimiter="\t"))
videos = sorted({r["video"] for r in rows})
E, W = {}, None
for sysname in {r["system"] for r in rows}:
    e = np.zeros(len(videos)); w = np.zeros(len(videos))
    for r in rows:
        if r["system"] == sysname:
            v = videos.index(r["video"]); e[v] += float(r["err_vi"]) + float(r["err_fx"]); w[v] += float(r["words_vi"]) + float(r["words_fx"])
    E[sysname] = e; W = w
enc = ["mamba", "conextbimamba", "conformer_relpos"]
c10 = {m: [f"v2a10_{m}", f"v2a10_{m}_seed43", f"v2a10_{m}_seed44"] for m in enc}
c40 = {m: [f"v2a_{m}_greedy", f"v2a_{m}_seed43_greedy", f"v2a_{m}_seed44_greedy"] for m in enc}
rng = np.random.default_rng(42); B = 10_000; V = len(videos)
idx = rng.integers(0, V, size=(B, V))
def pick(cols):  # mỗi lần lặp chọn một seed, độc lập
    s = rng.integers(0, 3, size=B); A = np.stack([E[c] for c in cols])
    return A[s[:, None], idx].sum(1)
wb = W[idx].sum(1)
def mean_wer(cols): return np.mean([E[c].sum() / W.sum() for c in cols])
# (1) hiệu-của-hiệu (B1 − CPE)@10 − (B1 − CPE)@40
d = (pick(c10["mamba"]) - pick(c10["conformer_relpos"]) - pick(c40["mamba"]) + pick(c40["conformer_relpos"])) / wb
pt = (mean_wer(c10["mamba"]) - mean_wer(c10["conformer_relpos"])) - (mean_wer(c40["mamba"]) - mean_wer(c40["conformer_relpos"]))
print("tương tác B1−CPE 10−40: %+.2f [%+.2f; %+.2f]" % (100*pt, 100*np.quantile(d,.025), 100*np.quantile(d,.975)))
for m in enc:
    d = (pick(c10[m]) - pick(c40[m])) / wb
    print("10→40 %s: %+.2f [%+.2f; %+.2f]" % (m, 100*(mean_wer(c10[m])-mean_wer(c40[m])), 100*np.quantile(d,.025), 100*np.quantile(d,.975)))
# (2) đếm video, cách 40 ms: kiểm theo trung bình lỗi các seed mỗi video
def counts(a, b):
    ea = np.mean([E[c] for c in a], 0); eb = np.mean([E[c] for c in b], 0)
    return int((ea < eb).sum()), int((ea > eb).sum())
print("kiểm 40 ms B1−ConExt (bảng: 20/9):", counts(c40["mamba"], c40["conextbimamba"]), " B1−CPE (15/13):", counts(c40["mamba"], c40["conformer_relpos"]), " ConExt−CPE (12/16):", counts(c40["conextbimamba"], c40["conformer_relpos"]))
for a, b in [("mamba","conformer_relpos"),("mamba","conextbimamba"),("conextbimamba","conformer_relpos")]:
    print("10 ms đếm video", a, b, counts(c10[a], c10[b]))
# (3) F một phía, df (2,2): P(F > f) = 1/(1+f)
sd = {m: np.std([E[c].sum()/W.sum() for c in c10[m]], ddof=1) for m in enc}
for m in ("mamba", "conextbimamba"):
    f = (sd["conformer_relpos"]/sd[m])**2; print("F 10ms CPE/%s: f=%.1f p=%.3f" % (m, f, 1/(1+f)))
# (4) GPU-giờ seed 43/44 từ session_summary phiên cuối
for m, sess in (("mamba",3),("conformer-relpos",3),("conextbimamba",2)):
    for s in (43,44):
        sm = json.load(open(f"reports/results/seed_10ms_2026-11-12/train-full-seed{s}-v2a-{m}-s{sess}/session_summary.json", encoding="utf-8"))
        lm = sm["last_metrics"]; print("GPU-h", m, s, round(lm.get("wall_seconds_total",0)/3600,2), "s/step", lm.get("sec_per_step"), "vram", lm.get("peak_vram_gb") or lm.get("vram_peak_gib"), sorted(k for k in lm if "vram" in k or "sec" in k or "wall" in k))
