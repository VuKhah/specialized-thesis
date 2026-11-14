"""Gom 6 run seed 43/44 cấu hình 10 ms (người dùng chốt 12/11, quy tắc `docs/notes/ket_qua/seed_10ms_quy_tac_2026-11-12.md`)
— chạy local, từ gốc repo. Như `collect_seeds.py` (40 ms) nhưng run nhiều phiên: checkpoint lấy từ phiên cuối.

1. Kiểm phiên cuối từng run (`session_summary.json` đã tải về `reports/results/seed_10ms_2026-11-12/`): returncode 0,
   38 epoch, `finished`, đúng seed. **Không in WER.**
2. Tải `epoch37.pt` vào `--ckpt_dir/dataset/<encoder>_seed<N>_ep37.pt` (gitignore `checkpoints/`).
3. `--push`: tạo/cập nhật dataset `kltn-v2a-10ms-seeds-ep37` trên A cho kernel `eval_gs2 --mode 10ms_seeds`.

    python scripts/kaggle/train_full/collect_seeds_10ms.py [--push]
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import accounts  # noqa: E402

RES = REPO / "reports/results/seed_10ms_2026-11-12"
# (tên encoder trong dataset — khớp CONFIGS["10ms"] của eval_gs2, model launch, seed, tài khoản, phiên cuối)
RUNS = [("mamba", "v2a-mamba", 43, "A", 3), ("mamba", "v2a-mamba", 44, "B", 3),
        ("conformer_relpos", "v2a-conformer-relpos", 43, "C", 3),
        ("conformer_relpos", "v2a-conformer-relpos", 44, "D", 3),
        ("conextbimamba", "v2a-conextbimamba", 43, "E", 2), ("conextbimamba", "v2a-conextbimamba", 44, "E", 2)]
DATASET_SLUG = "kltn-v2a-10ms-seeds-ep37"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=Path, default=REPO / "checkpoints/v2a_10ms_seeds")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    ds = args.ckpt_dir / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    ok = 0
    for enc, model, seed, acc, sess in RUNS:
        name = f"train-full-seed{seed}-{model}-s{sess}"
        s = json.loads((RES / name / "session_summary.json").read_text(encoding="utf-8"))
        good = (s["returncode"] == 0 and s["epochs_done"] == 38 and s["finished"]
                and f"--seed {seed}" in " ".join(s["extra_args"]))
        print(f"{enc} seed{seed} [{acc}] {name}: {'OK' if good else 'CÓ VẤN ĐỀ'}")
        if not good:
            continue
        dst = ds / f"{enc}_seed{seed}_ep37.pt"
        if not dst.exists():
            tmp = args.ckpt_dir / f"{enc}_seed{seed}"
            subprocess.run(["kaggle", "kernels", "output", f"{accounts.username(acc)}/{name}", "-p", str(tmp), "-q",
                            "--file-pattern", r"epoch37\.pt$"], env=accounts.env(acc), capture_output=True, timeout=1800)
            hits = sorted(tmp.rglob("epoch37.pt"))
            if not hits:
                print(f"  LỖI: không tải được epoch37.pt")
                continue
            shutil.move(str(hits[0]), dst)
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"  {dst.name}: {dst.stat().st_size / 2**20:.0f} MB")
        ok += 1
    print(f"{ok}/6 checkpoint sẵn sàng")
    if ok != 6 or not args.push:
        return
    a_user = accounts.username("A")
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET_SLUG, "id": f"{a_user}/{DATASET_SLUG}", "licenses": [{"name": "CC0-1.0"}]}), encoding="utf-8")
    # Chạy từ trong thư mục: `-p a/b/c` nhiều cấp lỗi trên Windows (ghi nhớ 19/10).
    r = subprocess.run(["kaggle", "datasets", "create", "-p", ".", "-q"], cwd=ds, env=accounts.env("A"),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(accounts.mask((r.stdout + r.stderr).strip())[-500:])


if __name__ == "__main__":
    main()
