"""Sinh dữ liệu tĩnh cho bản web (`web_demo/site/data/`): bảng token, thông tin 3 checkpoint, số clean-test.

    python web_demo/build_site_data.py

Mọi con số trên trang đọc từ tệp kết quả của repo, không gõ tay: WER clean-test từ lần chấm chung
`reports/results/clean_test_scored_2026-10-16_chung/results.json`; tham số, epoch, WER val từ chính checkpoint.
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web_demo.export_onnx import CKPT_DIR, MODELS, load  # noqa: E402

OUT = ROOT / "web_demo" / "site" / "data"
SCORED = ROOT / "reports/results/clean_test_scored_2026-10-16_chung/results.json"
LABELS = {"b1_mamba": "B1 Mamba hai chiều", "conextbimamba": "ConExtBiMamba", "conformer_relpe": "Conformer PE tương đối"}
SCORE_KEYS = {"b1_mamba": "v2a_mamba", "conextbimamba": "v2a_conextbimamba", "conformer_relpe": "v2a_conformer_relpos"}


def tokens() -> list[str]:
    """Chỉ số 0 = blank của CTC; mảnh SentencePiece dịch lên 1 (`BPETokenizer.encode`)."""
    pieces = [line.split("\t")[0] for line in (ROOT / "configs/tokenizer.vocab").read_text(encoding="utf-8").splitlines()]
    return ["<blank>"] + pieces


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    tok = tokens()
    (OUT / "tokens.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
    scored = json.loads(SCORED.read_text(encoding="utf-8"))["systems"]
    models = []
    for name, (cfg_path, ckpt) in MODELS.items():
        cfg = yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))
        state = torch.load(CKPT_DIR / ckpt, map_location="cpu")
        model = load(name, "sequential")
        onnx = ROOT / "web_demo/site/models" / f"{name}.onnx"
        key = SCORE_KEYS[name]
        models.append({
            "id": name, "label": LABELS[name], "encoder": cfg["encoder"]["type"], "checkpoint": ckpt,
            "epoch": state.get("epoch"), "seed": cfg["training"]["seed"],
            "encoder_params": sum(p.numel() for p in model.encoder.parameters()),
            "total_params": sum(p.numel() for p in model.parameters()),
            "wer_val": state.get("wer_val"), "wer_val_unseen": state.get("wer_val_unseen"),
            "clean_test_greedy": scored[f"{key}_greedy"]["wer"], "clean_test_lm": scored[f"{key}_lm"]["wer"],
            "sha256": hashlib.sha256((CKPT_DIR / ckpt).read_bytes()).hexdigest(),
            "onnx_bytes": onnx.stat().st_size if onnx.exists() else None,
        })
        print(name, models[-1]["encoder_params"], models[-1]["clean_test_greedy"], models[-1]["clean_test_lm"])
    info = {
        "models": models,
        "reference": {"pseudo_label": scored["pseudo_label"]["wer"], "parakeet_ft": scored["v2a10_parakeet_ft"]["wer"],
                      "phowhisper": scored["raw_phowhisper"]["wer"]},
        "vocab_size": len(tok),
    }
    (OUT / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
