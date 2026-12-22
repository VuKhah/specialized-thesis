"""Hình 4.1 khóa luận: sơ đồ quy trình công cụ phiên âm podcast dài (`src/demo/longform.py`). Chỉ tên khâu và tham số
dùng thật; số đo đánh giá nằm ở Bảng 4.2, không in vào hình. Điểm thưởng b đọc từ `grid_iv.json` (biến thể (iv)).

    python scripts/fig_san_pham_quy_trinh.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.bias_title import chosen_b  # noqa: E402

OUT = Path("reports/figures/san_pham/fig_quy_trinh.png")
BLUE, GREEN, GREY, ORANGE = "#dbe8f6", "#dff0d8", "#eeeeee", "#fbe5cc"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, ec="#555", lw=1))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=11, weight="bold")
    ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=9.5, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.3))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]  # cùng phông các hình khác của quyển
    b = f"{chosen_b('iv'):g}".replace(".", ",")
    fig, ax = plt.subplots(figsize=(13, 3.9))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    w, h, y = 2.35, 1.65, 2.15
    xs = [0.1, 2.7, 5.3, 7.9, 10.5]
    box(ax, xs[0], y, w, h, "Audio dài", "podcast dài hàng chục phút\nwav, flac, mp3; đổi về\n16 kHz một kênh", GREY)
    box(ax, xs[1], y, w, h, "Cắt tại chỗ lặng", "khung năng lượng thấp nhất\ntrong cửa sổ 10-15 s\n→ đoạn 10-15 s, đúng\nđộ dài lúc huấn luyện", BLUE)
    box(ax, xs[2], y, w, h, "Encoder 40 ms + CTC", "Conformer PE (mặc định\ntrên CPU), B1 hoặc\nConExtBiMamba, epoch 37\n→ log-xác suất từng đoạn", BLUE)
    box(ax, xs[3], y, w, h, "Beam search + LM", f"từ điển + LM 3-gram\n(mục 3.1.3), thưởng b = {b}\ncho từ ngữ cảnh; mốc\nthời gian, độ tin cậy", BLUE)
    box(ax, xs[4], y, w, h, "Đầu ra", "phụ đề SRT · văn bản\nJSON từng từ\ntrang HTML nghe-đọc\n(bấm từ để nghe)", GREEN)
    for a, c in zip(xs[:-1], xs[1:]):
        arrow(ax, a + w, y + h / 2, c, y + h / 2)
    box(ax, xs[3], 0.15, w, 1.3, "Ngữ cảnh (tùy chọn)", "tiêu đề + mô tả tập;\nbỏ đường dẫn, giữ tên\nriêng và từ tiếng Anh", ORANGE)
    arrow(ax, xs[3] + w / 2, 0.15 + 1.3, xs[3] + w / 2, y)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
