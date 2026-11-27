"""Vẽ các hình kiến trúc tổng quan cho báo cáo.

Chạy từ thư mục gốc dự án:
    python docs/baocao/make_architecture_figures.py

Tạo 5 hình trong docs/baocao/hinh/:
    f21_yolov8n_arch.png
    f22_yolov11s_arch.png
    f23_crnn_arch.png
    f24_vietocr_arch.png
    f25_parseq_arch.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "baocao" / "hinh"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# Bảng màu pastel, đồng bộ với các hình kết quả trong báo cáo.
C_INPUT = ("#F2F2F2", "#7F7F7F")
C_BLUE = ("#DCEBFA", "#2F5597")
C_TEAL = ("#D9EAF7", "#2A6F8E")
C_GREEN = ("#E2F0D9", "#38761D")
C_ORANGE = ("#FCE4D6", "#C55A11")
C_YELLOW = ("#FFF2CC", "#BF9000")
C_RED = ("#F4CCCC", "#990000")
C_PURPLE = ("#E4DFEC", "#5B2C6F")
C_GRAY = "#7F7F7F"


def box(ax, x, y, w, h, title, shape, colors, title_size=7.2, shape_size=6.5,
        dashed=False):
    """Vẽ một khối với tên tầng và kích thước tensor."""
    fc, ec = colors
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        fc=fc, ec=ec, lw=1.0,
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(patch)
    ax.text(x, y + 0.14, title, ha="center", va="center",
            fontsize=title_size, fontweight="semibold", linespacing=1.05)
    ax.text(x, y - h / 2 + 0.23, shape, ha="center", va="center",
            fontsize=shape_size, color="#444444")


def arrow(ax, x0, y0, x1, y1, rad=0.0, lw=1.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=lw, color="#333333",
                        shrinkA=1.5, shrinkB=1.5,
                        connectionstyle=f"arc3,rad={rad}"),
    )


def group(ax, x, y, w, h, label, color=C_GRAY):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        fc="none", ec=color, lw=0.9, linestyle=(0, (4, 2)),
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h + 0.10, label, ha="center", va="bottom",
            fontsize=7.0, color=color,
            bbox=dict(fc="white", ec="none", pad=0.15))


def new_fig(w, h, xmax, ymax, ymin=0.0):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
def fig_yolov8n():
    fig, ax = new_fig(7.5, 4.2, 25.0, 11.6, 0.3)
    y_top, y_mid, y_bot = 10.1, 6.3, 2.5
    w, h = 2.45, 1.65
    xs = [1.5, 4.4, 7.3, 10.2, 13.1, 16.0]

    box(ax, xs[0], y_top, w, h, "Input\n640×640", "3×640×640", C_INPUT, dashed=True)
    box(ax, xs[1], y_top, w, h, "P1 · Conv s2\n16 kênh", "16×320×320", C_BLUE)
    box(ax, xs[2], y_top, w, h, "P2 · C2f\n32 kênh", "32×160×160", C_BLUE)
    box(ax, xs[3], y_top, w, h, "P3 · C2f\n64 kênh", "64×80×80", C_TEAL)
    box(ax, xs[4], y_top, w, h, "P4 · C2f\n128 kênh", "128×40×40", C_TEAL)
    box(ax, xs[5], y_top, w, h, "P5 · C2f\n+ SPPF", "256×20×20", C_TEAL)

    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w / 2, y_top, b - w / 2, y_top)
        ax.text((a + b) / 2, y_top + 0.52, "s2", ha="center", va="bottom",
                fontsize=6.0, color="#666666")

    group(ax, 3.15, 9.15, 14.25, 2.05, "Backbone CSPDarknet")

    box(ax, xs[3], y_mid, w, 1.75, "Neck P3\nUpsample", "64×80×80", C_ORANGE)
    box(ax, xs[4], y_mid, w, 1.75, "Neck P4\nUpsample", "128×40×40", C_ORANGE)
    box(ax, xs[5], y_mid, w, 1.75, "Neck P5\nConv s2", "256×20×20", C_ORANGE)

    for x in xs[3:]:
        arrow(ax, x, y_top - h / 2, x, y_mid + 0.88)

    group(ax, xs[3] - w / 2 - 0.25, 4.95, 8.2, 2.65, "Neck PAN-FPN")

    box(ax, xs[3], y_bot, w, h, "Head P3\nDecoupled", "65×80×80", C_RED)
    box(ax, xs[4], y_bot, w, h, "Head P4\nDecoupled", "65×40×40", C_RED)
    box(ax, xs[5], y_bot, w, h, "Head P5\nDecoupled", "65×20×20", C_RED)
    for x in xs[3:]:
        arrow(ax, x, y_mid - 0.88, x, y_bot + 0.83)

    ax.text(9.0, 1.0, "Head: decoupled anchor-free · DFL reg_max = 16",
            ha="left", va="center", fontsize=6.8, color="#333333")

    ax.text(24.8, 0.6, "3,16 M tham số  ·  8,7 GFLOPs @ 640",
            ha="right", va="center", fontsize=7.2, color="#333333",
            fontweight="semibold")
    save(fig, "f21_yolov8n_arch.png")


def fig_yolov11s():
    fig, ax = new_fig(7.5, 4.2, 25.0, 11.6, 0.3)
    y_top, y_mid, y_bot = 10.1, 6.3, 2.5
    w, h = 2.45, 1.65
    xs = [1.5, 4.4, 7.3, 10.2, 13.1, 16.0]

    box(ax, xs[0], y_top, w, h, "Input\n640×640", "3×640×640", C_INPUT, dashed=True)
    box(ax, xs[1], y_top, w, h, "P1 · Conv s2\n32 kênh", "32×320×320", C_GREEN)
    box(ax, xs[2], y_top, w, h, "P2 · C3k2\n64 kênh", "64×160×160", C_GREEN)
    box(ax, xs[3], y_top, w, h, "P3 · C3k2\n128 kênh", "128×80×80", C_TEAL)
    box(ax, xs[4], y_top, w, h, "P4 · C3k2\n256 kênh", "256×40×40", C_TEAL)
    box(ax, xs[5], y_top, w, h, "P5 · C3k2\nSPPF+C2PSA", "512×20×20", C_PURPLE,
        title_size=6.6)

    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w / 2, y_top, b - w / 2, y_top)
        ax.text((a + b) / 2, y_top + 0.52, "s2", ha="center", va="bottom",
                fontsize=6.0, color="#666666")

    group(ax, 3.15, 9.15, 14.25, 2.05, "Backbone CSPDarknet + C2PSA")

    box(ax, xs[3], y_mid, w, 1.75, "Neck P3\nUpsample", "128×80×80", C_ORANGE)
    box(ax, xs[4], y_mid, w, 1.75, "Neck P4\nUpsample", "256×40×40", C_ORANGE)
    box(ax, xs[5], y_mid, w, 1.75, "Neck P5\nConv s2", "512×20×20", C_ORANGE)

    for x in xs[3:]:
        arrow(ax, x, y_top - h / 2, x, y_mid + 0.88)

    group(ax, xs[3] - w / 2 - 0.25, 4.95, 8.2, 2.65, "Neck PAN-FPN")

    box(ax, xs[3], y_bot, w, h, "Head P3\nDecoupled", "65×80×80", C_RED)
    box(ax, xs[4], y_bot, w, h, "Head P4\nDecoupled", "65×40×40", C_RED)
    box(ax, xs[5], y_bot, w, h, "Head P5\nDecoupled", "65×20×20", C_RED)
    for x in xs[3:]:
        arrow(ax, x, y_mid - 0.88, x, y_bot + 0.83)

    ax.text(9.0, 1.0, "Head: decoupled anchor-free · DFL reg_max = 16",
            ha="left", va="center", fontsize=6.8, color="#333333")

    ax.text(24.8, 0.6, "9,43 M tham số  ·  21,4 GFLOPs @ 640  ·  width 0,50",
            ha="right", va="center", fontsize=7.2, color="#333333",
            fontweight="semibold")
    save(fig, "f22_yolov11s_arch.png")


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------
def fig_crnn():
    fig, ax = new_fig(7.5, 3.7, 24.5, 8.65, 0.3)
    y1, y2 = 7.2, 3.2
    w, h = 3.35, 2.05
    xs1 = [1.9, 5.9, 9.9, 13.9, 17.9, 21.9]

    box(ax, xs1[0], y1, w, h, "Input\nảnh xám", "1×32×128", C_INPUT, dashed=True)
    box(ax, xs1[1], y1, w, h, "Conv1\n64 kênh", "64×16×64", C_BLUE)
    box(ax, xs1[2], y1, w, h, "Conv2\n128 kênh", "128×8×32", C_BLUE)
    box(ax, xs1[3], y1, w, h, "Conv3–4\n256 kênh", "256×4×32", C_BLUE)
    box(ax, xs1[4], y1, w, h, "Conv5–6\n512 kênh", "512×2×32", C_TEAL)
    box(ax, xs1[5], y1, w, h, "Conv7\n512 kênh", "512×1×32", C_TEAL)

    for a, b in zip(xs1, xs1[1:]):
        arrow(ax, a + w / 2, y1, b - w / 2, y1)

    group(ax, 4.0, 6.05, 19.55, 2.35, "CNN tự build  ·  MaxPool giảm chiều cao")

    xs2 = [14.0, 18.0, 22.0]
    box(ax, xs2[0], y2, w, h, "Sequence\n32 vị trí", "32×512", C_GREEN)
    box(ax, xs2[1], y2, w, h, "BiLSTM 2 lớp\nhidden 256×2", "32×512", C_GREEN)
    box(ax, xs2[2], y2, w, h, "FC + CTC\n33 lớp", "chuỗi ≤32", C_RED)

    # Conv7 -> Sequence (đi xuống), rồi Sequence -> BiLSTM -> FC.
    arrow(ax, xs1[5], y1 - h / 2, xs2[0], y2 + h / 2, rad=-0.12)
    arrow(ax, xs2[0] + w / 2, y2, xs2[1] - w / 2, y2)
    arrow(ax, xs2[1] + w / 2, y2, xs2[2] - w / 2, y2)

    group(ax, 12.15, 2.05, 13.2, 2.35, "BiLSTM + CTC  ·  blank = 0")

    ax.text(24.2, 0.6, "10,03 M tham số  ·  không pretrained",
            ha="right", va="center", fontsize=7.2, color="#333333",
            fontweight="semibold")
    save(fig, "f23_crnn_arch.png")


def fig_vietocr():
    fig, ax = new_fig(7.5, 3.5, 26.0, 7.95, 3.0)
    y = 6.4
    w, h = 2.45, 2.15
    xs = [1.4, 4.2, 7.0, 9.8, 12.6, 15.4, 18.2, 21.0, 23.8]

    box(ax, xs[0], y, w, h, "Input\nảnh RGB", "3×32×128", C_INPUT, dashed=True)
    box(ax, xs[1], y, w, h, "VGG block 1\n2×Conv 64", "64×16×64", C_BLUE)
    box(ax, xs[2], y, w, h, "VGG block 2\n2×Conv 128", "128×8×32", C_BLUE)
    box(ax, xs[3], y, w, h, "VGG block 3\n4×Conv 256", "256×4×32", C_TEAL)
    box(ax, xs[4], y, w, h, "VGG block 4\n4×Conv 512", "512×2×32", C_TEAL)
    box(ax, xs[5], y, w, h, "VGG block 5\n4×Conv 512", "512×2×32", C_TEAL)
    box(ax, xs[6], y, w, h, "1×1 Conv\n512→256", "64×256", C_GREEN)
    box(ax, xs[7], y, w, h, "Encoder ×6\n8 head", "64×256", C_ORANGE)
    box(ax, xs[8], y, w, h, "Decoder ×6\n+ Linear", "chuỗi ký tự", C_PURPLE)

    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w / 2, y, b - w / 2, y)

    group(ax, 2.85, 4.85, 13.9, 2.9, "VGG19-BN backbone  ·  BN + ReLU")
    group(ax, 19.55, 4.85, 7.0, 2.9, "Transformer  ·  d=256, FFN 2048")

    ax.text(25.8, 3.2, "37,8 M tham số  ·  pretrained tiếng Việt",
            ha="right", va="center", fontsize=7.2, color="#333333",
            fontweight="semibold")
    save(fig, "f24_vietocr_arch.png")


def fig_parseq():
    fig, ax = new_fig(7.5, 3.9, 24.0, 9.35, 1.8)
    y1, y2 = 7.4, 3.4
    w, h = 2.85, 2.15
    xs = [1.7, 5.2, 9.0, 13.2, 17.2, 21.2]

    box(ax, xs[0], y1, w, h, "Input\nảnh RGB", "3×32×128", C_INPUT, dashed=True)
    box(ax, xs[1], y1, w, h, "Patch 4×8\n384 chiều", "128 token×384", C_BLUE)
    box(ax, xs[2], y1, w, h, "ViT encoder\n12 block", "128×384", C_TEAL)
    box(ax, xs[3], y1, w, h, "Decoder ×1\n12 head", "seq×384", C_ORANGE)
    box(ax, xs[4], y1, w, h, "Head\nLinear 384→33", "33 lớp", C_RED)
    box(ax, xs[5], y1, w, h, "Output\nrefine 1", "chuỗi ký tự", C_GREEN)

    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w / 2, y1, b - w / 2, y1)

    # Text embedding đi vào decoder (tự hồi quy / teacher forcing).
    box(ax, xs[3], y2, 3.2, 1.55, "Text embedding\n35 token", "35×384", C_PURPLE)
    arrow(ax, xs[3], y2 + 0.78, xs[3], y1 - h / 2, rad=0.0)
    ax.text(xs[3] + 1.65, (y1 + y2) / 2, "cross-attention", fontsize=6.2,
            color="#666666", ha="left", va="center")

    group(ax, 7.45, 6.05, 3.25, 3.0, "ViT encoder · 6 head")
    group(ax, 11.6, 2.25, 4.0, 6.8, "Transformer decoder")

    ax.text(23.8, 2.0, "23,8 M tham số  ·  pretrained scene text",
            ha="right", va="center", fontsize=7.2, color="#333333",
            fontweight="semibold")
    save(fig, "f25_parseq_arch.png")


def main() -> None:
    fig_yolov8n()
    fig_yolov11s()
    fig_crnn()
    fig_vietocr()
    fig_parseq()


if __name__ == "__main__":
    main()
