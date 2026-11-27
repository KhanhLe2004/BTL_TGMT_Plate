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
def _detector_figure(top_boxes, neck_p3, fpn_p4, neck_p4, neck_p5,
                     head_shapes, params, filename, backbone_label):
    """Sơ đồ detector với đúng nhánh PAN-FPN: FPN P4, Neck P3/P4/P5."""
    fig, ax = new_fig(7.5, 5.2, 25.0, 12.4, -0.4)
    y_top, y_neck, y_neck4, y_head = 10.8, 7.2, 4.5, 2.2
    w, h = 2.45, 1.65
    wn, hn = 2.65, 1.9
    xs = [1.5, 4.4, 7.3, 10.2, 13.1, 16.0]

    for i, (x, item) in enumerate(zip(xs, top_boxes)):
        title, shape, colors, ts = item
        box(ax, x, y_top, w, h, title, shape, colors,
            title_size=ts, dashed=(i == 0))

    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w / 2, y_top, b - w / 2, y_top)
        ax.text((a + b) / 2, y_top + 0.52, "s2", ha="center", va="bottom",
                fontsize=6.0, color="#666666")

    group(ax, 3.15, 9.95, 14.25, 1.95, backbone_label)

    box(ax, xs[3], y_neck, wn, hn, *neck_p3, title_size=6.8)
    box(ax, xs[4], y_neck, wn, hn, *fpn_p4, title_size=6.8)
    box(ax, xs[5], y_neck, wn, hn, *neck_p5, title_size=6.8)
    box(ax, xs[4], y_neck4, wn, hn, *neck_p4, title_size=6.8)

    # Backbone -> neck.
    for x in (xs[3], xs[4], xs[5]):
        arrow(ax, x, y_top - h / 2, x, y_neck + hn / 2)
    # P5 còn đi vào FPN P4 (upsample).
    arrow(ax, xs[5] - wn / 2 - 0.02, y_top - h / 2,
          xs[4] + wn / 2 * 0.85, y_neck + hn / 2, rad=-0.18)

    # Top-down: FPN P4 -> Neck P3.
    arrow(ax, xs[4] - wn / 2, y_neck, xs[3] + wn / 2, y_neck)
    # Bottom-up: Neck P3 -> Neck P4 -> Neck P5.
    arrow(ax, xs[3] + wn / 2 * 0.65, y_neck - hn / 2,
          xs[4] - wn / 2 * 0.65, y_neck4 + hn / 2, rad=-0.15)
    arrow(ax, xs[4], y_neck - hn / 2, xs[4], y_neck4 + hn / 2)
    arrow(ax, xs[4] + wn / 2 * 0.65, y_neck4 + hn / 2,
          xs[5] - wn / 2 * 0.65, y_neck - hn / 2, rad=-0.15)

    # Vẽ nhóm sau các mũi tên để nhãn che phần dây đi qua.
    group(ax, xs[3] - wn / 2 - 0.2, 3.5, 8.75, 4.65, "Neck PAN-FPN")

    head_titles = ["Head P3\nDecoupled", "Head P4\nDecoupled", "Head P5\nDecoupled"]
    for x, title, shape in zip(xs[3:], head_titles, head_shapes):
        box(ax, x, y_head, w, h, title, shape, C_RED)
    for x in (xs[3], xs[5]):
        arrow(ax, x, y_neck - hn / 2, x, y_head + h / 2)
    arrow(ax, xs[4], y_neck4 - hn / 2, xs[4], y_head + h / 2)

    # Output sau decode: 5×8400 cho 1 lớp (4 tọa độ + 1 lớp).
    out_y, out_w, out_h = 0.55, 4.2, 1.1
    box(ax, xs[4], out_y, out_w, out_h, "Detect output\n5×8400",
        "4 tọa độ + 1 lớp", C_GREEN)
    for x in xs[3:]:
        arrow(ax, x, y_head - h / 2,
              xs[4] + (x - xs[4]) * 0.25, out_y + out_h / 2)

    ax.text(24.8, 12.15, params, ha="right", va="center", fontsize=7.2,
            color="#333333", fontweight="semibold")
    save(fig, filename)


def fig_yolov8n():
    _detector_figure(
        top_boxes=[
            ("Input\n640×640", "3×640×640", C_INPUT, 7.2),
            ("P1 · Conv s2\n16 kênh", "16×320×320", C_BLUE, 7.2),
            ("P2 · C2f\n32 kênh", "32×160×160", C_BLUE, 7.2),
            ("P3 · C2f\n64 kênh", "64×80×80", C_TEAL, 7.2),
            ("P4 · C2f\n128 kênh", "128×40×40", C_TEAL, 7.2),
            ("P5 · C2f\n+ SPPF", "256×20×20", C_TEAL, 7.2),
        ],
        neck_p3=("Neck P3\nUpsample", "64×80×80", C_ORANGE),
        fpn_p4=("FPN P4\nUpsample P5", "128×40×40", C_YELLOW),
        neck_p4=("Neck P4\nConv s2", "128×40×40", C_ORANGE),
        neck_p5=("Neck P5\nConv s2", "256×20×20", C_ORANGE),
        head_shapes=["65×80×80", "65×40×40", "65×20×20"],
        params="3,16 M tham số  ·  8,7 GFLOPs @ 640",
        filename="f21_yolov8n_arch.png",
        backbone_label="Backbone CSPDarknet",
    )


def fig_yolov11s():
    _detector_figure(
        top_boxes=[
            ("Input\n640×640", "3×640×640", C_INPUT, 7.2),
            ("P1 · Conv s2\n32 kênh", "32×320×320", C_GREEN, 7.2),
            ("P2 · C3k2\n128 kênh", "128×160×160", C_GREEN, 7.2),
            ("P3 · C3k2\n256 kênh", "256×80×80", C_TEAL, 7.2),
            ("P4 · C3k2\n256 kênh", "256×40×40", C_TEAL, 7.2),
            ("P5 · C3k2\nSPPF+C2PSA", "512×20×20", C_PURPLE, 6.6),
        ],
        neck_p3=("Neck P3\nUpsample", "128×80×80", C_ORANGE),
        fpn_p4=("FPN P4\nUpsample P5", "256×40×40", C_YELLOW),
        neck_p4=("Neck P4\nConv s2", "256×40×40", C_ORANGE),
        neck_p5=("Neck P5\nConv s2", "512×20×20", C_ORANGE),
        head_shapes=["65×80×80", "65×40×40", "65×20×20"],
        params="9,43 M tham số  ·  21,4 GFLOPs @ 640  ·  width 0,50",
        filename="f22_yolov11s_arch.png",
        backbone_label="Backbone CSPDarknet + C2PSA",
    )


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
    box(ax, xs2[0], y2, w, h, "Sequence\n+ BatchNorm1d", "32×512", C_GREEN)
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
    box(ax, xs[8], y, w, h, "Decoder ×6\n+ Linear", "seq×256 → 36", C_PURPLE)

    for a, b in zip(xs, xs[1:]):
        arrow(ax, a + w / 2, y, b - w / 2, y)

    group(ax, 2.85, 4.85, 13.9, 2.9, "VGG19-BN backbone  ·  BN + ReLU + AvgPool")
    group(ax, 19.55, 4.85, 7.0, 2.9, "Transformer  ·  d=256, FFN 2048")

    ax.text(25.8, 3.2, "37,5 M tham số  ·  pretrained tiếng Việt",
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
    box(ax, xs[5], y1, w, h, "Output\nrefine 1, max 25", "chuỗi ký tự", C_GREEN,
        title_size=6.4)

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
