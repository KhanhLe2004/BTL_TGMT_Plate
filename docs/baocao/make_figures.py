"""Tạo toàn bộ hình cho báo cáo 6 mô hình.

Chạy từ thư mục gốc dự án:
    python docs/baocao/make_figures.py

Bộ mô hình:
  Detection: yolov8n_scratch (baseline), yolov8n (COCO), yolov11s (COCO)
  OCR:       crnn_baseline, vietocr_clean (transfer), parseq (transfer)

Script bỏ qua hình nào chưa có dữ liệu (chưa train/đánh giá) và in cảnh báo.
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "baocao" / "hinh"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

BLUE, GREEN, ORANGE, GRAY = "#4C72B0", "#55A868", "#DD8452", "#8C8C8C"

DET_NAMES = {
    "yolov8n_scratch": "YOLOv8n scratch",
    "yolov8n": "YOLOv8n COCO",
    "yolov11s": "YOLOv11s COCO",
}
OCR_NAMES = {
    "crnn": "CRNN baseline",
    "vietocr": "VietOCR 60 epoch",
    "parseq": "PARSeq 60 epoch",
}


def warn(msg: str) -> None:
    print("[skip]", msg)


def load_json(rel: str):
    p = ROOT / rel
    if not p.exists():
        warn(f"thiếu {rel}")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def read_rows_csv(rel: str) -> list[dict]:
    p = ROOT / rel
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_labels(split: str) -> list[tuple[str, str]]:
    path = ROOT / "dataset" / "ocr_dataset" / "labels" / f"{split}.txt"
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rel, text = line.rstrip("\r\n").split("\t")
                out.append((rel, text.strip()))
    return out


def read_image(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def fig_dataset_examples() -> None:
    rows = read_labels("train")
    picks = random.Random(42).sample(rows, 8)
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 3.4))
    for ax, (rel, text) in zip(axes.ravel(), picks):
        img = read_image(ROOT / "dataset" / "ocr_dataset" / rel)
        ax.imshow(img[..., ::-1])
        ax.set_title(text, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "f31_vidu_crop.png")
    plt.close(fig)


def fig_boxes_per_image() -> None:
    base = ROOT / "dataset" / "detection_dataset" / "labels"
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    width = 0.27
    for i, split in enumerate(["train", "val", "test"]):
        files = [p for p in (base / split).glob("*.txt") if p.name != "classes.txt"]
        counts: Counter = Counter()
        for p in files:
            n = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
            counts[min(n, 5)] += 1
        vals = [100 * counts[k] / len(files) for k in range(6)]
        ax.bar(np.arange(6) + (i - 1) * width, vals, width, label=f"{split} (n = {len(files)})")
    ax.set_xticks(range(6))
    ax.set_xticklabels(["0", "1", "2", "3", "4", "≥5"])
    ax.set_xlabel("Số biển số trên một ảnh")
    ax.set_ylabel("Tỉ lệ ảnh (%)")
    ax.legend(frameon=False)
    fig.savefig(OUT / "f32_so_bien_tren_anh.png")
    plt.close(fig)


def fig_ocr_lengths() -> None:
    lengths = list(range(6, 11))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    width = 0.27
    for i, split in enumerate(["train", "val", "test"]):
        texts = [t for _, t in read_labels(split)]
        counts = Counter(len(t) for t in texts)
        vals = [100 * counts.get(k, 0) / len(texts) for k in lengths]
        ax.bar(np.arange(len(lengths)) + (i - 1) * width, vals, width,
               label=f"{split} (n = {len(texts)})")
    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels([str(k) for k in lengths])
    ax.set_xlabel("Số ký tự của nhãn")
    ax.set_ylabel("Tỉ lệ mẫu (%)")
    ax.legend(frameon=False)
    fig.savefig(OUT / "f33_do_dai_nhan.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, face, edge, size=8):
    patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.12",
                           fc=face, ec=edge, lw=1.1)
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=size)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#333333"))


def fig_pipeline() -> None:
    steps = [
        "Ảnh đầu vào\n(ảnh chụp phương tiện)",
        "Phát hiện biển số\nYOLOv8n scratch / YOLOv8n COCO / YOLOv11s",
        "Lọc box: khử trùng lặp (IoU > 0,5)\nvà bỏ box nhỏ",
        "Cắt crop biển số\n(đệm 2 % kích thước box)",
        "Nhận dạng ký tự\nCRNN / VietOCR / PARSeq",
        "Ghép biển 2 dòng, sửa ký tự\ntheo độ tin cậy",
        "Chuẩn hóa định dạng biển VN\nvà xác định loại biển",
        "Kết quả: hộp, chuỗi biển, loại biển,\nđộ tin cậy",
    ]
    fig, ax = plt.subplots(figsize=(6.6, 8.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.2, 12.6)
    ax.axis("off")
    cx, w, h, gap = 5.0, 8.0, 1.0, 1.45
    ys = [11.9 - i * gap for i in range(len(steps))]
    for i, (y, text) in enumerate(zip(ys, steps)):
        if i == len(steps) - 1:
            face, edge = "#D9EAD3", "#38761D"
        elif i in (1, 4):
            face, edge = "#FFF2CC", "#BF9000"
        else:
            face, edge = "#DCEBFA", "#2F5597"
        _box(ax, cx, y, w, h, text, face, edge)
    for i in range(len(steps) - 1):
        _arrow(ax, cx, ys[i] - h / 2 - 0.02, cx, ys[i + 1] + h / 2 + 0.02)
    fig.savefig(OUT / "f41_pipeline.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
def yolo_curve(name: str):
    rows = read_rows_csv(f"results/train_logs/detection/{name}/results.csv")
    if not rows:
        return None
    epochs = [int(r["epoch"]) for r in rows]
    map50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    val_box = [float(r["val/box_loss"]) for r in rows]
    return epochs, map50, val_box


def fig_detection_curves() -> None:
    items = [(key, DET_NAMES[key], color) for key, color in
             [("yolov8n_scratch", GRAY), ("yolov8n", BLUE), ("yolov11s", GREEN)]]
    curves = {}
    for key, label, color in items:
        c = yolo_curve(key)
        if c is None:
            warn(f"thiếu results.csv cho {key}")
            continue
        curves[key] = (label, color, c)
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for key, (label, color, (epochs, map50, val_box)) in curves.items():
        axes[0].plot(epochs, map50, label=label, color=color)
        axes[1].plot(epochs, val_box, label=label, color=color)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("mAP@0.5 (val)")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Box loss (val)")
    axes[1].grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "f51_detection_curves.png")
    plt.close(fig)


def fig_detection_pr() -> None:
    names = [("yolov8n_scratch", "YOLOv8n scratch"),
             ("yolov8n", "YOLOv8n COCO"),
             ("yolov11s", "YOLOv11s COCO")]
    panels = []
    for key, label in names:
        p = ROOT / "results" / "train_logs" / "detection" / key / "BoxPR_curve.png"
        if p.exists():
            panels.append((label, p))
    if not panels:
        warn("thiếu BoxPR_curve.png")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 2.8))
    if len(panels) == 1:
        axes = [axes]
    for ax, (label, p) in zip(axes, panels):
        ax.imshow(plt.imread(p))
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "f52_detection_pr.png")
    plt.close(fig)


def fig_detection_bars() -> None:
    data = load_json("results/evaluation/detection/detection_metrics.json")
    if not data:
        return
    metrics = [("mAP50", "mAP@0.5"), ("mAP75", "mAP@0.75"), ("mAP50_95", "mAP@0.5:0.95"),
               ("precision", "Precision"), ("recall", "Recall")]
    keys = [("yolov8n_scratch", "YOLOv8n scratch", GRAY),
            ("yolov8n", "YOLOv8n COCO", BLUE),
            ("yolov11s", "YOLOv11s COCO", GREEN)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(metrics))
    width = 0.27
    for i, (key, label, color) in enumerate(keys):
        if key not in data:
            continue
        vals = [data[key][m] for m, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                    ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0.5, 1.07)
    ax.set_ylabel("Giá trị")
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=8)
    fig.savefig(OUT / "f53_detection_bars.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------
_EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/\d+ \| loss=([\d.]+) \| val Acc=([\d.]+) CER=([\d.]+)"
)


def parse_epoch_log(rel: str) -> dict[int, tuple[float, float, float]]:
    p = ROOT / rel
    if not p.exists():
        return {}
    out: dict[int, tuple[float, float, float]] = {}
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _EPOCH_RE.search(line)
        if m:
            epoch = int(m.group(1))
            out[epoch] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return out


def parse_tb(rel: str) -> dict[int, tuple[float, float]]:
    """Đọc PARSeq từ TensorBoard: trả {epoch: (accuracy, CER)}."""
    base = ROOT / rel
    if not base.exists():
        return {}
    candidates = [base] if base.name.startswith("version_") else sorted(
        [p for p in base.glob("version_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return {}
    for p in candidates:
        ea = EventAccumulator(str(p))
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        if "val_accuracy" not in tags or "val_NED" not in tags:
            continue
        acc = ea.Scalars("val_accuracy")
        ned = ea.Scalars("val_NED")
        n = min(len(acc), len(ned))
        data = {}
        for i in range(n):
            # Lightning ghi accuracy và NED theo phần trăm (0–100)
            data[i + 1] = (acc[i].value / 100.0, 1.0 - ned[i].value / 100.0)
        if data:
            return data
    return {}


def fig_ocr_curves() -> None:
    crnn = parse_epoch_log("results/train_logs/ocr/crnn_baseline/train.log")
    viet = parse_epoch_log("results/train_logs/ocr/vietocr_60ep/train.log")
    parseq = parse_tb("results/train_logs/ocr/parseq_60ep/lightning_logs")

    series = []
    if crnn:
        series.append(("CRNN baseline", GRAY, {e: (v[1], v[2]) for e, v in crnn.items()}))
    if viet:
        series.append(("VietOCR 60 epoch", BLUE, {e: (v[1], v[2]) for e, v in viet.items()}))
    if parseq:
        series.append(("PARSeq 60 epoch", GREEN, parseq))
    if not series:
        warn("thiếu log OCR")
        return

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for label, color, values in series:
        epochs = sorted(values)
        axes[0].plot(epochs, [100 * values[e][0] for e in epochs], label=label, color=color)
        axes[1].plot(epochs, [100 * values[e][1] for e in epochs], label=label, color=color)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (val, %)")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CER (val, %)")
    axes[1].grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "f54_ocr_curves.png")
    plt.close(fig)


def fig_ocr_bars() -> None:
    data = load_json("results/evaluation/ocr_60ep/ocr_metrics.json")
    if not data:
        return
    keys = [("crnn", "CRNN\nbaseline", GRAY),
            ("vietocr", "VietOCR\n60 epoch", BLUE),
            ("parseq", "PARSeq\n60 epoch", GREEN)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    x = np.arange(len(keys))
    for i, (key, label, color) in enumerate(keys):
        if key not in data:
            continue
        acc = 100 * data[key]["acc_raw"]
        cer = 100 * data[key]["cer_raw"]
        axes[0].bar(x[i], acc, color=color)
        axes[0].text(x[i], acc + 1, f"{acc:.2f}%", ha="center", fontsize=7.5)
        axes[1].bar(x[i], cer, color=color)
        axes[1].text(x[i], cer + 0.5, f"{cer:.2f}%", ha="center", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label for _, label, _ in keys])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([label for _, label, _ in keys])
    axes[0].set_ylabel("Độ chính xác (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("CER (%)")
    axes[1].set_ylim(0, max(30, axes[1].get_ylim()[1]))
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "f55_ocr_bars.png")
    plt.close(fig)


def fig_parseq_layout() -> None:
    p = ROOT / "results" / "evaluation" / "ocr_60ep" / "per_sample_parseq.csv"
    if not p.exists():
        warn("thiếu per_sample_parseq.csv")
        return
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    order = [
        ("wide", "Biển 1 dòng\n(w/h ≥ 1,5)"),
        ("car2row", "Ô tô 2 dòng\n(1,3 ≤ w/h < 1,5)"),
        ("motoMid", "Xe máy cũ\n(1,16 ≤ w/h < 1,3)"),
        ("tall", "Dạng cao\n(w/h < 0,85)"),
        ("carA", "Dải nhập nhằng\n(0,85 ≤ w/h < 1,16)"),
    ]
    total = Counter(r["shape"] for r in rows)
    ok = Counter(r["shape"] for r in rows if r["correct_raw"] == "1")
    accs = [100 * ok[k] / total[k] for k, _ in order]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bars = ax.bar([label for _, label in order], accs, color=BLUE, width=0.6)
    for b, (k, _), a in zip(bars, order, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 1, f"{a:.1f}%\n({ok[k]}/{total[k]})",
                ha="center", fontsize=7.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Độ chính xác (%)")
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(OUT / "f56_parseq_layout.png")
    plt.close(fig)


def fig_parseq_examples() -> None:
    p = ROOT / "results" / "evaluation" / "ocr_60ep" / "per_sample_parseq.csv"
    if not p.exists():
        warn("thiếu per_sample_parseq.csv")
        return
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    correct = sorted((r for r in rows if r["correct_raw"] == "1"),
                     key=lambda r: float(r["confidence"]))[:4]
    wrong = sorted((r for r in rows if r["correct_raw"] == "0"),
                   key=lambda r: -float(r["confidence"]))[:4]
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 3.9))
    for row_idx, (group, is_ok) in enumerate([(correct, True), (wrong, False)]):
        for col, r in enumerate(group):
            img = read_image(ROOT / r["image"].replace("\\", "/"))
            ax = axes[row_idx, col]
            ax.imshow(img[..., ::-1])
            ax.axis("off")
            color = "#38761D" if is_ok else "#C00000"
            ax.set_title(f"GT: {r['target']}\nDự đoán: {r['pred_raw']} ({float(r['confidence']):.2f})",
                         fontsize=7.5, color=color)
    fig.text(0.005, 0.73, "Đúng", rotation=90, va="center", fontsize=9, color="#38761D")
    fig.text(0.005, 0.27, "Sai", rotation=90, va="center", fontsize=9, color="#C00000")
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    fig.savefig(OUT / "f57_parseq_examples.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def fig_benchmark() -> None:
    bench = load_json("results/evaluation/benchmark/benchmark.json")
    if not bench:
        return
    combos = [c for c in bench.get("combinations", []) if c["detector"] in DET_NAMES]
    combos.sort(key=lambda c: c["mean_ms"])
    labels = [f"{DET_NAMES[c['detector']]} + {OCR_NAMES[c['ocr']]}" for c in combos]
    values = [c["mean_ms"] for c in combos]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.barh(labels, values, color=GREEN)
    for b, v in zip(bars, values):
        ax.text(v + 20, b.get_y() + b.get_height() / 2, f"{v:.0f} ms", va="center", fontsize=7.5)
    ax.set_xlabel("Thời gian trung bình (ms / ảnh)")
    ax.set_xlim(0, max(values) * 1.15)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(OUT / "f58_benchmark.png")
    plt.close(fig)


def main() -> None:
    fig_dataset_examples()
    fig_boxes_per_image()
    fig_ocr_lengths()
    fig_pipeline()
    fig_detection_curves()
    fig_detection_pr()
    fig_detection_bars()
    fig_ocr_curves()
    fig_ocr_bars()
    fig_parseq_layout()
    fig_parseq_examples()
    fig_benchmark()
    # Hình kiến trúc 2-1..2-5 (script riêng, cùng thư mục).
    from make_architecture_figures import main as make_arch
    from make_char_confusion import main as make_char_confusion
    from make_learning_curves import main as make_learning

    make_arch()
    make_learning()
    make_char_confusion()
    print("Done:", OUT)


if __name__ == "__main__":
    main()
