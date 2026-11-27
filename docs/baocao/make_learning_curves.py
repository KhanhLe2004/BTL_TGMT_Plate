"""Vẽ đường cong huấn luyện chi tiết cho từng mô hình.

Tạo f59..f64 trong docs/baocao/hinh:
  - 3 detector: total train/val loss + val mAP@0.5 + val mAP@0.5:0.95
  - CRNN/VietOCR: train loss + val accuracy + val CER
  - PARSeq: train/val loss + val accuracy + val CER

Lưu ý dữ liệu log:
  - Detector không log train mAP.
  - CRNN/VietOCR không log val loss và train accuracy.
  - PARSeq không log train accuracy.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/\d+ \| loss=([\d.]+) \| val Acc=([\d.]+) CER=([\d.]+)"
)


def _save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


def _read_detection(name: str):
    p = ROOT / "results" / "train_logs" / "detection" / name / "results.csv"
    if not p.exists():
        print("missing", p)
        return None
    rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [
        float(r["train/box_loss"]) + float(r["train/cls_loss"]) + float(r["train/dfl_loss"])
        for r in rows
    ]
    val_loss = [
        float(r["val/box_loss"]) + float(r["val/cls_loss"]) + float(r["val/dfl_loss"])
        for r in rows
    ]
    map50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    map5095 = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    return epochs, train_loss, val_loss, map50, map5095


def fig_detector(label: str, folder: str, filename: str) -> None:
    data = _read_detection(folder)
    if data is None:
        return
    epochs, train_loss, val_loss, map50, map5095 = data
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    axes[0].plot(epochs, train_loss, color=BLUE, label="Train")
    axes[0].plot(epochs, val_loss, color=ORANGE, label="Val")
    axes[0].set_title("Tổng loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].plot(epochs, map50, color=GREEN)
    axes[1].set_title("mAP@0,5 (val)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.0)
    axes[2].plot(epochs, map5095, color=GREEN)
    axes[2].set_title("mAP@0,5:0,95 (val)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1.0)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(label, fontsize=9, fontweight="bold")
    fig.tight_layout()
    _save(fig, filename)


def parse_ocr_log(path: Path):
    if not path.exists():
        print("missing", path)
        return None
    epochs, loss, acc, cer = [], [], [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = EPOCH_RE.search(line)
        if m:
            epochs.append(int(m.group(1)))
            loss.append(float(m.group(2)))
            acc.append(float(m.group(3)))
            cer.append(float(m.group(4)))
    return epochs, loss, acc, cer


def fig_ocr_log(label: str, log_path: Path, filename: str) -> None:
    data = parse_ocr_log(log_path)
    if data is None:
        return
    epochs, loss, acc, cer = data
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    axes[0].plot(epochs, loss, color=BLUE)
    axes[0].set_title("Train loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].plot(epochs, [100 * x for x in acc], color=GREEN)
    axes[1].set_title("Val accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[2].plot(epochs, [100 * x for x in cer], color=ORANGE)
    axes[2].set_title("Val CER")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("CER (%)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(label, fontsize=9, fontweight="bold")
    fig.tight_layout()
    _save(fig, filename)


def fig_parseq():
    base = ROOT / "results" / "train_logs" / "ocr" / "parseq_60ep" / "lightning_logs" / "version_0"
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as exc:
        print("missing tensorboard", exc)
        return
    ea = EventAccumulator(str(base))
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not {"loss", "val_loss", "val_accuracy", "val_NED"} <= set(tags):
        print("missing PARSeq tags", tags)
        return
    train_steps = ea.Scalars("loss")
    val_steps = ea.Scalars("val_loss")
    acc = ea.Scalars("val_accuracy")
    ned = ea.Scalars("val_NED")
    n = min(len(val_steps), len(acc), len(ned))

    # Gom train loss theo từng epoch, dùng mốc step của val_loss.
    train_per_epoch = []
    prev = 0
    for i in range(n):
        end = val_steps[i].step
        vals = [s.value for s in train_steps if prev < s.step <= end]
        train_per_epoch.append(sum(vals) / len(vals) if vals else float("nan"))
        prev = end

    epochs = list(range(1, n + 1))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    axes[0].plot(epochs, train_per_epoch, color=BLUE, label="Train")
    axes[0].plot(epochs, [s.value for s in val_steps[:n]], color=ORANGE, label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].plot(epochs, [s.value for s in acc[:n]], color=GREEN)
    axes[1].set_title("Val accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[2].plot(epochs, [100 - s.value for s in ned[:n]], color=ORANGE)
    axes[2].set_title("Val CER")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("CER (%)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("PARSeq 60 epoch", fontsize=9, fontweight="bold")
    fig.tight_layout()
    _save(fig, "f64_learning_parseq.png")


def main() -> None:
    fig_detector("YOLOv8n scratch", "yolov8n_scratch", "f59_learning_yolov8n_scratch.png")
    fig_detector("YOLOv8n COCO", "yolov8n", "f60_learning_yolov8n_coco.png")
    fig_detector("YOLOv11s COCO", "yolov11s", "f61_learning_yolov11s.png")
    fig_ocr_log(
        "CRNN baseline",
        ROOT / "results" / "train_logs" / "ocr" / "crnn_baseline" / "train.log",
        "f62_learning_crnn.png",
    )
    fig_ocr_log(
        "VietOCR 60 epoch",
        ROOT / "results" / "train_logs" / "ocr" / "vietocr_60ep" / "train.log",
        "f63_learning_vietocr.png",
    )
    fig_parseq()


if __name__ == "__main__":
    main()
