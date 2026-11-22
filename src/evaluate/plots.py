"""Sinh toàn bộ biểu đồ so sánh từ các file JSON đánh giá → results/evaluation/.

Chạy:  python -m src.evaluate.plots
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.common import PROJECT_ROOT, ensure_dir
from src.utils.logger import get_logger

log = get_logger(__name__)

DET_JSON = PROJECT_ROOT / "results" / "evaluation" / "detection" / "detection_metrics.json"
OCR_JSON = PROJECT_ROOT / "results" / "evaluation" / "ocr" / "ocr_metrics.json"
BENCH_JSON = PROJECT_ROOT / "results" / "evaluation" / "benchmark" / "benchmark.json"
OUT_DIR = ensure_dir(PROJECT_ROOT / "results" / "evaluation")

COLORS = ["#4C72B0", "#55A868", "#C44E52"]


def _load(path: Path) -> dict:
    if not path.exists():
        log.warning("Chưa có %s — chạy script đánh giá tương ứng trước", path)
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_detection(data: dict) -> None:
    if not data:
        return
    models = list(data.keys())
    map50 = [data[m]["mAP50"] for m in models]
    map75 = [data[m]["mAP75"] for m in models]
    prec = [data[m]["precision"] for m in models]
    rec = [data[m]["recall"] for m in models]
    fps = [data[m]["fps"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(models))
    w = 0.38
    axes[0].bar(x - w / 2, map50, w, label="mAP@0.5", color="#4C72B0")
    axes[0].bar(x + w / 2, map75, w, label="mAP@0.75", color="#DD8452")
    axes[0].set_xticks(x, models)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("mAP các mô hình Detection (test set)")
    axes[0].legend()
    for i, v in enumerate(map50):
        axes[0].text(i - w / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    for i, v in enumerate(map75):
        axes[0].text(i + w / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

    w2 = 0.2
    axes[1].bar(x - 1.5 * w2, prec, w2, label="Precision", color="#55A868")
    axes[1].bar(x - 0.5 * w2, rec, w2, label="Recall", color="#4C72B0")
    axes[1].bar(x + 0.5 * w2, fps, w2, label="FPS", color="#C44E52")
    axes[1].set_xticks(x, models)
    axes[1].set_title("Precision / Recall / FPS")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("So sánh 3 mô hình Detection", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "detection" / "detection_comparison.png", dpi=150)
    plt.close(fig)
    log.info("→ %s", OUT_DIR / "detection" / "detection_comparison.png")


def plot_ocr(data: dict) -> None:
    if not data:
        return
    models = list(data.keys())
    cer_raw = [data[m]["cer_raw"] for m in models]
    cer_post = [data[m]["cer_post"] for m in models]
    acc_raw = [data[m]["acc_raw"] for m in models]
    acc_post = [data[m]["acc_post"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(models))
    w = 0.38
    axes[0].bar(x - w / 2, cer_raw, w, label="CER thô (raw)", color="#C44E52")
    axes[0].bar(x + w / 2, cer_post, w, label="CER sau post-process", color="#55A868")
    axes[0].set_xticks(x, models)
    axes[0].set_title("Character Error Rate (thấp = tốt)")
    axes[0].legend()
    for i, (r, p) in enumerate(zip(cer_raw, cer_post)):
        axes[0].text(i - w / 2, r + 0.005, f"{r:.3f}", ha="center", fontsize=9)
        axes[0].text(i + w / 2, p + 0.005, f"{p:.3f}", ha="center", fontsize=9)

    axes[1].bar(x - w / 2, acc_raw, w, label="Accuracy thô", color="#C44E52")
    axes[1].bar(x + w / 2, acc_post, w, label="Accuracy sau post-process", color="#55A868")
    axes[1].set_xticks(x, models)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Accuracy (exact match)")
    axes[1].legend()
    for i, (r, p) in enumerate(zip(acc_raw, acc_post)):
        axes[1].text(i - w / 2, r + 0.02, f"{r:.3f}", ha="center", fontsize=9)
        axes[1].text(i + w / 2, p + 0.02, f"{p:.3f}", ha="center", fontsize=9)

    fig.suptitle("So sánh 3 mô hình OCR (test set) — hiệu quả của post-processing", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ocr" / "ocr_comparison.png", dpi=150)
    plt.close(fig)
    log.info("→ %s", OUT_DIR / "ocr" / "ocr_comparison.png")


def plot_benchmark(data: dict) -> None:
    if not data:
        return
    dets = data.get("detectors", {})
    ocrs = data.get("ocr", {})

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    if dets:
        names = list(dets.keys())
        times = [dets[n]["mean_ms"] for n in names]
        axes[0].bar(names, times, color=COLORS[: len(names)])
        axes[0].set_title("Thời gian Detection (ms/ảnh)")
        for i, v in enumerate(times):
            axes[0].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
    if ocrs:
        names = list(ocrs.keys())
        times = [ocrs[n]["mean_ms"] for n in names]
        axes[1].bar(names, times, color=COLORS[: len(names)])
        axes[1].set_title("Thời gian OCR (ms/crop)")
        for i, v in enumerate(times):
            axes[1].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)

    fig.suptitle("Benchmark tốc độ", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "benchmark" / "speed_comparison.png", dpi=150)
    plt.close(fig)

    # Heatmap 9 tổ hợp end-to-end
    combos = data.get("combinations", [])
    if combos:
        dnames = sorted({c["detector"] for c in combos})
        onames = sorted({c["ocr"] for c in combos})
        mat = np.zeros((len(dnames), len(onames)))
        for c in combos:
            i = dnames.index(c["detector"])
            j = onames.index(c["ocr"])
            mat[i, j] = c["mean_ms"]
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(mat, cmap="YlGnBu_r")
        ax.set_xticks(range(len(onames)), onames)
        ax.set_yticks(range(len(dnames)), dnames)
        ax.set_xlabel("OCR")
        ax.set_ylabel("Detector")
        for i in range(len(dnames)):
            for j in range(len(onames)):
                ax.text(j, i, f"{mat[i, j]:.0f}ms", ha="center", va="center")
        ax.set_title("Thời gian end-to-end 9 tổ hợp (ms/ảnh)")
        plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "benchmark" / "combinations_heatmap.png", dpi=150)
        plt.close(fig)
        log.info("→ %s", OUT_DIR / "benchmark" / "combinations_heatmap.png")

    log.info("→ %s", OUT_DIR / "benchmark" / "speed_comparison.png")


def main() -> None:
    plot_detection(_load(DET_JSON))
    plot_ocr(_load(OCR_JSON))
    plot_benchmark(_load(BENCH_JSON))


if __name__ == "__main__":
    main()
