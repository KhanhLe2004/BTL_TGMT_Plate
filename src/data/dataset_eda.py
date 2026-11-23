"""Thống kê dataset + vẽ biểu đồ EDA → results/eda/.

Chạy:  python -m src.data.dataset_eda
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.ocr_labels import read_ocr_labels
from src.utils.common import PROJECT_ROOT, ensure_dir, imread_unicode

EDA_DIR = PROJECT_ROOT / "results" / "eda"
DET_IMAGES = PROJECT_ROOT / "dataset" / "detection_dataset" / "images"
DET_LABELS = PROJECT_ROOT / "dataset" / "detection_dataset" / "labels"
OCR_LABELS = {
    "train": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "train.txt",
    "val": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "val.txt",
    "test": PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / "test.txt",
}
_SPLITS = ["train", "val", "test"]


def detection_stats() -> dict:
    """Thống kê dataset detection: số ảnh/nhãn, boxes/ảnh, kích thước & tỉ lệ bbox."""
    stats = {}
    box_areas: list[float] = []
    box_ratios: list[float] = []
    boxes_per_img: list[int] = []
    for split in _SPLITS:
        img_dir = DET_IMAGES / split
        lbl_dir = DET_LABELS / split
        if not (img_dir.exists() and lbl_dir.exists()):
            continue
        n_imgs = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
        n_lbls = 0
        bpi = []
        for lbl_file in lbl_dir.glob("*.txt"):
            if lbl_file.name == "classes.txt":
                continue
            with open(lbl_file, encoding="utf-8") as f:
                lines = [l for l in f if l.strip()]
            n_lbls += 1
            bpi.append(len(lines))
            # Nhãn YOLO chuẩn hoá theo W/H ảnh; đổi về tỉ lệ pixel thật.
            img_file = next((p for p in (img_dir / f"{lbl_file.stem}.{ext}" for ext in ("jpg", "png")) if p.exists()), None)
            aspect = 1.0
            if img_file is not None:
                img = imread_unicode(img_file)
                aspect = img.shape[1] / max(img.shape[0], 1)
            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, _, _, w, h = (float(x) for x in parts[:5])
                box_areas.append(w * h)
                box_ratios.append((w / max(h, 1e-6)) * aspect)
        boxes_per_img.extend(bpi)
        stats[split] = {"images": n_imgs, "labels": n_lbls, "boxes": sum(bpi)}
    stats["box_areas"] = box_areas
    stats["box_ratios"] = box_ratios
    stats["boxes_per_img"] = boxes_per_img
    return stats


def ocr_stats() -> dict:
    """Thống kê dataset OCR: số mẫu, phân bố độ dài, tần suất kí tự."""
    stats = {}
    len_counter: Counter[int] = Counter()
    char_counter: Counter[str] = Counter()
    for split, path in OCR_LABELS.items():
        labels = read_ocr_labels(path)
        stats[split] = len(labels)
        for _, text in labels:
            len_counter[len(text)] += 1
            char_counter.update(text)
    stats["length_hist"] = dict(sorted(len_counter.items()))
    stats["char_freq"] = dict(sorted(char_counter.items(), key=lambda x: -x[1]))
    return stats


def plot_detection_eda(stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Số ảnh mỗi split
    splits = list(stats.keys())[:3]
    counts = [stats[s]["images"] for s in splits]
    axes[0].bar(splits, counts, color=["#4C72B0", "#55A868", "#C44E52"])
    axes[0].set_title("Số ảnh từng split (detection)")
    for i, v in enumerate(counts):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")

    # 2. Phân bố số biển số / ảnh
    bpi = np.array(stats["boxes_per_img"])
    axes[1].hist(bpi, bins=range(1, int(bpi.max()) + 2), color="#55A868", edgecolor="white")
    axes[1].set_title(f"Số biển số trên 1 ảnh (mean={bpi.mean():.2f})")
    axes[1].set_xlabel("Số biển số")

    # 3. Tỉ lệ rộng/cao của bbox
    ratios = np.array(stats["box_ratios"])
    axes[2].hist(np.clip(ratios, 0, 6), bins=30, color="#4C72B0", edgecolor="white")
    axes[2].set_title(f"Tỉ lệ rộng/cao bbox (median={np.median(ratios):.2f})")
    axes[2].set_xlabel("w/h")

    fig.suptitle("EDA — Dataset Detection (biển số xe)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "detection_eda.png", dpi=150)
    plt.close(fig)


def plot_ocr_eda(stats: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Số mẫu mỗi split
    splits = ["train", "val", "test"]
    counts = [stats[s] for s in splits]
    axes[0].bar(splits, counts, color=["#4C72B0", "#55A868", "#C44E52"])
    axes[0].set_title("Số mẫu từng split (OCR)")
    for i, v in enumerate(counts):
        axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold")

    # 2. Phân bố độ dài chuỗi
    lengths, freqs = zip(*stats["length_hist"].items())
    axes[1].bar(lengths, freqs, color="#55A868", edgecolor="white")
    axes[1].set_title("Phân bố độ dài chuỗi kí tự")
    axes[1].set_xlabel("Số kí tự")

    # 3. Tần suất kí tự
    chars = list(stats["char_freq"].keys())
    values = list(stats["char_freq"].values())
    axes[2].bar(range(len(chars)), values, color="#4C72B0")
    axes[2].set_xticks(range(len(chars)))
    axes[2].set_xticklabels(chars, fontsize=8)
    axes[2].set_title(f"Tần suất kí tự (charset {len(chars)} kí tự)")
    axes[2].set_xlabel("Kí tự")

    fig.suptitle("EDA — Dataset OCR (crop biển số)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "ocr_eda.png", dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = ensure_dir(EDA_DIR)

    det_stats = detection_stats()
    print("=== Detection ===")
    for split in _SPLITS:
        if split in det_stats:
            print(f"  {split}: {det_stats[split]['images']} ảnh, {det_stats[split]['boxes']} biển số")
    plot_detection_eda(det_stats, out_dir)
    print(f"  → {out_dir / 'detection_eda.png'}")

    ocr = ocr_stats()
    print("=== OCR ===")
    for split in _SPLITS:
        print(f"  {split}: {ocr[split]} mẫu")
    print(f"  charset ({len(ocr['char_freq'])} kí tự): {''.join(ocr['char_freq'].keys())}")
    plot_ocr_eda(ocr, out_dir)
    print(f"  → {out_dir / 'ocr_eda.png'}")


if __name__ == "__main__":
    main()
