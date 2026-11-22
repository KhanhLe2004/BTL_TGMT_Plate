"""Xác định hình dạng THẬT của từng biển số qua bbox trong dataset detection.

Crop OCR đặt tên xe_XXXX_pN.jpg (N = index box trong file label YOLO).
Tỉ lệ w/h của BOX detection phản ánh hình dạng biển:
  - rộng  (w/h >= 1.5) : biển 1 dòng (ô tô)
  - vuông (0.8 - 1.5)  : biển xe máy 2 dòng
  - cao   (w/h <  0.8) : biển ô tô 2 dòng (portrait)
"""
import sys
import re
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data.ocr_labels import read_ocr_labels

DET_LABELS = Path("dataset/detection_dataset/labels")


def load_boxes() -> dict[str, list[tuple[float, float]]]:
    """{tên ảnh gốc: [(w, h) chuẩn hoá của từng box]}"""
    out: dict[str, list[tuple[float, float]]] = {}
    for lbl in DET_LABELS.glob("*/*.txt"):
        if lbl.name == "classes.txt":
            continue
        with open(lbl, encoding="utf-8") as f:
            boxes = []
            for line in f:
                parts = line.split()
                if len(parts) >= 5:
                    boxes.append((float(parts[3]), float(parts[4])))  # w, h chuẩn hoá
            out[lbl.stem] = boxes
    return out


def main() -> None:
    boxes = load_boxes()
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")

    stats = defaultdict(Counter)  # len -> shape -> count
    for p, t in labels:
        m = re.match(r"^(xe_\d+)_p(\d+)", p.stem)
        if not m:
            continue
        src, idx = m.group(1), int(m.group(2))
        box_list = boxes.get(src)
        if not box_list or idx >= len(box_list):
            continue
        bw, bh = box_list[idx]
        ratio = bw / max(bh, 1e-9)
        if ratio >= 1.5:
            shape = "rong(1 dong)"
        elif ratio >= 0.8:
            shape = "vuong(2 dong)"
        else:
            shape = "cao(2 dong)"
        stats[len(t)][shape] += 1

    print("Hinh dang bien (theo bbox detection) x do dai nhan:")
    for L in [6, 7, 8, 9, 10]:
        c = stats[L]
        total = sum(c.values())
        if not total:
            continue
        print(f"  len-{L:>2} (n={total:>4}): " + " | ".join(f"{k}={v} ({100 * v / total:.0f}%)" for k, v in sorted(c.items())))

    # Tổng kết: số biển rộng/vuông/cao trong TOÀN BỘ dataset
    total = Counter()
    for c in stats.values():
        total.update(c)
    print()
    print("Toan bo dataset:", dict(total))


if __name__ == "__main__":
    main()
