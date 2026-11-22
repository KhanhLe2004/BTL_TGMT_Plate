"""Kiểm chứng heuristic BỀ RỘNG NÉT CHỮ dòng trên / dòng dưới.

Kỳ vọng:
  - Ô tô 2 dòng: "29A" / "034.94" → top/bottom ≈ 0.55-0.7
  - Xe máy 4 số: "66-N2" / "7139" → top/bottom ≈ 0.9-1.2
Tín hiệu mạnh hơn đếm ký tự vì không cần tách rời từng ký tự.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.data.ocr_labels import read_ocr_labels
from src.ocr.preprocess import load_bbox_shape_map
from src.utils.common import imread_unicode


def row_ink_ratio(image: np.ndarray) -> float:
    """Tỉ lệ bề rộng vùng có chữ dòng trên / dòng dưới (bỏ viền biển)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    # Cắt viền biển (10% mỗi phía) để không tính khung
    mx, my = int(w * 0.10), int(h * 0.10)
    gray = gray[my : h - my, mx : w - mx]
    h, w = gray.shape[:2]
    mid = h // 2
    top, bottom = gray[:mid], gray[mid:]

    def ink_width(row: np.ndarray) -> int:
        if row.size == 0:
            return 0
        _, th = cv2.threshold(row, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        col = (th > 0).sum(axis=0)
        cols = np.where(col >= max(1, row.shape[0] * 0.06))[0]
        if len(cols) == 0:
            return 0
        return int(cols[-1] - cols[0] + 1)

    wt, wb = ink_width(top), ink_width(bottom)
    if wb == 0:
        return 0.0
    return wt / wb


def main() -> None:
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")
    shapes = load_bbox_shape_map("dataset/detection_dataset/labels")

    groups = {"tall_8 (ô tô 2 dòng)": [], "square_8 (xe máy cũ)": [], "len9 (xe máy 5 số)": []}
    for p, t in labels:
        shape = shapes.get(p.name)
        if not shape:
            continue
        if len(t) == 8 and shape == "tall":
            groups["tall_8 (ô tô 2 dòng)"].append(p)
        elif len(t) == 8 and shape == "square":
            groups["square_8 (xe máy cũ)"].append(p)
        elif len(t) == 9:
            groups["len9 (xe máy 5 số)"].append(p)

    for name, paths in groups.items():
        ratios = np.array([row_ink_ratio(imread_unicode(p)) for p in paths])
        ratios = ratios[ratios > 0]
        print(f"{name}: n={len(ratios)} | P10={np.percentile(ratios,10):.2f} "
              f"median={np.median(ratios):.2f} P90={np.percentile(ratios,90):.2f}")

    # Rule: ratio < threshold → ô tô
    print("\nĐánh giá rule 'ratio < T → o_to':")
    tall = np.array([row_ink_ratio(imread_unicode(p)) for p in groups["tall_8 (ô tô 2 dòng)"]])
    square = np.array([row_ink_ratio(imread_unicode(p)) for p in groups["square_8 (xe máy cũ)"]])
    for T in (0.70, 0.75, 0.80, 0.85):
        acc_car = np.mean(tall < T) * 100
        acc_moto = np.mean(square >= T) * 100
        print(f"  T={T:.2f}: ô tô đúng {acc_car:.0f}% | xe máy đúng {acc_moto:.0f}%")


if __name__ == "__main__":
    main()
