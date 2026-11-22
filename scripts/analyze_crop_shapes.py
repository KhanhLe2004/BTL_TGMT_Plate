"""Phân tích kích thước crop OCR để phân biệt ô tô / xe máy."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.data.ocr_labels import read_ocr_labels


def main() -> None:
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")

    shapes = Counter()
    len_to_ratio = {}
    for p, t in labels:
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        shapes[(w, h)] += 1
        len_to_ratio.setdefault(len(t), []).append(w / h)

    print("Kich thuoc crop (w, h) — top 15:")
    for (w, h), n in shapes.most_common(15):
        print(f"  {w}x{h} (w/h={w / h:.2f}): {n}")
    print("So kich thuoc khac nhau:", len(shapes))
    print()
    print("Phan bo w/h theo do dai nhan:")
    for L in [6, 7, 8, 9, 10]:
        r = np.array(len_to_ratio[L])
        print(
            f"  len-{L:>2}: n={len(r):>4} | mean={r.mean():.2f} median={np.median(r):.2f} "
            f"| %rong(>1.5)={100 * np.mean(r > 1.5):.0f}%"
        )


if __name__ == "__main__":
    main()
