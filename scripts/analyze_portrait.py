"""Phân tích nhóm crop PORTRAIT (biển ô tô 2 dòng) trong dataset."""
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

    for L in [7, 8, 9]:
        ratios = []
        for p, t in labels:
            if len(t) != L:
                continue
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape[:2]
            ratios.append((w / h, t, str(p)))
        r = np.array([x[0] for x in ratios])
        print(
            f"len-{L}: n={len(r)} | P5={np.percentile(r, 5):.2f} P25={np.percentile(r, 25):.2f} "
            f"median={np.median(r):.2f} P75={np.percentile(r, 75):.2f} P95={np.percentile(r, 95):.2f} "
            f"| portrait(<1.0)={100 * np.mean(r < 1.0):.1f}% | vuong(1.0-1.5)={100 * np.mean((r >= 1.0) & (r < 1.5)):.1f}% "
            f"| rong(>=1.5)={100 * np.mean(r >= 1.5):.1f}%"
        )
        if L == 8:
            port = [x for x in ratios if x[0] < 1.0]
            print(f"   → len-8 PORTRAIT ({len(port)} mau), vi du:")
            for ratio, t, path in sorted(port)[:12]:
                print(f"     w/h={ratio:.2f}  {t}  {path}")


if __name__ == "__main__":
    main()
