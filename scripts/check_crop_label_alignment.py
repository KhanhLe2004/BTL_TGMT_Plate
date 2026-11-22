"""Kiểm chứng: crop OCR có khớp với bbox tương ứng trong dataset detection không?

Nếu crop xe_XXXX_pN được cắt từ box thứ N của ảnh xe_XXXX.jpg:
  tỉ lệ w/h của crop PHẢI tương quan mạnh với tỉ lệ w/h của box N.
Nếu nhãn/crop bị xáo trộn → tương quan ~0.
"""
import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.data.ocr_labels import read_ocr_labels

DET_LABELS = Path("dataset/detection_dataset/labels")


def load_boxes():
    out = {}
    for lbl in list(DET_LABELS.glob("train/*.txt")) + list(DET_LABELS.glob("val/*.txt")) + list(DET_LABELS.glob("test/*.txt")):
        if lbl.name == "classes.txt":
            continue
        with open(lbl, encoding="utf-8") as f:
            boxes = []
            for line in f:
                p = line.split()
                if len(p) >= 5:
                    boxes.append((float(p[3]), float(p[4])))
            out[lbl.stem] = boxes
    return out


def main() -> None:
    boxes = load_boxes()
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")

    pairs = []
    missing = 0
    for p, t in labels:
        m = re.match(r"^(xe_\d+)_p(\d+)", p.stem)
        if not m:
            continue
        src, idx = m.group(1), int(m.group(2))
        bl = boxes.get(src)
        if not bl or idx >= len(bl):
            missing += 1
            continue
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        crop_ratio = w / h
        box_ratio = bl[idx][0] / max(bl[idx][1], 1e-9)
        pairs.append((crop_ratio, box_ratio))

    print(f"Khớp được: {len(pairs)} | thiếu box: {missing}")
    if pairs:
        crop = np.array([a for a, b in pairs])
        box = np.array([b for a, b in pairs])
        corr = np.corrcoef(crop, box)[0, 1]
        print(f"Tương quan Pearson crop vs box: r = {corr:.4f}")
        # So sánh trực tiếp 15 mẫu
        print("\n15 mẫu (crop_ratio vs box_ratio):")
        for a, b in pairs[:15]:
            print(f"  crop={a:5.2f}  box={b:5.2f}  lệch={abs(a - b):5.2f}")

        # Nếu khớp đúng: sai số trung bình nhỏ; nếu xáo trộn: sai số ~1
        print(f"\nSai số tuyệt đối trung bình: {np.mean(np.abs(crop - box)):.3f}")

        # KIỂM TRA CHÉO: crop pN vs box M khác — nếu cũng tương quan ⇒ xáo trộn
        pairs_shift = []
        for p, t in labels:
            m = re.match(r"^(xe_\d+)_p(\d+)", p.stem)
            if not m:
                continue
            src, idx = m.group(1), int(m.group(2))
            bl = boxes.get(src)
            if not bl or len(bl) < 2:
                continue
            idx2 = (idx + 1) % len(bl)  # box khác
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape[:2]
            pairs_shift.append((w / h, bl[idx2][0] / max(bl[idx2][1], 1e-9)))
        if pairs_shift:
            c2 = np.corrcoef([a for a, b in pairs_shift], [b for a, b in pairs_shift])[0, 1]
            print(f"Đối chứng (crop pN vs box N+1): r = {c2:.4f}  ← nếu gần bằng r trên ⇒ crop không khớp nhãn")


if __name__ == "__main__":
    main()
