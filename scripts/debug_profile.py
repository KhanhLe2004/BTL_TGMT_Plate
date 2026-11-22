"""Debug: in profile hàng của vài crop để hiểu cấu trúc."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.data.ocr_labels import read_ocr_labels


def profile(img_gray: np.ndarray):
    h, w = img_gray.shape[:2]
    thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    prof = (thresh > 0).sum(axis=1) / max(w, 1)
    return prof


def main() -> None:
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")

    # Lấy vài mẫu: vuông len-9, portrait len-8, rộng len-8
    samples = {"square9": None, "portrait8": None, "wide8": None}
    for p, t in labels:
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]
        r = w / h
        if len(t) == 9 and 1.05 <= r <= 1.15 and samples["square9"] is None:
            samples["square9"] = (p, t, img)
        if len(t) == 8 and r < 0.4 and samples["portrait8"] is None:
            samples["portrait8"] = (p, t, img)
        if len(t) == 8 and r >= 2.0 and samples["wide8"] is None:
            samples["wide8"] = (p, t, img)

    for name, (p, t, img) in samples.items():
        h, w = img.shape[:2]
        prof = profile(img)
        # In profile dạng nén: mỗi hàng 1 ký tự ( . = trống, # = có chữ)
        disp = "".join("#" if v > 0.02 else "." for v in prof)
        print(f"{name}: {t}  {w}x{h} (w/h={w/h:.2f})  path={p.name}")
        print(f"  profile: {disp}")
        print()


if __name__ == "__main__":
    main()
