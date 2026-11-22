"""Xác định biển 1 dòng vs 2 dòng bằng horizontal projection.

Phân tích: với mỗi crop, binarize (Otsu), lấy profile tổng pixel từng hàng.
Biển 2 dòng có KHE TRỐNG rõ giữa 2 band chữ → kiểm tra phần giữa crop.
Kết hợp với tỉ lệ w/h để hiểu cấu trúc từng nhóm.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.data.ocr_labels import read_ocr_labels


def has_two_rows(img_gray: np.ndarray) -> bool:
    """Kiểm tra crop có 2 dòng chữ (khe trống giữa) hay không."""
    h, w = img_gray.shape[:2]
    if h < 20:
        return False
    # Binarize ngược: chữ = 1, nền = 0
    thresh = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    profile = (thresh > 0).sum(axis=1).astype(float) / max(w, 1)  # tỉ lệ pixel chữ mỗi hàng
    # Làm mượt nhẹ
    k = max(3, h // 20)
    kernel = np.ones(k) / k
    smooth = np.convolve(profile, kernel, mode="same")
    # Tìm các band chữ (liên tục > ngưỡng)
    band = smooth > 0.02
    # Đếm số band cách nhau bởi khoảng trống
    runs = []
    in_run = False
    for i, b in enumerate(band):
        if b and not in_run:
            start = i
            in_run = True
        elif not b and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, h - 1))
    runs = [(s, e) for s, e in runs if (e - s) >= h * 0.08]  # bỏ band quá ngắn
    if len(runs) < 2:
        return False
    # 2 band chính: khe giữa band 1 và band 2
    gap = runs[1][0] - runs[0][1]
    return gap >= h * 0.06


def main() -> None:
    labels = []
    for split in ["train", "val", "test"]:
        labels += read_ocr_labels(f"dataset/ocr_dataset/labels/{split}.txt")

    for L in [7, 8, 9]:
        stats = Counter()
        for p, t in labels:
            if len(t) != L:
                continue
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape[:2]
            ratio = w / h
            two = has_two_rows(img)
            if ratio < 1.0:
                shape = "portrait"
            elif ratio < 1.5:
                shape = "vuong"
            else:
                shape = "rong"
            stats[(shape, two)] += 1

        print(f"--- len-{L} ---")
        for shape in ["portrait", "vuong", "rong"]:
            n1 = stats.get((shape, False), 0)
            n2 = stats.get((shape, True), 0)
            print(f"  {shape:>9}: 1 dong={n1:>4} | 2 dong={n2:>4}")


if __name__ == "__main__":
    main()
