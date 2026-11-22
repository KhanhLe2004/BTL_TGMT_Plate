"""Đo tỉ lệ KHUNG BIỂN THẬT (vùng sáng lớn nhất) trong crop.

Kỳ vọng:
  - Biển ô tô 2 dòng: portrait ~0.5-0.75
  - Biển xe máy: landscape ~1.2-1.5
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.utils.common import imread_unicode


def plate_rect_ratio(img: np.ndarray) -> tuple[float, float]:
    """Trả về (tỉ lệ khung biển w/h, tỉ lệ crop w/h)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    crop_ratio = w / max(h, 1)

    # Vùng sáng (biển trắng/vàng) — ngưỡng Otsu đảo cho nền tối
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return crop_ratio, crop_ratio
    best = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(best)
    if area < 0.15 * w * h:  # không tìm thấy biển rõ ràng
        return crop_ratio, crop_ratio
    x, y, bw, bh = cv2.boundingRect(best)
    if bh == 0:
        return crop_ratio, crop_ratio
    return bw / bh, crop_ratio


web = Path("results/web")
crops = sorted(web.glob("*_plate*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
print(f"{'file':38} | plate_ratio | crop_ratio")
for c in crops:
    img = imread_unicode(c)
    pr, cr = plate_rect_ratio(img)
    marker = "CAO(2 dòng ô tô)" if pr < 0.85 else ("RỘNG/ngang" if pr >= 1.15 else "vuông")
    print(f"{c.name:38} | {pr:11.2f} | {cr:10.2f}  → {marker}")
