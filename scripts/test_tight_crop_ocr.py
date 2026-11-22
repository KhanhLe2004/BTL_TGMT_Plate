"""Test: cắt sát khung biển sáng → OCR lại ảnh 3 (EV vàng)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import imread_unicode


def tight_plate_crop(img: np.ndarray):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img, None
    best = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(best)
    if area < 0.15 * w * h:
        return img, None
    x, y, bw, bh = cv2.boundingRect(best)
    ratio_ok = 0.35 <= bw / max(bh, 1) <= 6.0
    if not ratio_ok or bw < 20 or bh < 10:
        return img, None
    px, py = int(bw * 0.02), int(bh * 0.02)
    x0, y0 = max(0, x + px), max(0, y + py)
    x1, y1 = min(w, x + bw - px), min(h, y + bh - py)
    return img[y0:y1, x0:x1], (bw, bh)


ocr = VietOCRModel("checkpoints/ocr/vietocr_best.pth")
ocr.load()

for name in ["96e036c38b32_plate0.jpg", "b16d3a8d5cf7_plate0.jpg", "33c9b36cb365_plate0.jpg", "2cc3473e755a_plate0.jpg"]:
    img = imread_unicode(Path("results/web") / name)
    tight, rect = tight_plate_crop(img)
    h, w = tight.shape[:2]
    print(f"\n{name}: gốc {img.shape[1]}x{img.shape[0]} (w/h={img.shape[1]/img.shape[0]:.2f})")
    if rect:
        print(f"  → tight {w}x{h} (w/h={w/h:.2f}) rect={rect}")
    print(f"  OCR gốc  : '{ocr.recognize(img).text}'")
    print(f"  OCR tight: '{ocr.recognize(tight).text}'")

ocr.unload()
