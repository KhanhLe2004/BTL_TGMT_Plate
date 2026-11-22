"""Validate: cắt sát khung biển → tách dòng → OCR đếm ký tự."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.ocr.postprocess import normalize_raw
from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import imread_unicode


def tight_plate_crop(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        best = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(best) >= 0.15 * w * h:
            x, y, bw, bh = cv2.boundingRect(best)
            pad_x, pad_y = int(bw * 0.03), int(bh * 0.03)
            x0, y0 = max(0, x + pad_x), max(0, y + pad_y)
            x1, y1 = min(w, x + bw - pad_x), min(h, y + bh - pad_y)
            if x1 > x0 and y1 > y0:
                return img[y0:y1, x0:x1]
    return img


web = Path("results/web")
crops = sorted(web.glob("*_plate*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]

ocr = VietOCRModel("checkpoints/ocr/vietocr_best.pth")
ocr.load()

print(f"{'file':38} | {'whole':13} | {'top':9} {'bot':9} | top_n bot_n | dự đoán")
for c in crops:
    img = imread_unicode(c)
    t = tight_plate_crop(img)
    h, w = t.shape[:2]
    mid = h // 2
    whole = ocr.recognize(t).text
    top = ocr.recognize(t[:mid]).text
    bot = ocr.recognize(t[mid:]).text
    tn = len(normalize_raw(top))
    bn = len(normalize_raw(bot))
    pred = "O_TO" if (tn <= 3 and bn >= 4) else ("XE_MAY" if tn >= 4 else "?")
    print(f"{c.name:38} | {whole:13} | {top:9} {bot:9} | {tn:>5} {bn:>5} | {pred}")

ocr.unload()
