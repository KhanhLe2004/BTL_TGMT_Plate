"""Phân tích crop thật từ results/web: OCR toàn biển + OCR từng dòng.

Mục tiêu: kiểm chứng rule "dòng trên <=3 ký tự → ô tô, >=4 → xe máy"
trên ảnh thật người dùng vừa upload.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.ocr.postprocess import normalize_raw
from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import imread_unicode

web = Path("results/web")
crops = sorted(web.glob("*_plate*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]

ocr = VietOCRModel("checkpoints/ocr/vietocr_best.pth")
ocr.load()

print(f"{'file':38} | {'whole':14} | {'top':10} | {'bottom':10} | top_n bot_n | shape")
for c in crops:
    img = imread_unicode(c)
    h, w = img.shape[:2]
    ratio = w / max(h, 1)
    whole = ocr.recognize(img).text
    mid = h // 2
    top = ocr.recognize(img[:mid]).text
    bottom = ocr.recognize(img[mid:]).text
    tn = len(normalize_raw(top))
    bn = len(normalize_raw(bottom))
    print(f"{c.name:38} | {whole:14} | {top:10} | {bottom:10} | {tn:>5} {bn:>5} | w/h={ratio:.2f}")

ocr.unload()
