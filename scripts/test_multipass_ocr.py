"""Thử multi-pass OCR trên crop ảnh 3 (EV vàng): gốc / CLAHE / Otsu / sharpen."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import imread_unicode

crop_path = Path("results/web/96e036c38b32_plate0.jpg")
img = imread_unicode(crop_path)
print("crop:", img.shape)

ocr = VietOCRModel("checkpoints/ocr/vietocr_best.pth")
ocr.load()

# 1. Gốc
print("1. gốc            :", ocr.recognize(img).text)

# 2. CLAHE (cân bằng sáng cục bộ)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
print("2. CLAHE          :", ocr.recognize(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)).text)

# 3. Otsu binarize (text tối trên nền sáng → đảo để text sáng? thử cả 2)
_, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("3. Otsu thuận     :", ocr.recognize(cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)).text)
print("4. Otsu đảo       :", ocr.recognize(cv2.cvtColor(255 - otsu, cv2.COLOR_GRAY2BGR)).text)

# 5. Sharpen
kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
sharp = cv2.filter2D(img, -1, kernel)
print("5. Sharpen        :", ocr.recognize(sharp).text)

# 6. Upscale 2x
up = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
print("6. Upscale 2x     :", ocr.recognize(up).text)

ocr.unload()
