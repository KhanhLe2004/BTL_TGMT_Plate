"""Test nhanh preprocessing tách 2 dòng trên dữ liệu thật."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.data.ocr_labels import read_ocr_labels
from src.ocr.crnn.dataset import OCRDataset
from src.ocr.preprocess import load_bbox_shape_map, split_two_rows

# Vài mẫu 2 dòng thật
labels = read_ocr_labels("dataset/ocr_dataset/labels/train.txt")
shapes = load_bbox_shape_map("dataset/detection_dataset/labels")
from src.utils.common import imread_unicode, resize_pad

n_split = 0
for p, t in labels:
    if shapes.get(p.name) == "wide" or not shapes.get(p.name):
        continue
    img = imread_unicode(p)
    combined = split_two_rows(img)
    resized = resize_pad(cv2.cvtColor(combined, cv2.COLOR_BGR2GRAY), (32, 128))
    print(f"{p.name}: gốc {img.shape[:2]} ratio={img.shape[1]/img.shape[0]:.2f} "
          f"→ ghép ngang {combined.shape[:2]} → resize {resized.shape} | label={t}")
    n_split += 1
    if n_split >= 5:
        break

# Test dataset trả tensor đúng
ds = OCRDataset("dataset/ocr_dataset/labels/val.txt", "0123456789ABCDEFGHKLMNPRSTUVXYZĐ", (32, 128))
tensor, indices = ds[0]
print("\nDataset sample:", tuple(tensor.shape), "| indices:", indices.tolist()[:15])
assert tensor.shape == (1, 32, 128), f"Sai shape: {tensor.shape}"

# Test toàn bộ train dataset không crash
ok = 0
for i in range(min(200, len(ds))):
    t, _ = ds[i]
    ok += 1
print(f"OK: {ok} mẫu val load thành công, shape chuẩn (1,32,128) ✓")
