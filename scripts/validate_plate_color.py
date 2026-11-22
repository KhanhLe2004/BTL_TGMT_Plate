"""Kiểm chứng phân loại màu nền trên crop thật + thống kê dataset."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random

from src.data.ocr_labels import read_ocr_labels
from src.ocr.plate_color import classify_plate_color
from src.utils.common import imread_unicode

print("=== Crop thật của người dùng ===")
cases = {
    "33c9b36cb365_plate0.jpg": "xe máy 4 số (ảnh 1)",
    "33c9b36cb365_plate1.jpg": "xe máy 4 số (ảnh 1)",
    "2cc3473e755a_plate0.jpg": "xe máy 4 số (ảnh 2)",
    "96e036c38b32_plate0.jpg": "ô tô EV biển vàng (ảnh 3)",
    "b16d3a8d5cf7_plate0.jpg": "ô tô ban đêm (ảnh 4)",
}
for name, label in cases.items():
    info = classify_plate_color(imread_unicode(Path("results/web") / name))
    note = f" | {info.note}" if info.note else ""
    print(f"  {label:32} → {info.color:8} ({info.confidence:.2f}){note}")

print("\n=== Thống kê 300 crop dataset (train) ===")
labels = read_ocr_labels("dataset/ocr_dataset/labels/train.txt")
random.seed(0)
sample = random.sample(labels, 300)
cnt = Counter()
for p, t in sample:
    cnt[classify_plate_color(imread_unicode(p)).color] += 1
for k, v in cnt.most_common():
    print(f"  {k:8}: {v}")
