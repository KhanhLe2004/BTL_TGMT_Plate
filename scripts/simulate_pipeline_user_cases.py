"""Mô phỏng pipeline mới trên 4 crop thật: đo vùng sáng → shape → OCR → parse."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.postprocess import parse_plate, shape_from_ratio
from src.ocr.preprocess import measure_plate_ratio
from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import imread_unicode

cases = [
    ("33c9b36cb365_plate0.jpg", "XE MÁY (ảnh 1 - 66-N2 7139)", "xe_may"),
    ("33c9b36cb365_plate1.jpg", "XE MÁY (ảnh 1 - 66-N4 8882)", "xe_may"),
    ("2cc3473e755a_plate0.jpg", "XE MÁY (ảnh 2 - 36-P1 1481)", "xe_may"),
    ("96e036c38b32_plate0.jpg", "Ô TÔ EV (ảnh 3 - 29E-106.05)", "o_to"),
    ("b16d3a8d5cf7_plate0.jpg", "Ô TÔ (ảnh 4 - 29A-034.94)", "o_to"),
]

ocr = VietOCRModel("checkpoints/ocr/vietocr_best.pth")
ocr.load()

ok = 0
for name, label, expected in cases:
    img = imread_unicode(Path("results/web") / name)
    ratio = measure_plate_ratio(img)
    shape = shape_from_ratio(ratio)
    res = ocr.recognize(img, plate_shape=shape)
    info = parse_plate(res.text, plate_shape=shape)
    mark = "✓" if info.plate_type == expected else "✗"
    ok += info.plate_type == expected
    print(f"{mark} {label:30} | content w/h={ratio:.2f} ({shape:7}) | OCR='{res.text}' → {info.formatted:14} | {info.plate_type}")

print(f"\nPhân loại đúng: {ok}/{len(cases)}")
ocr.unload()
