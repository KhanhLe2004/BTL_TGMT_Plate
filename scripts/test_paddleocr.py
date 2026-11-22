"""Test PaddleOCR baseline: tải model + đọc thử vài crop."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ocr_labels import read_ocr_labels
from src.ocr.paddleocr_model import PaddleOCRModel
from src.utils.common import imread_unicode

ocr = PaddleOCRModel()
ocr.load()

labels = read_ocr_labels("dataset/ocr_dataset/labels/val.txt")
ok = 0
for img_path, target in labels[:5]:
    img = imread_unicode(img_path)
    res = ocr.recognize(img)
    print(f"GT: {target:12} | PRED: {res.text:12} | conf={res.confidence:.3f} | {res.time_ms:.0f}ms")
