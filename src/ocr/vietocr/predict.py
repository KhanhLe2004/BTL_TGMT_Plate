"""Inference VietOCR — demo nhanh trên 1 ảnh biển số.

Chạy:  python -m src.ocr.vietocr.predict --image path/to/plate.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.ocr.vietocr.model import VietOCRModel
from src.utils.common import imread_unicode

DEFAULT_WEIGHTS = "checkpoints/ocr/vietocr_best.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description="VietOCR inference")
    parser.add_argument("--image", required=True, help="ảnh crop biển số")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    image = imread_unicode(args.image)
    ocr = VietOCRModel(args.weights)
    result = ocr.recognize(image)
    print(f"Đọc được : '{result.text}'")
    print(f"Confidence: {result.confidence:.3f} | Thời gian: {result.time_ms:.1f} ms")


if __name__ == "__main__":
    main()
