"""Inference CRNN — demo nhanh trên 1 ảnh biển số.

Chạy:  python -m src.ocr.crnn.predict --image path/to/plate.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.ocr.crnn.model import CRNNModel
from src.utils.common import imread_unicode

DEFAULT_WEIGHTS = "checkpoints/ocr/crnn_best.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description="CRNN OCR inference")
    parser.add_argument("--image", required=True, help="ảnh crop biển số")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    image = imread_unicode(args.image)
    ocr = CRNNModel(args.weights)
    result = ocr.recognize(image)
    print(f"Đọc được : '{result.text}'")
    print(f"Confidence: {result.confidence:.3f} | Thời gian: {result.time_ms:.1f} ms")


if __name__ == "__main__":
    main()
