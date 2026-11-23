"""Test parse riêng của PaddleOCR: bỏ logo, sort dòng trên → dưới."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.paddleocr_model import PaddleOCRModel


def test_parse_result_filters_logo_and_sorts_lines():
    # PaddleOCR có thể trả dòng dưới trước và nhận cả logo HONDA.
    result = {
        "rec_texts": ["861.70", "HONDA", "89-E1"],
        "rec_scores": [1.0, 1.0, 0.98],
        "rec_boxes": [
            [0, 300, 500, 400],   # bottom
            [0, 10, 500, 80],     # logo
            [0, 100, 500, 200],   # top
        ],
    }
    text, conf, chars = PaddleOCRModel._parse_result([result])
    assert text == "89-E1861.70"
    assert conf > 0.9
    assert len(chars) == len("89-E1861.70")
