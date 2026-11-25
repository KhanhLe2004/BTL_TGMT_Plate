"""Test helper shape dùng chung cho train/eval/inference."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.preprocess import (
    count_row_chars,
    deskew_plate,
    measure_plate_ratio,
    shape_from_crop,
    split_two_rows,
    to_single_line,
    upscale_for_ocr,
)


def _plate(w: int, h: int) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    x1, y1, x2, y2 = w // 10, h // 10, 9 * w // 10, 9 * h // 10
    img[y1:y2, x1:x2] = 255
    return img


def test_measure_empty_is_safe():
    assert measure_plate_ratio(np.zeros((0, 0, 3), dtype=np.uint8)) == 1.0


def test_shape_from_crop_wide_and_tall():
    assert shape_from_crop(_plate(300, 80)) == "wide"
    assert shape_from_crop(_plate(80, 300)) == "tall"


def test_shape_from_crop_deterministic():
    img = _plate(200, 160)
    assert shape_from_crop(img) == shape_from_crop(img)


def test_deskew_small_crop_is_noop():
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    assert deskew_plate(img) is img


def test_upscale_small_crop():
    img = np.zeros((100, 150, 3), dtype=np.uint8)
    out = upscale_for_ocr(img, min_side=480, min_scale=2.0, max_scale=4.0)
    assert out.shape[0] >= 200
    assert out.shape[1] >= 300


def test_split_two_rows_with_gap():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[10:35, 20:180] = 255
    img[65:90, 20:180] = 255
    out = split_two_rows(img)
    assert out.shape == (50, 400, 3)


def _two_line_plate(top: str, bottom: str, bg=(245, 245, 245), fg=(20, 20, 20)) -> np.ndarray:
    img = np.full((100, 220, 3), bg, dtype=np.uint8)
    cv2.putText(img, top, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, fg, 2)
    cv2.putText(img, bottom, (15, 88), cv2.FONT_HERSHEY_SIMPLEX, 1.0, fg, 2)
    return img


def test_split_two_rows_blue_plate():
    # Biển xanh chữ trắng: polarity ngược vẫn phải tách được.
    img = _two_line_plate("66N2", "7139", bg=(140, 60, 20), fg=(250, 250, 250))
    out = split_two_rows(img)
    assert out.shape[1] == img.shape[1] * 2
    assert out.shape[0] < img.shape[0]


def test_wide_plate_to_single_line_keeps_original():
    # Ảnh 1 dòng: shape "wide" -> không tách dòng.
    img = np.full((80, 300, 3), 245, dtype=np.uint8)
    cv2.putText(img, "29A12345", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
    assert to_single_line(img, "wide") is img


def test_count_row_chars_two_line():
    assert count_row_chars(_two_line_plate("29A", "12345")) == (3, 5)
    assert count_row_chars(_two_line_plate("66N2", "7139")) == (4, 4)
    assert count_row_chars(_two_line_plate("78G1", "04308")) == (4, 5)


def test_count_row_chars_blue_plate():
    img = _two_line_plate("66N2", "7139", bg=(140, 60, 20), fg=(250, 250, 250))
    assert count_row_chars(img) == (4, 4)


def test_count_row_chars_no_confident_split_returns_zero():
    # Ảnh 1 dòng: không có split đủ chắc -> không trả hint sai.
    img = np.full((80, 300, 3), 245, dtype=np.uint8)
    cv2.putText(img, "29A12345", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 2)
    assert count_row_chars(img) == (0, 0)
