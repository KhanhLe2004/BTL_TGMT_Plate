"""Test helper shape dùng chung cho train/eval/inference."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.preprocess import (
    deskew_plate,
    measure_plate_ratio,
    shape_from_crop,
    split_two_rows,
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
