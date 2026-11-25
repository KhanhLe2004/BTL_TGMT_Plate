"""Test deskew + orientation TTA dùng chung cho OCR."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.orientation import (
    deskew_plate,
    estimate_plate_angle,
    orientation_variants,
)


def _synthetic_plate() -> np.ndarray:
    """Biển 2 dòng đơn giản: nền sáng, các kí tự là khối tối."""
    img = np.full((90, 160, 3), 245, dtype=np.uint8)
    for y in (28, 62):
        for i in range(7):
            x = 14 + i * 20
            cv2.rectangle(img, (x, y), (x + 10, y + 12), (20, 20, 20), -1)
    return img


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def test_upright_plate_is_not_deskewed():
    img = _synthetic_plate()
    assert abs(estimate_plate_angle(img)) < 1.0
    out, angle = deskew_plate(img)
    assert out is img and angle == 0.0


def test_estimate_and_deskew_tilted_plate():
    tilted = _rotate(_synthetic_plate(), 10.0)
    angle = estimate_plate_angle(tilted)
    # Ảnh xoay +10° cần xoay ngược -10° để thẳng.
    assert -12.0 <= angle <= -8.0
    out, applied = deskew_plate(tilted)
    assert abs(applied - angle) < 1e-6
    assert out.shape == tilted.shape


def test_orientation_variants_shapes():
    img = _synthetic_plate()
    variants = orientation_variants(img)
    assert [deg for deg, _ in variants] == [0, 90, 180, 270]
    assert variants[0][1] is img
    assert variants[1][1].shape == (img.shape[1], img.shape[0], 3)
    assert variants[2][1].shape == img.shape
    assert variants[3][1].shape == (img.shape[1], img.shape[0], 3)
