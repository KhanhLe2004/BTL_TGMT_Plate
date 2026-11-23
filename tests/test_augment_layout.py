"""Test augmentation + layout variants (không cần model/GPU)."""
from __future__ import annotations

import random

import cv2
import numpy as np

from src.ocr.augment import augment_plate
from src.ocr.preprocess import layout_variants


def _plate_like(h: int = 80, w: int = 120) -> np.ndarray:
    """Ảnh giả 2 dòng chữ trắng trên nền tối."""
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.rectangle(img, (5, 5), (w - 5, h - 5), (220, 220, 220), 2)
    cv2.putText(img, "29A", (15, h // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2)
    cv2.putText(img, "12345", (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250, 250, 250), 2)
    return img


def test_augment_preserves_shape_dtype():
    random.seed(0)
    np.random.seed(0)
    img = _plate_like()
    out = augment_plate(img, strength="strong")
    assert out.ndim == 3 and out.shape[2] == 3
    assert out.dtype == np.uint8
    # Không được biến ảnh thành toàn một màu (mất chữ)
    assert out.std() > 1.0


def test_augment_grayscale():
    random.seed(1)
    img = cv2.cvtColor(_plate_like(), cv2.COLOR_BGR2GRAY)
    out = augment_plate(img, strength="normal")
    assert out.ndim == 2
    assert out.dtype == np.uint8
    assert out.std() > 1.0


def test_layout_variants_two_rows():
    img = _plate_like(80, 120)
    variants = layout_variants(img)
    assert len(variants) == 2
    # Bản tách 2 dòng phải rộng hơn (hstack top | bottom)
    assert variants[1].shape[1] > variants[0].shape[1]
    assert variants[1].shape[0] <= variants[0].shape[0]


def test_layout_variants_tiny():
    tiny = np.full((10, 10, 3), 255, dtype=np.uint8)
    variants = layout_variants(tiny)
    assert len(variants) == 1
