"""Unit test phân loại màu nền biển số (ảnh tổng hợp)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.plate_color import (
    COLOR_BLUE,
    COLOR_RED,
    COLOR_UNKNOWN,
    COLOR_WHITE,
    COLOR_YELLOW,
    classify_plate_color,
)


def make_plate(bg_bgr: tuple[int, int, int], text_bgr: tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    """Tạo ảnh biển tổng hợp: nền màu + vài vạch 'chữ'."""
    img = np.full((80, 200, 3), bg_bgr, dtype=np.uint8)
    # khung viền
    cv2.rectangle(img, (2, 2), (197, 77), (60, 60, 60), 1)
    # chữ giả
    for i in range(9):
        x = 22 + i * 18
        cv2.rectangle(img, (x, 25), (x + 9, 55), text_bgr, -1)
    return img


def test_white_private():
    img = make_plate((245, 245, 245))  # trắng
    info = classify_plate_color(img)
    assert info.color == COLOR_WHITE


def test_yellow_business():
    img = make_plate((30, 210, 235))  # vàng BGR ~ (30,210,235) → H≈27, S cao
    info = classify_plate_color(img)
    assert info.color == COLOR_YELLOW


def test_blue_government():
    img = make_plate((160, 90, 40), text_bgr=(250, 250, 250))  # nền xanh đậm, chữ trắng
    info = classify_plate_color(img)
    assert info.color == COLOR_BLUE


def test_red_military():
    img = make_plate((40, 40, 200), text_bgr=(250, 250, 250))  # nền đỏ
    info = classify_plate_color(img)
    assert info.color == COLOR_RED


def test_aged_white_not_yellow():
    # Trắng ố vàng nhẹ: S trung bình (~70, dưới ngưỡng vàng thật 95) → vẫn TRẮNG + ghi chú
    img = make_plate((170, 215, 235))
    info = classify_plate_color(img)
    assert info.color == COLOR_WHITE
    assert "ố" in info.note


def test_empty_image():
    info = classify_plate_color(np.zeros((0, 0, 3), dtype=np.uint8))
    assert info.color == COLOR_UNKNOWN


def test_white_with_small_blue_patch():
    # Biển trắng có vùng xanh nhỏ (~20-25% nền sau khi bỏ viền) → không phải biển xanh thật
    img = make_plate((245, 245, 245))
    cv2.rectangle(img, (60, 15), (130, 41), (160, 90, 40), -1)  # vùng xanh nhỏ
    info = classify_plate_color(img)
    assert info.color == COLOR_WHITE
    assert "ít màu" in info.note or "lệch màu" in info.note


def test_yellow_light_tier_is_yellow():
    # Vàng nhạt (S ~110) vẫn phải là vàng, không bị đẩy về trắng.
    img = make_plate((130, 205, 235))
    info = classify_plate_color(img)
    assert info.color == COLOR_YELLOW


def test_low_saturation_yellow_is_still_yellow():
    # Vàng bẩn/thiếu sáng: S thấp (~85) nhưng V không quá cao → vẫn là vàng.
    bgr = cv2.cvtColor(np.uint8([[[25, 85, 140]]]), cv2.COLOR_HSV2BGR)[0, 0]
    img = make_plate(tuple(int(v) for v in bgr))
    info = classify_plate_color(img)
    assert info.color == COLOR_YELLOW


def test_blue_cast_white_plate():
    # Biển trắng bị ám xanh nhẹ toàn mặt + chữ đen → vẫn TRẮNG (không có chữ trắng)
    img = make_plate((220, 200, 160))
    info = classify_plate_color(img)
    assert info.color == COLOR_WHITE
    assert "lệch màu" in info.note or "ít màu" in info.note
