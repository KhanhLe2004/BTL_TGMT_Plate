"""Test quality gate crop OCR (không cần checkpoint thật)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.quality import is_bad_crop


def test_gate_disabled(monkeypatch):
    monkeypatch.setenv("OCR_QUALITY_GATE", "0")
    assert not is_bad_crop(np.full((32, 96, 3), 120, dtype=np.uint8))


def test_gate_tiny_crop():
    # Crop quá nhỏ luôn bị coi là không đủ biển.
    assert is_bad_crop(np.full((10, 10, 3), 120, dtype=np.uint8))


def test_gate_blank_crop():
    # Ảnh gần như đồng nhất: không đủ căn cứ, để OCR xử lý.
    assert not is_bad_crop(np.full((32, 96, 3), 120, dtype=np.uint8))


def test_gate_empty_input():
    assert not is_bad_crop(None)
    assert not is_bad_crop(np.zeros((0, 0, 3), dtype=np.uint8))
