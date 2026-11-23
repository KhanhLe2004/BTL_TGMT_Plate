"""Test metric không được âm thầm bỏ qua mẫu khi độ dài lệch."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate.metrics import accuracy, cer, edit_distance


def test_edit_distance_basic():
    assert edit_distance("ABC", "ABC") == 0
    assert edit_distance("ABC", "ABD") == 1
    assert edit_distance("", "ABC") == 3


def test_cer_rejects_length_mismatch():
    with pytest.raises(ValueError):
        cer(["A"], ["A", "B"])


def test_accuracy_rejects_length_mismatch():
    with pytest.raises(ValueError):
        accuracy(["A"], ["A", "B"])
