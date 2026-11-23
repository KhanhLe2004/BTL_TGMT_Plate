"""Regression test: pipeline_viz phải ghi FILE ảnh, không tạo thư mục cùng tên."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.pipeline_viz import create_compare_grid


def test_compare_grid_creates_file_not_directory(tmp_path):
    out = tmp_path / "grid.png"
    items = [
        ("A", np.full((40, 80, 3), 10, dtype=np.uint8), True),
        ("B", np.full((40, 80, 3), 200, dtype=np.uint8), False),
    ]
    create_compare_grid(items, str(out), cols=2)
    assert out.is_file()
    assert out.stat().st_size > 0
    assert not out.is_dir()
