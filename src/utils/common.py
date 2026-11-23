"""Các hàm tiện ích dùng chung cho toàn dự án."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

# Đường dẫn gốc dự án (BTL_Plate/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict:
    """Đọc file yaml, resolve đường dẫn tương đối so với thư mục chứa file."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def imread_unicode(path: str | Path) -> np.ndarray:
    """Đọc ảnh hỗ trợ đường dẫn chứa kí tự Unicode (tiếng Việt)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    """Ghi ảnh hỗ trợ đường dẫn Unicode."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def letterbox(img: np.ndarray, new_size: tuple[int, int] = (640, 640)) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize ảnh giữ tỉ lệ + pad xám về kích thước vuông.

    Returns:
        (ảnh đã resize, hệ số scale, (pad_w, pad_h))
    """
    h, w = img.shape[:2]
    tw, th = new_size
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (tw - nw) // 2, (th - nh) // 2
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, (pad_w, pad_h)


def resize_pad(img: np.ndarray, new_size: tuple[int, int] = (32, 128)) -> np.ndarray:
    """Resize giữ tỉ lệ + pad phải về (H, W) — dùng cho OCR crop.

    Giữ nguyên số kênh: ảnh xám (2D) → 2D, ảnh màu (3D) → 3D.
    """
    h, w = img.shape[:2]
    th, tw = new_size
    scale = min(th / h, tw / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    if nw < 1 or nh < 1:
        nw, nh = max(nw, 1), max(nh, 1)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 2:
        canvas = np.full((th, tw), 255, dtype=np.uint8)
    else:
        canvas = np.full((th, tw, img.shape[2]), 255, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = 42) -> None:
    """Cố định seed cho random/numpy/torch để train tái lập được."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


class Timer:
    """Đo thời gian thực thi (ms) — dùng trong benchmark."""

    def __init__(self) -> None:
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
