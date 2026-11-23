"""Sinh ảnh minh hoạ trực quan:

1. `create_step_grid`  — ảnh grid mô tả từng BƯỚC của pipeline xử lý ảnh
2. `create_compare_grid` — lưới so sánh kết quả nhiều tổ hợp (3×3)
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import ensure_dir
from .visualize import _get_font

_TITLE_H = 36
_PAD = 10


def _save_png(path: str, img: np.ndarray) -> None:
    """Ghi ảnh an toàn: ghi file tạm rồi replace (retry nếu bị lock)."""
    import time
    import uuid

    path = str(path)
    tmp = path + ".tmp"
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"imencode thất bại: {path}")
    buf.tofile(tmp)
    for _ in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.3)
    # Fallback: tên file mới
    alt = path.replace(".png", f"_{uuid.uuid4().hex[:6]}.png")
    os.replace(tmp, alt)


def _concat_rows(row_imgs: list[np.ndarray]) -> np.ndarray:
    """Ghép các hàng ảnh — pad trắng cho bằng chiều rộng trước khi vconcat."""
    max_w = max(r.shape[1] for r in row_imgs)
    padded = []
    for r in row_imgs:
        if r.shape[1] < max_w:
            r = cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        padded.append(r)
    return cv2.vconcat(padded)


def create_step_grid(
    steps: list[tuple[str, np.ndarray]],
    out_path: str,
    per_row: int = 5,
    target_h: int = 220,
) -> np.ndarray:
    """Ghép các ảnh theo từng bước xử lý thành 1 grid có tiêu đề.

    Args:
        steps: [(tiêu đề, ảnh BGR), ...] theo đúng thứ tự pipeline
        out_path: nơi lưu ảnh grid
        per_row: số ảnh trên 1 hàng
        target_h: chiều cao chuẩn của mỗi ảnh trong grid
    """
    # Bỏ qua các ảnh không hợp lệ (None/rỗng)
    clean_steps = [(t, img) for t, img in steps if isinstance(img, np.ndarray) and img.size > 0]
    tiles: list[np.ndarray] = []
    for title, img in clean_steps:
        tiles.append(_make_tile(title, img, target_h))

    rows = [tiles[i : i + per_row] for i in range(0, len(tiles), per_row)]
    row_imgs = []
    for row in rows:
        while len(row) < per_row:  # pad hàng cuối
            blank = np.full_like(row[0], 255)
            row.append(blank)
        row_imgs.append(cv2.hconcat(row))
    grid = _concat_rows(row_imgs)

    ensure_dir(Path(out_path).parent)
    _save_png(out_path, grid)
    return grid


def create_compare_grid(
    items: list[tuple[str, np.ndarray, bool]],
    out_path: str,
    cols: int = 3,
    target_h: int = 240,
) -> np.ndarray:
    """Lưới so sánh kết quả: viền XANH nếu đúng, ĐỎ nếu sai.

    Args:
        items: [(nhãn, ảnh BGR, đúng/sai), ...]
    """
    tiles = []
    for label, img, correct in items:
        color = (0, 180, 0) if correct else (0, 0, 220)  # BGR
        tile = _make_tile(label, img, target_h, border_color=color, border_size=5)
        tiles.append(tile)

    rows = [tiles[i : i + cols] for i in range(0, len(tiles), cols)]
    row_imgs = []
    for row in rows:
        while len(row) < cols:
            blank = np.full_like(row[0], 255)
            row.append(blank)
        row_imgs.append(cv2.hconcat(row))
    grid = _concat_rows(row_imgs)

    ensure_dir(Path(out_path).parent)
    _save_png(out_path, grid)
    return grid


def _make_tile(
    title: str,
    img: np.ndarray,
    target_h: int,
    border_color: tuple[int, int, int] | None = None,
    border_size: int = 3,
) -> np.ndarray:
    """Tạo 1 ô ảnh: tiêu đề + ảnh resize (giữ tỉ lệ) + viền tuỳ chọn."""
    h, w = img.shape[:2]
    scale = target_h / max(h, 1)
    resized = cv2.resize(img, (max(int(w * scale), 1), target_h), interpolation=cv2.INTER_AREA)

    tile_w = resized.shape[1] + 2 * _PAD
    tile = np.full((_TITLE_H + target_h + 2 * _PAD, tile_w, 3), 255, dtype=np.uint8)
    tile[_TITLE_H + _PAD : _TITLE_H + _PAD + target_h, _PAD : _PAD + resized.shape[1]] = resized

    # Tiêu đề bằng PIL (hỗ trợ tiếng Việt)
    pil = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _get_font(15)
    tw = draw.textbbox((0, 0), title, font=font)[2]
    draw.text(((tile_w - tw) // 2, 8), title, font=font, fill=(30, 30, 30))
    tile = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    if border_color is not None:
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile.shape[0] - 1), border_color, border_size)
    return tile
