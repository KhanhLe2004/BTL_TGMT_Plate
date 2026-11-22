"""Vẽ bounding box + text (hỗ trợ Unicode tiếng Việt) lên ảnh."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Màu viền theo loại xe
PLATE_TYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "o_to": (255, 128, 0),        # cam
    "xe_may": (0, 200, 0),        # xanh lá
    "xe_may_dien": (200, 0, 200), # tím
    "quan_doi": (0, 0, 220),      # đỏ
    "ngoai_giao": (0, 215, 255),  # vàng
    "unknown": (128, 128, 128),   # xám
}
_DEFAULT_COLOR = (0, 0, 255)  # đỏ (BGR)

_FONT_PATHS = [
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _FONT_PATHS:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_boxes(
    image: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    texts: list[str] | None = None,
    confidences: list[float] | None = None,
    plate_types: list[str] | None = None,
    thickness: int = 2,
) -> np.ndarray:
    """Vẽ boxes + text lên ảnh BGR, trả về ảnh BGR đã vẽ.

    Args:
        image: ảnh BGR gốc
        boxes: danh sách (x1, y1, x2, y2)
        texts: nhãn cho mỗi box (biển số đã đọc)
        confidences: confidence từng box
        plate_types: loại xe (o_to/xe_may/...) → màu viền tương ứng
    """
    img = image.copy()
    texts = texts or [""] * len(boxes)
    confidences = confidences or [None] * len(boxes)
    plate_types = plate_types or [None] * len(boxes)

    for box, text, conf, ptype in zip(boxes, texts, confidences, plate_types):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        color = PLATE_TYPE_COLORS.get(ptype or "unknown", _DEFAULT_COLOR)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label = text
        if conf is not None:
            label = f"{text} ({conf:.2f})" if text else f"{conf:.2f}"
        if label:
            img = _draw_text(img, label, x1, max(y1 - 24, 0), color)

    return img


def _draw_text(img_bgr: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> np.ndarray:
    """Vẽ text Unicode bằng PIL lên ảnh BGR."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _get_font(18)

    # Kích thước hộp nền
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle([x, y, x + tw + 8, y + th + 6], fill=(*color, 255))
    draw.text((x + 4, y + 2), text, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
