"""Tiền xử lý đặc thù biển số Việt Nam cho OCR.

Vấn đề: ~68% biển xe máy VN là biển 2 DÒNG (vuông). Khi ép cả biển vào
ảnh OCR 1 dòng (H=32), mỗi kí tự chỉ còn 4-5px → không đọc được.

Giải pháp: tách 2 dòng theo chiều ngang rồi GHÉP NGANG (row1 | row2)
thành 1 dòng dài — đúng thứ tự kí tự của nhãn (row1 + row2).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.ocr.postprocess import PLATE_SHAPE_WIDE_RATIO


def is_wide_plate(image: np.ndarray) -> bool:
    """Biển 1 dòng (rộng) hay 2 dòng (vuông/cao) — theo tỉ lệ w/h."""
    h, w = image.shape[:2]
    return (w / max(h, 1)) >= PLATE_SHAPE_WIDE_RATIO


def measure_plate_ratio(image: np.ndarray) -> float:
    """Đo tỉ lệ w/h của VÙNG BIỂN SÁNG bên trong crop (ổn định hơn box detector).

    Detector box đôi khi rộng hơn biển (ảnh chụp ban đêm / box lỏng) → dùng
    tỉ lệ box dễ tách dòng sai. Tìm khung biển (vùng sáng lớn nhất) để đo.
    Fallback: tỉ lệ crop nếu không tìm thấy khung rõ ràng.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    crop_ratio = w / max(h, 1)
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return crop_ratio
    if not cnts:
        return crop_ratio
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.15 * w * h:
        return crop_ratio
    x, y, bw, bh = cv2.boundingRect(best)
    ratio = bw / max(bh, 1)
    if 0.3 <= ratio <= 6.0:
        return ratio
    return crop_ratio


def split_two_rows(image: np.ndarray) -> np.ndarray:
    """Tách biển 2 dòng thành 2 nửa trên/dưới, ghép ngang thành 1 dòng.

    Input: ảnh biển 2 dòng (H×W) — nửa trên = dòng 1, nửa dưới = dòng 2.
    Output: ảnh (H/2 × 2W) chứa dòng 1 bên trái, dòng 2 bên phải.
    """
    h = image.shape[0]
    mid = h // 2
    top = image[:mid]
    bottom = image[mid:]
    if top.shape[0] == 0 or bottom.shape[0] == 0:
        return image
    # Cân bằng chiều cao nếu lệch 1px
    hh = min(top.shape[0], bottom.shape[0])
    top, bottom = top[:hh], bottom[:hh]
    return np.hstack([top, bottom])


def to_single_line(image: np.ndarray, plate_shape: str | None = None) -> np.ndarray:
    """Chuẩn hoá biển số về dạng 1 dòng.

    Args:
        plate_shape: nếu biết hình dạng ("wide"/"car2row"/"square"/"tall")
            thì dùng trực tiếp; None → tự đo tỉ lệ vùng biển.
    """
    if plate_shape is not None:
        return image if plate_shape == "wide" else split_two_rows(image)
    return image if is_wide_plate(image) else split_two_rows(image)


def count_row_chars(image: np.ndarray) -> tuple[int, int]:
    """Đếm số ký tự dòng TRÊN / DÒNG DƯỚI của biển 2 dòng.

    Phân biệt 2 dòng ô tô (top 3: "29A") vs xe máy 4 số cũ (top 4: "66-N2").
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    mid = h // 2
    top, bottom = gray[:mid], gray[mid:]

    def _count(row: np.ndarray) -> int:
        if row.size == 0:
            return 0
        rh, rw = row.shape
        scale = max(1, int(round(64 / max(rh, 1))))  # chuẩn hoá chiều cao ~64
        row2 = cv2.resize(row, (rw * scale, rh * scale), interpolation=cv2.INTER_CUBIC)
        _, th = cv2.threshold(row2, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(th)
        cnt = 0
        for i in range(1, n):
            _, _, ww, hh, area = stats[i]
            if hh < row2.shape[0] * 0.35 or area < 25:
                continue  # nhiễu / nét ngang
            if ww < 2 or ww > row2.shape[1] * 0.45:
                continue  # quá to = dính cả cụm
            cnt += 1
        return cnt

    return _count(top), _count(bottom)


def load_bbox_shape_map(det_labels_dir) -> dict[str, str]:
    """Map tên crop OCR (xe_XXXX_pN.jpg) → hình dạng biển từ bbox detection gốc.

    Dùng cho dataset train: chính xác hơn tỉ lệ crop (crop bị pad khi tạo).
    """
    from pathlib import Path

    from src.ocr.postprocess import shape_from_ratio

    shapes: dict[str, str] = {}
    det_labels_dir = Path(det_labels_dir)
    for lbl in det_labels_dir.glob("*/*.txt"):
        if lbl.name == "classes.txt":
            continue
        with open(lbl, encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        for i, line in enumerate(lines):
            parts = line.split()
            if len(parts) >= 5:
                w, h = float(parts[3]), float(parts[4])
                shapes[f"{lbl.stem}_p{i}.jpg"] = shape_from_ratio(w / max(h, 1e-9))
    return shapes
