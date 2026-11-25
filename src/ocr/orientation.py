"""Deskew + orientation TTA dùng chung cho VietOCR / CRNN / PARSeq.

- Deskew: ước lượng góc nghiêng nhỏ bằng projection profile của text
  (black-hat + Otsu), xoay thẳng nếu góc đủ lớn và đủ chắc.
- Orientation TTA: thử 0/90/180/270, chọn kết quả theo parse hợp lệ + confidence;
  sau đó thử thêm candidate đã deskew để không làm giảm kết quả crop đang đúng.
- Không sửa label/dataset; chỉ dùng lúc inference/eval.
"""
from __future__ import annotations

import time
from dataclasses import replace

import cv2
import numpy as np

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.postprocess import parse_plate
from src.ocr.preprocess import shape_from_crop
from src.utils.logger import get_logger

log = get_logger(__name__)

_ROTATIONS = (
    (0, None),
    (90, cv2.ROTATE_90_CLOCKWISE),
    (180, cv2.ROTATE_180),
    (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
)

# Chỉ xoay khi góc đủ lớn; dưới ngưỡng này coi như thẳng.
_MIN_DESKEW_ANGLE = 1.0
# Điểm projection phải tăng ít nhất 2% so với ảnh không xoay.
_MIN_SCORE_GAIN = 1.02
_ANGLE_MAX_SIDE = 280  # hạ kích thước để tìm góc nhanh (280 giữ đủ chi tiết text)


def _resize_for_angle(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    scale = max(h, w) / float(_ANGLE_MAX_SIDE)
    if scale <= 1.0:
        return gray
    return cv2.resize(
        gray,
        (max(8, int(round(w / scale))), max(8, int(round(h / scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _projection_score(gray: np.ndarray, angle: float) -> float:
    """Điểm 'độ nét' của projection hàng khi xoay ảnh một góc (độ)."""
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return 0.0
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rot = cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    # Bỏ viền để tránh contour nền chi phối projection.
    y0, y1 = int(h * 0.12), int(h * 0.88)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return 0.0
    roi = rot[y0:y1, x0:x1]
    # Otsu inverse: kí tự tối trên nền sáng (biển trắng/vàng) thành foreground.
    _, th = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    proj = (th > 0).sum(axis=1).astype(np.float32)
    proj -= proj.mean()
    return float(proj @ proj)


def _best_angle(gray: np.ndarray, candidates) -> tuple[float, float]:
    best_score, best_angle = -1.0, 0.0
    for angle in candidates:
        score = _projection_score(gray, float(angle))
        if score > best_score + 1e-9 or (
            abs(score - best_score) <= 1e-9 and abs(angle) < abs(best_angle)
        ):
            best_score, best_angle = score, float(angle)
    return best_score, best_angle


def estimate_plate_angle(image: np.ndarray, max_angle: float = 20.0) -> float:
    """Ước lượng góc cần xoay để thẳng biển (độ), 0 nếu không đủ chắc.

    Trả về góc áp dụng trực tiếp cho ``cv2.getRotationMatrix2D``.
    """
    if image is None or image.size == 0 or max_angle <= 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0
    gray = _resize_for_angle(gray)

    base_score = _projection_score(gray, 0.0)
    coarse = np.arange(-max_angle, max_angle + 1e-6, 2.0)
    _, coarse_angle = _best_angle(gray, coarse)
    fine = np.arange(
        max(-max_angle, coarse_angle - 2.0),
        min(max_angle, coarse_angle + 2.0) + 1e-6,
        0.5,
    )
    best_score, best_angle = _best_angle(gray, fine)

    if abs(best_angle) < _MIN_DESKEW_ANGLE:
        return 0.0
    if best_score < base_score * _MIN_SCORE_GAIN:
        return 0.0
    return float(best_angle)


def _rotate(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def deskew_plate(image: np.ndarray, max_angle: float = 20.0) -> tuple[np.ndarray, float]:
    """Xoay thẳng biển theo góc nghiêng nhỏ. Trả (ảnh, góc đã xoay)."""
    angle = estimate_plate_angle(image, max_angle=max_angle)
    if abs(angle) < _MIN_DESKEW_ANGLE:
        return image, 0.0
    return _rotate(image, angle), float(angle)


def orientation_variants(image: np.ndarray) -> list[tuple[int, np.ndarray]]:
    out = []
    for deg, code in _ROTATIONS:
        out.append((deg, image if code is None else cv2.rotate(image, code)))
    return out


def _score_result(text: str, conf: float, shape: str) -> float:
    try:
        plate = parse_plate(text, plate_shape=shape)
        valid = 2.5 if plate.is_valid else 0.0
    except Exception:
        valid = 0.0
    length = 0.25 if 5 <= len(text) <= 10 else -0.5
    return float(conf) + valid + length


def recognize_oriented(
    ocr: BaseOCR,
    image: np.ndarray,
    plate_shape: str | None = None,
    use_deskew: bool = True,
    use_tta: bool = True,
    max_angle: float = 20.0,
) -> OcrResult:
    """Nhận diện crop với deskew + 4 hướng, chọn kết quả tốt nhất."""
    if image is None or image.size == 0:
        return OcrResult(text="", confidence=0.0)

    total_ms = 0.0

    # Không TTA: deskew rồi nhận diện 1 lần.
    if not use_tta:
        base, deskew_angle = image, 0.0
        if use_deskew:
            try:
                base, deskew_angle = deskew_plate(image, max_angle=max_angle)
            except Exception as e:
                log.warning("deskew lỗi: %s", e)
        shape = plate_shape or shape_from_crop(base)
        t0 = time.perf_counter()
        r = ocr.recognize(base, plate_shape=shape)
        total_ms += (time.perf_counter() - t0) * 1000.0
        return replace(
            r,
            orientation_deg=0,
            deskew_angle=deskew_angle,
            plate_shape=shape,
            time_ms=total_ms,
        )

    # Bước 1: orientation TTA trên ảnh gốc.
    best: tuple[float, int, OcrResult, str, np.ndarray] | None = None
    for deg, variant in orientation_variants(image):
        shape = shape_from_crop(variant)
        try:
            t0 = time.perf_counter()
            r = ocr.recognize(variant, plate_shape=shape)
            total_ms += (time.perf_counter() - t0) * 1000.0
        except Exception as e:
            log.warning("OCR lỗi hướng %d: %s", deg, e)
            continue
        score = _score_result(r.text, r.confidence, shape)
        # Ưu tiên nhẹ hướng gốc khi điểm gần nhau.
        if deg == 0:
            score += 0.03
        if best is None or score > best[0]:
            best = (score, deg, r, shape, variant)

    if best is None:
        return OcrResult(text="", confidence=0.0)

    tta_deg, tta_variant = best[1], best[4]
    deskew_angle = 0.0

    def _run_deskew(variant: np.ndarray, deg: int, angle: float) -> None:
        nonlocal best, deskew_angle, total_ms
        deskewed = _rotate(variant, angle)
        dshape = shape_from_crop(deskewed)
        try:
            t0 = time.perf_counter()
            r2 = ocr.recognize(deskewed, plate_shape=dshape)
            total_ms += (time.perf_counter() - t0) * 1000.0
        except Exception as e:
            log.warning("OCR lỗi sau deskew: %s", e)
            return
        score2 = _score_result(r2.text, r2.confidence, dshape)
        if deg == 0:
            score2 += 0.03
        if score2 > best[0]:
            best = (score2, deg, r2, dshape, deskewed)
            deskew_angle = angle

    if use_deskew:
        # Candidate A: deskew ảnh gốc 0° (trường hợp phổ biến: biển hơi nghiêng).
        try:
            angle0 = estimate_plate_angle(image, max_angle=max_angle)
        except Exception as e:
            log.warning("deskew lỗi: %s", e)
            angle0 = 0.0
        if abs(angle0) >= _MIN_DESKEW_ANGLE:
            _run_deskew(image, 0, angle0)

        # Candidate B: deskew theo hướng TTA thắng (biển xoay 90/180/270 + nghiêng).
        if tta_deg != 0:
            try:
                angle_b = estimate_plate_angle(tta_variant, max_angle=max_angle)
            except Exception as e:
                log.warning("deskew lỗi: %s", e)
                angle_b = 0.0
            if abs(angle_b) >= _MIN_DESKEW_ANGLE:
                _run_deskew(tta_variant, tta_deg, angle_b)

    _, deg, r, shape, _ = best
    return replace(
        r,
        orientation_deg=deg,
        deskew_angle=deskew_angle,
        plate_shape=shape,
        time_ms=total_ms,
    )
