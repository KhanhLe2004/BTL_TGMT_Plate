"""Tiền xử lý đặc thù biển số Việt Nam cho OCR.

Vấn đề: ~68% biển xe máy VN là biển 2 DÒNG (vuông). Khi ép cả biển vào
ảnh OCR 1 dòng (H=32), mỗi kí tự chỉ còn 4-5px → không đọc được.

Giải pháp: tách 2 dòng theo chiều ngang rồi GHÉP NGANG (row1 | row2)
thành 1 dòng dài — đúng thứ tự kí tự của nhãn (row1 + row2).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.ocr.postprocess import PLATE_SHAPE_WIDE_RATIO, shape_from_ratio


def deskew_plate(
    image: np.ndarray,
    min_angle: float = 5.0,
    max_angle: float = 40.0,
) -> np.ndarray:
    """⚠️ DEPRECATED — KHÔNG dùng trong pipeline OCR nữa.

    Hàm cũ lấy contour sáng lớn nhất (thường là nền/kính xe chứ không phải
    biển), xoay và tạo canvas lớn hơn → làm hỏng ảnh, sai tách 2 dòng.
    Đo trên val: 125/340 ảnh bị đổi kích thước; bỏ deskew tăng VietOCR
    từ 42.4% lên 71.2% và CRNN từ 1.2% lên 52.7% (không train lại).

    Giữ hàm để tương thích import cũ; chỉ dùng nếu thực sự muốn thử nghiệm
    và phải kiểm chứng confidence OCR trước/sau. Deskew mới dùng chung cho
    VietOCR/CRNN/PARSeq nằm ở ``src.ocr.orientation.deskew_plate``.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if min(h, w) < 96:
        return image
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return image
    if not cnts:
        return image
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.10 * w * h:
        return image

    (cx, cy), _, angle = cv2.minAreaRect(best)
    # Chuẩn hoá góc về [-45, 45]. minAreaRect trả angle trong [0, 90)
    # (hoặc [-90, 0) tuỳ phiên bản OpenCV).
    a = float(angle)
    if a > 45:
        a -= 90
    if a < -45:
        a += 90
    if abs(a) < min_angle or abs(a) > max_angle:
        return image

    m = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - cx
    m[1, 2] += nh / 2 - cy
    return cv2.warpAffine(
        image, m, (nw, nh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def upscale_for_ocr(
    image: np.ndarray,
    min_side: int = 480,
    min_scale: float = 2.0,
    max_scale: float = 4.0,
) -> np.ndarray:
    """Phóng to crop nhỏ trước OCR (PaddleOCR detector cần text đủ lớn).

    CRNN/VietOCR tự resize về 32×128 nên không cần dùng hàm này.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return image
    h, w = image.shape[:2]
    short = min(h, w)
    if short >= min_side:
        return image
    scale = min(max_scale, max(min_scale, min_side / max(short, 1)))
    return cv2.resize(
        image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )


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
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return 1.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return 1.0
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


def shape_from_crop(image: np.ndarray) -> str:
    """Hình dạng biển từ chính crop OCR (nguồn duy nhất cho train/eval/inference).

    Dùng cùng phép đo với pipeline web (`measure_plate_ratio`) để tránh
    tình trạng training tách dòng khác inference.
    """
    return shape_from_ratio(measure_plate_ratio(image))


def split_two_rows(image: np.ndarray) -> np.ndarray:
    """Tách biển 2 dòng thành 2 nửa trên/dưới, ghép ngang thành 1 dòng.

    Ưu tiên tìm KHE TRỐNG thật gần giữa ảnh bằng horizontal projection;
    fallback về h//2 nếu không có khe rõ (tránh cắt vào chữ).
    """
    h = image.shape[0]
    if h < 8:
        return image
    mid = h // 2
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        proj = (th > 0).sum(axis=1)
        lo, hi = int(h * 0.30), int(h * 0.70)
        if hi - lo >= 2:
            # Tìm run toàn số 0 dài nhất quanh giữa; chọn tâm run đó.
            best_start = best_len = -1
            cur_start = -1
            for y in range(lo, hi):
                if proj[y] == 0:
                    if cur_start < 0:
                        cur_start = y
                else:
                    if cur_start >= 0:
                        if y - cur_start > best_len:
                            best_len, best_start = y - cur_start, cur_start
                        cur_start = -1
            if cur_start >= 0 and hi - cur_start > best_len:
                best_len, best_start = hi - cur_start, cur_start
            if best_len >= 2:
                mid = best_start + best_len // 2
    except Exception:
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


def layout_variants(image: np.ndarray) -> list[np.ndarray]:
    """Sinh các layout ứng viên cho 1 crop: [nguyên bản, tách 2 dòng ghép ngang].

    Dùng cho max-confidence layout selection: model tự chọn layout đọc tốt
    hơn thay vì tin vào ngưỡng w/h thủ công. Với ảnh quá thấp (<16px) chỉ
    trả về nguyên bản.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return []
    variants = [image]
    if image.shape[0] >= 16 and image.shape[1] >= 16:
        try:
            split = split_two_rows(image)
        except Exception:
            split = image
        # split_two_rows luôn hstack top/bottom; với ảnh 1 dòng nó vẫn tạo
        # ảnh khác (nửa trên | nửa dưới) — cứ đưa vào để model tự quyết định.
        if split is not None and split.size and split.shape != image.shape:
            variants.append(split)
    return variants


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



