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


_ROW_SPLIT_GAP_MIN_FRAC = 0.015   # khe tối thiểu 1.5% chiều cao
_ROW_SPLIT_VALLEY_RATIO = 0.35    # valley phải thấp hơn >=65% so với peak
_ROW_SPLIT_VALLEY_BALANCE = 0.50  # lượng mực trên/dưới phải tương đối cân
_ROW_SPLIT_GAP_BALANCE = 0.30


def _binarize_pair(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trả 2 mask: (chữ tối trên nền sáng, chữ sáng trên nền tối)."""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return 255 - th, th


def _smoothed_projection(binary: np.ndarray) -> np.ndarray:
    proj = (binary > 0).sum(axis=1).astype(np.float32)
    if proj.size == 0:
        return proj
    k = max(3, (proj.size // 25) | 1)
    return cv2.GaussianBlur(proj.reshape(-1, 1), (1, k), 0).ravel()


def _row_split_candidate(
    gray: np.ndarray, binary: np.ndarray
) -> tuple[float, int, str, float, float, int] | None:
    """Tìm 1 ứng viên điểm cắt dòng: (score, split_y, source, ratio, balance, gap_len)."""
    h, w = gray.shape[:2]
    if h < 12 or w < 8:
        return None
    proj = _smoothed_projection(binary)
    if proj.size == 0 or float(proj.max()) <= 0:
        return None

    lo, hi = max(2, int(h * 0.22)), min(h - 2, int(h * 0.78))
    if hi - lo < 2:
        return None

    # 1) Khe gần như trống: ưu tiên run dài nhất trong dải giữa.
    gap_thr = max(1.0, float(proj.max()) * 0.08)
    best_run: tuple[int, int] | None = None
    start = -1
    for y in range(lo, hi):
        if proj[y] <= gap_thr:
            if start < 0:
                start = y
        elif start >= 0:
            if best_run is None or (y - start) > (best_run[1] - best_run[0]):
                best_run = (start, y)
            start = -1
    if start >= 0 and (
        best_run is None or (hi - start) > (best_run[1] - best_run[0])
    ):
        best_run = (start, hi)

    min_gap = max(2, int(round(h * _ROW_SPLIT_GAP_MIN_FRAC)))
    if best_run is not None and (best_run[1] - best_run[0]) >= min_gap:
        split = (best_run[0] + best_run[1]) // 2
        source, gap_len = "gap", best_run[1] - best_run[0]
        ratio = 0.0
    else:
        segment = proj[lo:hi]
        split = lo + int(np.argmin(segment))
        source, gap_len = "valley", 0
        top_peak = float(proj[:split].max()) if split > 0 else 0.0
        bot_peak = float(proj[split:].max()) if split < h else 0.0
        peak = min(top_peak, bot_peak)
        ratio = float(proj[split]) / max(peak, 1e-6)

    if split <= int(h * 0.20) or split >= int(h * 0.80):
        return None
    top_ink = float(proj[:split].sum())
    bot_ink = float(proj[split:].sum())
    total = top_ink + bot_ink
    if total <= 0:
        return None
    balance = min(top_ink, bot_ink) / max(top_ink, bot_ink)
    if min(top_ink, bot_ink) / total < 0.15:
        return None

    score = balance * max(0.0, 1.0 - min(ratio, 1.0))
    score *= 1.0 - abs(split / h - 0.5)
    if source == "gap":
        score += 0.15
    return float(score), int(split), source, float(ratio), float(balance), int(gap_len)


def _find_row_split(
    image: np.ndarray, allow_valley: bool = True
) -> tuple[int | None, bool]:
    """Tìm điểm cắt 2 dòng. Trả (split_y, confident).

    confident=True: có khe/valley đủ rõ.
    confident=False: fallback h//2 (caller chỉ nên dùng cho ảnh non-wide).
    split_y=None: ảnh quá nhỏ/không hợp lệ.

    allow_valley=False: chỉ nhận khe trắng thật; valley dùng cho đếm ký tự.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None, False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.shape[0] < 12 or gray.shape[1] < 8:
        return None, False

    candidates = []
    for binary in _binarize_pair(gray):
        cand = _row_split_candidate(gray, binary)
        if cand is not None:
            candidates.append(cand)
    if candidates:
        cand = max(candidates, key=lambda c: c[0])
        score, split, source, ratio, balance, gap_len = cand
        center = gray.shape[0] // 2
        # Split quá xa tâm dễ cắt mất một dòng; chỉ nhận khi gần tâm.
        max_diff = gray.shape[0] * (0.12 if source == "gap" else 0.06)
        near_center = abs(split - center) <= max_diff
        if (
            source == "gap"
            and balance >= _ROW_SPLIT_GAP_BALANCE
            and near_center
        ):
            return split, True
        if (
            source == "valley"
            and allow_valley
            and ratio <= _ROW_SPLIT_VALLEY_RATIO
            and balance >= _ROW_SPLIT_VALLEY_BALANCE
            and near_center
        ):
            return split, True

    # Fallback cũ: caller chỉ gọi cho ảnh non-wide (shape gợi ý 2 dòng).
    return gray.shape[0] // 2, False


def limit_image_side(image: np.ndarray, max_side: int = 1280) -> np.ndarray:
    """Giới hạn cạnh dài ảnh crop trước augmentation (tránh MemoryError)."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return image
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    return cv2.resize(
        image,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def split_two_rows(image: np.ndarray) -> np.ndarray:
    """Tách biển 2 dòng thành 1 dòng (hstack top | bottom).

    Ưu tiên khe trắng thật gần tâm. Nếu không có, fallback h//2 — chỉ nên
    gọi cho ảnh non-wide (shape đã gợi ý 2 dòng); ảnh wide 1 dòng caller
    giữ nguyên. Valley không dùng ở đây để tránh cắt sai; count_row_chars
    mới dùng valley có kiểm chứng.
    """
    split, _ = _find_row_split(image, allow_valley=False)
    if split is None:
        return image

    top = image[:split]
    bottom = image[split:]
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
    trả về nguyên bản. Split chỉ dùng gap thật/h//2 an toàn; model quyết định.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return []
    variants = [image]
    if image.shape[0] >= 16 and image.shape[1] >= 16:
        try:
            split = split_two_rows(image)
        except Exception:
            split = image
        # split_two_rows có thể trả nguyên bản nếu không đủ căn cứ tách;
        # chỉ thêm khi thật sự tạo được layout khác.
        if split is not None and split.size and split.shape != image.shape:
            variants.append(split)
    return variants


def _count_chars_in_row(row: np.ndarray) -> int:
    """Đếm component giống ký tự trong 1 dòng (best-effort)."""
    if row is None or row.size == 0:
        return 0
    gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY) if row.ndim == 3 else row
    rh, rw = gray.shape[:2]
    if rh < 8 or rw < 8:
        return 0

    # Chuẩn hoá chiều cao đúng 64px (cả upscale lẫn downscale).
    target_h = 64
    target_w = max(8, int(round(rw * target_h / rh)))
    row2 = cv2.resize(
        gray, (target_w, target_h),
        interpolation=cv2.INTER_CUBIC if rh < target_h else cv2.INTER_AREA,
    )
    _, th = cv2.threshold(row2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best = 0
    for binary in (th, 255 - th):
        n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        cnt = 0
        for i in range(1, n):
            x, _, ww, hh, area = stats[i]
            if hh < target_h * 0.25 or hh > target_h * 0.98:
                continue  # quá nhỏ (dấu chấm/gạch) hoặc dính cả dòng
            if ww < target_w * 0.02 or ww > target_w * 0.35:
                continue
            if area < 15:
                continue
            aspect = hh / max(ww, 1)
            if aspect < 0.8 or aspect > 6.0:
                continue
            if x <= 1 or x + ww >= target_w - 1:
                continue  # viền trái/phải
            cnt += 1
        best = max(best, cnt)
    return best


def count_row_chars(image: np.ndarray) -> tuple[int, int]:
    """Đếm số ký tự dòng TRÊN / DÒNG DƯỚI của biển 2 dòng.

    Đây là hint best-effort, chỉ dùng khi tách dòng đủ chắc. Nếu không
    chắc, trả (0, 0) để parser quay về dùng shape.

    Phân biệt 2 dòng ô tô (top 3: "29A") vs xe máy 4 số cũ (top 4: "66-N2").
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return 0, 0
    split, confident = _find_row_split(image)
    if split is None or not confident:
        return 0, 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    top, bottom = gray[:split], gray[split:]
    if top.shape[0] == 0 or bottom.shape[0] == 0:
        return 0, 0
    return _count_chars_in_row(top), _count_chars_in_row(bottom)



