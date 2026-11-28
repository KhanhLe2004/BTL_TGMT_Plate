"""Phân loại MÀU NỀN biển số Việt Nam.

Quy ước:
  - Trắng : xe cá nhân
  - Vàng  : xe kinh doanh (taxi, xe hợp đồng, vận tải...)
  - Xanh  : xe cơ quan nhà nước
  - Đỏ    : xe quân đội

Xử lý ca khó: biển TRẮNG bị ố ngả vàng — phân biệt bằng ĐỘ BÃO HOÀ (S):
  - Biển vàng thật: S cao (thường > 100) + hue 15-38
  - Biển trắng ố  : S thấp (30-90) + V cao → vẫn coi là TRẮNG, kèm ghi chú
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COLOR_WHITE = "white"
COLOR_YELLOW = "yellow"
COLOR_BLUE = "blue"
COLOR_RED = "red"
COLOR_UNKNOWN = "unknown"

PLATE_COLOR_LABELS = {
    COLOR_WHITE: "Biển trắng — xe cá nhân",
    COLOR_YELLOW: "Biển vàng — xe kinh doanh",
    COLOR_BLUE: "Biển xanh — cơ quan nhà nước",
    COLOR_RED: "Biển đỏ — quân đội",
    COLOR_UNKNOWN: "Không xác định màu biển",
}


@dataclass
class PlateColorInfo:
    """Kết quả phân loại màu nền biển."""

    color: str = COLOR_UNKNOWN
    label: str = PLATE_COLOR_LABELS[COLOR_UNKNOWN]
    confidence: float = 0.0
    note: str = ""

    def __repr__(self) -> str:
        return f"PlateColorInfo('{self.color}', conf={self.confidence:.2f})"


# --- Ngưỡng HSV (OpenCV: H 0-180, S 0-255, V 0-255) ---
_SAT_MIN = 60          # S tối thiểu để coi là "có màu"
_VAL_MIN = 70          # loại chữ đen (V thấp)
_YELLOW_S_MIN_REAL = 70   # dưới ngưỡng này: gần như chắc chắn trắng bị ố
_YELLOW_S_CONFIDENT = 95  # vàng rõ ràng (S >= 95)
_YELLOW_WHITE_MAX_V = 190  # vàng nhạt nhưng rất sáng: ưu tiên trắng bị ố
_BLUE_RED_MIN_COLORED_FRAC = 0.35  # biển xanh/đỏ thật: nền gần như phủ kín màu
_BLUE_RED_CAST_RATIO = 0.80  # bright_S / S_med_colored > mức này = lệch màu (không có chữ trắng)
_COLORED_FRAC = 0.20   # tỉ lệ pixel màu / pixel nền để coi là biển màu
_DOMINANT_FRAC = 0.45  # tỉ lệ áp đảo của 1 nhóm màu


def classify_plate_color(image: np.ndarray) -> PlateColorInfo:
    """Phân loại màu nền biển từ ảnh crop (BGR).

    Returns:
        PlateColorInfo(color, label, confidence, note)
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return PlateColorInfo()

    img = image
    # Bỏ viền biển (12% mỗi phía) — tránh khung/đinh ốc ảnh hưởng màu
    h, w = img.shape[:2]
    mx, my = int(w * 0.12), int(h * 0.12)
    if w - 2 * mx > 10 and h - 2 * my > 6:
        img = img[my : h - my, mx : w - mx]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    hue = hsv[..., 0]

    # Nền = pixel không phải chữ đen (V > _VAL_MIN)
    bg = val > _VAL_MIN
    n_bg = int(bg.sum())
    if n_bg < 30:
        return PlateColorInfo(note="ảnh tối, không đủ pixel nền")

    colored = bg & (sat >= _SAT_MIN)
    frac_colored = float(colored.sum()) / n_bg

    # Nền chủ yếu trắng (kể cả ố vàng nhẹ — S thấp)
    if frac_colored < _COLORED_FRAC:
        conf = min(1.0, 1.0 - frac_colored)
        return PlateColorInfo(COLOR_WHITE, PLATE_COLOR_LABELS[COLOR_WHITE], round(conf, 3))

    h_col = hue[colored]
    s_col = sat[colored]
    n_col = int(colored.sum())

    masks = {
        COLOR_YELLOW: (h_col >= 15) & (h_col <= 38),
        COLOR_BLUE: (h_col >= 90) & (h_col <= 135),
        COLOR_RED: (h_col <= 10) | (h_col >= 160),
    }
    # Màu chiếm ưu thế
    best_color, best_n = COLOR_UNKNOWN, 0
    for c, m in masks.items():
        n = int(m.sum())
        if n > best_n:
            best_color, best_n = c, n

    if best_n / n_col < _DOMINANT_FRAC:
        return PlateColorInfo(
            COLOR_UNKNOWN,
            PLATE_COLOR_LABELS[COLOR_UNKNOWN],
            round(best_n / n_col, 3),
            note="màu không rõ ràng",
        )

    frac = best_n / n_col
    conf = round(min(1.0, 0.5 * frac_colored + 0.5 * frac), 3)

    # Ca khó 1: VÀNG — phân lớp theo độ bão hoà S và độ sáng V
    #   S < 70                         : trắng bị ố nhẹ → TRẮNG + ghi chú
    #   70 <= S < 95 và V >= 210       : vàng rất nhạt nhưng rất sáng → ưu tiên TRẮNG
    #   70 <= S < 95 và V < 210        : vàng nhạt/ố → VÀNG, confidence thấp hơn
    #   S >= 95                        : vàng rõ ràng
    if best_color == COLOR_YELLOW:
        yellow_mask = masks[COLOR_YELLOW]
        med_s = float(np.median(s_col[yellow_mask]))
        med_v = float(np.median(val[colored][yellow_mask])) if yellow_mask.any() else 0.0
        if med_s < _YELLOW_S_MIN_REAL:
            return PlateColorInfo(
                COLOR_WHITE,
                PLATE_COLOR_LABELS[COLOR_WHITE],
                confidence=round(conf * 0.8, 3),
                note="nền hơi ngả vàng (nghi biển trắng bị ố) — cần kiểm tra thêm",
            )
        if med_s < _YELLOW_S_CONFIDENT and med_v >= _YELLOW_WHITE_MAX_V:
            return PlateColorInfo(
                COLOR_WHITE,
                PLATE_COLOR_LABELS[COLOR_WHITE],
                confidence=round(conf * 0.75, 3),
                note="nền ngả vàng rất sáng (nghi biển trắng bị ố) — cần kiểm tra thêm",
            )
        if med_s < _YELLOW_S_CONFIDENT:
            return PlateColorInfo(
                COLOR_YELLOW,
                PLATE_COLOR_LABELS[COLOR_YELLOW],
                confidence=round(conf * 0.85, 3),
                note="vàng nhạt/nghi biển vàng kinh doanh — cần kiểm tra thêm",
            )

    # Ca khó 2: biển XANH/ĐỎ thật phải phủ kín màu (>= 35% pixel nền)
    # + có CHỮ TRẮNG: pixel sáng nhất có S THẤP HƠN HẲN nền màu
    #   (so sánh TƯƠNG ĐỐI — biển xanh đêm vẫn nhận đúng; biển trắng bị ám màu
    #    thì pixel sáng nhất chính là nền ám → tỉ lệ ~1)
    if best_color in (COLOR_BLUE, COLOR_RED):
        if frac_colored < _BLUE_RED_MIN_COLORED_FRAC:
            # Nền phần lớn trắng, chỉ ám màu nhẹ → biển trắng bị lệch màu
            return PlateColorInfo(
                COLOR_WHITE,
                PLATE_COLOR_LABELS[COLOR_WHITE],
                confidence=round(conf * 0.7, 3),
                note="nền ít màu (nghi biển trắng bị ám màu) — cần kiểm tra thêm",
            )
        v_bg = val[bg]
        bright = bg & (val >= np.percentile(v_bg, 92))
        if int(bright.sum()) >= 10:
            bright_sat = float(np.median(sat[bright]))
            med_s_colored = float(np.median(s_col)) if n_col else 0.0
            if med_s_colored > 0 and (bright_sat / med_s_colored) > _BLUE_RED_CAST_RATIO:
                return PlateColorInfo(
                    COLOR_WHITE,
                    PLATE_COLOR_LABELS[COLOR_WHITE],
                    confidence=round(conf * 0.7, 3),
                    note="ánh sáng gây lệch màu (nghi biển trắng) — cần kiểm tra thêm",
                )

    return PlateColorInfo(best_color, PLATE_COLOR_LABELS[best_color], conf)
