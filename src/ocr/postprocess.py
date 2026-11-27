"""Chuẩn hoá & phân loại biển số Việt Nam từ chuỗi kí tự thô của OCR.

Quy tắc theo Thông tư 24/2023/TT-BCA + các định dạng cũ vẫn lưu hành:

  - Ô tô          : 30A-123.45      (raw 8 kí tự: 2 số + 1 chữ + 5 số)
  - Ô tô 2 chữ sê-ri: 29LD-123.45   (LD, KT, CD, RM, MK, DA...)
  - Ô tô cũ 4 số  : 30A-1234        (7 kí tự — TRÙNG dạng với xe máy cũ 3 số)
  - Xe máy (2023+): 29-AA-123.45    (2 CHỮ CÁI sê-ri, 9 kí tự)
  - Xe máy 5 số   : 59-X1-123.45    (2010–2023, 9 kí tự)
  - Xe máy 4 số cũ: 29-P4-1234      (1996–2010, 8 kí tự, biển 2 dòng)
  - Xe máy 3 số cũ: 29-115-P4       (trước 1996, 7 kí tự, biển 2 dòng)
  - Xe máy <50cc  : 29-AA-1234      (8 kí tự: 2 chữ cái + 4 số)
  - Xe máy điện   : 29-MĐ1-123.45   (10 kí tự — SÊ-RI MĐ CHỈ CHO XE MÁY ĐIỆN)
  - Quân đội      : TM-25-76        (2 chữ cái + 4 số, nhóm 2-2)
  - Ngoại giao    : 29-506-NN-15    (NN/NG/QT)

LƯU Ý QUY ĐỊNH:
  - Chữ cái sê-ri KHÔNG dùng: I, J, O, Q, W (dễ nhầm số 1/0).
  - Chữ Đ CHỈ xuất hiện trong cụm MĐ (xe máy điện).
  - Ô tô điện KHÔNG có sê-ri riêng — dùng chung biển ô tô thường.
  - Đuôi ô tô tối đa 5 số (không tồn tại 6 số).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ---- Loại biển số ----
PLATE_TYPE_CAR = "o_to"
PLATE_TYPE_MOTO = "xe_may"
PLATE_TYPE_EMOTO = "xe_may_dien"
PLATE_TYPE_MILITARY = "quan_doi"
PLATE_TYPE_DIPLOMATIC = "ngoai_giao"
PLATE_TYPE_UNKNOWN = "unknown"

# ---- Chữ cái sê-ri hợp lệ (bỏ I, J, O, Q, W) ----
_SERIES = "ABCDEFGHKLMNPRSTUVXYZ"

# ---- Sê-ri 2 chữ cái CỦA Ô TÔ (Thông tư 24/2023, Điều 37) ----
# LD: liên doanh | KT: quân đội làm kinh tế | CD: chuyên dùng | RM: rơ-moóc
# MK: máy kéo | DA: dự án | HC: phạm vi hạn chế | TĐ: xe thí điểm | LB: chuyên dùng cũ
CAR_SPECIAL_SERIES = {"LD", "KT", "CD", "RM", "MK", "DA", "HC", "TĐ", "LB"}

# ---- Hằng số nhận dạng hình dạng biển số (theo tỉ lệ w/h vùng biển sáng) ----
# 5 dải — HIỆU CHỈNH TỪ MẪU THỰC TẾ ĐÃ XÁC NHẬN (9 biển):
#   (ô tô: 30A=0.90, 51H=1.11, 29A=1.45, 35A=1.74, 15A=3.72...;
#    xe máy cũ: 66-N2=0.76, 66-N4=0.76, 53-P1=0.64, 36-P1=1.21)
#   - tall     : w/h < 0.85           → xe máy 4 số cũ
#   - carA     : 0.85 <= w/h < 1.16   → ô tô 2 dòng
#   - motoMid  : 1.16 <= w/h < 1.30   → xe máy 4 số cũ
#   - car2row  : 1.30 <= w/h < 1.50   → ô tô 2 dòng
#   - wide     : w/h >= 1.50          → ô tô 1 dòng
# ⚠️ Đây là ngưỡng hiệu chỉnh trên mẫu nhỏ — UI luôn hiển thị ghi chú nhập nhằng.
PLATE_SHAPE_WIDE_RATIO = 1.5
PLATE_SHAPE_CAR2ROW_RATIO = 1.3
PLATE_SHAPE_MOTOMID_RATIO = 1.16
PLATE_SHAPE_CARA_RATIO = 0.85
PLATE_SHAPE_TALL_RATIO = 0.85

# Các shape được hiểu là XE MÁY (cũ); còn lại là ô tô
MOTO_LIKE_SHAPES = {"tall", "square", "motoMid"}


def shape_from_ratio(ratio: float) -> str:
    """Chuyển tỉ lệ w/h → 'wide' | 'car2row' | 'motoMid' | 'carA' | 'tall'."""
    if ratio >= PLATE_SHAPE_WIDE_RATIO:
        return "wide"
    if ratio >= PLATE_SHAPE_CAR2ROW_RATIO:
        return "car2row"
    if ratio >= PLATE_SHAPE_MOTOMID_RATIO:
        return "motoMid"
    if ratio >= PLATE_SHAPE_CARA_RATIO:
        return "carA"
    return "tall"

# ---- Sê-ri 2 chữ cái XE MÁY ĐIỆN (đời mới — người dùng xác nhận MA) ----
E_MOTO_SERIES = {"MA", "MB", "MC"}

# ---- Mã tỉnh hợp lệ: 11..99, loại trừ mã CHƯA TỪNG CẤP ----
# 28 = Hoà Bình, 80 = cơ quan Trung ương → GIỮ LẠI (vẫn lưu hành)
_UNUSED_PROVINCES = {"13", "42", "44", "45", "46", "87", "91", "96"}
_VALID_PROVINCES = {str(c) for c in range(11, 100)} - _UNUSED_PROVINCES

# ---- Sửa lỗi OCR: kí tự KHÔNG tồn tại trên biển số dân sự VN ----
CONFUSION_MAP = str.maketrans({"O": "0", "Q": "0", "I": "1", "J": "1", "W": "V"})


@dataclass
class PlateInfo:
    """Thông tin biển số sau chuẩn hoá."""

    raw: str                    # chuỗi gốc OCR đọc được
    cleaned: str = ""           # sau khi sửa kí tự nhầm
    formatted: str = ""         # định dạng hiển thị chuẩn (30A-123.45)
    plate_type: str = PLATE_TYPE_UNKNOWN
    is_valid: bool = False      # có khớp định dạng VN không
    note: str = ""              # ghi chú (vd: "biển cũ", "nhập nhằng với ô tô")

    def __repr__(self) -> str:
        return f"PlateInfo('{self.formatted}', type={self.plate_type}, valid={self.is_valid})"


# ============================================================
# Các pattern regex — áp dụng theo thứ tự (cụ thể trước)
# S = [ABCDEFGHKLMNPSTUVXYZ]
# ============================================================

# Biển ngoại giao / nước ngoài: 29-506-NN-15 (NG | NN | QT | CV)
_RE_DIPLOMATIC = re.compile(rf"^(\d{{2}})(\d{{3}})(NG|NN|QT|CV)(\d{{2,3}})$")
# Biển quân đội: TM-25-76 (6 kí tự raw, bắt đầu bằng 2 chữ cái)
_RE_MILITARY = re.compile(rf"^([A-Z]{{2}})(\d{{4,5}})$")
# Xe máy điện: 29MĐ123456 (10 kí tự) — sê-ri MĐ chỉ cấp cho xe máy điện
_RE_EMOTO = re.compile(r"^(\d{2})MĐ(\d)(\d{3})(\d{2})$")
# 9 kí tự, 2 chữ cái: xe máy mới 2023+ (29AA12345) HOẶC ô tô sê-ri đặc biệt (29LD12345, 29TĐ12345)
_RE_MOTO_NEW2 = re.compile(rf"^(\d{{2}})([{_SERIES}]{{2}}|TĐ)(\d{{5}})$")
# 9 kí tự, 1 chữ + 1 số: xe máy 5 số (59X112345)
_RE_MOTO_5SO = re.compile(rf"^(\d{{2}})([{_SERIES}])(\d)(\d{{3}})(\d{{2}})$")
# 8 kí tự, 2 chữ cái: xe máy <50cc (29AA1234)
_RE_MOTO_50CC = re.compile(rf"^(\d{{2}})([{_SERIES}]{{2}})(\d{{4}})$")
# 8 kí tự, 1 chữ + 5 số: NHẬP NHẰNG về MẶT VĂN BẢN giữa:
#   - ô tô 5 số (29C-672.36, biển 1 DÒNG rộng ~2:1)
#   - xe máy 4 số cũ (29-C6-7236, biển 2 DÒNG vuông ~1:1)
# → phân biệt bằng TỈ LỆ CROP (wide_plate), xem parse_plate
_RE_8CHAR_AMB = re.compile(rf"^(\d{{2}})([{_SERIES}])(\d{{5}})$")
# 7 kí tự, 1 chữ + 4 số: NHẬP NHẰNG giữa:
#   - ô tô cũ 4 số (29D-3763, biển 1 dòng)
#   - xe máy 3 số cũ (29-763-D3, biển 2 dòng, bố cục 2/5)
_RE_7CHAR_AMB = re.compile(rf"^(\d{{2}})([{_SERIES}])(\d{{4}})$")
# 7 kí tự, 2 dòng: xe máy 3 số cũ có bố cục 2/5 (top 2 số, bottom 5 ký tự):
#   31 / 818-N1 -> raw 31818N1 -> 31-818-N1
# (không phải định dạng chuẩn — chỉ dùng sửa lỗi thứ tự đọc của OCR/nhãn)
_RE_MOTO_REV = re.compile(rf"^(\d{{2}})(\d{{3}})([{_SERIES}])(\d)$")


def _format_tail(digits: str) -> str:
    """Chèn dấu chấm vào phần số đuôi: 12345 → 123.45."""
    if len(digits) == 5:
        return f"{digits[:3]}.{digits[3:]}"
    return digits


def fix_confusions(text: str) -> str:
    """Sửa các kí tự không tồn tại trên biển số VN (O→0, I→1, W→V...).

    THỨ TỰ QUAN TRỌNG:
      1. Sửa nhầm chữ/số TRƯỚC (I→1, O→0...) — nếu OCR đọc "29MDI12345",
         phải thành "29MD112345" đã rồi mới nhận diện được cụm MD.
      2. Sau đó mới chuyển MD/TD → MĐ/TĐ (xe máy điện / xe thí điểm).
      3. Cuối cùng, Đ lẻ (ngoài MĐ/TĐ) → D.
    """
    text = text.upper().strip()
    # Bảo vệ token ngoại giao QT trước khi Q→0 (Q không có trên biển dân sự,
    # nhưng QT là sê-ri hợp lệ của biển ngoại giao).
    text = re.sub(r"QT", "\uE000T", text)
    text = text.translate(CONFUSION_MAP)
    text = text.replace("\uE000T", "QT")
    text = re.sub(r"^(\d{0,2})MD(?=\d)", lambda m: m.group(1) + "MĐ", text)
    text = re.sub(r"^(\d{0,2})TD(?=\d)", lambda m: m.group(1) + "TĐ", text)
    text = re.sub(r"(?<![MT])Đ", "D", text)
    return text


def normalize_raw(text: str) -> str:
    """Bỏ kí tự lạ, giữ lại A-Z, 0-9, Đ."""
    cleaned = "".join(ch for ch in text.upper() if ch.isalnum() or ch == "Đ")
    return fix_confusions(cleaned)


def _check_province(cleaned: str, info: PlateInfo) -> bool:
    """Kiểm tra mã tỉnh (chỉ áp dụng cho biển bắt đầu bằng 2 số)."""
    province = cleaned[:2]
    if province not in _VALID_PROVINCES:
        info.is_valid = False
        info.plate_type = PLATE_TYPE_UNKNOWN
        info.note = f"mã tỉnh {province} không hợp lệ"
        return False
    return True


def _row_char_type_hint(
    cleaned: str, row_chars: tuple[int, int] | None
) -> str | None:
    """Suy loại xe từ số ký tự dòng trên/dưới (hint best-effort).

    Chỉ trả 'car'/'moto' khi số đếm khớp pattern rõ; còn lại trả None.
    """
    if not row_chars:
        return None
    try:
        top, bottom = int(row_chars[0]), int(row_chars[1])
    except (TypeError, ValueError, IndexError):
        return None
    if top <= 0 or bottom <= 0:
        return None

    if len(cleaned) == 8:
        # Ô tô 5 số: dòng trên 3 (29A), dòng dưới 5 (03494)
        if 5 <= bottom <= 6 and top <= 3:
            return "car"
        # Xe máy 4 số cũ: dòng trên 4 (66N2), dòng dưới 4 (7139)
        if 4 <= top <= 5 and 3 <= bottom <= 4:
            return "moto"
    elif len(cleaned) == 7:
        # Dạng 2 số + 1 chữ + 4 số (30A1234) là ô tô cũ 4 số: trên 3, dưới 4.
        # Count 2/5 không đủ tin để ép moto vì có thể là nhiễu (30Y2788 thật
        # ra là ô tô 3/4). Xe máy 3 số cũ 2/5 để shape/_RE_MOTO_REV quyết định.
        if 3 <= top <= 4 and 4 <= bottom <= 5:
            return "car"
    return None


def parse_plate(
    raw_text: str,
    plate_shape: str | None = None,
    row_chars: tuple[int, int] | None = None,
    vehicle_type: str | None = None,
) -> PlateInfo:
    """Phân tích chuỗi thô của OCR → PlateInfo (định dạng + loại xe).

    Args:
        raw_text: chuỗi kí tự thô OCR đọc được.
        plate_shape: hình dạng biển số (gỡ NHẬP NHẰNG văn bản):
            - "wide"   = biển rộng 1 dòng  → Ô TÔ
            - "car2row"= biển ô tô 2 dòng
            - "carA"   = dải nhập nhằng giữa ô tô 2 dòng và xe máy cũ
            - "square"/"tall"/"motoMid" = biển 2 dòng → XE MÁY cũ
            - None     = không có thông tin ảnh → mặc định Ô TÔ (định dạng chuẩn)
                          kèm ghi chú nhập nhằng.
        row_chars: (số ký tự dòng trên, số ký tự dòng dưới) nếu đếm được.
            Dùng để phân biệt 8 ký tự ô tô 5 số (3/5) vs xe máy 4 số cũ (4/4).
            Với 7 ký tự, ô tô cũ 4 số là 3/4; xe máy 3 số cũ có bố cục 2/5
            nhưng raw (vd 31818N1) đi qua _RE_MOTO_REV.
        vehicle_type: "car"/"moto" lấy từ ngữ cảnh phương tiện (detector/classifier).
            Với 8 ký tự 4/4, đây là tín hiệu quyết định vì text/shape giống nhau.
    """
    raw = raw_text.strip()
    cleaned = normalize_raw(raw)
    info = PlateInfo(raw=raw, cleaned=cleaned)

    if not cleaned:
        info.note = "rỗng"
        return info

    m = _RE_DIPLOMATIC.fullmatch(cleaned)
    if m:
        info.plate_type = PLATE_TYPE_DIPLOMATIC
        info.formatted = f"{m[1]}-{m[2]}-{m[3]}-{m[4]}"
        info.is_valid = True
        if not _check_province(cleaned, info):
            pass
        return info

    m = _RE_MILITARY.fullmatch(cleaned)
    if m:
        info.plate_type = PLATE_TYPE_MILITARY
        tail = m[2]
        # Biển quân đội in theo nhóm: AB-12-34 (4 số) hoặc AB-123-45 (5 số).
        if len(tail) == 4:
            tail = f"{tail[:2]}-{tail[2:]}"
        elif len(tail) == 5:
            tail = f"{tail[:3]}-{tail[3:]}"
        info.formatted = f"{m[1]}-{tail}"
        info.is_valid = True
        return info

    m = _RE_EMOTO.fullmatch(cleaned)
    if m:
        info.plate_type = PLATE_TYPE_EMOTO
        info.formatted = f"{m[1]}-MĐ{m[2]}-{m[3]}.{m[4]}"
        info.is_valid = True
        _check_province(cleaned, info)
        return info

    m = _RE_MOTO_NEW2.fullmatch(cleaned)
    if m:
        series = m[2]
        tail = _format_tail(m[3])
        if series in CAR_SPECIAL_SERIES:
            info.plate_type = PLATE_TYPE_CAR
            info.formatted = f"{m[1]}{series}-{tail}"
            info.note = f"sê-ri ô tô đặc biệt ({series})"
        elif series in E_MOTO_SERIES:
            info.plate_type = PLATE_TYPE_EMOTO
            info.formatted = f"{m[1]}-{series}-{tail}"
            info.note = f"xe máy điện (sê-ri mới {series})"
        else:
            info.plate_type = PLATE_TYPE_MOTO
            info.formatted = f"{m[1]}-{series}-{tail}"
            info.note = "xe máy 2 chữ cái (từ 2023)"
        info.is_valid = True
        _check_province(cleaned, info)
        return info

    m = _RE_MOTO_5SO.fullmatch(cleaned)
    if m:
        info.plate_type = PLATE_TYPE_MOTO
        info.formatted = f"{m[1]}-{m[2]}{m[3]}-{m[4]}.{m[5]}"
        info.is_valid = True
        _check_province(cleaned, info)
        return info

    m = _RE_MOTO_50CC.fullmatch(cleaned)
    if m:
        if m[2] in CAR_SPECIAL_SERIES:
            # Sê-ri đặc biệt của ô tô (LD/KT/CD...) với đuôi 4 số kiểu cũ.
            info.plate_type = PLATE_TYPE_CAR
            info.formatted = f"{m[1]}{m[2]}-{m[3]}"
            info.note = f"sê-ri ô tô đặc biệt ({m[2]}, đuôi 4 số)"
        else:
            info.plate_type = PLATE_TYPE_MOTO
            info.formatted = f"{m[1]}-{m[2]}-{m[3]}"
            info.note = "xe máy <50cc"
        info.is_valid = True
        _check_province(cleaned, info)
        return info

    m = _RE_8CHAR_AMB.fullmatch(cleaned)
    if m:
        # 8 ký tự 1 chữ (vd "30A62539" ô tô / "66N27139" xe máy cũ):
        #   ưu tiên ngữ cảnh phương tiện, rồi số ký tự dòng, cuối cùng là shape.
        hint = _row_char_type_hint(cleaned, row_chars)
        hint_note = (
            f"đếm dòng {row_chars[0]}/{row_chars[1]}"
            if hint is not None and row_chars is not None
            else ""
        )
        if vehicle_type == "car":
            info.plate_type = PLATE_TYPE_CAR
            # 4/4: ô tô cũ 2 ký tự series + 4 số (99H1-5541).
            # 3/5: ô tô 1 ký tự series + 5 số (30E-660.82).
            if row_chars is not None and row_chars[0] >= 4 and row_chars[1] >= 4:
                info.formatted = f"{m[1]}{m[2]}{m[3][0]}-{m[3][1:]}"
                info.note = "ô tô 4 số cũ (2 ký tự series, ngữ cảnh phương tiện)"
            else:
                info.formatted = f"{m[1]}{m[2]}-{_format_tail(m[3])}"
                info.note = "ô tô 2 dòng (ngữ cảnh phương tiện)"
        elif vehicle_type == "moto":
            info.plate_type = PLATE_TYPE_MOTO
            info.formatted = f"{m[1]}-{m[2]}{m[3][0]}-{m[3][1:]}"
            info.note = "xe máy 4 số cũ (ngữ cảnh phương tiện)"
        elif hint == "moto" or (hint is None and plate_shape in MOTO_LIKE_SHAPES):
            info.plate_type = PLATE_TYPE_MOTO
            info.formatted = f"{m[1]}-{m[2]}{m[3][0]}-{m[3][1:]}"
            if hint == "moto":
                info.note = f"xe máy 4 số cũ ({hint_note})"
            else:
                info.note = f"xe máy 4 số cũ — nếu là ô tô: {m[1]}{m[2]}-{_format_tail(m[3])}"
        else:
            info.plate_type = PLATE_TYPE_CAR
            info.formatted = f"{m[1]}{m[2]}-{_format_tail(m[3])}"
            if hint == "car":
                info.note = f"ô tô 2 dòng ({hint_note})"
            elif plate_shape == "car2row":
                info.note = "ô tô biển 2 dòng"
            elif plate_shape == "carA":
                info.note = (
                    f"ô tô 2 dòng (dải hình dạng nhập nhằng — nếu là xe máy cũ: "
                    f"{m[1]}-{m[2]}{m[3][0]}-{m[3][1:]})"
                )
            elif plate_shape is None:
                info.note = f"có thể là xe máy cũ: {m[1]}-{m[2]}{m[3][0]}-{m[3][1:]}"
        info.is_valid = True
        _check_province(cleaned, info)
        return info

    m = _RE_7CHAR_AMB.fullmatch(cleaned)
    if m:
        # Dạng 2 số + 1 chữ + 4 số:
        #   - ô tô cũ 4 số (30Y-2788): top 3 / bottom 4
        #   - xe máy 3 số cũ (31-115-P4): top 2 / bottom 5
        # Row-count 7 ký tự dễ nhiễu nên chỉ dùng để xác nhận ô tô (3/4);
        # xe máy 3 số cũ dạng 2/5 thường có raw 31818N1 -> _RE_MOTO_REV.
        hint = _row_char_type_hint(cleaned, row_chars)
        hint_note = (
            f"đếm dòng {row_chars[0]}/{row_chars[1]}"
            if hint is not None and row_chars is not None
            else ""
        )
        if hint != "car" and plate_shape in MOTO_LIKE_SHAPES:
            info.plate_type = PLATE_TYPE_MOTO
            info.formatted = f"{m[1]}-{m[3][1:]}-{m[2]}{m[3][0]}"
            info.note = f"xe máy 3 số cũ — nếu là ô tô cũ: {m[1]}{m[2]}-{m[3]}"
        else:
            info.plate_type = PLATE_TYPE_CAR
            info.formatted = f"{m[1]}{m[2]}-{m[3]}"
            if hint == "car":
                info.note = f"ô tô cũ 4 số ({hint_note})"
            elif plate_shape is None:
                info.note = f"có thể là xe máy cũ: {m[1]}-{m[3][1:]}-{m[2]}{m[3][0]}"
        info.is_valid = True
        _check_province(cleaned, info)
        return info

    m = _RE_MOTO_REV.fullmatch(cleaned)
    if m:
        # Bố cục 2/5: top 2 số, bottom 5 ký tự (vd 31 / 818-N1).
        info.plate_type = PLATE_TYPE_MOTO
        info.formatted = f"{m[1]}-{m[2]}-{m[3]}{m[4]}"
        info.is_valid = True
        info.note = (
            f"xe máy 3 số cũ (bố cục 2/5: "
            f"{m[1]} / {m[2]}-{m[3]}{m[4]})"
        )
        _check_province(cleaned, info)
        return info

    # Fallback: không khớp định dạng VN
    info.formatted = cleaned
    if len(cleaned) >= 2 and cleaned[:2].isdigit():
        info.formatted = f"{cleaned[:2]}-{cleaned[2:]}"
    info.note = info.note or "không khớp định dạng VN"
    return info


def is_valid_vn_plate(text: str) -> bool:
    """Kiểm tra nhanh chuỗi có khớp định dạng biển số VN không."""
    return parse_plate(text).is_valid


# ============================================================
# TỰ SỬA LỖI OCR (dùng confidence từng ký tự)
# ============================================================
# Ký tự dễ đọc nhầm (đặt ký tự hay nhầm nhất lên đầu — 6↔9 ưu tiên)
_OCR_CONFUSIONS = {
    "0": "OQD8",
    "1": "7IL47",
    "2": "7Z",
    "3": "8",
    "4": "A9",
    "5": "6S",
    "6": "985G",
    "7": "12T",
    "8": "036B",
    "9": "460",
    "A": "4",
    "B": "8",
    "C": "G",
    "D": "0",
    "E": "F",
    "F": "E",
    "G": "6C",
    "H": "N",
    "L": "1",
    "M": "N",
    "N": "MH",
    "O": "0",
    "P": "R",
    "R": "P",
    "S": "5",
    "T": "7",
    "U": "V",
    "V": "U",
    "X": "K",
    "Z": "2",
}


def _looks_valid(text: str) -> bool:
    """Chuỗi có khớp MỘT định dạng biển VN hợp lệ không (chỉ xét định dạng)."""
    info = parse_plate(text)
    return info.is_valid and info.plate_type != PLATE_TYPE_UNKNOWN


def repair_plate_text(
    text: str,
    char_confs: list[float] | None = None,
    max_tries: int = 60,
) -> tuple[str, str]:
    """Tự sửa lỗi OCR dựa trên confidence từng ký tự.

    Chiến lược (dừng khi tìm được chuỗi hợp lệ):
      1. Xoá ký tự THỪA có conf thấp (lỗi insertion, vd "314A05744")
      2. Xoá 2 ký tự nếu cả 2 conf rất thấp
      3. Thay 1 ký tự nghi ngờ bằng ký tự dễ nhầm (6↔9, A↔4...)
      4. Sửa mã tỉnh không tồn tại (vd 46→49)

    Returns:
        (text_mới, ghi_chú). Ghi chú rỗng nếu không sửa gì.
    """
    raw = text.strip()
    cleaned = normalize_raw(raw)
    if not cleaned:
        return raw, ""
    if _looks_valid(cleaned):
        return raw, ""

    confs = list(char_confs or [])
    if len(confs) != len(cleaned):
        # căn lại cho khớp (phòng trường hợp normalize đổi độ dài)
        confs = (confs + [0.5] * len(cleaned))[: len(cleaned)]

    tries = 0
    order = sorted(range(len(cleaned)), key=lambda i: confs[i])
    low_positions = [i for i in order if confs[i] < 0.6][:6]

    def _try(cand: str, note: str) -> tuple[str, str] | None:
        nonlocal tries
        tries += 1
        if _looks_valid(cand):
            return cand, note
        return None

    # 1) Xoá 1 ký tự thừa (ưu tiên conf thấp)
    for i in low_positions:
        if len(cleaned) - 1 < 7:
            break
        res = _try(cleaned[:i] + cleaned[i + 1 :], f"đã xoá ký tự thừa '{cleaned[i]}' (OCR đọc dư)")
        if res:
            return res
        if tries >= max_tries:
            return raw, ""

    # 1b) Thử xoá mọi vị trí theo conf TĂNG DẦN — tránh xoá 2 số đầu (mã tỉnh)
    #     trừ khi conf rất thấp (< 0.3)
    for include_province in (False, True):
        for i in order:
            if i in low_positions or len(cleaned) - 1 < 7:
                continue
            if not include_province and i <= 1 and confs[i] >= 0.3:
                continue
            res = _try(cleaned[:i] + cleaned[i + 1 :], f"đã xoá ký tự '{cleaned[i]}' (nghi OCR dư)")
            if res:
                return res
            if tries >= max_tries:
                return raw, ""

    # 2) Xoá 2 ký tự conf rất thấp
    very_low = [i for i in low_positions if confs[i] < 0.45][:3]
    for a in range(len(very_low)):
        for b in range(a + 1, len(very_low)):
            i, j = sorted((very_low[a], very_low[b]), reverse=True)
            cand = cleaned[:j] + cleaned[j + 1 :]
            cand = cand[:i] + cand[i + 1 :]
            res = _try(cand, "đã xoá 2 ký tự nhiễu (OCR đọc dư)")
            if res:
                return res
            if tries >= max_tries:
                return raw, ""

    # 3) Thay 1 ký tự nghi ngờ bằng ký tự dễ nhầm
    for i in low_positions:
        for alt in _OCR_CONFUSIONS.get(cleaned[i], ""):
            if alt == cleaned[i]:
                continue
            cand = cleaned[:i] + alt + cleaned[i + 1 :]
            res = _try(cand, f"đã sửa '{cleaned[i]}'→'{alt}' (OCR nhầm ký tự)")
            if res:
                return res
            if tries >= max_tries:
                return raw, ""

    # 4) Sửa mã tỉnh (2 số đầu) — chỉ khi vị trí đó conf thấp
    if len(cleaned) >= 7:
        for pos in (1, 0):
            if confs[pos] >= 0.6:
                continue
            for d in "0123456789":
                if d == cleaned[pos]:
                    continue
                cand = cleaned[:pos] + d + cleaned[pos + 1 :]
                res = _try(cand, f"đã sửa mã tỉnh {cleaned[:2]}→{cand[:2]} (có thể sai, cần kiểm tra)")
                if res:
                    return res
                if tries >= max_tries:
                    return raw, ""

    return raw, ""


def repair_shape_conflict(
    text: str,
    char_confs: list[float] | None = None,
    plate_shape: str | None = None,
    row_chars: tuple[int, int] | None = None,
) -> tuple[str, str]:
    """Sửa mâu thuẫn giữa HÌNH DẠNG biển và định dạng text.

    Trường hợp thực tế: biển RỘNG (ô tô) nhưng OCR đọc 9 ký tự dạng xe máy
    5 số (vd "59H693319") — do đọc dư 1 ký tự. Thử xoá 1 ký tự (ưu tiên
    conf thấp) để về định dạng ô tô hợp lệ.

    Returns:
        (text_mới, ghi_chú). Không sửa được → giữ nguyên, ghi chú rỗng.
    """
    if plate_shape not in ("wide", "car2row", "carA"):
        return text, ""
    cleaned = normalize_raw(text)
    info = parse_plate(cleaned, plate_shape=plate_shape, row_chars=row_chars)
    if not info.is_valid or info.plate_type != PLATE_TYPE_MOTO or len(cleaned) != 9:
        return text, ""

    confs = list(char_confs or [])
    if len(confs) != len(cleaned):
        confs = [1.0] * len(cleaned)

    # Chỉ sửa khi model THẬT SỰ không chắc (có ký tự conf thấp).
    # Nếu mọi ký tự đều tự tin → tin text gốc (tránh phá biển xe máy hợp lệ).
    if min(confs) >= 0.7:
        return text, ""

    # Thử xoá ký tự theo conf TĂNG DẦN — ký tự OCR đọc dư thường conf thấp
    order = sorted(range(len(cleaned)), key=lambda i: confs[i])
    for i in order:
        if i <= 1:  # không xoá mã tỉnh
            continue
        cand = cleaned[:i] + cleaned[i + 1 :]
        cinfo = parse_plate(cand, plate_shape=plate_shape, row_chars=row_chars)
        if cinfo.is_valid and cinfo.plate_type == PLATE_TYPE_CAR:
            return cand, f"biển rộng — đã xoá ký tự '{cleaned[i]}' (sửa về ô tô)"
    return text, ""
