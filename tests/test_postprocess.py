"""Unit test chuẩn hoá định dạng biển số VN (theo Thông tư 24/2023)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr import postprocess as pp


def test_confusion_fix():
    assert pp.fix_confusions("29O1925I1") == "290192511"
    assert pp.fix_confusions("MD123456") == "MĐ123456"
    # Đ lẻ (không trong cụm MĐ/TĐ) → D
    assert pp.fix_confusions("29Đ12345") == "29D12345"


def test_confusion_order_ocr_i_as_1():
    # Bug thứ tự: OCR đọc "29MDI12345" (I thay 1) — phải sửa I→1 TRƯỚC
    # rồi mới nhận diện MD→MĐ, nếu không sẽ mất dấu Đ và trượt EMOTO
    info = pp.parse_plate("29MDI12345")
    assert info.plate_type == pp.PLATE_TYPE_EMOTO
    assert info.formatted == "29-MĐ1-123.45"


def test_normalize_removes_noise():
    assert pp.normalize_raw("29N1-925.11") == "29N192511"
    assert pp.normalize_raw(" 30A 123.45 ") == "30A12345"


# ---------- Ô TÔ ----------
def test_car_special_series():
    info = pp.parse_plate("29LD12345")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "29LD-123.45"


def test_car_special_series_td():
    # TĐ = xe thí điểm (Thông tư 24/2023); OCR có thể đọc D thay Đ
    for raw in ("29TĐ12345", "29TD12345"):
        info = pp.parse_plate(raw)
        assert info.plate_type == pp.PLATE_TYPE_CAR, raw
        assert info.formatted == "29TĐ-123.45", raw


def test_car_special_series_hc():
    info = pp.parse_plate("29HC12345")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "29HC-123.45"


def test_8char_ambiguous_default_car():
    # Không có thông tin shape → mặc định ô tô (định dạng chuẩn 30A-123.45)
    info = pp.parse_plate("30A12345")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "30A-123.45"
    assert "xe máy" in info.note


def test_8char_wide_plate_is_car():
    # Biển rộng (1 dòng) → ô tô
    info = pp.parse_plate("29C67236", plate_shape="wide")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "29C-672.36"


def test_8char_car2row_is_car():
    # Dải 1.25-1.5: ô tô 2 dòng (thực đo ảnh thật 1.39-1.45)
    info = pp.parse_plate("29A03494", plate_shape="car2row")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "29A-034.94"
    assert "2 dòng" in info.note


def test_8char_square_is_old_moto():
    # Aliases "square"/"tall"/"motoMid" đều là xe máy cũ
    info = pp.parse_plate("36P11481", plate_shape="square")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "36-P1-1481"


def test_8char_tall_plate_is_old_moto():
    # Biển cao (4 số xe máy cũ, thực đo 0.76-0.84) → xe máy
    info = pp.parse_plate("66N27139", plate_shape="tall")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "66-N2-7139"


def test_7char_ambiguous():
    info = pp.parse_plate("30A1234", plate_shape="wide")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "30A-1234"

    info = pp.parse_plate("30A1234", plate_shape="car2row")
    assert info.plate_type == pp.PLATE_TYPE_CAR

    # vuông/cao → xe máy 3 số cũ
    info = pp.parse_plate("29D3763", plate_shape="square")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "29-763-D3"


def test_shape_from_ratio():
    assert pp.shape_from_ratio(2.5) == "wide"
    assert pp.shape_from_ratio(1.39) == "car2row"
    assert pp.shape_from_ratio(1.21) == "motoMid"
    assert pp.shape_from_ratio(1.0) == "carA"
    assert pp.shape_from_ratio(0.5) == "tall"


def test_8char_carA_is_car():
    # Dải 0.85-1.16: ô tô 2 dòng (thực đo 30A=0.90, 51H=1.11)
    for text, expected in (("30A62539", "30A-625.39"), ("51H69362", "51H-693.62")):
        info = pp.parse_plate(text, plate_shape="carA")
        assert info.plate_type == pp.PLATE_TYPE_CAR
        assert info.formatted == expected


def test_8char_motoMid_is_old_moto():
    # Dải 1.16-1.30: xe máy 4 số cũ (thực đo 36-P1=1.21)
    info = pp.parse_plate("36P11481", plate_shape="motoMid")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "36-P1-1481"


def test_row_chars_override_shape_for_8char():
    # Shape đo sai thành motoMid nhưng dòng trên 3 / dưới 5 -> ô tô 5 số.
    info = pp.parse_plate("29A03494", plate_shape="motoMid", row_chars=(3, 5))
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "29A-034.94"
    assert "đếm dòng 3/5" in info.note

    # Shape đo sai thành car2row nhưng dòng trên 4 / dưới 4 -> xe máy 4 số cũ.
    info = pp.parse_plate("29A03494", plate_shape="car2row", row_chars=(4, 4))
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "29-A0-3494"
    assert "đếm dòng 4/4" in info.note


def test_row_chars_override_shape_for_7char():
    # 30A1234 là ô tô cũ 4 số (3/4); shape tall sai nhưng row-count xác nhận.
    info = pp.parse_plate("30A1234", plate_shape="tall", row_chars=(3, 4))
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "30A-1234"
    assert "đếm dòng 3/4" in info.note


def test_7char_old_moto_2_5_layout():
    # Xe máy 3 số cũ: top 2 số, bottom 5 ký tự.
    # Raw 31818N1 (31 / 818-N1) đi qua _RE_MOTO_REV.
    info = pp.parse_plate("31818N1", plate_shape="carA")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "31-818-N1"
    assert "2/5" in info.note

    # Raw 31P4115 (31 / P4-115), shape tall -> xe máy, chuẩn hoá 31-115-P4.
    info = pp.parse_plate("31P4115", plate_shape="tall", row_chars=(2, 5))
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "31-115-P4"


def test_7char_row_count_2_5_noise_does_not_override_car():
    # 30Y2788 thực tế là ô tô 3/4; count 2/5 là nhiễu, không được ép sang moto.
    info = pp.parse_plate("30Y2788", plate_shape="carA", row_chars=(2, 5))
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "30Y-2788"


def test_vehicle_context_car_4_4():
    # 99H1 / 5541: cùng text/shape với moto, nhưng context nói ô tô.
    info = pp.parse_plate(
        "99H15541", plate_shape="motoMid", row_chars=(4, 4), vehicle_type="car"
    )
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "99H1-5541"
    assert "ngữ cảnh" in info.note


def test_vehicle_context_moto_4_4():
    info = pp.parse_plate(
        "99H15541", plate_shape="car2row", row_chars=(4, 4), vehicle_type="moto"
    )
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "99-H1-5541"


def test_vehicle_context_car_3_5():
    info = pp.parse_plate(
        "99H15541", plate_shape="wide", row_chars=(3, 5), vehicle_type="car"
    )
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "99H-155.41"


def test_row_chars_invalid_falls_back_to_shape():
    info = pp.parse_plate("29A03494", plate_shape="motoMid", row_chars=(0, 0))
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "29-A0-3494"


# ---------- XE MÁY ----------
def test_moto_5so():
    info = pp.parse_plate("59X112345")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "59-X1-123.45"


def test_moto_new_2letters_2023():
    info = pp.parse_plate("29AA12345")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "29-AA-123.45"
    assert "2023" in info.note


def test_moto_new_2letters_35ab():
    # Biển thực tế 35-AB 204.61: phải giữ dấu gạch giữa mã tỉnh và sê-ri.
    info = pp.parse_plate("35AB20461")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "35-AB-204.61"


def test_moto_2letters_vs_car():
    # BD không thuộc sê-ri ô tô đặc biệt → xe máy mới
    info = pp.parse_plate("29BD10548")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "29-BD-105.48"


def test_moto_50cc():
    info = pp.parse_plate("29AA1234")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "29-AA-1234"
    assert "50cc" in info.note


def test_moto_old_3digit():
    info = pp.parse_plate("31P4115", plate_shape="tall")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "31-115-P4"


def test_moto_reversed_order_2row():
    # Nhãn đảo thứ tự dòng của biển 2 dòng - sửa về 31-115-P4
    info = pp.parse_plate("31115P4")
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "31-115-P4"


# ---------- XE MÁY ĐIỆN ----------
def test_electric_moto():
    info = pp.parse_plate("29MĐ123456")
    assert info.plate_type == pp.PLATE_TYPE_EMOTO
    assert info.formatted == "29-MĐ1-234.56"


def test_electric_moto_ocr_reads_D():
    info = pp.parse_plate("29MD123456")
    assert info.plate_type == pp.PLATE_TYPE_EMOTO


def test_electric_car_not_a_format():
    # Ô tô điện KHÔNG có sê-ri MĐ (dùng chung biển ô tô thường)
    info = pp.parse_plate("29MĐ12345")
    assert not info.is_valid


# ---------- BIỂN ĐẶC THÙ ----------
def test_military():
    info = pp.parse_plate("TM2576")
    assert info.plate_type == pp.PLATE_TYPE_MILITARY
    assert info.formatted == "TM-25-76"


def test_military_5digits():
    info = pp.parse_plate("TM12345")
    assert info.plate_type == pp.PLATE_TYPE_MILITARY
    assert info.formatted == "TM-123-45"


def test_diplomatic():
    info = pp.parse_plate("29506NN15")
    assert info.plate_type == pp.PLATE_TYPE_DIPLOMATIC
    assert info.formatted == "29-506-NN-15"


def test_diplomatic_cv():
    # CV = công vụ ngoại giao (Thông tư 24/2023)
    info = pp.parse_plate("29346CV01")
    assert info.plate_type == pp.PLATE_TYPE_DIPLOMATIC
    assert info.formatted == "29-346-CV-01"


# ---------- KIỂM TRA TỈNH / LỖI ----------
def test_province_28_hoa_binh_valid():
    # 28 = Hoà Bình — mã đang lưu hành, không được loại trừ
    info = pp.parse_plate("28N143135")
    assert info.is_valid
    assert info.plate_type == pp.PLATE_TYPE_MOTO
    assert info.formatted == "28-N1-431.35"


def test_province_80_trung_uong_valid():
    # 80 = cơ quan Trung ương / ngoại giao — giữ lại
    info = pp.parse_plate("80B5599")
    assert info.is_valid


def test_invalid_province():
    for raw in ("13A12345", "42A12345"):  # mã CHƯA TỪNG CẤP
        info = pp.parse_plate(raw)
        assert not info.is_valid, raw
        assert info.plate_type == pp.PLATE_TYPE_UNKNOWN


def test_ocr_confusion_on_real_plate():
    # OCR đọc O thay vì 0
    info = pp.parse_plate("3OA12345")
    assert info.is_valid
    assert info.formatted == "30A-123.45"


def test_garbage_fallback():
    info = pp.parse_plate("XYZ")
    assert not info.is_valid
    assert info.formatted == "XYZ"


def test_diplomatic_qt_not_confused_with_zero():
    info = pp.parse_plate("29506QT15")
    assert info.plate_type == pp.PLATE_TYPE_DIPLOMATIC
    assert info.formatted == "29-506-QT-15"


def test_special_car_series_4_digit_tail():
    info = pp.parse_plate("29LD1234")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "29LD-1234"


def test_repair_shape_conflict_car_a():
    # carA là dải ô tô 2 dòng; đọc dư 1 ký tự phải được sửa về ô tô.
    out, note = pp.repair_shape_conflict("59H693319", [0.4] * 9, "carA")
    assert out != "59H693319"
    assert note
