"""Unit test tự sửa lỗi OCR + sê-ri xe máy điện MA."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr import postprocess as pp


def test_valid_text_no_repair():
    text = "29A03494"
    out, note = pp.repair_plate_text(text, [0.9] * len(text))
    assert out == text
    assert note == ""


def test_remove_inserted_char():
    # "314A05744" thừa '4' (conf thấp) → "31A05744"
    text = "314A05744"
    confs = [0.9, 0.9, 0.3, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    out, note = pp.repair_plate_text(text, confs)
    assert out == "31A05744"
    assert "xoá" in note


def test_province_repair_46():
    # 46 không tồn tại; '6' conf thấp → thử nhầm lẫn, ưu tiên 6→9 (49 hợp lệ)
    text = "46F39534"
    confs = [0.9, 0.3] + [0.9] * 6
    out, note = pp.repair_plate_text(text, confs)
    assert out == "49F39534"
    assert note != ""


def test_ma_series_is_electric_moto():
    info = pp.parse_plate("37MA52477", plate_shape="square")
    assert info.plate_type == pp.PLATE_TYPE_EMOTO
    assert info.formatted == "37-MA-524.77"


def test_garbage_not_repaired():
    out, note = pp.repair_plate_text("XYZ", [0.9] * 3)
    assert out == "XYZ"
    assert note == ""


def test_repair_disabled_when_confident():
    # Chuỗi 7 ký tự "hợp lệ" sẵn — không đụng vào
    out, note = pp.repair_plate_text("31P4115", [0.99] * 7)
    assert out == "31P4115"
    assert note == ""


def test_shape_conflict_wide_plate_fixes_moto9():
    # Biển RỘNG nhưng text 9 ký tự dạng xe máy 5 số → xoá ký tự conf thấp nhất
    # (dữ liệu thật: "59H693319", ký tự '3' ở index 6 có conf 0.54)
    text = "59H693319"
    confs = [1.0, 1.0, 0.95, 0.98, 1.0, 1.0, 0.54, 1.0, 1.0]
    out, note = pp.repair_shape_conflict(text, confs, plate_shape="wide")
    assert out == "59H69319"
    assert "xoá" in note
    info = pp.parse_plate(out, plate_shape="wide")
    assert info.plate_type == pp.PLATE_TYPE_CAR
    assert info.formatted == "59H-693.19"


def test_shape_conflict_not_applied_for_square():
    # Biển vuông (2 dòng) + 9 ký tự xe máy 5 số = KHÔNG mâu thuẫn
    text = "29N192511"
    out, note = pp.repair_shape_conflict(text, [0.9] * 9, plate_shape="square")
    assert out == text
    assert note == ""
