"""Tạo slide thuyết trình cho BTL nhận diện biển số xe Việt Nam.

Chạy từ thư mục gốc dự án:
    python docs/baocao/make_slides.py

Đầu ra:
    docs/baocao/BTL_TGMT.pptx
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
HINH = ROOT / "docs" / "baocao" / "hinh"
OUT = ROOT / "docs" / "baocao" / "BTL_TGMT.pptx"

# Bảng màu lấy theo tinh thần mẫu slide: trắng, navy, xanh nhạt.
NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
LIGHT_BLUE = RGBColor(0xD9, 0xE2, 0xF3)
PALE_BLUE = RGBColor(0xF2, 0xF7, 0xFC)
VERY_LIGHT = RGBColor(0xEA, 0xF3, 0xFB)
GRAY = RGBColor(0x59, 0x59, 0x59)
MID_GRAY = RGBColor(0x7F, 0x7F, 0x7F)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
GREEN = RGBColor(0x54, 0x82, 0x35)
RED = RGBColor(0xC0, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Times New Roman"

prs = Presentation()
prs.slide_width = Inches(20)
prs.slide_height = Inches(11.25)
BLANK = prs.slide_layouts[6]

prs.core_properties.title = "Nhận diện biển số xe Việt Nam"
prs.core_properties.author = "Nhóm 13"
prs.core_properties.subject = "Bài tập lớn Thị giác máy tính"
prs.core_properties.comments = "Slide thuyết trình dựa trên báo cáo BTL_TGMT.docx"


def set_font(run, size, bold=False, color=NAVY, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def add_rich_runs(paragraph, text, size, color=NAVY, bold=False, italic=False):
    """Cho phép **đoạn in đậm** trong text."""
    parts = str(text).split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        run = paragraph.add_run()
        run.text = part
        set_font(run, size, bold=bold or (i % 2 == 1), color=color, italic=italic)


def add_text(slide, x, y, w, h, text, size=20, color=NAVY, bold=False,
             italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.0, space_after=0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = str(text).split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        add_rich_runs(p, line, size, color=color, bold=bold, italic=italic)
    return box


def add_bullets(slide, x, y, w, h, items, size=19, color=NAVY,
                accent=BLUE, space_after=6, line_spacing=1.02):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for idx, item in enumerate(items):
        level, text = item if isinstance(item, tuple) else (0, item)
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.30 + 0.30 * level))))
        pPr.set("indent", str(int(-Inches(0.22))))
        prefix = "•  " if level == 0 else "–  "
        r = p.add_run()
        r.text = prefix
        set_font(r, size if level == 0 else size - 1.5, bold=True, color=accent)
        add_rich_runs(
            p, text,
            size if level == 0 else size - 1.5,
            color=color,
        )
    return box


def add_shape(slide, shape_type, x, y, w, h, fill=None, line=None, line_width=0.75):
    shape = slide.shapes.add_shape(
        shape_type, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    return shape


def add_footer(slide, idx):
    line = add_shape(
        slide, MSO_SHAPE.RECTANGLE, 0.8, 10.78, 18.4, 0.012,
        fill=LIGHT_BLUE,
    )
    line.name = "footer-line"
    add_text(slide, 0.82, 10.88, 10.5, 0.25,
             "Nhóm 13 · Nhận diện biển số xe Việt Nam · Thị giác máy tính",
             size=9.5, color=MID_GRAY)
    add_text(slide, 17.8, 10.86, 1.4, 0.28, f"{idx:02d}", size=9.5,
             color=MID_GRAY, align=PP_ALIGN.RIGHT)


def add_source(slide, x, y, w, text):
    add_text(slide, x, y, w, 0.3, text, size=9.5, color=MID_GRAY, italic=True)


def add_content_slide(title, part, idx, title_size=29):
    slide = prs.slides.add_slide(BLANK)
    add_text(slide, 0.84, 0.26, 12.5, 0.3, part.upper(), size=10.5,
             color=BLUE, bold=True)
    add_shape(slide, MSO_SHAPE.RECTANGLE, 0.8, 0.62, 0.075, 0.62, fill=BLUE)
    add_text(slide, 1.02, 0.55, 17.8, 0.78, title, size=title_size,
             color=NAVY, bold=True)
    add_shape(slide, MSO_SHAPE.RECTANGLE, 0.8, 1.42, 18.4, 0.012,
              fill=LIGHT_BLUE)
    add_footer(slide, idx)
    return slide


def add_picture_fit(slide, path, x, y, w, h, border=True, border_color=LIGHT_BLUE):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    left = x + (w - pw) / 2
    top = y + (h - ph) / 2
    pic = slide.shapes.add_picture(
        str(path), Inches(left), Inches(top), Inches(pw), Inches(ph)
    )
    if border:
        pic.line.color.rgb = border_color
        pic.line.width = Pt(0.75)
    return left, top, pw, ph


def add_image_card(slide, path, x, y, w, h, pad=0.1, border=LIGHT_BLUE,
                   shadow=False):
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
              fill=WHITE, line=border, line_width=0.75)
    add_picture_fit(slide, path, x + pad, y + pad, w - 2 * pad, h - 2 * pad,
                    border=False)


def add_stat_card(slide, x, y, w, h, number, label, accent=BLUE):
    add_shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h,
              fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
    add_text(slide, x + 0.15, y + 0.12, w - 0.3, 0.62, number,
             size=30, color=accent, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, x + 0.12, y + 0.82, w - 0.24, 0.52, label,
             size=12.5, color=GRAY, align=PP_ALIGN.CENTER)


def add_table(slide, data, x, y, w, h, col_widths=None, font_size=14,
              header_size=14, first_col_bold=False,
              aligns=None, header_fill=NAVY, body_fill_a=WHITE,
              body_fill_b=PALE_BLUE, text_color=NAVY):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    table = shape.table
    table.first_row = True
    table.horz_banding = False
    if col_widths:
        for j, cw in enumerate(col_widths):
            table.columns[j].width = Inches(cw)
    header_h = 0.55
    body_h = min(0.85, max(0.35, (h - header_h) / max(1, rows - 1)))
    table.rows[0].height = Inches(header_h)
    for i in range(1, rows):
        table.rows[i].height = Inches(body_h)
    for i in range(rows):
        for j in range(cols):
            cell = table.cell(i, j)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = body_fill_a if i % 2 == 1 else body_fill_b
            tf = cell.text_frame
            tf.word_wrap = True
            tf.clear()
            p = tf.paragraphs[0]
            if aligns:
                p.alignment = aligns[j]
            else:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            add_rich_runs(
                p, data[i][j],
                header_size if i == 0 else font_size,
                color=WHITE if i == 0 else text_color,
                bold=(i == 0) or (first_col_bold and j == 0),
            )
    return table


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ============================================================
# 1. TITLE
# ============================================================
t = prs.slides.add_slide(BLANK)

add_shape(t, MSO_SHAPE.OVAL, -1.9, -2.7, 7.0, 7.0, fill=VERY_LIGHT)
add_shape(t, MSO_SHAPE.OVAL, 16.7, 8.8, 5.2, 5.2, fill=VERY_LIGHT)
add_shape(t, MSO_SHAPE.ROUNDED_RECTANGLE, -1.45, 4.55, 2.15, 4.45,
          fill=BLUE)
add_text(t, 0.75, 9.95, 3.8, 0.55, "»»»»»", size=36, color=BLUE, bold=True)

if (HINH / "logo_utc.jpg").exists():
    add_picture_fit(t, HINH / "logo_utc.jpg", 18.15, 0.35, 1.15, 1.15,
                    border=False)

add_text(t, 0.9, 0.45, 15.0, 0.32,
         "TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI", size=14, color=NAVY, bold=True)
add_text(t, 0.9, 0.82, 15.0, 0.3,
         "KHOA CÔNG NGHỆ THÔNG TIN", size=11.5, color=GRAY)
add_text(t, 0.9, 1.72, 15.5, 0.35,
         "BÀI TẬP LỚN · HỌC PHẦN THỊ GIÁC MÁY TÍNH", size=13,
         color=BLUE, bold=True)
add_text(t, 0.9, 2.28, 16.8, 2.1,
         "NHẬN DIỆN BIỂN SỐ XE\nVIỆT NAM",
         size=44, color=NAVY, bold=True, line_spacing=0.95)
add_text(t, 0.9, 4.55, 15.0, 0.5,
         "Từ ảnh thực tế đến chuỗi biển số có cấu trúc",
         size=20, color=GRAY, italic=True)
add_shape(t, MSO_SHAPE.RECTANGLE, 0.9, 5.28, 3.4, 0.045, fill=BLUE)

add_text(t, 0.9, 6.1, 2.0, 0.35, "GVHD:", size=17, color=NAVY, bold=True)
add_text(t, 2.1, 6.1, 6.0, 0.35, "Ts. Đào Thị Lệ Thủy", size=17, color=NAVY)
add_text(t, 0.9, 6.62, 2.0, 0.35, "Lớp:", size=17, color=NAVY, bold=True)
add_text(t, 2.1, 6.62, 4.0, 0.35, "N03", size=17, color=NAVY)
add_text(t, 0.9, 7.14, 2.0, 0.35, "Nhóm:", size=17, color=NAVY, bold=True)
add_text(t, 2.1, 7.14, 4.0, 0.35, "13", size=17, color=NAVY)

add_text(t, 10.15, 6.08, 8.0, 0.35,
         "SINH VIÊN THỰC HIỆN", size=11.5, color=BLUE, bold=True)
add_text(t, 10.15, 6.62, 8.4, 1.55,
         "221230878 — Lê Sĩ Khánh\n"
         "221230877 — Đoàn Duy Khánh\n"
         "221230764 — Hồ Văn Cường",
         size=17, color=NAVY, line_spacing=1.15)
add_text(t, 0.9, 10.25, 7.0, 0.3, "Hà Nội, 2026", size=11, color=MID_GRAY)

notes(t, "Chào thầy/cô và các bạn. Nhóm 13 trình bày bài tập lớn Nhận diện biển số xe Việt Nam. "
         "Bài toán gồm phát hiện vị trí biển và nhận dạng chuỗi ký tự, hướng tới một pipeline end-to-end có demo web.")

# ============================================================
# 2. AGENDA
# ============================================================
s = prs.slides.add_slide(BLANK)
add_text(s, 0.84, 0.26, 12.5, 0.3, "TỔNG QUAN", size=10.5, color=BLUE, bold=True)
add_shape(s, MSO_SHAPE.RECTANGLE, 0.8, 0.62, 0.075, 0.62, fill=BLUE)
add_text(s, 1.02, 0.55, 17.8, 0.78, "Nội dung trình bày", size=30,
         color=NAVY, bold=True)
add_shape(s, MSO_SHAPE.RECTANGLE, 0.8, 1.42, 18.4, 0.012, fill=LIGHT_BLUE)
add_footer(s, 2)

agenda = [
    ("01", "Bài toán & dữ liệu", "Đặc thù biển số Việt Nam, bộ dữ liệu tự chụp và cách chia tập."),
    ("02", "Sáu mô hình & pipeline", "Ba detector, ba mô hình OCR, chiến lược baseline và transfer learning."),
    ("03", "Thực nghiệm & kết quả", "mAP, Accuracy, CER, ma trận nhầm lẫn và thời gian xử lý."),
    ("04", "Demo & kết luận", "Ứng dụng web, đánh đổi thiết kế, hạn chế và hướng phát triển."),
]
positions = [(0.9, 1.9), (10.2, 1.9), (0.9, 5.2), (10.2, 5.2)]
for (num, title, desc), (x, y) in zip(agenda, positions):
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, 8.8, 2.8,
              fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
    add_text(s, x + 0.35, y + 0.18, 1.4, 0.7, num, size=30, color=BLUE, bold=True)
    add_text(s, x + 1.55, y + 0.22, 6.8, 0.5, title, size=22, color=NAVY, bold=True)
    add_text(s, x + 1.55, y + 0.82, 6.8, 1.4, desc, size=15, color=GRAY,
             line_spacing=1.05)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 1.5, 8.55, 17.0, 1.1,
          fill=VERY_LIGHT, line=None)
add_text(s, 1.8, 8.78, 16.4, 0.65,
         "Mục tiêu: so sánh 6 mô hình trên cùng tập test, xây dựng pipeline end-to-end và demo web.",
         size=17, color=NAVY, italic=True, align=PP_ALIGN.CENTER)
notes(s, "Bố cục gồm bốn phần: bài toán và dữ liệu; sáu mô hình và pipeline; kết quả thực nghiệm; demo và kết luận.")

# ============================================================
# 3. BÀI TOÁN
# ============================================================
s = add_content_slide("Bài toán nhận diện biển số Việt Nam",
                      "Phần 1 · Bài toán & dữ liệu", 3)
add_text(s, 0.85, 1.7, 9.2, 1.15,
         "Từ một ảnh chụp phương tiện, xác định vị trí biển số và đọc ra chuỗi ký tự có cấu trúc.",
         size=22, color=NAVY, bold=True, line_spacing=1.05)
add_bullets(s, 0.85, 3.15, 9.4, 3.7, [
    "**ALPR** phục vụ giám sát giao thông, bãi đỗ, thu phí và kiểm soát ra vào.",
    "Bài toán gồm hai giai đoạn: **phát hiện biển** → **nhận dạng ký tự**.",
    "Khó hơn OCR thông thường: biển nhỏ, nghiêng, mờ, ngược sáng hoặc bị che.",
    "Nhiều thế hệ định dạng cùng lưu hành; ô tô và xe máy khác bố cục.",
    "Đầu ra có cấu trúc: hộp bao, chuỗi, loại biển, confidence và thời gian.",
], size=18, space_after=9)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 7.45, 9.2, 1.35,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 7.6, 8.7, 1.0,
         "**Đặc thù Việt Nam:** 7–10 ký tự, một dòng/hai dòng, ký tự dễ nhầm 0–O–D–Q, 8–B, 5–S, 6–9–8, H–N–M.",
         size=15.5, color=NAVY, line_spacing=1.05)
add_picture_fit(s, HINH / "f31_vidu_crop.png", 10.45, 1.7, 9.0, 4.9)
add_source(s, 10.45, 6.72, 9.0,
           "Nguồn: BTL_TGMT.docx — ví dụ crop biển số trong bộ dữ liệu")
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 10.45, 7.45, 9.0, 1.35,
          fill=NAVY, line=None)
add_text(s, 10.7, 7.6, 8.5, 1.05,
         "Hướng tiếp cận: phát hiện → nhận dạng → hậu xử lý theo định dạng biển số Việt Nam.",
         size=17, color=WHITE, bold=True, line_spacing=1.05)
notes(s, "Điểm khó của bài toán không chỉ là OCR mà còn là hình dạng, số dòng và định dạng biển. "
         "Vì vậy nhóm chọn pipeline hai giai đoạn và hậu xử lý theo luật định dạng Việt Nam.")

# ============================================================
# 4. MỤC TIÊU & PHẠM VI
# ============================================================
s = add_content_slide("Mục tiêu & phạm vi", "Phần 1 · Bài toán & dữ liệu", 4)
add_text(s, 0.85, 1.65, 12.0, 0.45,
         "Bốn mục tiêu của đề tài", size=20, color=BLUE, bold=True)
goals = [
    ("01", "Bộ dữ liệu", "Ảnh tự chụp + nhãn phát hiện và nhãn chuỗi ký tự.\n4.018 ảnh phát hiện / 5.244 crop OCR."),
    ("02", "Sáu mô hình", "Một baseline from-scratch và hai mô hình transfer cho mỗi bài toán.\nYOLOv8n/11s; CRNN/VietOCR/PARSeq."),
    ("03", "Đánh giá", "Cùng tập test, cùng metric: mAP@0,5; mAP@0,5:0,95; Accuracy; CER; ms/ảnh."),
    ("04", "Ứng dụng", "Pipeline end-to-end và giao diện web demo.\nFastAPI + React: Test, So sánh, Lịch sử."),
]
pos = [(0.85, 2.25), (10.25, 2.25), (0.85, 4.55), (10.25, 4.55)]
for (num, title, desc), (x, y) in zip(goals, pos):
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, 8.7, 1.95,
              fill=WHITE, line=LIGHT_BLUE, line_width=0.75)
    add_text(s, x + 0.25, y + 0.18, 1.0, 0.55, num, size=22, color=BLUE, bold=True)
    add_text(s, x + 1.1, y + 0.18, 7.1, 0.45, title, size=20, color=NAVY, bold=True)
    add_text(s, x + 1.1, y + 0.72, 7.1, 0.95, desc, size=14.5, color=GRAY,
             line_spacing=1.0)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 6.9, 18.1, 2.0,
          fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 7.1, 3.3, 0.4, "PHẠM VI", size=13, color=BLUE, bold=True)
add_bullets(s, 1.1, 7.48, 17.4, 1.7, [
    "Ảnh tĩnh JPG do nhóm tự chụp từ camera; chưa xử lý video thời gian thực và tracking.",
    "Demo bật thêm lọc crop bị cắt/nửa biển và bộ phân xử ngữ cảnh xe cho biển 8 ký tự nhập nhằng.",
    "Các thành phần chỉ dùng cho demo không tham gia đánh giá 6 mô hình.",
], size=15.5, space_after=4)
notes(s, "Mục tiêu là so sánh công bằng sáu mô hình, không chỉ chạy một mô hình tốt nhất. "
         "Phạm vi là ảnh tĩnh; các bộ lọc của demo được tách khỏi đánh giá để tránh làm sai lệch kết quả.")

# ============================================================
# 5. ĐẶC ĐIỂM BIỂN SỐ
# ============================================================
s = add_content_slide("Đặc điểm biển số & thách thức", "Phần 1 · Bài toán & dữ liệu", 5)
plate_rows = [
    ["Dạng biển", "Ví dụ", "Số ký tự"],
    ["Ô tô một dòng", "30A-123.45", "8"],
    ["Ô tô cũ 4 số", "30A-1234", "7"],
    ["Xe máy 5 số", "59-X1-123.45", "9"],
    ["Xe máy 4 số cũ", "29-P4-1234", "8"],
    ["Xe máy điện", "29-MĐ1-123.45", "10"],
    ["Quân đội / ngoại giao", "TM-25-76 / 29-506-NN-15", "5–10"],
]
add_table(s, plate_rows, 0.85, 1.72, 9.35, 4.9,
          col_widths=[3.25, 4.1, 2.0], font_size=14.5, header_size=14.5)
add_source(s, 0.85, 6.75, 9.3, "Nguồn: BTL_TGMT.docx — Bảng 1-2")

add_text(s, 10.75, 1.7, 8.1, 0.45, "Thách thức chính", size=21, color=NAVY, bold=True)
add_bullets(s, 10.75, 2.3, 8.1, 4.8, [
    "Nhập nhằng 7/8/9 ký tự giữa ô tô và xe máy cũ.",
    "Hai dòng / một dòng, tỷ lệ và khoảng cách ký tự khác nhau.",
    "Ký tự dễ nhầm khi mờ, nghiêng, ngược sáng: 8–9, 0–8, 5–6, 3–2.",
    "Biển bị cắt hoặc che khuất → OCR thiếu/thừa ký tự.",
    "Dữ liệu thực tế mất cân bằng giữa các định dạng.",
], size=17, space_after=9)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 10.75, 7.35, 8.0, 1.55,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 11.0, 7.55, 7.5, 1.15,
         "→ Kết hợp hình dạng, số ký tự từng dòng, màu nền và ngữ cảnh xe để chọn định dạng.",
         size=16, color=NAVY, bold=True, line_spacing=1.05)
notes(s, "Bảng này giải thích vì sao cùng một chuỗi 8 ký tự có thể là ô tô hoặc xe máy cũ. "
         "Hình dạng và số ký tự từng dòng là tín hiệu quan trọng, không chỉ chuỗi OCR.")

# ============================================================
# 6. DATASET
# ============================================================
s = add_content_slide("Bộ dữ liệu tự chụp & quy mô", "Phần 1 · Bài toán & dữ liệu", 6)
stats = [
    ("4.018", "ảnh phát hiện"),
    ("5.244", "crop nhận dạng"),
    ("3", "tập train / val / test"),
    ("100%", "ảnh JPG tự chụp"),
]
for i, (num, label) in enumerate(stats):
    add_stat_card(s, 0.8 + i * 4.72, 1.55, 4.35, 1.45, num, label)
add_picture_fit(s, HINH / "f32_so_bien_tren_anh.png", 0.8, 3.35, 8.9, 4.75)
add_source(s, 0.8, 8.15, 8.8,
           "Nguồn: BTL_TGMT.docx — Hình 3-1. Số biển số trên mỗi ảnh")
add_picture_fit(s, HINH / "f33_do_dai_nhan.png", 10.2, 3.35, 8.9, 4.75)
add_source(s, 10.2, 8.15, 8.8,
           "Nguồn: BTL_TGMT.docx — Hình 3-2. Độ dài nhãn văn bản")
add_bullets(s, 0.8, 8.6, 18.3, 1.55, [
    "Ảnh tự chụp từ camera, chỉ JPG; gán nhãn phát hiện bằng LabelImg, nhãn OCR được rà soát thủ công.",
    "Chia nhóm 80/10/10; crop cùng nguồn hoặc cùng chuỗi được đưa vào cùng một tập để tránh rò rỉ.",
    "Độ dài nhãn tập trung ở 8–9 ký tự; biển 6–7 và 10 ký tự ít hơn, phản ánh dữ liệu thực tế.",
], size=14.5, space_after=3)
notes(s, "Tổng cộng 4.018 ảnh phát hiện và 5.244 crop OCR. Điểm quan trọng là chia theo nhóm nguồn/chuỗi, "
         "không để cùng một biển xuất hiện ở cả train và test. Phân bố 8–9 ký tự chiếm đa số.")

# ============================================================
# 7. PIPELINE
# ============================================================
s = add_content_slide("Pipeline end-to-end", "Phần 2 · Sáu mô hình & pipeline", 7)
add_bullets(s, 0.85, 1.7, 10.7, 6.8, [
    "**Phát hiện:** 3 detector YOLO; confidence 0,25; NMS IoU 0,5; bỏ box nhỏ/trùng.",
    "**Crop:** đệm 2% mỗi cạnh để giữ viền ký tự.",
    "**OCR:** CRNN / VietOCR / PARSeq; thử 0° → 90° → 180° → 270°; dừng sớm nếu confidence ≥ 0,88.",
    "**Hậu xử lý:** ghép biển hai dòng, sửa ký tự theo confidence, chuẩn hóa định dạng Việt Nam.",
    "**Đầu ra:** bbox, chuỗi thô/chuẩn hóa, loại biển, confidence, thời gian xử lý.",
    "**Đánh giá:** cùng pipeline cho 6 mô hình; benchmark đo 9 tổ hợp detector × OCR.",
    "**Warm-up:** chạy một lượt trước khi đo để loại bỏ độ trễ khởi tạo CUDA.",
], size=17, space_after=8)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 5.15, 9.0, 1.15,
          fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 5.3, 8.5, 0.8,
         "**3 detector × 3 OCR = 9 tổ hợp** — cùng pipeline cho đánh giá và demo.",
         size=15, color=NAVY, line_spacing=1.0)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 7.55, 10.5, 1.2,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 7.7, 10.0, 0.9,
         "**Demo bật thêm:** lọc crop bị cắt/nửa biển (giữ crop, bỏ OCR) và phân xử ngữ cảnh xe cho biển 8 ký tự nhập nhằng.",
         size=15.5, color=NAVY, line_spacing=1.05)
add_image_card(s, HINH / "f41_pipeline.png", 12.5, 1.45, 6.7, 8.8, pad=0.08)
add_source(s, 12.5, 10.3, 6.7,
           "Nguồn: BTL_TGMT.docx — Hình 4-1. Sơ đồ pipeline")
notes(s, "Pipeline dùng chung cho đánh giá và benchmark. Các bộ lọc chất lượng crop và ngữ cảnh xe chỉ bật trong demo, "
         "không dùng khi đánh giá sáu mô hình.")

# ============================================================
# 8. SÁU MÔ HÌNH
# ============================================================
s = add_content_slide("Sáu mô hình, một pipeline", "Phần 2 · Sáu mô hình & pipeline", 8)
model_rows = [
    ["Bài toán", "Baseline from-scratch", "Transfer 1", "Transfer 2"],
    ["Phát hiện biển số", "YOLOv8n scratch\n3,16M", "YOLOv8n COCO\n3,14M", "YOLOv11s COCO\n9,43M"],
    ["Nhận dạng ký tự", "CRNN baseline\n10,03M", "VietOCR\n37,5M", "PARSeq\n23,8M"],
]
add_table(s, model_rows, 0.85, 1.7, 18.2, 2.9,
          col_widths=[3.7, 4.7, 4.7, 4.7], font_size=17, header_size=15)
add_source(s, 0.85, 4.75, 18.0, "Nguồn: BTL_TGMT.docx — Bảng 4-1")
add_bullets(s, 0.85, 5.2, 18.1, 2.6, [
    "Cùng dữ liệu, cùng tập test, cùng metric cho cả ba mô hình trong mỗi bài toán.",
    "**Detector:** YOLOv8n scratch và YOLOv8n COCO cùng kiến trúc, chỉ khác khởi tạo → đo ảnh hưởng của pretrained.",
    "**OCR:** CRNN nhỏ huấn luyện từ đầu; VietOCR và PARSeq là hai mô hình lớn hơn có pretrained.",
], size=17, space_after=10)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 8.15, 18.15, 1.0,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 8.32, 17.6, 0.7,
         "**Điểm mấu chốt:** kết quả phản ánh kiến trúc + recipe huấn luyện, chưa phải ablation kiến trúc thuần.",
         size=16.5, color=NAVY, line_spacing=1.05)
notes(s, "Đây là xương sống của báo cáo: ba detector và ba mô hình OCR. "
         "Cặp YOLOv8n scratch/COCO giúp tách riêng ảnh hưởng pretrained; CRNN là baseline cho bài toán chuỗi.")

# ============================================================
# 9. KIẾN TRÚC DETECTOR
# ============================================================
s = add_content_slide("Phát hiện: YOLOv8n và YOLOv11s",
                      "Phần 2 · Sáu mô hình & pipeline", 9)
add_image_card(s, HINH / "f21_yolov8n_arch.png", 0.65, 1.5, 9.2, 6.35, pad=0.06)
add_text(s, 0.65, 7.95, 9.2, 0.3, "YOLOv8n — dùng cho cả scratch và COCO",
         size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_image_card(s, HINH / "f22_yolov11s_arch.png", 10.15, 1.5, 9.2, 6.35, pad=0.06)
add_text(s, 10.15, 7.95, 9.2, 0.3, "YOLOv11s COCO",
         size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_bullets(s, 0.85, 8.4, 18.2, 2.2, [
    "**YOLOv8n:** CSPDarknet + C2f, PAN-FPN, decoupled head, DFL; 3,16M (scratch) / 3,14M (COCO); 8,7 GFLOPs.",
    "**YOLOv11s:** C3k2 + C2PSA, width 0,50; 9,43M tham số; 21,4 GFLOPs.",
    "Cùng input 640, ba mức đặc trưng P3/P4/P5; khác biệt chính là dung lượng và attention.",
], size=14.5, space_after=4)
add_source(s, 0.85, 10.45, 18.0,
           "Nguồn: BTL_TGMT.docx — Hình 2-1, Hình 2-2")
notes(s, "Hai kiến trúc dùng cùng giao diện phát hiện ba mức P3/P4/P5. YOLOv11s tăng dung lượng và thêm C2PSA, "
         "đổi lại chậm hơn và nặng hơn YOLOv8n.")

# ============================================================
# 10. CRNN
# ============================================================
s = add_content_slide("Nhận dạng: CRNN baseline",
                      "Phần 2 · Sáu mô hình & pipeline", 10)
add_image_card(s, HINH / "f23_crnn_arch.png", 0.8, 1.5, 12.6, 6.9, pad=0.07)
add_source(s, 0.8, 8.55, 12.6, "Nguồn: BTL_TGMT.docx — Hình 2-3")
add_text(s, 13.9, 1.7, 5.2, 0.4, "ĐIỂM CHÍNH", size=12, color=BLUE, bold=True)
add_bullets(s, 13.9, 2.15, 5.2, 5.7, [
    "Input 1×32×128 grayscale → CNN tự build → 32 vị trí × 512.",
    "BiLSTM 2 lớp + CTC blank = 0.",
    "10,03M tham số; 120 epoch from scratch.",
    "Không dùng pretrained.",
], size=15.5, space_after=10)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 8.95, 18.2, 1.15,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 9.13, 17.7, 0.8,
         "**Vai trò baseline:** đo mức sàn khi không có pretrained — 31,24% accuracy, CER 21,09%.",
         size=16.5, color=NAVY)
notes(s, "CRNN là baseline duy nhất huấn luyện hoàn toàn từ đầu. Kiến trúc nhẹ, nhanh, nhưng độ chính xác thấp; "
         "đây là mốc để thấy pretrained quan trọng thế nào ở bài toán chuỗi.")

# ============================================================
# 11. VIETOCR & PARSEQ
# ============================================================
s = add_content_slide("Nhận dạng: VietOCR và PARSeq",
                      "Phần 2 · Sáu mô hình & pipeline", 11)
add_image_card(s, HINH / "f24_vietocr_arch.png", 0.65, 1.5, 9.2, 5.2, pad=0.06)
add_text(s, 0.65, 6.75, 9.2, 0.3, "VietOCR — VGG19-BN + Transformer",
         size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_image_card(s, HINH / "f25_parseq_arch.png", 10.15, 1.5, 9.2, 5.2, pad=0.06)
add_text(s, 10.15, 6.75, 9.2, 0.3, "PARSeq — ViT + Transformer decoder",
         size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_bullets(s, 0.85, 7.25, 18.2, 3.0, [
    "**VietOCR:** VGG19-BN + Transformer encoder–decoder; 37,5M tham số; pretrained tiếng Việt; fine-tune 60 epoch.",
    "**PARSeq:** ViT encoder + Transformer decoder hoán vị; 23,8M tham số; pretrained scene text; 60 epoch.",
    "Cả hai dùng ảnh RGB 32×128; PARSeq không phải thử hai bố cục khi suy luận.",
    "PARSeq nhẹ hơn VietOCR 13,7M tham số nhưng accuracy cao hơn 17,9 điểm.",
], size=16, space_after=6)
add_source(s, 0.85, 10.45, 18.0,
           "Nguồn: BTL_TGMT.docx — Hình 2-4, Hình 2-5")
notes(s, "VietOCR dùng backbone VGG và Transformer, còn PARSeq dùng ViT và giải mã hoán vị. "
         "PARSeq nhẹ hơn VietOCR nhưng chính xác hơn nhờ pretrained scene text và cơ chế hoán vị.")

# ============================================================
# 12. TRAINING & ENVIRONMENT
# ============================================================
s = add_content_slide("Huấn luyện & môi trường", "Phần 2 · Sáu mô hình & pipeline", 12)
train_rows = [
    ["Mô hình", "Epoch / batch", "Thời gian"],
    ["YOLOv8n scratch", "40 / 8", "2 giờ 26 phút"],
    ["YOLOv8n COCO", "40 / 8", "2 giờ 25 phút"],
    ["YOLOv11s COCO", "40 / 8", "2 giờ 42 phút"],
    ["CRNN baseline", "120 / 32", "39,7 phút"],
    ["VietOCR", "60 / 24", "47,9 phút"],
    ["PARSeq", "60 / 16", "71,4 phút"],
    ["Tổng", "—", "≈ 10 giờ 12 phút"],
]
add_table(s, train_rows, 0.85, 1.7, 10.7, 6.5,
          col_widths=[4.2, 2.7, 3.8], font_size=14.5, header_size=14.5,
          first_col_bold=True)
add_source(s, 0.85, 8.35, 10.6, "Nguồn: BTL_TGMT.docx — Bảng 4-2, Bảng 4-3")
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 11.9, 1.7, 7.2, 2.25,
          fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 12.15, 1.88, 6.7, 0.4, "PHẦN CỨNG", size=12, color=BLUE, bold=True)
add_text(s, 12.15, 2.28, 6.7, 1.4,
         "NVIDIA RTX 3060 Laptop\n6 GB VRAM · Windows",
         size=17, color=NAVY, line_spacing=1.1)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 11.9, 4.2, 7.2, 2.75,
          fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 12.15, 4.38, 6.7, 0.4, "PHẦN MỀM", size=12, color=BLUE, bold=True)
add_text(s, 12.15, 4.78, 6.7, 1.95,
         "Python 3.13 · PyTorch 2.6 + CUDA 12.4\nUltralytics · PyTorch Lightning · timm\nOpenCV · FastAPI · React · SQLite\nSeed 42",
         size=14.5, color=NAVY, line_spacing=1.12)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 11.9, 7.2, 7.2, 1.65,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 12.15, 7.38, 6.7, 1.3,
         "**Early stopping:** patience 10 cho detector; VietOCR/PARSeq fine-tune 60 epoch.",
         size=14.5, color=NAVY, line_spacing=1.05)
notes(s, "Tổng thời gian huấn luyện khoảng 10 giờ 12 phút trên RTX 3060 Laptop 6 GB. "
         "Detector dùng 40 epoch; CRNN 120 epoch; VietOCR/PARSeq 60 epoch.")

# ============================================================
# 13. DETECTION CURVES
# ============================================================
s = add_content_slide("Hội tụ của ba detector", "Phần 3 · Thực nghiệm & kết quả", 13)
add_picture_fit(s, HINH / "f51_detection_curves.png", 1.8, 1.55, 16.4, 6.8)
add_source(s, 1.8, 8.4, 16.4, "Nguồn: BTL_TGMT.docx — Hình 5-1")
add_bullets(s, 0.85, 8.75, 18.2, 1.2, [
    "COCO khởi đầu cao và hội tụ nhanh; scratch xuất phát thấp, tiệm cận muộn hơn.",
    "mAP@0,5 cuối khoảng 0,90–0,91; box loss giảm đều trên cả ba mô hình.",
    "Pretrained cải thiện chủ yếu chất lượng hộp/localization hơn là khả năng phát hiện thô.",
], size=14, space_after=0)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 9.72, 18.2, 0.78,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.05, 9.85, 17.8, 0.55,
         "**Kết luận:** pretrained hội tụ nhanh và cho hộp khít hơn; baseline vẫn rất mạnh ở mAP@0,5.",
         size=13.5, color=NAVY)
notes(s, "Đường cong cho thấy lợi thế hội tụ của pretrained. Tuy nhiên mAP@0,5 của scratch vẫn đạt khoảng 0,90, "
         "nên khác biệt chính nằm ở chất lượng hộp và các ngưỡng IoU cao.")

# ============================================================
# 14. DETECTION RESULTS
# ============================================================
s = add_content_slide("Kết quả phát hiện trên test", "Phần 3 · Thực nghiệm & kết quả", 14)
det_rows = [
    ["Mô hình", "mAP@0,5", "mAP@0,75", "mAP@0,5:0,95", "Precision", "Recall"],
    ["YOLOv8n scratch", "0,903", "0,812", "0,695", "0,879", "0,931"],
    ["YOLOv8n COCO", "0,906", "0,889", "0,716", "0,906", "0,944"],
    ["YOLOv11s COCO", "0,907", "0,800", "0,654", "0,889", "0,961"],
]
add_table(s, det_rows, 0.85, 1.65, 10.8, 2.8,
          col_widths=[3.1, 1.55, 1.55, 1.9, 1.65, 1.45],
          font_size=14, header_size=13)
add_source(s, 0.85, 4.6, 10.7, "Nguồn: BTL_TGMT.docx — Bảng 5-1")
add_picture_fit(s, HINH / "f53_detection_bars.png", 11.8, 1.55, 7.8, 3.95)
add_source(s, 11.8, 5.6, 7.8, "Nguồn: BTL_TGMT.docx — Hình 5-3")
add_bullets(s, 0.85, 6.05, 18.2, 2.4, [
    "Cả ba detector đều vượt **mAP@0,5 = 0,90**.",
    "**YOLOv8n COCO** cân bằng nhất: 0,906 / 0,716; 58 FP và 33 FN.",
    "**YOLOv11s** có recall cao nhất 0,961 (bỏ sót 23/591) nhưng hộp kém khít hơn: mAP@0,75 = 0,800, mAP@0,5:0,95 = 0,654.",
    "Không mô hình nào thắng mọi chỉ số: chọn theo mục tiêu recall hay chất lượng hộp.",
], size=16, space_after=6)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 8.9, 18.2, 0.95,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 9.05, 17.7, 0.65,
         "**Chọn mô hình:** YOLOv8n COCO nếu cần cân bằng localization/tốc độ; YOLOv11s nếu ưu tiên recall.",
         size=16, color=NAVY)
notes(s, "Ba detector đều rất mạnh ở mAP@0,5. YOLOv8n COCO là lựa chọn cân bằng; YOLOv11s nhỉnh hơn recall nhưng "
         "localization kém hơn. Đây là lý do nhóm không chọn một mô hình duy nhất cho mọi mục tiêu.")

# ============================================================
# 15. OCR CURVES
# ============================================================
s = add_content_slide("Hội tụ của ba mô hình OCR", "Phần 3 · Thực nghiệm & kết quả", 15)
add_picture_fit(s, HINH / "f54_ocr_curves.png", 1.8, 1.55, 16.4, 6.8)
add_source(s, 1.8, 8.4, 16.4, "Nguồn: BTL_TGMT.docx — Hình 5-4")
add_bullets(s, 0.85, 8.75, 18.2, 1.2, [
    "PARSeq và VietOCR bứt phá trong khoảng 15 epoch đầu; PARSeq đạt ~86% val accuracy, CER ~3%.",
    "CRNN mất hơn 20 epoch mới bắt đầu nhận dạng được chuỗi; bão hòa ~28%, CER còn ~20%.",
    "Khoảng cách lớn phản ánh lợi ích của pretrained và kiến trúc lớn cho bài toán chuỗi.",
], size=14, space_after=0)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 9.72, 18.2, 0.78,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.05, 9.85, 17.8, 0.55,
         "**Kết luận:** pretrained tạo khoảng cách lớn; CRNN huấn luyện từ đầu bị giới hạn bởi dữ liệu.",
         size=13.5, color=NAVY)
notes(s, "Đây là bằng chứng rõ nhất cho vai trò của transfer learning: hai mô hình pretrained hội tụ nhanh và đạt "
         "độ chính xác cao hơn hẳn CRNN huấn luyện từ đầu.")

# ============================================================
# 16. OCR RESULTS
# ============================================================
s = add_content_slide("Kết quả nhận dạng trên test", "Phần 3 · Thực nghiệm & kết quả", 16)
ocr_rows = [
    ["Mô hình", "Accuracy", "CER"],
    ["CRNN baseline", "31,24%", "21,09%"],
    ["VietOCR 60 epoch", "68,57%", "11,00%"],
    ["PARSeq 60 epoch", "86,48%", "3,13%"],
]
add_table(s, ocr_rows, 0.85, 1.7, 7.1, 2.4,
          col_widths=[3.4, 1.9, 1.8], font_size=16, header_size=15,
          first_col_bold=True)
add_source(s, 0.85, 4.25, 7.0, "Nguồn: BTL_TGMT.docx — Bảng 5-2")
add_picture_fit(s, HINH / "f55_ocr_bars.png", 8.5, 1.55, 10.4, 4.55)
add_source(s, 8.5, 6.25, 10.3, "Nguồn: BTL_TGMT.docx — Hình 5-5")
add_bullets(s, 0.85, 6.7, 18.2, 2.1, [
    "**PARSeq** đạt 86,48% accuracy và CER 3,13%; hơn CRNN 55,2 điểm và hơn VietOCR 17,9 điểm.",
    "**VietOCR** đạt 68,57% / 11,00%; **CRNN** chỉ đạt 31,24% / 21,09%.",
    "Kết quả chính lấy **trước hậu xử lý**; 521/525 crop test không trùng chuỗi với train/val.",
], size=16.5, space_after=6)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 8.95, 18.2, 0.95,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 9.1, 17.7, 0.65,
         "**Kết luận:** PARSeq là lựa chọn tốt nhất cho OCR; khoảng cách với CRNN cho thấy pretrained gần như bắt buộc.",
         size=16, color=NAVY)
notes(s, "PARSeq là mô hình tốt nhất cho OCR. Khoảng cách với CRNN cho thấy huấn luyện từ đầu trên dữ liệu nhỏ "
         "rất khó. Nhóm báo cáo kết quả raw để tránh ảnh hưởng của các luật hậu xử lý chưa hoàn thiện.")

# ============================================================
# 17. CONFUSION PARSEQ
# ============================================================
s = add_content_slide("Ma trận nhầm lẫn: PARSeq", "Phần 3 · Thực nghiệm & kết quả", 17)
add_bullets(s, 0.85, 1.7, 9.4, 7.4, [
    "**119 lỗi thay thế** trên 66 mẫu sai cùng độ dài; 73,1% là chữ số → chữ số.",
    "**8→9** nhiều nhất (9 lần); 9→8 và 0→8 (5 mỗi cặp); 8↔9 = 14 lỗi.",
    "**8** là ký tự sai nhiều nhất: 19/318 lần xuất hiện (6,0%).",
    "Nhóm 0↔8 (7), 5↔6 (5), 6↔0 (5), 3→2 (4): các cặp nét cong/khép kín.",
    "5 mẫu lệch độ dài: 4 dài hơn, 1 ngắn hơn; một mẫu xoay 180° sai hoàn toàn.",
], size=16.5, space_after=10)
add_image_card(s, HINH / "f65_char_confusion_parseq.png", 10.7, 1.45, 8.55, 8.0, pad=0.05)
add_source(s, 10.7, 9.55, 8.5, "Nguồn: BTL_TGMT.docx — Hình 5-6")
add_text(s, 0.85, 9.35, 9.4, 0.7,
         "Chi tiết đầy đủ cho cả ba mô hình: Hình 5-6 đến 5-8 trong báo cáo.",
         size=11.5, color=MID_GRAY, italic=True)
notes(s, "PARSeq sai ít nhất và lỗi tập trung vào các cặp chữ số gần nhau. 8/9 là cặp lớn nhất; ngoài ra còn "
         "0/8, 5/6, 3/2. Các mẫu lệch độ dài và xoay ảnh vẫn là điểm yếu.")

# ============================================================
# 18. CONFUSION VIETOCR & CRNN
# ============================================================
s = add_content_slide("Ma trận nhầm lẫn: VietOCR và CRNN",
                      "Phần 3 · Thực nghiệm & kết quả", 18)
add_image_card(s, HINH / "f66_char_confusion_vietocr.png", 0.55, 1.4, 9.0, 8.05, pad=0.05)
add_image_card(s, HINH / "f67_char_confusion_crnn.png", 10.45, 1.4, 9.0, 8.05, pad=0.05)
add_text(s, 0.55, 9.55, 9.0, 0.3, "VietOCR — 328 lỗi thay thế",
         size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_text(s, 10.45, 9.55, 9.0, 0.3, "CRNN baseline — 714 lỗi thay thế",
         size=12, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
add_text(s, 0.85, 9.95, 18.2, 0.55,
         "VietOCR: 5→3 (14), 7→1 (12), 6→0 (10) · CRNN: 8→0 (24), 6→8 (22), 7→1 (21); lỗi lan rộng hơn nhiều.",
         size=12.5, color=GRAY, align=PP_ALIGN.CENTER)
add_source(s, 0.85, 10.45, 18.2,
           "Nguồn: BTL_TGMT.docx — Hình 5-7, Hình 5-8")
notes(s, "Khi mô hình yếu đi, lỗi không chỉ tăng mà còn phân tán. VietOCR vẫn tập trung ở một số cặp; "
         "CRNN gần như phủ kín các cặp chữ số, với 714 lỗi thay thế.")

# ============================================================
# 19. BENCHMARK
# ============================================================
s = add_content_slide("Thời gian xử lý end-to-end", "Phần 3 · Thực nghiệm & kết quả", 19)
bench_rows = [
    ["Detector", "CRNN", "VietOCR", "PARSeq"],
    ["YOLOv8n scratch", "142,1", "1.626,5", "333,0"],
    ["YOLOv8n COCO", "144,7", "1.443,2", "322,0"],
    ["YOLOv11s COCO", "161,0", "2.040,8", "411,2"],
]
add_table(s, bench_rows, 0.85, 1.7, 9.9, 2.5,
          col_widths=[3.3, 2.2, 2.2, 2.2], font_size=15, header_size=14)
add_text(s, 0.85, 4.35, 9.9, 0.3, "Đơn vị: ms/ảnh", size=10.5, color=MID_GRAY, italic=True)
add_source(s, 0.85, 4.65, 9.8, "Nguồn: BTL_TGMT.docx — Bảng 5-4")
add_picture_fit(s, HINH / "f58_benchmark.png", 11.0, 1.55, 8.3, 4.0)
add_source(s, 11.0, 5.65, 8.2, "Nguồn: BTL_TGMT.docx — Hình 5-9")
add_bullets(s, 0.85, 5.95, 18.2, 2.3, [
    "CRNN nhanh nhất 142–161 ms nhưng accuracy chỉ 31,24%.",
    "**YOLOv8n COCO + PARSeq: 322 ms**; **YOLOv11s + PARSeq: 411 ms** — nhóm cân bằng tốt nhất.",
    "VietOCR chậm 1,4–2,0 giây/ảnh vì phải thử cả bố cục một dòng và hai dòng.",
    "Đo trên 10 ảnh, sau warm-up, chưa tối ưu ONNX/TensorRT → chỉ so sánh tương đối.",
], size=15.5, space_after=5)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 8.8, 18.2, 0.95,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 8.95, 17.7, 0.65,
         "**Khuyến nghị:** YOLOv8n COCO + PARSeq cho cân bằng; YOLOv11s + PARSeq nếu ưu tiên recall.",
         size=16, color=NAVY)
notes(s, "Nếu ưu tiên tốc độ, CRNN nhanh nhưng không đủ chính xác. Trong các tổ hợp chính xác, "
         "YOLOv8n COCO + PARSeq là lựa chọn cân bằng; YOLOv11s + PARSeq nếu ưu tiên recall.")

# ============================================================
# 20. DEMO
# ============================================================
s = add_content_slide("Demo web end-to-end", "Phần 4 · Demo & kết luận", 20)
add_bullets(s, 0.85, 1.7, 9.2, 5.8, [
    "**FastAPI + React:** trang Test, So sánh 3×3 tổ hợp, Lịch sử.",
    "Chọn detector/OCR; xem bbox, crop, chuỗi thô/chuẩn hóa, confidence và thời gian.",
    "**Lọc crop bị cắt:** giữ crop, bỏ OCR, trường biển số rỗng.",
    "**Phân xử ngữ cảnh xe** cho biển 8 ký tự nhập nhằng (chỉ demo).",
    "**Lịch sử:** xem lại kết quả và xuất CSV.",
    "API: `/api/models`, `/api/predict`, `/api/batch`, `/api/compare`, `/api/history`.",
], size=16, space_after=8)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 5.55, 9.0, 0.95,
          fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 5.72, 8.5, 0.65,
         "**49,8 ms** detection · **286,8 ms** OCR · **336,6 ms** tổng",
         size=15, color=NAVY)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 7.55, 9.0, 1.35,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 7.72, 8.5, 1.0,
         "**Kết quả thử:** 35H-042.38; 30-K3-6254; biển bị cắt → giữ crop và bỏ OCR.",
         size=15, color=NAVY, line_spacing=1.05)
add_image_card(s, HINH / "f42_demo_ui.png", 10.35, 1.4, 9.1, 8.55, pad=0.06)
add_source(s, 10.35, 10.05, 9.0, "Nguồn: BTL_TGMT.docx — Hình 4-2")
notes(s, "Demo cho phép chọn detector và OCR, xem kết quả trực quan và so sánh 9 tổ hợp. "
         "Hai tính năng chỉ dành cho demo là lọc crop bị cắt và phân xử ngữ cảnh xe.")

# ============================================================
# 21. DISCUSSION
# ============================================================
s = add_content_slide("Thảo luận: đánh đổi & hạn chế",
                      "Phần 4 · Demo & kết luận", 21)
cards = [
    ("PRETRAINED", "Detection chỉ +0,4 mAP@0,5 nhưng +2,1 mAP@0,5:0,95 và +2,7 precision. OCR: VietOCR +37,3, PARSeq +55,2 điểm accuracy so với baseline."),
    ("ĐỘ CHÍNH XÁC vs TỐC ĐỘ", "YOLOv8n COCO cân bằng nhất; YOLOv11s recall cao nhất. PARSeq chính xác nhất và nhanh hơn VietOCR trong pipeline."),
    ("HẬU XỬ LÝ", "Luật hiện tại làm giảm accuracy của cả ba mô hình OCR; PARSeq mất 6 mẫu đúng. Cần rà soát trước khi dùng thực tế."),
    ("HẠN CHẾ", "Dữ liệu còn nhỏ, chưa đa dạng; chưa đánh giá end-to-end toàn bộ test; benchmark 10 ảnh; hệ thống tập đóng."),
]
pos = [(0.85, 1.7), (10.25, 1.7), (0.85, 4.25), (10.25, 4.25)]
for (title, body), (x, y) in zip(cards, pos):
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, 8.75, 2.2,
              fill=WHITE, line=LIGHT_BLUE, line_width=0.75)
    add_text(s, x + 0.25, y + 0.18, 8.2, 0.35, title, size=12,
             color=BLUE, bold=True)
    add_text(s, x + 0.25, y + 0.6, 8.2, 1.45, body, size=15,
             color=NAVY, line_spacing=1.02)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 7.0, 18.15, 1.35,
          fill=VERY_LIGHT, line=LIGHT_BLUE, line_width=0.75)
add_text(s, 1.1, 7.18, 17.6, 1.0,
         "**Điểm mạnh:** transfer learning cải thiện rất rõ ở OCR; detector baseline đã mạnh nên pretrained chỉ tinh chỉnh chất lượng hộp. "
         "**Điểm cần cải thiện:** hậu xử lý và đánh giá end-to-end.",
         size=16.5, color=NAVY, line_spacing=1.08)
notes(s, "Ba điểm thảo luận chính: pretrained có lợi nhưng mức độ khác nhau giữa detection và OCR; "
         "đánh đổi accuracy/tốc độ; và hậu xử lý hiện là điểm yếu cần sửa.")

# ============================================================
# 22. CONCLUSION
# ============================================================
s = add_content_slide("Kết luận & hướng phát triển",
                      "Phần 4 · Demo & kết luận", 22)
add_text(s, 0.85, 1.65, 8.8, 0.4, "KẾT QUẢ CHÍNH", size=13, color=BLUE, bold=True)
add_bullets(s, 0.85, 2.1, 8.8, 7.1, [
    "6 mô hình, 2 bài toán, 1 pipeline end-to-end.",
    "Detection: mAP@0,5 0,903–0,907; YOLOv8n COCO cân bằng, YOLOv11s recall 0,961.",
    "OCR: PARSeq 86,48% / 3,13%; VietOCR 68,57% / 11,00%; CRNN 31,24% / 21,09%.",
    "Demo web hoàn chỉnh; YOLOv8n COCO + PARSeq khoảng 322 ms/ảnh.",
], size=16.5, space_after=10)
add_text(s, 10.25, 1.65, 8.6, 0.4, "HƯỚNG PHÁT TRIỂN", size=13, color=BLUE, bold=True)
add_bullets(s, 10.25, 2.1, 8.6, 3.0, [
    "Bổ sung dữ liệu và hard-negative cho các cặp 8/9, 0/8, 5/6, 3/2.",
    "Sửa/tắt luật shape conflict; đánh giá hậu xử lý trên cùng biểu diễn chuỗi.",
    "Đánh giá end-to-end toàn bộ tập test; tối ưu ONNX/TensorRT.",
    "Mở rộng video realtime, tracking và cơ chế từ chối ảnh không có biển.",
], size=16.5, space_after=8)
lessons = [
    ("01", "TRANSFER LEARNING", "Rõ ở OCR, khiêm tốn ở detector."),
    ("02", "KIẾN TRÚC + PRETRAINED", "PARSeq vượt VietOCR dù cùng transfer."),
    ("03", "HẬU XỬ LÝ", "Cần rà soát trước khi triển khai."),
    ("04", "ĐÁNH GIÁ", "Cần end-to-end và thêm dữ liệu."),
]
for i, (num, title, body) in enumerate(lessons):
    x = 0.85 + i * 4.62
    add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, 5.4, 4.35, 1.75,
              fill=PALE_BLUE, line=LIGHT_BLUE, line_width=0.75)
    add_text(s, x + 0.2, 5.55, 0.7, 0.35, num, size=14, color=BLUE, bold=True)
    add_text(s, x + 0.85, 5.55, 3.25, 0.3, title, size=10.5, color=BLUE, bold=True)
    add_text(s, x + 0.2, 6.0, 3.95, 0.9, body, size=13.5, color=NAVY,
             line_spacing=1.0)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 0.85, 8.55, 18.15, 0.95,
          fill=NAVY, line=None)
add_text(s, 1.1, 8.72, 17.6, 0.6,
         "Sáu mô hình – một pipeline – một demo có thể chạy end-to-end.",
         size=17, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
notes(s, "Tóm lại: hệ thống đã hoàn thành mục tiêu so sánh sáu mô hình và xây dựng demo. "
         "Hướng tiếp theo là cải thiện dữ liệu, sửa hậu xử lý và đánh giá end-to-end đầy đủ.")

# ============================================================
# 23. THANK YOU
# ============================================================
s = prs.slides.add_slide(BLANK)
add_shape(s, MSO_SHAPE.OVAL, -1.9, -2.7, 7.0, 7.0, fill=VERY_LIGHT)
add_shape(s, MSO_SHAPE.OVAL, 16.7, 8.8, 5.2, 5.2, fill=VERY_LIGHT)
add_shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, -1.45, 4.55, 2.15, 4.45, fill=BLUE)
add_text(s, 4.0, 4.1, 12.0, 1.0, "CẢM ƠN!", size=60, color=NAVY, bold=True,
         align=PP_ALIGN.CENTER)
add_text(s, 4.0, 5.35, 12.0, 0.55,
         "Nhóm 13 — Nhận diện biển số xe Việt Nam",
         size=22, color=GRAY, align=PP_ALIGN.CENTER)
add_text(s, 4.0, 6.35, 12.0, 0.6, "Q&A", size=28, color=BLUE, bold=True,
         align=PP_ALIGN.CENTER)
add_text(s, 0.9, 10.25, 7.0, 0.3, "Hà Nội, 2026", size=11, color=MID_GRAY)
notes(s, "Cảm ơn thầy/cô và các bạn đã lắng nghe. Nhóm sẵn sàng trả lời câu hỏi.")

prs.save(OUT)
print("Saved:", OUT)
