"""Dựng báo cáo .docx từ noi_dung.md (cùng thư mục).

Chạy từ thư mục gốc dự án:
    python docs/baocao/build_docx.py

Cú pháp đánh dấu trong noi_dung.md:
  # / ## / ###              chương / mục / tiểu mục (đưa vào mục lục)
  ::title <tiêu đề>          tiêu đề căn giữa, xuống trang, đưa vào mục lục
  ::title0 <tiêu đề>         tiêu đề căn giữa, xuống trang, không đưa vào mục lục
  ::cover ... ::end          trang bìa; "!!" đầu dòng = chữ lớn đậm, "**...**" = đậm
  ::toc / ::lof / ::lot      mục lục / danh mục hình / danh mục bảng
  ::figure <file> | <chú thích> | <rộng cm>
  ::table <chú thích>        theo sau là các dòng bảng dạng "| a | b |"
  - <mục>  /  "  - " lồng cấp 2
  1) <đoạn đánh số>
  ``` khối mã ```
Chữ đậm **...**, chữ nghiêng *...*, mã `...` được hỗ trợ trong đoạn văn và ô bảng.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = HERE / "noi_dung.md"
OUT = HERE / "BaoCao_BTL_NhanDienBienSoXe.docx"
FONT = "Times New Roman"
CENTER = WD_ALIGN_PARAGRAPH.CENTER
JUSTIFY = WD_ALIGN_PARAGRAPH.JUSTIFY
LEFT = WD_ALIGN_PARAGRAPH.LEFT
CAPTION_RE = re.compile(r"^((?:Hình|Bảng)\s+\d+\s*-\s*\d+\.)\s*(.*)$")
INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*)")
AFTER_UPDATE_FIELDS = [
    "w:hdrShapeDefaults", "w:footnotePr", "w:endnotePr", "w:compat", "w:docVars",
    "w:rsids", "m:mathPr", "w:attachedSchema", "w:themeFontLang", "w:clrSchemeMapping",
    "w:doNotIncludeSubdocsInStats", "w:doNotAutoCompressPictures", "w:forceUpgrade",
    "w:captions", "w:readModeInkLockDown", "w:smartTagType", "w:shapeDefaults",
    "w:doNotEmbedSmartTags", "w:decimalSymbol", "w:listSeparator",
]


def parse(lines: list[str]) -> list[tuple]:
    blocks: list[tuple] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            blocks.append(("para", " ".join(buf)))
            buf.clear()

    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        s = raw.strip()
        i += 1
        if not s:
            flush()
            continue
        if s.startswith("```"):
            flush()
            code: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(("code", code))
            continue
        if s == "::cover":
            flush()
            items: list[str] = []
            while i < len(lines) and lines[i].strip() != "::end":
                items.append(lines[i].strip())
                i += 1
            i += 1
            blocks.append(("cover", items))
            continue
        if s.startswith("::table"):
            flush()
            caption = s[len("::table"):].strip()
            rows: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            blocks.append(("table", caption, rows))
            continue
        if s.startswith("::figure"):
            flush()
            parts = [p.strip() for p in s[len("::figure"):].split("|")]
            width = float(parts[2]) if len(parts) > 2 else 14.0
            blocks.append(("figure", parts[0], parts[1], width))
            continue
        if s.startswith("::title0 "):
            flush()
            blocks.append(("title0", s[len("::title0 "):]))
            continue
        if s.startswith("::title "):
            flush()
            blocks.append(("title", s[len("::title "):]))
            continue
        if s in ("::toc", "::lof", "::lot"):
            flush()
            blocks.append((s[2:], ""))
            continue
        if s.startswith("### "):
            flush()
            blocks.append(("h3", s[4:]))
            continue
        if s.startswith("## "):
            flush()
            blocks.append(("h2", s[3:]))
            continue
        if s.startswith("# "):
            flush()
            blocks.append(("h1", s[2:]))
            continue
        if s.startswith("- "):
            flush()
            level = 2 if raw.startswith("  ") else 1
            blocks.append(("bullet", level, s[2:]))
            continue
        if re.match(r"^\d+\) ", s):
            flush()
            blocks.append(("numbered", s))
            continue
        if raw.startswith("  ") and blocks and blocks[-1][0] == "bullet" and not buf:
            kind, level, text = blocks[-1]
            blocks[-1] = (kind, level, text + " " + s)
            continue
        buf.append(s)
    flush()
    return blocks


def force_font(style, size=None, bold=None, italic=None) -> None:
    style.font.name = FONT
    rfonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    rfonts.set(qn("w:eastAsia"), FONT)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)


def add_field(par, instr: str, placeholder: str = "1") -> None:
    def fld(kind: str) -> None:
        run = par.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        run._r.append(el)

    fld("begin")
    run = par.add_run()
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = f" {instr} "
    run._r.append(instr_el)
    fld("separate")
    par.add_run(placeholder)
    fld("end")


def setup(doc) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(3), Cm(2)
    sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.5)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    force_font(normal, size=13)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(6)
    for name, size, italic in (("Heading 1", 14, False), ("Heading 2", 13, False),
                               ("Heading 3", 13, True)):
        st = doc.styles[name]
        force_font(st, size=size, bold=True, italic=italic)
        st.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True
    for name in ("List Bullet", "List Bullet 2"):
        force_font(doc.styles[name], size=13)

    footer = sec.footer.paragraphs[0]
    footer.alignment = CENTER
    add_field(footer, "PAGE")

    doc.core_properties.title = "Báo cáo bài tập lớn: Nhận diện biển số xe Việt Nam"
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    for child in settings:
        if child.tag in {qn(t) for t in AFTER_UPDATE_FIELDS}:
            child.addprevious(upd)
            break
    else:
        settings.append(upd)


def add_runs(par, text: str, size=None, bold: bool = False, italic: bool = False):
    for part in INLINE_RE.split(text):
        if not part:
            continue
        b, it, mono = bold, italic, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            part, mono = part[1:-1], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, it = part[1:-1], True
        run = par.add_run(part)
        run.bold = b
        run.italic = it
        if size:
            run.font.size = Pt(size)
        if mono:
            run.font.name = "Consolas"
    return par


def add_caption(par, caption: str, size: float) -> None:
    m = CAPTION_RE.match(caption)
    if m:
        run = par.add_run(m.group(1) + " ")
        run.bold = True
        run.font.size = Pt(size)
        add_runs(par, m.group(2), size=size)
    else:
        add_runs(par, caption, size=size)


def add_title(doc, text: str, toc: bool) -> None:
    if toc:
        p = doc.add_heading("", level=1)
        add_runs(p, text)
    else:
        p = doc.add_paragraph()
        add_runs(p, text, size=14, bold=True)
    p.alignment = CENTER
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(12)


def render_cover(doc, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph()
        p.alignment = CENTER
        p.paragraph_format.space_after = Pt(4)
        if not item:
            continue
        if item.startswith("!!"):
            p.paragraph_format.space_before = Pt(6)
            add_runs(p, item[2:].strip(), size=16, bold=True)
        else:
            add_runs(p, item, size=13)


def render_para(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(1)
    p.paragraph_format.space_after = Pt(6)
    p.alignment = JUSTIFY
    add_runs(p, text)


def render_bullet(doc, level: int, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet" if level == 1 else "List Bullet 2")
    p.paragraph_format.space_after = Pt(3)
    p.alignment = JUSTIFY
    add_runs(p, text)


def render_numbered(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.75)
    p.paragraph_format.space_after = Pt(3)
    p.alignment = JUSTIFY
    add_runs(p, text)


def render_code(doc, lines: list[str]) -> None:
    for line in lines:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def render_figure(doc, rel: str, caption: str, width: float) -> None:
    p = doc.add_paragraph()
    p.alignment = CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    path = HERE / rel
    if path.exists():
        p.add_run().add_picture(str(path), width=Cm(width))
    else:
        run = p.add_run(f"[Chờ hình: {rel}]")
        run.italic = True
    cap = doc.add_paragraph()
    cap.alignment = CENTER
    cap.paragraph_format.space_after = Pt(10)
    add_caption(cap, caption, 12)


def shade(cell, fill: str = "D9D9D9") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def render_table(doc, caption: str, rows: list[str]) -> None:
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = CENTER
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(4)
        add_caption(cap, caption, 12)
    body: list[list[str]] = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells if c):
            continue
        body.append(cells)
    ncols = max(len(r) for r in body)
    table = doc.add_table(rows=len(body), cols=ncols)
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, cells in enumerate(body):
        for ci in range(ncols):
            cell = table.cell(ri, ci)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            par.alignment = LEFT
            text = cells[ci] if ci < len(cells) else ""
            add_runs(par, text, size=10.5, bold=(ri == 0))
            if ri == 0:
                shade(cell)
    mark = OxmlElement("w:tblHeader")
    mark.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(mark)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(6)


def render_list(doc, entries: list[str]) -> None:
    for entry in entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        add_runs(p, entry, size=12)


def main(out_path: Path = OUT) -> None:
    blocks = parse(SRC.read_text(encoding="utf-8").splitlines())
    figure_list = [b[2] for b in blocks if b[0] == "figure"]
    table_list = [b[1] for b in blocks if b[0] == "table" and CAPTION_RE.match(b[1])]

    doc = Document()
    setup(doc)
    for b in blocks:
        kind = b[0]
        if kind == "cover":
            render_cover(doc, b[1])
        elif kind == "title":
            add_title(doc, b[1], toc=True)
        elif kind == "title0":
            add_title(doc, b[1], toc=False)
        elif kind == "h1":
            p = doc.add_heading("", level=1)
            add_runs(p, b[1])
            p.paragraph_format.page_break_before = True
        elif kind == "h2":
            p = doc.add_heading("", level=2)
            add_runs(p, b[1])
        elif kind == "h3":
            p = doc.add_heading("", level=3)
            add_runs(p, b[1])
        elif kind == "toc":
            p = doc.add_paragraph()
            add_field(p, 'TOC \\o "1-3" \\h \\z \\u',
                      "Mục lục sẽ hiện khi mở tệp trong Word: chuột phải vào vùng này, chọn Update Field.")
        elif kind == "lof":
            render_list(doc, figure_list)
        elif kind == "lot":
            render_list(doc, table_list)
        elif kind == "para":
            render_para(doc, b[1])
        elif kind == "bullet":
            render_bullet(doc, b[1], b[2])
        elif kind == "numbered":
            render_numbered(doc, b[1])
        elif kind == "code":
            render_code(doc, b[1])
        elif kind == "figure":
            render_figure(doc, b[1], b[2], b[3])
        elif kind == "table":
            render_table(doc, b[1], b[2])
    doc.save(out_path)
    print("Saved:", out_path)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    main(target)
