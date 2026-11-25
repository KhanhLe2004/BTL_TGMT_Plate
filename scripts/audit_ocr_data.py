"""Audit OCR dataset: inventory, flags, model-assisted review, contact sheets, CSV.

Mục đích:
  - Tìm label sai, crop lỗi, duplicate text/source, split leakage.
  - Sinh CSV để review tay (KEEP/CORRECT/REJECT/UNSURE).
  - Sinh contact sheet (nhiều crop/trang) để review nhanh bằng mắt.
  - Có thể chạy VietOCR/CRNN final để flag high-confidence disagreement.

Chạy:
    python scripts/audit_ocr_data.py --split test --models both
    python scripts/audit_ocr_data.py --split val  --models both
    python scripts/audit_ocr_data.py --split train --models none
    # Sau khi review xong mới chạy model-assisted cho train nếu cần:
    python scripts/audit_ocr_data.py --split train --models both

Output:
    results/review/ocr_review_{split}.csv
    results/review/contact_sheets/{split}/page_XXX.jpg
    results/review/audit_report.json
    results/review/summary.md

Không sửa label/ảnh. Việc apply correction làm ở script riêng.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ocr_labels import read_ocr_labels  # noqa: E402,F401
from src.evaluate.metrics import edit_distance  # noqa: E402
from src.ocr.postprocess import normalize_raw, parse_plate  # noqa: E402
from src.ocr.preprocess import shape_from_crop  # noqa: E402
from src.utils.common import ensure_dir, imread_unicode, load_yaml  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)

LABEL_DIR = ROOT / "dataset" / "ocr_dataset" / "labels"
DATASET_DIR = ROOT / "dataset" / "ocr_dataset"
SPLITS = ["train", "val", "test"]
CHARSET = load_yaml(ROOT / "configs" / "ocr" / "vietocr.yaml").get(
    "vocab", "0123456789ABCDEFGHKLMNPRSTUVXYZĐ"
)
SHAPES = {"wide", "car2row", "carA", "motoMid", "tall", "square"}

PAGE_COLS = 4
PAGE_ROWS = 6
PAGE_SIZE = PAGE_COLS * PAGE_ROWS
TILE_W = 330
TILE_H = 180
IMG_W = 320
IMG_H = 110
HEADER_H = 24

FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")
try:
    FONT = ImageFont.truetype(str(FONT_PATH), 13)
    FONT_SMALL = ImageFont.truetype(str(FONT_PATH), 11)
    FONT_HEADER = ImageFont.truetype(str(FONT_PATH), 14)
except Exception:  # pragma: no cover
    FONT = ImageFont.load_default()
    FONT_SMALL = FONT
    FONT_HEADER = FONT


# ----------------------------------------------------------------------
# Read labels (giữ rel_path gốc để apply correction sau này)
# ----------------------------------------------------------------------
def read_rows(split: str) -> list[dict]:
    path = LABEL_DIR / f"{split}.txt"
    rows: list[dict] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            rel = parts[0].strip()
            text = parts[1].strip()
            image = (LABEL_DIR / rel).resolve()
            if not image.exists():
                image = (DATASET_DIR / rel).resolve()
            if not image.exists():
                image = (ROOT / rel).resolve()
            rows.append(
                {
                    "split": split,
                    "line_no": line_no,
                    "rel_path": rel,
                    "target": text,
                    "image": image,
                }
            )
    return rows


def source_id(rel_path: str) -> str:
    stem = Path(rel_path).stem
    m = re.match(r"^(.*?)_p\d+$", stem)
    return m.group(1) if m else stem


def plate_frac(gray: np.ndarray) -> float | None:
    """Tỉ lệ diện tích bbox vùng sáng lớn nhất / diện tích crop."""
    h, w = gray.shape[:2]
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return None
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < 0.10 * w * h:
        return None
    _, _, bw, bh = cv2.boundingRect(best)
    return float(bw * bh) / float(max(w * h, 1))


# ----------------------------------------------------------------------
# Inventory flags
# ----------------------------------------------------------------------
def label_flags(row: dict) -> None:
    raw = row["target"]
    norm = normalize_raw(raw)
    flags: list[str] = []

    chars_bad = sorted(set(norm) - set(CHARSET))
    if chars_bad:
        flags.append("invalid_charset")
    if any(not (c.isalnum() or c == "Đ") for c in raw):
        flags.append("separator")
    if len(norm) < 5 or len(norm) > 10:
        flags.append("len_outlier")
    if re.fullmatch(r"\d{2}\d{3}[A-Z]\d", norm):
        flags.append("row_order_suspect")

    try:
        info = parse_plate(norm)
        parse_valid, parse_note = bool(info.is_valid), info.note
    except Exception:
        parse_valid, parse_note = False, "parse_error"
    if not parse_valid:
        flags.append("parse_invalid")

    row.update(
        norm_text=norm,
        label_len=len(norm),
        chars_bad=chars_bad,
        parse_valid=parse_valid,
        parse_note=parse_note,
        label_flags=flags,
    )


def image_flags(row: dict) -> None:
    flags: list[str] = []
    row["h"] = row["w"] = 0
    row["shape"] = "unknown"
    row["blur"] = None
    row["brightness"] = None
    row["contrast"] = None
    row["plate_frac"] = None
    try:
        img = imread_unicode(row["image"])
    except Exception:
        flags.append("image_error")
        row["image_flags"] = flags
        return
    h, w = img.shape[:2]
    row["h"], row["w"] = int(h), int(w)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    if min(h, w) < 20:
        flags.append("tiny")
    elif min(h, w) < 32:
        flags.append("small")

    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    row["blur"] = round(blur, 1)
    if blur < 25:
        flags.append("blurry")

    mean, std = float(gray.mean()), float(gray.std())
    row["brightness"] = round(mean, 1)
    row["contrast"] = round(std, 1)
    if mean < 40:
        flags.append("dark")
    if mean > 220:
        flags.append("overexposed")
    if std < 20:
        flags.append("low_contrast")

    frac = plate_frac(gray)
    row["plate_frac"] = round(frac, 3) if frac is not None else None
    if frac is not None and frac < 0.50:
        flags.append("loose_crop")
    if frac is not None and frac < 0.15:
        flags.append("no_plate")

    try:
        row["shape"] = shape_from_crop(img)
    except Exception:
        row["shape"] = "unknown"
    row["image_flags"] = flags


# ----------------------------------------------------------------------
# Model-assisted predictions
# ----------------------------------------------------------------------
def load_models(kind: str):
    v = c = None
    if kind in ("vietocr", "both"):
        from src.ocr.vietocr.model import VietOCRModel

        v = VietOCRModel()
        v.load()
    if kind in ("crnn", "both"):
        from src.ocr.crnn.model import CRNNModel

        c = CRNNModel()
        c.load()
    return v, c


def model_flags(rows: list[dict], models: str) -> None:
    if models == "none":
        return
    v, c = load_models(models)
    for i, row in enumerate(rows):
        if "image_error" in row.get("image_flags", []):
            continue
        try:
            image = imread_unicode(row["image"])
        except Exception:
            continue
        shape = row.get("shape")
        hint = shape if shape in SHAPES else None

        v_text = v_conf = ""
        c_text = c_conf = ""
        if v is not None:
            try:
                res = v.recognize(image, plate_shape=hint)
                v_text, v_conf = res.text, float(res.confidence)
            except Exception as e:
                log.warning("VietOCR lỗi %s: %s", row["image"], e)
                v_text, v_conf = "", 0.0
        if c is not None:
            try:
                res = c.recognize(image, plate_shape=hint)
                c_text, c_conf = res.text, float(res.confidence)
            except Exception as e:
                log.warning("CRNN lỗi %s: %s", row["image"], e)
                c_text, c_conf = "", 0.0

        v_valid = parse_plate(v_text, plate_shape=hint).is_valid if v_text else False
        c_valid = parse_plate(c_text, plate_shape=hint).is_valid if c_text else False
        v_correct = v_text == row["target"]
        c_correct = c_text == row["target"]
        v_edit = edit_distance(v_text, row["target"]) if v_text else 99
        c_edit = edit_distance(c_text, row["target"]) if c_text else 99

        mflags: list[str] = []
        if v is not None and c is not None:
            if v_text == c_text and not v_correct and max(v_conf, c_conf) >= 0.90:
                mflags.append("label_suspect")
            if v_text != c_text and v_conf >= 0.90 and c_conf >= 0.90:
                mflags.append("high_conf_disagree")
            if v_text != c_text:
                mflags.append("model_disagree")
            if not v_correct and not c_correct:
                mflags.append("both_wrong")
            if v_correct and not c_correct:
                mflags.append("v_only_correct")
            if c_correct and not v_correct:
                mflags.append("c_only_correct")
        if v_text and not v_correct and v_conf >= 0.95:
            mflags.append("v_high_conf_wrong")
        if c_text and not c_correct and c_conf >= 0.95:
            mflags.append("c_high_conf_wrong")
        confs = [x for x in (v_conf, c_conf) if isinstance(x, (int, float)) and x > 0]
        if confs and max(confs) < 0.80:
            mflags.append("low_conf")

        row.update(
            v_pred=v_text,
            v_conf=round(v_conf, 4) if v is not None else "",
            v_valid=int(v_valid),
            c_pred=c_text,
            c_conf=round(c_conf, 4) if c is not None else "",
            c_valid=int(c_valid),
            v_correct=int(v_correct),
            c_correct=int(c_correct),
            edit_v=v_edit,
            edit_c=c_edit,
            model_flags=mflags,
        )
        if (i + 1) % 50 == 0:
            log.info("  model %d/%d", i + 1, len(rows))

    if v is not None:
        v.unload()
    if c is not None:
        c.unload()


# ----------------------------------------------------------------------
# Duplicate / split flags
# ----------------------------------------------------------------------
def add_global_flags(all_rows: list[dict], selected: set[str]) -> None:
    text_splits: dict[str, set[str]] = defaultdict(set)
    source_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    text_count: Counter[str] = Counter()
    hash_count: Counter[str] = Counter()
    source_count: Counter[str] = Counter()

    for row in all_rows:
        text_splits[row["target"]].add(row["split"])
        source_splits[row["source"]].add(row["split"])
        text_count[row["target"]] += 1
        source_count[row["source"]] += 1
        try:
            h = hashlib.md5(Path(row["image"]).read_bytes()).hexdigest()
        except Exception:
            h = ""
        row["hash"] = h
        if h:
            hash_splits[h].add(row["split"])
            hash_count[h] += 1

    for row in all_rows:
        if row["split"] not in selected:
            continue
        flags: list[str] = []
        if len(text_splits[row["target"]]) > 1:
            flags.append("dup_text_split")
        if text_count[row["target"]] > 1:
            flags.append("dup_text")
        if len(source_splits[row["source"]]) > 1:
            flags.append("source_split")
        if source_count[row["source"]] > 1:
            flags.append("dup_source")
        if row["hash"] and len(hash_splits[row["hash"]]) > 1:
            flags.append("dup_image_split")
        if row["hash"] and hash_count[row["hash"]] > 1:
            flags.append("dup_image")
        row["dup_flags"] = flags
        row["dup_text_splits"] = len(text_splits[row["target"]])
        row["source_splits"] = len(source_splits[row["source"]])
        row["dup_image_count"] = hash_count.get(row["hash"], 0)

    # global stats
    glob = {
        "text_in_multiple_splits": sum(1 for v in text_splits.values() if len(v) > 1),
        "source_in_multiple_splits": sum(1 for v in source_splits.values() if len(v) > 1),
        "image_hash_in_multiple_splits": sum(1 for v in hash_splits.values() if len(v) > 1),
        "duplicate_texts": sum(1 for c in text_count.values() if c > 1),
        "duplicate_sources": sum(1 for c in source_count.values() if c > 1),
    }
    return glob


# ----------------------------------------------------------------------
# Priority + final flags
# ----------------------------------------------------------------------
def finalize(rows: list[dict]) -> None:
    for row in rows:
        flags = list(dict.fromkeys(
            row.get("label_flags", []) + row.get("image_flags", []) + row.get("dup_flags", [])
        ))
        mf = row.get("model_flags", [])
        flags.extend(x for x in mf if x not in flags)

        p = 3
        if "image_error" in flags:
            p = 0
        if "label_suspect" in mf:
            p = 0
        if "tiny" in flags:
            p = min(p, 1)
        if "both_wrong" in mf or "high_conf_disagree" in mf or "v_high_conf_wrong" in mf or "c_high_conf_wrong" in mf:
            p = min(p, 1)
        if "parse_invalid" in flags:
            p = min(p, 2)
        # Dup/split flags quan trọng cho group split, nhưng KHÔNG phải lỗi nhãn.
        # Để p=2 để review nhãn (p0/p1) không bị loãng bởi 245 mẫu trùng text.
        if "dup_text_split" in flags or "source_split" in flags or "dup_image_split" in flags:
            p = min(p, 2)
        if "row_order_suspect" in flags:
            p = min(p, 1)
        if "no_plate" in flags or "loose_crop" in flags:
            p = min(p, 2)
        if "blurry" in flags or "small" in flags or "dark" in flags or "low_contrast" in flags or "overexposed" in flags:
            p = min(p, 2)
        if "low_conf" in mf:
            p = min(p, 2)
        row["priority"] = p
        row["flags"] = ";".join(flags)


# ----------------------------------------------------------------------
# CSV + contact sheets
# ----------------------------------------------------------------------
CSV_COLS = [
    "idx", "split", "page", "pos_on_page", "priority", "flags",
    "rel_path", "image", "target", "norm_text", "label_len", "shape",
    "v_pred", "v_conf", "v_valid", "c_pred", "c_conf", "c_valid",
    "edit_v", "edit_c", "status", "corrected_text", "note",
]


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fit_image(path: Path) -> Image.Image | None:
    try:
        img = imread_unicode(path)
    except Exception:
        return None
    h, w = img.shape[:2]
    scale = min(IMG_W / max(w, 1), IMG_H / max(h, 1))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    canvas = Image.new("RGB", (IMG_W, IMG_H), "white")
    canvas.paste(pil, ((IMG_W - nw) // 2, (IMG_H - nh) // 2))
    return canvas


def _short(text: str, n: int = 30) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def write_contact_sheets(split: str, rows: list[dict], out_dir: Path) -> int:
    n_pages = (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE
    page_w = PAGE_COLS * TILE_W
    page_h = HEADER_H + PAGE_ROWS * TILE_H
    for page in range(n_pages):
        sheet = Image.new("RGB", (page_w, page_h), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (6, 4),
            f"{split} | page {page + 1}/{n_pages} | sorted by priority (0 = review first)",
            fill="black", font=FONT_HEADER,
        )
        for pos in range(PAGE_SIZE):
            idx = page * PAGE_SIZE + pos
            if idx >= len(rows):
                break
            row = rows[idx]
            col, r = pos % PAGE_COLS, pos // PAGE_COLS
            x, y = col * TILE_W, HEADER_H + r * TILE_H
            draw.rectangle([x, y, x + TILE_W - 1, y + TILE_H - 1], outline="#dddddd")

            pic = _fit_image(Path(row["image"]))
            if pic is None:
                draw.rectangle([x + 5, y + 5, x + IMG_W + 5, y + IMG_H + 5], fill="#ffe0e0")
                draw.text((x + 10, y + 40), "IMAGE ERROR", fill="red", font=FONT)
            else:
                sheet.paste(pic, (x + 5, y + 5))

            flags = row.get("flags", "")
            draw.text((x + 5, y + 118), _short(f"#{idx} p{row['priority']} {flags}", 52), fill="#333333", font=FONT_SMALL)
            draw.text((x + 5, y + 133), f"GT: {_short(row['target'], 26)}", fill="black", font=FONT)
            if row.get("v_pred", "") != "":
                draw.text((x + 5, y + 150), f"V: {_short(row['v_pred'], 22)} ({row['v_conf']})", fill="#1a5dad", font=FONT_SMALL)
            if row.get("c_pred", "") != "":
                draw.text((x + 5, y + 165), f"C: {_short(row['c_pred'], 22)} ({row['c_conf']})", fill="#a33b00", font=FONT_SMALL)
        out = out_dir / f"page_{page:03d}.jpg"
        sheet.save(out, quality=90)
    return n_pages


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def summarize_split(rows: list[dict]) -> dict:
    flags_count: Counter[str] = Counter()
    for r in rows:
        flags_count.update((r.get("flags") or "").split(";"))
    flags_count.pop("", None)
    len_hist = Counter(r.get("label_len", 0) for r in rows)
    priority = Counter(r.get("priority", 3) for r in rows)
    out = {
        "n": len(rows),
        "priority": dict(sorted(priority.items())),
        "label_len": dict(sorted(len_hist.items())),
        "flags": dict(flags_count.most_common()),
        "unique_texts": len({r["target"] for r in rows}),
        "unique_sources": len({r["source"] for r in rows}),
    }
    has_models = any(
        r.get("v_pred", "") != "" or r.get("c_pred", "") != "" for r in rows
    )
    if has_models:
        v_rows = [r for r in rows if r.get("v_pred", "") != ""]
        c_rows = [r for r in rows if r.get("c_pred", "") != ""]
        both_rows = [r for r in rows if r.get("v_pred", "") != "" and r.get("c_pred", "") != ""]
        out["model"] = {
            "v_acc": round(sum(r.get("v_correct", 0) for r in v_rows) / max(len(v_rows), 1), 4) if v_rows else None,
            "c_acc": round(sum(r.get("c_correct", 0) for r in c_rows) / max(len(c_rows), 1), 4) if c_rows else None,
            "both_correct": round(sum(1 for r in both_rows if r.get("v_correct") and r.get("c_correct")) / max(len(both_rows), 1), 4) if both_rows else None,
            "both_wrong": round(sum(1 for r in both_rows if "both_wrong" in r.get("model_flags", [])) / max(len(both_rows), 1), 4) if both_rows else None,
            "union_oracle": round(sum(1 for r in both_rows if r.get("v_correct") or r.get("c_correct")) / max(len(both_rows), 1), 4) if both_rows else None,
            "label_suspect": sum(1 for r in rows if "label_suspect" in r.get("model_flags", [])),
            "high_conf_disagree": sum(1 for r in rows if "high_conf_disagree" in r.get("model_flags", [])),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all", choices=["all", *SPLITS])
    parser.add_argument("--models", default="none", choices=["none", "vietocr", "crnn", "both"])
    parser.add_argument("--limit", type=int, default=0, help="giới hạn mẫu mỗi split (0 = tất cả)")
    parser.add_argument("--out", default="results/review")
    parser.add_argument("--no-sheets", action="store_true")
    args = parser.parse_args()

    out_dir = ensure_dir(ROOT / args.out)
    sheets_dir = ensure_dir(out_dir / "contact_sheets")
    selected = SPLITS if args.split == "all" else [args.split]

    # Read all splits for duplicate/source/split flags
    all_rows: list[dict] = []
    for split in SPLITS:
        for row in read_rows(split):
            row["source"] = source_id(row["rel_path"])
            all_rows.append(row)
            if split in selected:
                # label flags for selected; also for all (cheap)
                pass
    for row in all_rows:
        label_flags(row)
    global_stats = add_global_flags(all_rows, set(selected))

    report_path = out_dir / "audit_report.json"
    report = {"splits": {}, "global": global_stats}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report.setdefault("splits", {})
            report["global"] = global_stats
        except Exception:
            pass

    for split in selected:
        rows = [r for r in all_rows if r["split"] == split]
        if args.limit:
            rows = rows[: args.limit]
        log.info("[%s] %d mẫu | đang tính image flags...", split, len(rows))
        for r in rows:
            image_flags(r)
        if args.models != "none":
            log.info("[%s] model-assisted: %s", split, args.models)
            model_flags(rows, args.models)
        finalize(rows)
        rows.sort(key=lambda r: (r["priority"], r["rel_path"]))
        for idx, r in enumerate(rows):
            r["idx"] = idx
            r["page"] = idx // PAGE_SIZE
            r["pos_on_page"] = idx % PAGE_SIZE
            r["split"] = split
            r["image"] = str(Path(r["image"]).resolve().relative_to(ROOT)) if Path(r["image"]).is_relative_to(ROOT) else str(r["image"])

        csv_path = out_dir / f"ocr_review_{split}.csv"
        # Giữ status/note/corrected_text đã review nếu chạy lại audit.
        if csv_path.exists():
            try:
                old = {
                    r["rel_path"]: r
                    for r in csv.DictReader(open(csv_path, encoding="utf-8-sig"))
                }
                for r in rows:
                    o = old.get(r["rel_path"])
                    if not o:
                        continue
                    for key in ("status", "corrected_text", "note"):
                        if o.get(key):
                            r[key] = o[key]
            except Exception as e:
                log.warning("Không merge được review cũ %s: %s", csv_path, e)
        write_csv(rows, csv_path)
        log.info("[%s] → %s", split, csv_path)

        if not args.no_sheets:
            sdir = ensure_dir(sheets_dir / split)
            n_pages = write_contact_sheets(split, rows, sdir)
            log.info("[%s] → %d contact sheet trang tại %s", split, n_pages, sdir)

        report["splits"][split] = summarize_split(rows)
        log.info("[%s] %s", split, json.dumps(report["splits"][split], ensure_ascii=False)[:500])

    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("→ %s", report_path)

    # summary markdown
    all_splits = list(report.get("splits", {}).keys())
    lines = [
        "# OCR data audit",
        "",
        f"- Output: `{out_dir}`",
        f"- Splits đã audit: {', '.join(all_splits)}",
        "",
        "## Cách review",
        "1. Mở `ocr_review_<split>.csv` bằng Excel.",
        "2. Mở `contact_sheets/<split>/page_XXX.jpg` tương ứng cột `page`.",
        "3. Điền `status` = KEEP / CORRECT / REJECT / UNSURE.",
        "4. Nếu CORRECT, điền `corrected_text` (không dấu cách/chấm/gạch).",
        "5. Apply bằng `scripts/apply_ocr_corrections.py` (sau khi review).",
        "",
        "## Global duplicate/split",
        f"```json\n{json.dumps(global_stats, ensure_ascii=False, indent=2)}\n```",
        "",
        "## Theo split",
    ]
    for split in all_splits:
        lines.append(f"### {split}")
        lines.append(f"```json\n{json.dumps(report['splits'][split], ensure_ascii=False, indent=2)}\n```")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("→ %s", out_dir / "summary.md")


if __name__ == "__main__":
    main()
