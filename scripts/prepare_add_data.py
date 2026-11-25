"""Prepare new OCR data from dataset/data_add (Hướng A: auto-label + review).

Pipeline:
  1. Convert HEIC/JPG -> JPG chuẩn, rename xe_<id>.jpg (start 2852).
  2. YOLOv11s detect plate -> YOLO labels + crop OCR (xe_<id>_pN.jpg).
  3. Pseudo-label OCR bằng VietOCR + CRNN final; chọn target + flags.
  4. Group split 80/10/10 theo source (video prefix / ảnh gốc) + pseudo text.
  5. Ghi dataset/data_add_processed/{detection,ocr}/... + review CSV.

Output review:
  results/review_add/ocr_review_{train,val,test}.csv
Chạy UI:
  set OCR_REVIEW_DIR=results/review_add
  set OCR_REVIEW_PORT=8502
  python scripts/review_ui.py

Sau review:
  python scripts/apply_ocr_corrections.py \
    --csv results/review_add/ocr_review_train.csv \
    --labels-dir dataset/data_add_processed/ocr/labels \
    --reject-dir dataset/data_add_processed/ocr/skipped/review_rejected --apply
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pillow_heif import register_heif_opener  # noqa: E402

register_heif_opener()

from src.detection.yolov11s.model import YOLOv11sDetector  # noqa: E402
from src.evaluate.metrics import edit_distance  # noqa: E402
from src.ocr.postprocess import normalize_raw, parse_plate  # noqa: E402
from src.ocr.preprocess import shape_from_crop  # noqa: E402
from src.utils.common import ensure_dir, imwrite_unicode, load_yaml  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
CHARSET = set(
    load_yaml(ROOT / "configs" / "ocr" / "vietocr.yaml").get(
        "vocab", "0123456789ABCDEFGHKLMNPRSTUVXYZĐ"
    )
)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
PAGE_SIZE = 24
CSV_COLS = [
    "idx", "split", "page", "pos_on_page", "priority", "flags",
    "rel_path", "image", "target", "norm_text", "label_len", "shape",
    "v_pred", "v_conf", "v_valid", "c_pred", "c_conf", "c_valid",
    "edit_v", "edit_c", "status", "corrected_text", "note",
]


class DSU:
    def __init__(self) -> None:
        self.parent: list[int] = []
        self.size: list[int] = []

    def add(self) -> int:
        i = len(self.parent)
        self.parent.append(i)
        self.size.append(1)
        return i

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def video_source(stem: str) -> str:
    """Frame video: group theo user + session (ổn định giữa các timestamp).

    Tên frame dạng: <epoch_ms>_<user_id>_<session_id>_<hash>.jpg
    Các frame cùng video/session phải cùng group để tránh leakage, dù timestamp khác.
    Ảnh thường: lấy theo tên ảnh.
    """
    m = re.match(r"^\d{10,}_([^_]+)_([^_]+)_", stem)
    if m:
        return f"vid_{m.group(1)}_{m.group(2)}"
    m = re.match(r"^(\d{10,})_", stem)
    if m:
        return f"vid_{m.group(1)}"
    m = re.match(r"^(IMG_\d+)", stem)
    if m:
        return f"img_{m.group(1)}"
    return f"img_{stem}"


def convert_image(src: Path, dst: Path) -> tuple[int, int]:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, "JPEG", quality=95, optimize=True)
    return w, h


def crop_with_pad(img: np.ndarray, box, pad: float) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box.xyxy
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(round(bw * pad)), int(round(bh * pad))
    x1, y1 = max(0, int(x1) - mx), max(0, int(y1) - my)
    x2, y2 = min(w, int(x2) + mx), min(h, int(y2) + my)
    return img[y1:y2, x1:x2]


def crop_quality(crop: np.ndarray) -> dict:
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    flags = []
    if min(h, w) < 20:
        flags.append("tiny")
    elif min(h, w) < 32:
        flags.append("small")
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur < 25:
        flags.append("blurry")
    mean, std = float(gray.mean()), float(gray.std())
    if mean < 40:
        flags.append("dark")
    if mean > 220:
        flags.append("overexposed")
    if std < 20:
        flags.append("low_contrast")
    frac: float | None = None
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            best = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(best) >= 0.10 * w * h:
                _, _, bw, bh = cv2.boundingRect(best)
                frac = float(bw * bh) / max(w * h, 1)
    except Exception:
        pass
    if frac is not None and frac < 0.5:
        flags.append("loose_crop")
    try:
        shape = shape_from_crop(crop)
    except Exception:
        shape = "unknown"
    return {"flags": flags, "blur": round(blur, 1), "shape": shape, "plate_frac": frac}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="dataset/data_add")
    ap.add_argument("--out", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--start-id", type=int, default=2852)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--min-w", type=int, default=40)
    ap.add_argument("--min-h", type=int, default=20)
    ap.add_argument("--min-aspect", type=float, default=0.35)
    ap.add_argument("--max-aspect", type=float, default=6.0)
    ap.add_argument("--pad", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=0, help="0 = tất cả; dùng để smoke test")
    ap.add_argument("--skip-ocr", action="store_true", help="smoke test conversion/detection")
    args = ap.parse_args()

    src = ROOT / args.src
    out = ensure_dir(ROOT / args.out)
    review_dir = ensure_dir(ROOT / args.review_dir)
    log_file = out / "prepare.log"
    global log
    log = setup_logger("prepare_add_data", log_file=log_file)

    src_images = sorted(
        [p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    )
    if args.limit:
        src_images = src_images[: args.limit]
    log.info("Nguồn: %d ảnh | out=%s | start_id=%d", len(src_images), out, args.start_id)
    if not src_images:
        log.error("Không có ảnh trong %s", src)
        return

    stage = ensure_dir(out / "source_stage")
    ocr_stage = ensure_dir(out / "ocr_stage")
    det_stage = ensure_dir(out / "det_stage")

    # ---------------- 1) convert + rename ----------------
    images: list[dict] = []
    for i, p in enumerate(src_images):
        new_id = args.start_id + i
        name = f"xe_{new_id:04d}"
        dst = stage / f"{name}.jpg"
        t0 = time.time()
        try:
            w, h = convert_image(p, dst)
        except Exception as e:
            log.warning("Convert lỗi %s: %s", p, e)
            continue
        images.append(
            {
                "new_id": new_id,
                "name": name,
                "original": str(p.relative_to(ROOT)),
                "image": str(dst.relative_to(ROOT)),
                "kind": p.suffix.lower().lstrip("."),
                "source": video_source(p.stem),
                "w": w,
                "h": h,
                "boxes": [],
                "crops": [],
            }
        )
        if (i + 1) % 50 == 0:
            log.info("  convert %d/%d (%.2fs/ảnh)", i + 1, len(src_images), time.time() - t0)

    # ---------------- 2) detect + crop ----------------
    det = YOLOv11sDetector()
    det.load()
    for i, rec in enumerate(images):
        img = cv2.imread(str(ROOT / rec["image"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        try:
            boxes = det.detect(img, conf_thresh=min(0.25, args.conf))
        except Exception as e:
            log.warning("Detect lỗi %s: %s", rec["image"], e)
            boxes = []
        kept = []
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy
            bw, bh = x2 - x1, y2 - y1
            if b.confidence < args.conf:
                continue
            if bw < args.min_w or bh < args.min_h:
                continue
            ar = bw / max(bh, 1e-6)
            if ar < args.min_aspect or ar > args.max_aspect:
                continue
            kept.append(b)
        # sort: confidence desc, area desc
        kept.sort(key=lambda b: (-b.confidence, -((b.x2 - b.x1) * (b.y2 - b.y1))))
        rec["boxes"] = [
            {
                "xyxy": [float(v) for v in b.xyxy],
                "conf": float(b.confidence),
                "xc": float((b.x1 + b.x2) / 2 / W),
                "yc": float((b.y1 + b.y2) / 2 / H),
                "w": float((b.x2 - b.x1) / W),
                "h": float((b.y2 - b.y1) / H),
            }
            for b in kept
        ]
        # detection label (kept boxes)
        label_path = det_stage / f"{rec['name']}.txt"
        with open(label_path, "w", encoding="utf-8") as f:
            for b in kept:
                x1, y1, x2, y2 = b.xyxy
                f.write(
                    f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                    f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"
                )
        rec["det_label"] = str(label_path.relative_to(ROOT))
        # OCR crops
        for j, b in enumerate(kept):
            crop = crop_with_pad(img, b, args.pad)
            if crop is None or crop.size == 0:
                continue
            crop_path = ocr_stage / f"{rec['name']}_p{j}.jpg"
            imwrite_unicode(crop_path, crop)
            q = crop_quality(crop)
            rec["crops"].append(
                {
                    "p": j,
                    "crop": str(crop_path.relative_to(ROOT)),
                    "rel": None,  # set after split
                    "det_conf": float(b.confidence),
                    "crop_flags": q["flags"],
                    "blur": q["blur"],
                    "shape": q["shape"],
                    "plate_frac": q["plate_frac"],
                    "v_pred": "",
                    "v_conf": 0.0,
                    "v_valid": 0,
                    "c_pred": "",
                    "c_conf": 0.0,
                    "c_valid": 0,
                    "target": "",
                    "pseudo_src": "",
                    "flags": "",
                    "priority": 3,
                }
            )
        if (i + 1) % 50 == 0:
            log.info("  detect %d/%d | boxes=%d crops=%d", i + 1, len(images), len(kept), len(rec["crops"]))
    det.unload()

    # ---------------- 3) pseudo OCR ----------------
    if not args.skip_ocr:
        from src.ocr.crnn.model import CRNNModel
        from src.ocr.vietocr.model import VietOCRModel

        v = VietOCRModel()
        v.load()
        c = CRNNModel()
        c.load()
        total = sum(len(x["crops"]) for x in images)
        done = 0
        for rec in images:
            for cr in rec["crops"]:
                crop = cv2.imread(str(ROOT / cr["crop"]))
                if crop is None:
                    continue
                shape = cr["shape"] if cr["shape"] in {"wide", "car2row", "carA", "motoMid", "tall", "square"} else None
                try:
                    rv = v.recognize(crop, plate_shape=shape)
                    v_text, v_conf = rv.text, float(rv.confidence)
                except Exception as e:
                    log.warning("VietOCR lỗi %s: %s", cr["crop"], e)
                    v_text, v_conf = "", 0.0
                try:
                    rc = c.recognize(crop, plate_shape=shape)
                    c_text, c_conf = rc.text, float(rc.confidence)
                except Exception as e:
                    log.warning("CRNN lỗi %s: %s", cr["crop"], e)
                    c_text, c_conf = "", 0.0
                v_valid = parse_plate(v_text, plate_shape=shape).is_valid if v_text else False
                c_valid = parse_plate(c_text, plate_shape=shape).is_valid if c_text else False

                if v_text and c_text and v_text == c_text:
                    target, src_t, conf = v_text, "agree", max(v_conf, c_conf)
                elif v_text and v_valid and v_conf >= 0.55:
                    target, src_t, conf = v_text, "v", v_conf
                elif c_text and c_valid:
                    target, src_t, conf = c_text, "c", c_conf
                elif v_text:
                    target, src_t, conf = v_text, "v_low", v_conf
                elif c_text:
                    target, src_t, conf = c_text, "c_low", c_conf
                else:
                    target, src_t, conf = "", "empty", 0.0

                flags: list[str] = list(cr["crop_flags"])
                if src_t == "agree":
                    flags.append("v_c_agree")
                elif v_text and c_text and v_text != c_text:
                    flags.append("v_c_disagree")
                if src_t == "v":
                    flags.append("pseudo_v")
                elif src_t == "c":
                    flags.append("pseudo_c")
                elif src_t in ("v_low", "c_low"):
                    flags.append("pseudo_low")
                if v_conf < 0.70:
                    flags.append("v_low_conf")
                if c_conf < 0.70:
                    flags.append("c_low_conf")
                if not target:
                    flags.append("empty_target")
                if cr["det_conf"] < 0.50:
                    flags.append("det_low")
                if len(rec["boxes"]) > 1:
                    flags.append("multi_plate")
                if rec["source"].startswith("vid_"):
                    flags.append("video_frame")
                if target:
                    norm = normalize_raw(target)
                    if len(norm) < 5 or len(norm) > 10:
                        flags.append("len_outlier")
                    if set(norm) - CHARSET:
                        flags.append("invalid_charset")
                    if not parse_plate(norm, plate_shape=shape).is_valid:
                        flags.append("parse_invalid")
                else:
                    norm = ""

                p = 3
                if "empty_target" in flags or (
                    "v_c_disagree" in flags and v_conf >= 0.75 and c_conf >= 0.75
                ) or ("v_low_conf" in flags and "c_low_conf" in flags):
                    p = 0
                elif (
                    "v_c_disagree" in flags
                    or "pseudo_c" in flags
                    or "pseudo_low" in flags
                    or "det_low" in flags
                    or "tiny" in flags
                    or "blurry" in flags
                ):
                    p = 1
                elif (
                    "multi_plate" in flags
                    or "video_frame" in flags
                    or "loose_crop" in flags
                    or "small" in flags
                    or "len_outlier" in flags
                    or "invalid_charset" in flags
                    or "parse_invalid" in flags
                ):
                    p = 2

                cr.update(
                    v_pred=v_text,
                    v_conf=round(v_conf, 4),
                    v_valid=int(v_valid),
                    c_pred=c_text,
                    c_conf=round(c_conf, 4),
                    c_valid=int(c_valid),
                    target=target,
                    norm_text=norm,
                    pseudo_src=src_t,
                    flags=";".join(dict.fromkeys(flags)),
                    priority=p,
                    edit_v=edit_distance(v_text, target) if v_text and target else 0,
                    edit_c=edit_distance(c_text, target) if c_text and target else 0,
                )
                done += 1
                if done % 50 == 0:
                    log.info("  pseudo OCR %d/%d", done, total)
        v.unload()
        c.unload()
    else:
        for rec in images:
            for cr in rec["crops"]:
                cr.update(target="", norm_text="", flags=";".join(cr["crop_flags"]), priority=3)

    # ---------------- 4) group split ----------------
    dsu = DSU()
    node: dict[tuple[str, str], int] = {}

    def get_node(kind: str, value: str) -> int:
        key = (kind, value)
        if key not in node:
            node[key] = dsu.add()
        return node[key]

    for rec in images:
        src_key = rec["source"]
        dsu.union(get_node("S", src_key), get_node("I", rec["name"]))
        for cr in rec["crops"]:
            t = cr.get("target", "").strip()
            if t:
                dsu.union(get_node("S", src_key), get_node("T", t))

    groups: dict[int, list[dict]] = defaultdict(list)
    for rec in images:
        groups[dsu.find(get_node("I", rec["name"]))].append(rec)
    group_list = list(groups.items())
    rng = random.Random(args.seed)
    rng.shuffle(group_list)
    group_list.sort(key=lambda kv: len(kv[1]), reverse=True)

    total_imgs = len(images)
    r = args.ratios
    targets = {
        "train": int(total_imgs * r[0]),
        "val": int(total_imgs * r[1]),
        "test": total_imgs - int(total_imgs * r[0]) - int(total_imgs * r[1]),
    }
    counts = {s: 0 for s in targets}
    assigned: dict[str, list[dict]] = {s: [] for s in targets}
    for _, grecs in group_list:
        split = max(targets, key=lambda s: (targets[s] - counts[s], s == "train"))
        if counts[split] >= targets[split]:
            split = min(targets, key=lambda s: counts[s])
        assigned[split].extend(grecs)
        counts[split] += len(grecs)

    esc = lambda p: str(Path(p).resolve().relative_to(ROOT)) if Path(p).is_relative_to(ROOT) else str(p)

    # ---------------- 5) write output ----------------
    det_root = ensure_dir(out / "detection")
    ocr_root = ensure_dir(out / "ocr")
    for split in targets:
        ensure_dir(det_root / "images" / split)
        ensure_dir(det_root / "labels" / split)
        ensure_dir(ocr_root / "images" / split)
        ensure_dir(ocr_root / "labels")
        ensure_dir(ocr_root / "skipped" / "review_rejected" / split)
        labels_lines = []
        rows = []
        for rec in assigned[split]:
            full = ROOT / rec["image"]
            dst = det_root / "images" / split / f"{rec['name']}.jpg"
            shutil.copy2(full, dst)
            lbl = det_root / "labels" / split / f"{rec['name']}.txt"
            src_lbl = ROOT / rec["det_label"]
            if src_lbl.exists():
                shutil.copy2(src_lbl, lbl)
            else:
                lbl.write_text("", encoding="utf-8")
            for cr in rec["crops"]:
                crop_src = ROOT / cr["crop"]
                crop_dst = ocr_root / "images" / split / f"{rec['name']}_p{cr['p']}.jpg"
                shutil.copy2(crop_src, crop_dst)
                rel = f"images/{split}/{rec['name']}_p{cr['p']}.jpg"
                cr["rel"] = rel
                cr["split"] = split
                cr["image_rel"] = str(crop_dst.relative_to(ROOT))
                labels_lines.append(f"{rel}\t{cr['target']}")
                rows.append(cr)
        # labels
        (ocr_root / "labels" / f"{split}.txt").write_text(
            "\n".join(labels_lines) + ("\n" if labels_lines else ""), encoding="utf-8"
        )
        # review CSV sorted by priority
        rows.sort(key=lambda r: (int(r["priority"]), r["rel"]))
        for idx, cr in enumerate(rows):
            cr["idx"] = idx
            cr["page"] = idx // PAGE_SIZE
            cr["pos_on_page"] = idx % PAGE_SIZE
            cr["split"] = split
        with open(review_dir / f"ocr_review_{split}.csv", "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
            writer.writeheader()
            for cr in rows:
                writer.writerow(
                    {
                        "idx": cr["idx"],
                        "split": split,
                        "page": cr["page"],
                        "pos_on_page": cr["pos_on_page"],
                        "priority": cr["priority"],
                        "flags": cr["flags"],
                        "rel_path": cr["rel"],
                        "image": cr["image_rel"],
                        "target": cr["target"],
                        "norm_text": cr.get("norm_text", ""),
                        "label_len": len(cr.get("norm_text", "") or cr.get("target", "")),
                        "shape": cr["shape"],
                        "v_pred": cr["v_pred"],
                        "v_conf": cr["v_conf"],
                        "v_valid": cr["v_valid"],
                        "c_pred": cr["c_pred"],
                        "c_conf": cr["c_conf"],
                        "c_valid": cr["c_valid"],
                        "edit_v": cr.get("edit_v", 0),
                        "edit_c": cr.get("edit_c", 0),
                        "status": "",
                        "corrected_text": "",
                        "note": "",
                    }
                )
        log.info("[%s] images=%d crops=%d", split, len(assigned[split]), len(rows))

    # data.yaml
    (det_root / "data.yaml").write_text(
        "# Dataset data_add_processed — YOLO format\n"
        f"path: {det_root.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        "names:\n  0: license_plate\n",
        encoding="utf-8",
    )

    # manifest
    with open(out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        cols = [
            "new_id", "name", "split", "kind", "source", "w", "h",
            "original", "image", "det_label", "n_boxes", "n_crops",
            "crops", "targets", "pseudo_src", "flags",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for split in targets:
            for rec in assigned[split]:
                targets_list = [c["target"] for c in rec["crops"] if c["target"]]
                srcs = sorted({c["pseudo_src"] for c in rec["crops"] if c["pseudo_src"]})
                fl = sorted({x for c in rec["crops"] for x in c["flags"].split(";") if x})
                w.writerow(
                    {
                        "new_id": rec["new_id"],
                        "name": rec["name"],
                        "split": split,
                        "kind": rec["kind"],
                        "source": rec["source"],
                        "w": rec["w"],
                        "h": rec["h"],
                        "original": rec["original"],
                        "image": str((det_root / "images" / split / f"{rec['name']}.jpg").relative_to(ROOT)),
                        "det_label": str((det_root / "labels" / split / f"{rec['name']}.txt").relative_to(ROOT)),
                        "n_boxes": len(rec["boxes"]),
                        "n_crops": len(rec["crops"]),
                        "crops": ";".join(c["rel"] for c in rec["crops"]),
                        "targets": ";".join(targets_list),
                        "pseudo_src": ";".join(srcs),
                        "flags": ";".join(fl),
                    }
                )

    report = {
        "source": str(src.relative_to(ROOT)),
        "out": str(out.relative_to(ROOT)),
        "n_source_images": len(src_images),
        "n_converted": len(images),
        "n_groups": len(groups),
        "ratios": r,
        "targets": targets,
        "counts": {s: {"images": len(assigned[s]), "crops": sum(len(x["crops"]) for x in assigned[s])} for s in targets},
        "crop_total": sum(len(x["crops"]) for x in images),
        "no_plate_images": sum(1 for x in images if not x["crops"]),
        "video_sources": dict(Counter(x["source"] for x in images if x["source"].startswith("vid_"))),
        "priority": {s: dict(Counter(c["priority"] for x in assigned[s] for c in x["crops"])) for s in targets},
        "flags": {s: dict(Counter(f for x in assigned[s] for c in x["crops"] for f in c["flags"].split(";") if f)) for s in targets},
    }
    (out / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (review_dir / "summary.md").write_text(
        "# Review data_add\n\n"
        f"- Nguồn: {len(images)} ảnh, {report['crop_total']} crop\n"
        f"- Split: {report['counts']}\n"
        "- Review: KEEP/CORRECT/REJECT/UNSURE\n"
        "- Apply: xem README/scripts/apply_ocr_corrections.py\n",
        encoding="utf-8",
    )
    log.info("XONG: %d ảnh, %d crop | %s", len(images), report["crop_total"], out)
    log.info("Review CSV: %s | UI: OCR_REVIEW_DIR=%s OCR_REVIEW_PORT=8502 python scripts/review_ui.py",
             review_dir, args.review_dir)


if __name__ == "__main__":
    main()
