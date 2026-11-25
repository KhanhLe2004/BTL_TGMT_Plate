"""Phục hồi các ảnh data_add không detect được biển (n_crops=0).

Chạy sau scripts/prepare_add_data.py:
    python scripts/recover_add_missing.py --dry-run --limit 20
    python scripts/recover_add_missing.py

Cách làm:
  - Chỉ xử lý ảnh có n_crops=0 trong manifest.
  - Detector YOLOv11s chạy 4 rotation (0/90cw/180/90ccw), imgsz 1280 + augment,
    conf thấp; lọc box theo kích thước/tỉ lệ; chọn rotation tốt nhất.
  - Nếu rotation != 0: xoay ảnh full cho upright rồi ghi đè detection image/label.
  - Crop + pseudo-label OCR giống prepare_add_data, append vào labels + review CSV.
  - Cập nhật manifest.csv, split_report.json, recover_report.json.

Không đụng các ảnh đã có crop. Review/apply vẫn dùng review_ui + apply_review_add.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.yolov11s.model import YOLOv11sDetector  # noqa: E402
from src.evaluate.metrics import edit_distance  # noqa: E402
from src.ocr.crnn.model import CRNNModel  # noqa: E402
from src.ocr.postprocess import normalize_raw, parse_plate  # noqa: E402
from src.ocr.preprocess import shape_from_crop  # noqa: E402
from src.ocr.vietocr.model import VietOCRModel  # noqa: E402
from src.utils.common import ensure_dir, imwrite_unicode, load_yaml  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
CHARSET = set(load_yaml(ROOT / "configs" / "ocr" / "vietocr.yaml")["vocab"])
PAGE_SIZE = 24
CSV_COLS = [
    "idx", "split", "page", "pos_on_page", "priority", "flags",
    "rel_path", "image", "target", "norm_text", "label_len", "shape",
    "v_pred", "v_conf", "v_valid", "c_pred", "c_conf", "c_valid",
    "edit_v", "edit_c", "status", "corrected_text", "note",
]
SHAPES = {"wide", "car2row", "carA", "motoMid", "tall", "square"}
ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def crop_with_pad(img: np.ndarray, xyxy: tuple[float, float, float, float], pad: float) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = xyxy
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
    frac = None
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


def box_ok(x1: float, y1: float, x2: float, y2: float, W: int, H: int, args) -> bool:
    bw, bh = x2 - x1, y2 - y1
    if bw < args.min_w or bh < args.min_h:
        return False
    if bw > args.max_frac_w * W or bh > args.max_frac_h * H:
        return False
    if (bw * bh) / max(W * H, 1) > args.max_area_frac:
        return False
    ar = bw / max(bh, 1e-6)
    return args.min_aspect <= ar <= args.max_aspect


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def containment(a, b) -> float:
    """Tỉ lệ diện tích b nằm trong a."""
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ab = (bx2 - bx1) * (by2 - by1)
    return inter / ab if ab > 0 else 0.0


def dedup(boxes: list[dict]) -> list[dict]:
    boxes = sorted(boxes, key=lambda b: -b["conf"])
    kept: list[dict] = []
    for b in boxes:
        drop = False
        for k in kept:
            if iou(b["xyxy"], k["xyxy"]) > 0.5:
                drop = True
                break
            # b nằm trong k (k lớn hơn) và conf không vượt trội -> bỏ b
            if containment(k["xyxy"], b["xyxy"]) > 0.8 and b["conf"] <= k["conf"] * 1.15:
                drop = True
                break
            # k nằm trong b (b lớn hơn) -> bỏ b nếu b chỉ là xe/khung lớn
            if containment(b["xyxy"], k["xyxy"]) > 0.8 and k["conf"] >= b["conf"] * 0.5:
                drop = True
                break
        if not drop:
            kept.append(b)
    return kept


def predict_boxes(det: YOLOv11sDetector, img: np.ndarray, args) -> list[dict]:
    H, W = img.shape[:2]
    res = det._model.predict(
        source=img, conf=args.conf_low, imgsz=args.imgsz,
        augment=True, device=det.device, verbose=False,
    )
    out: list[dict] = []
    for r in res:
        if r.boxes is None:
            continue
        for b in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
            if box_ok(x1, y1, x2, y2, W, H, args):
                out.append({"xyxy": (x1, y1, x2, y2), "conf": float(b.conf[0])})
    return out


def pseudo_label(v: VietOCRModel, c: CRNNModel, crop: np.ndarray, q: dict,
                 det_conf: float, multi: bool, video: bool,
                 extra_flag: str = "recovered") -> dict:
    shape = q["shape"] if q["shape"] in SHAPES else None
    try:
        rv = v.recognize(crop, plate_shape=shape)
        v_text, v_conf = rv.text, float(rv.confidence)
    except Exception as e:
        log.warning("VietOCR lỗi: %s", e)
        v_text, v_conf = "", 0.0
    try:
        rc = c.recognize(crop, plate_shape=shape)
        c_text, c_conf = rc.text, float(rc.confidence)
    except Exception as e:
        log.warning("CRNN lỗi: %s", e)
        c_text, c_conf = "", 0.0

    v_valid = parse_plate(v_text, plate_shape=shape).is_valid if v_text else False
    c_valid = parse_plate(c_text, plate_shape=shape).is_valid if c_text else False

    if v_text and c_text and v_text == c_text:
        target, src_t = v_text, "agree"
    elif v_text and v_valid and v_conf >= 0.55:
        target, src_t = v_text, "v"
    elif c_text and c_valid:
        target, src_t = c_text, "c"
    elif v_text:
        target, src_t = v_text, "v_low"
    elif c_text:
        target, src_t = c_text, "c_low"
    else:
        target, src_t = "", "empty"

    flags = list(q["flags"])
    if src_t == "agree":
        flags.append("v_c_agree")
    elif v_text and c_text and v_text != c_text:
        flags.append("v_c_disagree")
    if src_t in ("v", "v_low"):
        flags.append("pseudo_v")
    elif src_t in ("c", "c_low"):
        flags.append("pseudo_c")
    if src_t in ("v_low", "c_low"):
        flags.append("pseudo_low")
    if v_conf < 0.70:
        flags.append("v_low_conf")
    if c_conf < 0.70:
        flags.append("c_low_conf")
    if not target:
        flags.append("empty_target")
    if det_conf < 0.50:
        flags.append("det_low")
    if multi:
        flags.append("multi_plate")
    if video:
        flags.append("video_frame")
    if extra_flag:
        flags.append(extra_flag)

    norm = normalize_raw(target) if target else ""
    if target:
        if len(norm) < 5 or len(norm) > 10:
            flags.append("len_outlier")
        if set(norm) - CHARSET:
            flags.append("invalid_charset")
        if not parse_plate(norm, plate_shape=shape).is_valid:
            flags.append("parse_invalid")

    if "empty_target" in flags or (
        "v_c_disagree" in flags and v_conf >= 0.75 and c_conf >= 0.75
    ) or ("v_low_conf" in flags and "c_low_conf" in flags):
        p = 0
    elif (
        "v_c_disagree" in flags or "pseudo_c" in flags or "pseudo_low" in flags
        or "det_low" in flags or "tiny" in flags or "blurry" in flags
    ):
        p = 1
    elif (
        "multi_plate" in flags or "video_frame" in flags or "loose_crop" in flags
        or "small" in flags or "len_outlier" in flags or "invalid_charset" in flags
        or "parse_invalid" in flags
    ):
        p = 2
    else:
        p = 3

    return {
        "v_pred": v_text, "v_conf": round(v_conf, 4), "v_valid": int(v_valid),
        "c_pred": c_text, "c_conf": round(c_conf, 4), "c_valid": int(c_valid),
        "target": target, "norm_text": norm, "pseudo_src": src_t,
        "flags": ";".join(dict.fromkeys(flags)), "priority": p,
        "edit_v": edit_distance(v_text, target) if v_text and target else 0,
        "edit_c": edit_distance(c_text, target) if c_text and target else 0,
    }


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_review(path: Path, rows: list[dict]) -> None:
    rows.sort(key=lambda r: (int(r["priority"]), r["rel_path"]))
    for idx, r in enumerate(rows):
        r["idx"] = idx
        r["page"] = idx // PAGE_SIZE
        r["pos_on_page"] = idx % PAGE_SIZE
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.35, help="ngưỡng conf cuối")
    ap.add_argument("--conf-low", type=float, default=0.05)
    ap.add_argument("--min-w", type=int, default=40)
    ap.add_argument("--min-h", type=int, default=20)
    ap.add_argument("--min-aspect", type=float, default=0.45)
    ap.add_argument("--max-aspect", type=float, default=6.0)
    ap.add_argument("--max-frac-w", type=float, default=0.35)
    ap.add_argument("--max-frac-h", type=float, default=0.25)
    ap.add_argument("--max-area-frac", type=float, default=0.07)
    ap.add_argument("--max-boxes", type=int, default=4)
    ap.add_argument("--pad", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    review_dir = ROOT / args.review_dir
    log_file = data_dir / "recover.log"
    global log
    log = setup_logger("recover_add_missing", log_file=log_file)

    man_path = data_dir / "manifest.csv"
    with open(man_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        man_fields = list(reader.fieldnames or [])
        man_rows = list(reader)
    targets = [r for r in man_rows if int(r["n_crops"]) == 0]
    if args.limit:
        targets = targets[: args.limit]
    log.info("Ảnh no-crop: %d (xử lý %d)", sum(1 for r in man_rows if int(r["n_crops"]) == 0), len(targets))
    if not targets:
        return

    det = YOLOv11sDetector()
    det.load()
    v = VietOCRModel()
    v.load()
    c = CRNNModel()
    c.load()

    label_cache: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        label_cache[split] = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    review_cache = {
        split: read_csv(review_dir / f"ocr_review_{split}.csv")
        for split in ("train", "val", "test")
    }

    recovered = []
    t0 = time.time()
    for i, rec in enumerate(targets, 1):
        name, split = rec["name"], rec["split"]
        img_path = ROOT / rec["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            log.warning("Không đọc được %s", img_path)
            continue
        H0, W0 = img.shape[:2]

        best_rot, best_boxes = 0, []
        for deg, code in ROTATIONS.items():
            rot = img if code is None else cv2.rotate(img, code)
            boxes = predict_boxes(det, rot, args)
            best_conf = max((b["conf"] for b in boxes), default=0.0)
            cur_conf = max((b["conf"] for b in best_boxes), default=0.0)
            # ưu tiên 0° nếu không kém hơn đáng kể
            if best_conf > cur_conf * 1.15 + 0.05 or (not best_boxes and best_conf > 0):
                best_rot, best_boxes = deg, boxes

        final = [b for b in best_boxes if b["conf"] >= args.conf]
        final = dedup(final)[: args.max_boxes]
        if not final:
            if args.dry_run:
                log.info("[dry] %s: không có box đạt conf>=%.2f", name, args.conf)
            continue

        rot_img = img if best_rot == 0 else cv2.rotate(img, ROTATIONS[best_rot])
        H, W = rot_img.shape[:2]
        log.info("[%d/%d] %s: rot=%d boxes=%d conf=%s", i, len(targets), name, best_rot,
                 len(final), ",".join(f"{b['conf']:.2f}" for b in final))
        if args.dry_run:
            recovered.append({"name": name, "rot": best_rot,
                              "boxes": [[round(v, 1) for v in b["xyxy"]] + [round(b["conf"], 3)] for b in final]})
            continue

        # ghi đè detection image (upright) + label
        imwrite_unicode(img_path, rot_img)
        with open(data_dir / "detection" / "labels" / split / f"{name}.txt", "w", encoding="utf-8") as f:
            for b in final:
                x1, y1, x2, y2 = b["xyxy"]
                f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")

        crops_meta, targets_list, srcs, all_flags = [], [], set(), set()
        for j, b in enumerate(final):
            crop = crop_with_pad(rot_img, b["xyxy"], args.pad)
            if crop is None or crop.size == 0:
                continue
            crop_path = data_dir / "ocr" / "images" / split / f"{name}_p{j}.jpg"
            ensure_dir(crop_path.parent)
            imwrite_unicode(crop_path, crop)
            q = crop_quality(crop)
            pl = pseudo_label(v, c, crop, q, b["conf"], len(final) > 1,
                              rec["source"].startswith("vid_"))
            rel = f"images/{split}/{crop_path.name}"
            row = {
                "idx": 0, "split": split, "page": 0, "pos_on_page": 0,
                "priority": pl["priority"], "flags": pl["flags"],
                "rel_path": rel, "image": str(crop_path.relative_to(ROOT)),
                "target": pl["target"], "norm_text": pl["norm_text"],
                "label_len": len(pl["norm_text"] or pl["target"]), "shape": q["shape"],
                "v_pred": pl["v_pred"], "v_conf": pl["v_conf"], "v_valid": pl["v_valid"],
                "c_pred": pl["c_pred"], "c_conf": pl["c_conf"], "c_valid": pl["c_valid"],
                "edit_v": pl["edit_v"], "edit_c": pl["edit_c"],
                "status": "", "corrected_text": "", "note": "",
            }
            review_cache[split].append(row)
            label_cache[split].append(f"{rel}\t{pl['target']}")
            crops_meta.append(rel)
            if pl["target"]:
                targets_list.append(pl["target"])
            srcs.add(pl["pseudo_src"])
            all_flags.update(x for x in pl["flags"].split(";") if x)

        if not crops_meta:
            continue
        rec["n_boxes"] = str(len(final))
        rec["n_crops"] = str(len(crops_meta))
        rec["crops"] = ";".join(crops_meta)
        rec["targets"] = ";".join(targets_list)
        rec["pseudo_src"] = ";".join(sorted(srcs))
        rec["flags"] = ";".join(sorted(all_flags))
        rec["w"], rec["h"] = str(W), str(H)
        recovered.append({"name": name, "split": split, "rot": best_rot, "crops": len(crops_meta),
                          "targets": targets_list})

    det.unload()
    v.unload()
    c.unload()

    if args.dry_run:
        out = review_dir / "recover_dry_run.json"
        out.write_text(json.dumps(recovered, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("[dry] dự kiến phục hồi %d ảnh / %d crop -> %s",
                 len(recovered), sum(x.get("crops", 1) for x in recovered), out)
        return

    if not recovered:
        log.info("Không phục hồi được ảnh nào.")
        return

    # ghi labels + review
    for split, lines in label_cache.items():
        (data_dir / "ocr" / "labels" / f"{split}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        write_review(review_dir / f"ocr_review_{split}.csv", review_cache[split])

    # manifest
    with open(man_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=man_fields)
        w.writeheader()
        w.writerows(man_rows)

    # report
    report_path = data_dir / "split_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        rows = [r for r in man_rows if r["split"] == split]
        crops = [x for r in rows for x in r["crops"].split(";") if x]
        report["counts"][split] = {"images": len(rows), "crops": len(crops)}
        report["priority"][split] = dict(Counter(
            int(r["priority"]) for r in review_cache[split]))
        flags = Counter()
        for r in review_cache[split]:
            for x in (r.get("flags") or "").split(";"):
                if x:
                    flags[x] += 1
        report["flags"][split] = dict(flags)
    report["crop_total"] = sum(len([x for x in r["crops"].split(";") if x]) for r in man_rows)
    report["no_plate_images"] = sum(1 for r in man_rows if int(r["n_crops"]) == 0)
    report["recovered"] = {
        "images": len(recovered),
        "crops": sum(x["crops"] for x in recovered),
        "rotations": dict(Counter(x["rot"] for x in recovered)),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (data_dir / "recover_report.json").write_text(
        json.dumps(recovered, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("XONG: phục hồi %d ảnh / %d crop trong %.1fs",
             len(recovered), sum(x["crops"] for x in recovered), time.time() - t0)
    log.info("Áp dụng xong nhớ review lại các crop mới (flag 'recovered').")


if __name__ == "__main__":
    main()
