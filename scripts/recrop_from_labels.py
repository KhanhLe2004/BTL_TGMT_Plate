"""Cắt lại OCR crop từ detection label YOLO đã sửa bằng LabelImg.

Quy trình:
  1. Mở LabelImg với detection images/labels của split.
  2. Sửa/thêm/xoá box biển, Save (YOLO).
  3. Chạy:
       python scripts/recrop_from_labels.py --changed
     hoặc:
       python scripts/recrop_from_labels.py --names xe_3308,xe_3406

Script sẽ:
  - đọc label YOLO hiện tại của các ảnh được chọn;
  - move crop cũ sang ocr/skipped/relabeled/<split>/<timestamp>/;
  - xoá dòng OCR label + OCR review cũ của ảnh đó;
  - cắt crop mới, chạy pseudo-label OCR, thêm review row (flag `relabeled`);
  - cập nhật manifest + crop review CSV + split_report.
  - KHÔNG sửa detection label (giữ nguyên box bạn vừa vẽ).

Lần đầu:
    python scripts/recrop_from_labels.py --init-state
Sau đó sửa label rồi:
    python scripts/recrop_from_labels.py --changed
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.ocr.crnn.model import CRNNModel  # noqa: E402
from src.ocr.vietocr.model import VietOCRModel  # noqa: E402
from src.utils.common import ensure_dir, imwrite_unicode  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

from recover_add_missing import (  # noqa: E402
    crop_quality,
    crop_with_pad,
    pseudo_label,
    read_csv,
    write_review,
)

log = get_logger(__name__)
SPLITS = ("train", "val", "test")
STATE_NAME = "labeling_state.json"


def label_sig(path: Path) -> str:
    if not path.exists():
        return ""
    st = path.stat()
    return f"{st.st_mtime_ns}:{st.st_size}"


def load_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_boxes(path: Path, W: int, H: int, min_w: int, min_h: int) -> list[list[int]]:
    boxes: list[list[int]] = []
    if not path.exists():
        return boxes
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            log.warning("%s:%d format lạ: %r", path.name, ln, line)
            continue
        try:
            cls, cx, cy, bw, bh = int(float(parts[0])), *map(float, parts[1:])
        except ValueError:
            log.warning("%s:%d không parse được: %r", path.name, ln, line)
            continue
        if cls != 0:
            log.warning("%s:%d class=%d (bỏ qua, chỉ nhận class 0)", path.name, ln, cls)
            continue
        x1 = int(round((cx - bw / 2) * W))
        y1 = int(round((cy - bh / 2) * H))
        x2 = int(round((cx + bw / 2) * W))
        y2 = int(round((cy + bh / 2) * H))
        x1, x2 = max(0, min(x1, W)), max(0, min(x2, W))
        y1, y2 = max(0, min(y1, H)), max(0, min(y2, H))
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 < min_w or y2 - y1 < min_h:
            log.warning("%s:%d box quá nhỏ %dx%d — bỏ qua", path.name, ln, x2 - x1, y2 - y1)
            continue
        boxes.append([x1, y1, x2, y2])
    # bỏ box trùng gần như hoàn toàn
    out: list[list[int]] = []
    for b in boxes:
        dup = False
        for k in out:
            ix1, iy1 = max(b[0], k[0]), max(b[1], k[1])
            ix2, iy2 = min(b[2], k[2]), min(b[3], k[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(1, min((b[2] - b[0]) * (b[3] - b[1]), (k[2] - k[0]) * (k[3] - k[1]))) > 0.95:
                dup = True
                break
        if not dup:
            out.append(b)
    return out


def update_report(data_dir: Path, review_dir: Path, man: list[dict]) -> None:
    report_path = data_dir / "split_report.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for split in SPLITS:
        recs = [r for r in man if r["split"] == split]
        report["counts"][split] = {
            "images": len(recs),
            "crops": sum(int(r["n_crops"]) for r in recs),
        }
        p = review_dir / f"ocr_review_{split}.csv"
        rows = read_csv(p) if p.exists() else []
        report["priority"][split] = dict(Counter(int(r["priority"]) for r in rows))
        flags = Counter()
        for r in rows:
            for x in (r.get("flags") or "").split(";"):
                if x:
                    flags[x] += 1
        report["flags"][split] = dict(flags)
    report["crop_total"] = sum(int(r["n_crops"]) for r in man)
    report["no_plate_images"] = sum(1 for r in man if int(r["n_crops"]) == 0)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--crop-review-dir", default="results/review_crop")
    ap.add_argument("--names", default="", help="comma-separated xe_XXXX")
    ap.add_argument("--names-file", default="", help="file chứa mỗi dòng một xe_XXXX")
    ap.add_argument("--changed", action="store_true", help="các label có mtime/size khác state")
    ap.add_argument("--init-state", action="store_true", help="tạo baseline state từ label hiện tại")
    ap.add_argument("--no-ocr", action="store_true", help="chỉ cắt crop, không chạy OCR")
    ap.add_argument("--min-w", type=int, default=20)
    ap.add_argument("--min-h", type=int, default=10)
    ap.add_argument("--pad", type=float, default=0.03)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data_dir = ROOT / args.data_dir
    review_dir = ROOT / args.review_dir
    crop_review_dir = ROOT / args.crop_review_dir
    state_path = data_dir / STATE_NAME
    log_file = data_dir / "recrop.log"
    global log
    log = setup_logger("recrop_from_labels", log_file=log_file)

    man = read_csv(data_dir / "manifest.csv")
    man_fields = list(man[0].keys()) if man else []
    manmap = {r["name"]: r for r in man}

    if args.init_state:
        state = {r["name"]: label_sig(ROOT / r["det_label"]) for r in man}
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Đã tạo baseline %s cho %d ảnh. Giờ sửa label rồi chạy --changed.",
                 state_path, len(state))
        return

    if args.names:
        names = [x.strip() for x in args.names.split(",") if x.strip()]
    elif args.names_file:
        names = [
            x.strip() for x in (ROOT / args.names_file).read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
    elif args.changed:
        state = load_state(state_path)
        if not state:
            log.error("Chưa có %s. Chạy --init-state trước.", state_path)
            return
        names = [
            r["name"] for r in man
            if state.get(r["name"], "") != label_sig(ROOT / r["det_label"])
        ]
    else:
        log.error("Chọn --names ... hoặc --changed (hoặc --init-state).")
        return

    names = [n for n in names if n in manmap]
    if args.limit:
        names = names[: args.limit]
    if not names:
        log.info("Không có ảnh nào cần cắt lại.")
        return
    log.info("Ảnh cần cắt lại: %d — %s", len(names), ", ".join(names[:15]))

    # preload caches
    label_cache = {}
    review_cache = {}
    fields_cache = {}
    for split in SPLITS:
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        label_cache[split] = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
        rp = review_dir / f"ocr_review_{split}.csv"
        rows = read_csv(rp) if rp.exists() else []
        review_cache[split] = rows
        fields_cache[split] = list(rows[0].keys()) if rows else []

    if args.dry_run:
        for name in names:
            rec = manmap[name]
            p = ROOT / rec["det_label"]
            boxes = 0
            if p.exists():
                # chỉ đếm sơ bộ
                boxes = sum(1 for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
            old = [r for r in review_cache[rec["split"]] if r["rel_path"].startswith(f"images/{rec['split']}/{name}_p")]
            log.info("%s [%s] label boxes=%d | crop cũ=%d", name, rec["split"], boxes, len(old))
        log.info("DRY-RUN — chưa ghi gì.")
        return

    v = c = None
    if not args.no_ocr:
        v = VietOCRModel()
        v.load()
        c = CRNNModel()
        c.load()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label_backup = ensure_dir(data_dir / "ocr" / "labels" / "backup")
    review_backup = ensure_dir(review_dir / "backup_relabel")
    relabel_root = ensure_dir(data_dir / "ocr" / "skipped" / "relabeled")
    done = []
    t0 = time.time()

    for idx, name in enumerate(names, 1):
        rec = manmap[name]
        split = rec["split"]
        img_path = ROOT / rec["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            log.warning("Không đọc được %s", img_path)
            continue
        H, W = img.shape[:2]
        boxes = read_boxes(ROOT / rec["det_label"], W, H, args.min_w, args.min_h)

        # backup + remove crop cũ
        old_files = sorted((data_dir / "ocr" / "images" / split).glob(f"{name}_p*.jpg"))
        old_rels = {
            r["rel_path"] for r in review_cache[split]
            if Path(r["rel_path"]).name.startswith(f"{name}_p")
        }
        old_rels |= {f"images/{split}/{p.name}" for p in old_files}
        if old_rels:
            bdir = ensure_dir(relabel_root / split / stamp)
            for rel in old_rels:
                src = data_dir / "ocr" / rel
                if src.exists():
                    shutil.move(str(src), str(bdir / src.name))
        label_cache[split] = [
            l for l in label_cache[split]
            if not Path(l.split("\t", 1)[0].strip()).name.startswith(f"{name}_p")
        ]
        review_cache[split] = [
            r for r in review_cache[split]
            if not Path(r["rel_path"]).name.startswith(f"{name}_p")
        ]

        new_rels, targets, srcs, all_flags = [], [], set(), set()
        for j, b in enumerate(boxes):
            crop = crop_with_pad(img, tuple(b), args.pad)
            if crop is None or crop.size == 0:
                continue
            crop_path = data_dir / "ocr" / "images" / split / f"{name}_p{j}.jpg"
            ensure_dir(crop_path.parent)
            imwrite_unicode(crop_path, crop)
            rel = f"images/{split}/{crop_path.name}"
            new_rels.append(rel)
            if args.no_ocr:
                t = ""
                row = {
                    "idx": 0, "split": split, "page": 0, "pos_on_page": 0,
                    "priority": 1, "flags": "relabeled",
                    "rel_path": rel, "image": str(crop_path.relative_to(ROOT)),
                    "target": "", "norm_text": "", "label_len": 0,
                    "shape": "", "v_pred": "", "v_conf": "", "v_valid": "",
                    "c_pred": "", "c_conf": "", "c_valid": "",
                    "edit_v": 0, "edit_c": 0, "status": "", "corrected_text": "", "note": "",
                }
            else:
                q = crop_quality(crop)
                pl = pseudo_label(v, c, crop, q, 1.0, len(boxes) > 1,
                                  rec["source"].startswith("vid_"), extra_flag="relabeled")
                t = pl["target"]
                row = {
                    "idx": 0, "split": split, "page": 0, "pos_on_page": 0,
                    "priority": pl["priority"], "flags": pl["flags"],
                    "rel_path": rel, "image": str(crop_path.relative_to(ROOT)),
                    "target": t, "norm_text": pl["norm_text"],
                    "label_len": len(pl["norm_text"] or t), "shape": q["shape"],
                    "v_pred": pl["v_pred"], "v_conf": pl["v_conf"], "v_valid": pl["v_valid"],
                    "c_pred": pl["c_pred"], "c_conf": pl["c_conf"], "c_valid": pl["c_valid"],
                    "edit_v": pl["edit_v"], "edit_c": pl["edit_c"],
                    "status": "", "corrected_text": "", "note": "",
                }
                srcs.add(pl["pseudo_src"])
                all_flags.update(x for x in pl["flags"].split(";") if x)
            review_cache[split].append(row)
            label_cache[split].append(f"{rel}\t{t}")
            if t:
                targets.append(t)

        rec["n_boxes"] = str(len(boxes))
        rec["n_crops"] = str(len(new_rels))
        rec["crops"] = ";".join(new_rels)
        rec["targets"] = ";".join(targets)
        rec["pseudo_src"] = ";".join(sorted(srcs))
        rec["flags"] = ";".join(sorted(all_flags))
        rec["w"], rec["h"] = str(W), str(H)
        done.append({"name": name, "split": split, "boxes": len(boxes), "crops": len(new_rels)})
        log.info("[%d/%d] %s [%s]: %d box -> %d crop", idx, len(names), name, split, len(boxes), len(new_rels))

    if v is not None:
        v.unload()
    if c is not None:
        c.unload()

    # backup + ghi label/review
    for split in SPLITS:
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        shutil.copy2(p, label_backup / f"{split}_before_relabel_{stamp}.txt")
        p.write_text("\n".join(label_cache[split]) + ("\n" if label_cache[split] else ""), encoding="utf-8")
        rp = review_dir / f"ocr_review_{split}.csv"
        if fields_cache[split]:
            shutil.copy2(rp, review_backup / f"{split}_before_relabel_{stamp}.csv")
            write_review(rp, review_cache[split])

    # manifest
    man_path = data_dir / "manifest.csv"
    with open(man_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=man_fields)
        w.writeheader()
        w.writerows(man)

    # xoá row crop review cũ của các ảnh relabel rồi rebuild
    crop_dir = crop_review_dir
    if crop_dir.exists():
        names_set = {d["name"] for d in done}
        for split in SPLITS:
            p = crop_dir / f"crop_review_{split}.csv"
            if not p.exists():
                continue
            rows = read_csv(p)
            if not rows:
                continue
            fields = list(rows[0].keys())
            keep = [r for r in rows if Path(r["rel_path"]).name.rsplit("_p", 1)[0] not in names_set]
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(keep)
        subprocess.call([
            sys.executable, str(ROOT / "scripts" / "build_crop_review.py"),
            "--data-dir", str(data_dir),
            "--ocr-review-dir", str(review_dir),
            "--out", str(crop_review_dir),
        ], cwd=ROOT)

    # state
    state = load_state(state_path)
    for d in done:
        state[d["name"]] = label_sig(ROOT / manmap[d["name"]]["det_label"])
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    update_report(data_dir, review_dir, man)
    no_crop = [r for r in man if int(r["n_crops"]) == 0]
    if no_crop:
        with open(data_dir / "ocr_no_crop_after_relabel.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name", "split", "source", "image", "n_boxes", "det_label"])
            w.writeheader()
            for r in no_crop:
                w.writerow({k: r.get(k, "") for k in ["name", "split", "source", "image", "n_boxes", "det_label"]})
    (data_dir / "relabel_report.json").write_text(
        json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("XONG: %d ảnh / %d crop trong %.1fs", len(done), sum(d["crops"] for d in done), time.time() - t0)
    log.info("Review crop lại các ảnh vừa relabel (flag `relabeled`) trước khi review OCR.")


if __name__ == "__main__":
    main()
