"""Crop tay các ảnh data_add không detect được (chọn box bằng chuột).

Bước 1 - annotate:
    python scripts/manual_crop_add.py
    # hoặc chỉ vài ảnh:
    python scripts/manual_crop_add.py --names xe_3308,xe_3406

Điều khiển:
    - Kéo chuột trái để vẽ box quanh biển.
    - R : xoay 90° CW (box đã vẽ cũng xoay theo).
    - U : undo box cuối.
    - C : xoá hết box.
    - Enter / N : lưu & sang ảnh tiếp.
    - X : đánh dấu ảnh không có biển (no_plate).
    - Esc / Q : lưu ảnh hiện tại & thoát.
    - S : lưu JSON ngay (không sang ảnh).

Bước 2 - apply:
    python scripts/manual_crop_add.py --apply

Apply sẽ:
    - xoay ảnh full theo rotation đã chọn, ghi đè detection image;
    - ghi detection label YOLO;
    - crop + pseudo-label OCR, append labels + review CSV;
    - cập nhật manifest.csv, split_report.json, no_crop_images.csv.

File annotate: results/review_add/manual_boxes.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.ocr.crnn.model import CRNNModel  # noqa: E402
from src.ocr.vietocr.model import VietOCRModel  # noqa: E402
from src.utils.common import ensure_dir, imwrite_unicode  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

from recover_add_missing import (  # noqa: E402
    CSV_COLS,
    ROTATIONS,
    crop_quality,
    crop_with_pad,
    pseudo_label,
    read_csv,
    write_review,
)

log = get_logger(__name__)
WIN = "manual plate crop"
HELP = (
    "Enter/N next | R rotate90 | U undo | C clear | X no-plate | S save | Esc quit"
)


def rotate_boxes_cw(boxes: list[list[int]], W: int, H: int) -> list[list[int]]:
    """Xoay box 90° CW theo ảnh WxH."""
    out = []
    for x1, y1, x2, y2 in boxes:
        out.append([H - y2, x1, H - y1, x2])
    return out


class Annotator:
    def __init__(self, rec: dict, existing: dict | None, max_w: int, max_h: int) -> None:
        self.rec = rec
        self.name = rec["name"]
        self.base = cv2.imread(str(ROOT / rec["image"]))
        if self.base is None:
            raise FileNotFoundError(rec["image"])
        self.rotation = int(existing.get("rotation", 0)) if existing else 0
        self.boxes = [[int(v) for v in b] for b in (existing or {}).get("boxes", [])]
        self.status = (existing or {}).get("status", "")
        self.max_w, self.max_h = max_w, max_h
        self.img = self._rotated()
        self.scale = 1.0
        self.disp = self.img
        self.drawing = False
        self.start: tuple[int, int] | None = None
        self.cur: tuple[int, int] | None = None
        self.message = ""
        self.msg_until = 0.0

    def _rotated(self) -> np.ndarray:
        code = ROTATIONS.get(self.rotation)
        return self.base if code is None else cv2.rotate(self.base, code)

    def _resize(self) -> None:
        h, w = self.img.shape[:2]
        self.scale = min(self.max_w / w, self.max_h / h, 1.0)
        self.disp = cv2.resize(
            self.img, (max(1, int(w * self.scale)), max(1, int(h * self.scale))),
            interpolation=cv2.INTER_AREA,
        )

    def _flash(self, msg: str) -> None:
        self.message = msg
        self.msg_until = time.time() + 2.5

    def _to_orig(self, x: int, y: int) -> tuple[int, int]:
        h, w = self.img.shape[:2]
        ox = int(round(x / self.scale))
        oy = int(round(y / self.scale))
        return min(max(ox, 0), w - 1), min(max(oy, 0), h - 1)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.cur = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.cur = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            if self.start is None:
                return
            x1, y1 = self._to_orig(*self.start)
            x2, y2 = self._to_orig(x, y)
            self.start = None
            self.cur = None
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            h, w = self.img.shape[:2]
            min_area = 0.001 * w * h
            if x2 - x1 >= 20 and y2 - y1 >= 10 and (x2 - x1) * (y2 - y1) >= min_area:
                self.boxes.append([x1, y1, x2, y2])
            else:
                self._flash("Box qua nho / khong hop le (bo qua)")

    def render(self, idx: int, total: int) -> None:
        self._resize()
        canvas = self.disp.copy()
        for i, (x1, y1, x2, y2) in enumerate(self.boxes, 1):
            p1 = (int(x1 * self.scale), int(y1 * self.scale))
            p2 = (int(x2 * self.scale), int(y2 * self.scale))
            cv2.rectangle(canvas, p1, p2, (0, 220, 0), 2)
            cv2.putText(canvas, str(i), (p1[0] + 3, max(p1[1] + 16, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
        if self.drawing and self.start and self.cur:
            cv2.rectangle(canvas, self.start, self.cur, (0, 0, 255), 2)

        bar_h = 46
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], bar_h), (0, 0, 0), -1)
        line1 = f"{self.name}  {idx}/{total}  rot={self.rotation}  boxes={len(self.boxes)}"
        cv2.putText(canvas, line1, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, HELP, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    (200, 200, 200), 1, cv2.LINE_AA)
        if self.message and time.time() < self.msg_until:
            cv2.putText(canvas, self.message, (8, canvas.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow(WIN, canvas)

    def run(self, idx: int, total: int) -> tuple[dict | None, bool]:
        """Trả về (entry, quit). entry=None nếu không lưu ảnh hiện tại."""
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        while True:
            self.render(idx, total)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, ord("n"), ord("N")):
                if not self.boxes:
                    self._flash("Chua co box: ve box, hoac nhan X neu khong co bien")
                    continue
                cv2.destroyWindow(WIN)
                return self._entry("boxes"), False
            if key in (ord("x"), ord("X")):
                if self.boxes:
                    self._flash("Dang co box: U/C de xoa truoc khi danh dau no-plate")
                    continue
                cv2.destroyWindow(WIN)
                return self._entry("no_plate"), False
            if key in (ord("r"), ord("R")):
                old_h, old_w = self.img.shape[:2]
                self.boxes = rotate_boxes_cw(self.boxes, old_w, old_h)
                self.rotation = (self.rotation + 90) % 360
                self.img = self._rotated()
                self.start = None
                self.cur = None
                self.drawing = False
                self._flash("Xoay 90 CW")
                continue
            if key in (ord("u"), ord("U")):
                if self.boxes:
                    self.boxes.pop()
                    self._flash("Undo")
                continue
            if key in (ord("c"), ord("C")):
                self.boxes.clear()
                self._flash("Cleared")
                continue
            if key in (ord("s"), ord("S")):
                ent = self._entry("boxes" if self.boxes else self.status)
                if ent:
                    cv2.destroyWindow(WIN)
                    return ent, False
                continue
            if key in (27, ord("q"), ord("Q")):
                ent = self._entry("boxes") if self.boxes else None
                cv2.destroyWindow(WIN)
                return ent, True
        return None, True

    def _entry(self, status: str) -> dict:
        return {
            "name": self.name,
            "image": self.rec["image"],
            "split": self.rec["split"],
            "rotation": self.rotation,
            "boxes": [[int(v) for v in b] for b in self.boxes],
            "status": status,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }


def load_names(args, data_dir: Path) -> list[str]:
    if args.names:
        return [x.strip() for x in args.names.split(",") if x.strip()]
    p = data_dir / "no_crop_images.csv"
    if not p.exists():
        return []
    return [r["name"] for r in csv.DictReader(open(p, encoding="utf-8-sig"))]


def save_json(path: Path, data: dict) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def annotate(args) -> None:
    data_dir = ROOT / args.data_dir
    json_path = ROOT / args.boxes_json
    man = {r["name"]: r for r in csv.DictReader(
        open(data_dir / "manifest.csv", encoding="utf-8-sig"))}
    names = load_names(args, data_dir)
    if not names:
        print("Không có ảnh no-crop để annotate.")
        return
    data = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    if args.redo:
        for n in names:
            data.pop(n, None)
    pending = [
        n for n in names
        if n not in data or data[n].get("status") not in ("boxes", "no_plate")
    ]
    if not pending:
        print("Tất cả ảnh đã annotate. Dùng --redo để làm lại.")
        print(f"JSON: {json_path}")
        return
    print(f"Ảnh cần annotate: {len(pending)} / {len(names)}")
    print("Điều khiển:", HELP)
    quit_all = False
    for i, name in enumerate(pending, 1):
        if name not in man:
            print("Bỏ qua (không có trong manifest):", name)
            continue
        try:
            ann = Annotator(man[name], data.get(name), args.max_width, args.max_height)
        except Exception as e:
            print("Lỗi mở ảnh", name, e)
            continue
        entry, quit_now = ann.run(i, len(pending))
        if entry:
            data[name] = entry
            save_json(json_path, data)
            print(f"  saved {name}: {entry['status']} rot={entry['rotation']} boxes={len(entry['boxes'])}")
        if quit_now:
            quit_all = True
            break
    save_json(json_path, data)
    print(f"\nJSON: {json_path}")
    if quit_all:
        print("Đã thoát giữa chừng; chạy lại để annotate tiếp.")
    else:
        print("Annotate xong. Apply bằng:")
        print("  python scripts/manual_crop_add.py --apply")


def apply_boxes(args) -> None:
    data_dir = ROOT / args.data_dir
    review_dir = ROOT / args.review_dir
    json_path = ROOT / args.boxes_json
    if not json_path.exists():
        print("Chưa có", json_path)
        return
    manual = json.loads(json_path.read_text(encoding="utf-8"))
    items = {k: v for k, v in manual.items() if v.get("status") == "boxes" and v.get("boxes")}
    no_plate_names = {k for k, v in manual.items() if v.get("status") == "no_plate"}
    if not items and not no_plate_names:
        print("Không có box/no_plate nào để apply.")
        return

    log_file = data_dir / "manual_crop.log"
    global log
    log = setup_logger("manual_crop_add", log_file=log_file)

    man_path = data_dir / "manifest.csv"
    with open(man_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        man_fields = list(reader.fieldnames or [])
        man_rows = list(reader)
    man = {r["name"]: r for r in man_rows}

    label_cache: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        p = data_dir / "ocr" / "labels" / f"{split}.txt"
        label_cache[split] = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    review_cache = {
        split: read_csv(review_dir / f"ocr_review_{split}.csv")
        for split in ("train", "val", "test")
    }

    v = c = None
    if items:
        v = VietOCRModel()
        v.load()
        c = CRNNModel()
        c.load()

    done = []
    t0 = time.time()
    for i, (name, ent) in enumerate(items.items(), 1):
        rec = man.get(name)
        if not rec:
            log.warning("Không có %s trong manifest — bỏ qua", name)
            continue
        if int(rec["n_crops"]) > 0 and not args.force:
            log.warning("%s đã có %s crop — bỏ qua (dùng --force nếu muốn thêm)",
                        name, rec["n_crops"])
            continue
        split = rec["split"]
        img_path = ROOT / rec["image"]
        base = cv2.imread(str(img_path))
        if base is None:
            log.warning("Không đọc được %s", img_path)
            continue
        rot = int(ent.get("rotation", 0)) % 360
        code = ROTATIONS.get(rot)
        img = base if code is None else cv2.rotate(base, code)
        H, W = img.shape[:2]
        boxes = []
        for x1, y1, x2, y2 in ent.get("boxes", []):
            x1, x2 = sorted((max(0, int(x1)), min(W, int(x2))))
            y1, y2 = sorted((max(0, int(y1)), min(H, int(y2))))
            if x2 - x1 >= 20 and y2 - y1 >= 10:
                boxes.append([x1, y1, x2, y2])
        if not boxes:
            log.warning("%s: không có box hợp lệ", name)
            continue

        imwrite_unicode(img_path, img)
        with open(data_dir / "detection" / "labels" / split / f"{name}.txt", "w", encoding="utf-8") as f:
            for x1, y1, x2, y2 in boxes:
                f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                        f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")

        existing = [c for c in rec["crops"].split(";") if c]
        existing_idxs = set()
        for c in existing:
            m = re.search(rf"{re.escape(name)}_p(\d+)\.jpg$", c)
            if m:
                existing_idxs.add(int(m.group(1)))
        next_idx = max(existing_idxs, default=-1) + 1

        new_crops = []
        targets = []
        srcs = set()
        all_flags = set()
        for b in boxes:
            crop = crop_with_pad(img, tuple(b), args.pad)
            if crop is None or crop.size == 0:
                continue
            crop_path = data_dir / "ocr" / "images" / split / f"{name}_p{next_idx}.jpg"
            ensure_dir(crop_path.parent)
            imwrite_unicode(crop_path, crop)
            q = crop_quality(crop)
            pl = pseudo_label(v, c, crop, q, 1.0, len(boxes) > 1,
                              rec["source"].startswith("vid_"), extra_flag="manual")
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
            new_crops.append(rel)
            if pl["target"]:
                targets.append(pl["target"])
            srcs.add(pl["pseudo_src"])
            all_flags.update(x for x in pl["flags"].split(";") if x)
            next_idx += 1
            log.info("%s: crop p%d box=%s target=%r conf=%.3f/%.3f",
                     name, next_idx - 1, b, pl["target"], pl["v_conf"], pl["c_conf"])

        if not new_crops:
            continue
        rec["n_boxes"] = str(len(boxes))
        rec["n_crops"] = str(len(existing) + len(new_crops))
        rec["crops"] = ";".join(existing + new_crops)
        rec["targets"] = ";".join([x for x in rec["targets"].split(";") if x] + targets)
        rec["pseudo_src"] = ";".join(
            x for x in sorted(set(rec["pseudo_src"].split(";")) | srcs) if x
        )
        rec["flags"] = ";".join(
            x for x in sorted(set(rec["flags"].split(";")) | all_flags) if x
        )
        rec["w"], rec["h"] = str(W), str(H)
        done.append({"name": name, "split": split, "rotation": rot,
                     "boxes": len(boxes), "crops": len(new_crops), "targets": targets})
        log.info("[%d/%d] %s: %d box / %d crop", i, len(items), name, len(boxes), len(new_crops))

    if v is not None:
        v.unload()
    if c is not None:
        c.unload()
    if not done and not no_plate_names:
        log.info("Không có gì được apply.")
        return

    for split, lines in label_cache.items():
        (data_dir / "ocr" / "labels" / f"{split}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        write_review(review_dir / f"ocr_review_{split}.csv", review_cache[split])

    with open(man_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=man_fields)
        w.writeheader()
        w.writerows(man_rows)

    # no_crop / no_plate
    no_crop_path = data_dir / "no_crop_images.csv"
    no_crop = list(csv.DictReader(open(no_crop_path, encoding="utf-8-sig"))) if no_crop_path.exists() else []
    done_names = {d["name"] for d in done}
    remaining = [r for r in no_crop if r["name"] not in done_names | no_plate_names]
    if no_crop:
        with open(no_crop_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(no_crop[0].keys()))
            w.writeheader()
            w.writerows(remaining)
    confirmed = [r for r in no_crop if r["name"] in no_plate_names]
    if confirmed:
        with open(data_dir / "no_plate_confirmed.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(confirmed[0].keys()))
            w.writeheader()
            w.writerows(confirmed)

    # report
    report_path = data_dir / "split_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        recs = [r for r in man_rows if r["split"] == split]
        report["counts"][split] = {
            "images": len(recs),
            "crops": sum(len([x for x in r["crops"].split(";") if x]) for r in recs),
        }
        rows = review_cache[split]
        report["priority"][split] = dict(Counter(int(r["priority"]) for r in rows))
        flags = Counter()
        for r in rows:
            for x in (r.get("flags") or "").split(";"):
                if x:
                    flags[x] += 1
        report["flags"][split] = dict(flags)
    report["crop_total"] = sum(len([x for x in r["crops"].split(";") if x]) for r in man_rows)
    report["no_plate_images"] = sum(1 for r in man_rows if int(r["n_crops"]) == 0)
    report["manual"] = {
        "images": len(done),
        "crops": sum(d["crops"] for d in done),
        "no_plate": len(no_plate_names),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (data_dir / "manual_apply_report.json").write_text(
        json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("XONG: %d ảnh / %d crop trong %.1fs",
             len(done), sum(d["crops"] for d in done), time.time() - t0)
    log.info("Review các crop mới (flag 'manual') rồi apply_review_add như bình thường.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--boxes-json", default="results/review_add/manual_boxes.json")
    ap.add_argument("--names", default="", help="comma-separated; mặc định đọc no_crop_images.csv")
    ap.add_argument("--redo", action="store_true", help="annotate lại các ảnh đã có trong JSON")
    ap.add_argument("--apply", action="store_true", help="apply JSON -> dataset")
    ap.add_argument("--force", action="store_true", help="cho phép ảnh đã có crop")
    ap.add_argument("--max-width", type=int, default=1400)
    ap.add_argument("--max-height", type=int, default=900)
    ap.add_argument("--pad", type=float, default=0.03)
    args = ap.parse_args()
    if args.apply:
        apply_boxes(args)
    else:
        annotate(args)


if __name__ == "__main__":
    main()
