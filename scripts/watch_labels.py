"""Watcher: tự phát hiện label YOLO thay đổi và tự cắt lại crop.

Chạy nền:
    python scripts/watch_labels.py
hoặc double-click watch_labels.bat.

Luồng:
  LabelImg autosave .txt
    -> watcher thấy mtime/size đổi
    -> đợi `--debounce` giây cho ổn định
    -> chạy recrop_from_labels.py --names-file ...
    -> crop/label/review/manifest/report tự cập nhật.

Không tự apply crop review; bạn vẫn review GOOD/BAD/UNSURE ở cổng 8503.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
SPLITS = ("train", "val", "test")
LOCK_STALE = 900  # giây


def read_csv(path: Path) -> list[dict]:
    import csv

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sig(path: Path) -> str:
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


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dataset/data_add_processed")
    ap.add_argument("--review-dir", default="results/review_add")
    ap.add_argument("--crop-review-dir", default="results/review_crop")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--debounce", type=float, default=8.0)
    ap.add_argument("--once", action="store_true", help="xử lý thay đổi hiện tại rồi thoát")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-ocr", action="store_true")
    args = ap.parse_args()
    if args.once:
        args.debounce = 0.0

    data_dir = ROOT / args.data_dir
    review_dir = ROOT / args.review_dir
    crop_review_dir = ROOT / args.crop_review_dir
    log_file = data_dir / "watch_labels.log"
    global log
    log = setup_logger("watch_labels", log_file=log_file)

    man = read_csv(data_dir / "manifest.csv")
    targets = {r["name"]: ROOT / r["det_label"] for r in man}
    state_path = data_dir / "labeling_state.json"
    state = load_state(state_path)
    if not state:
        state = {n: sig(p) for n, p in targets.items()}
        save_state(state_path, state)
        log.info("Tạo baseline %s cho %d ảnh", state_path, len(state))

    lock = data_dir / ".watch_labels.lock"
    now = time.time()
    if lock.exists():
        try:
            age = now - lock.stat().st_mtime
        except OSError:
            age = LOCK_STALE + 1
        if age < LOCK_STALE:
            log.error("Watcher khác đang chạy (lock %s, %.0fs trước). Thoát.", lock, age)
            return
    lock.write_text(str(os.getpid()), encoding="utf-8")
    log.info("Watch %d label | interval=%.1fs debounce=%.1fs | log=%s",
             len(targets), args.interval, args.debounce, log_file)

    pending: dict[str, tuple[str, float]] = {}
    next_retry = 0.0
    try:
        while True:
            now = time.time()
            current = {n: sig(p) for n, p in targets.items()}
            for name, s in current.items():
                if s != state.get(name, ""):
                    if name not in pending or pending[name][0] != s:
                        pending[name] = (s, now)
                        log.info("changed: %s", name)
                elif name in pending:
                    pending.pop(name, None)
                    log.info("reverted/saved baseline: %s", name)

            ready = (
                bool(pending)
                and now - max(ts for _, ts in pending.values()) >= args.debounce
                and now >= next_retry
            )
            if ready:
                names = sorted(pending)
                log.info("recrop %d ảnh: %s", len(names), ", ".join(names[:10]))
                if args.dry_run:
                    log.info("DRY-RUN — không chạy recrop.")
                    if args.once:
                        break
                    pending.clear()
                else:
                    nf = data_dir / ".pending_relabel.txt"
                    nf.write_text("\n".join(names) + "\n", encoding="utf-8")
                    cmd = [
                        sys.executable, str(ROOT / "scripts" / "recrop_from_labels.py"),
                        "--names-file", str(nf),
                        "--data-dir", str(data_dir),
                        "--review-dir", str(review_dir),
                        "--crop-review-dir", str(crop_review_dir),
                    ]
                    if args.no_ocr:
                        cmd.append("--no-ocr")
                    code = subprocess.call(cmd, cwd=ROOT)
                    try:
                        nf.unlink()
                    except OSError:
                        pass
                    if code == 0:
                        state = load_state(state_path)
                        for n in names:
                            state[n] = current.get(n, "")
                        save_state(state_path, state)
                        pending.clear()
                        log.info("recrop xong %d ảnh", len(names))
                    else:
                        next_retry = now + 30
                        log.error("recrop lỗi exit=%d — thử lại sau 30s", code)

            try:
                lock.touch()
            except OSError:
                pass
            if args.once:
                if not pending or next_retry > time.time():
                    break
            time.sleep(max(0.2, args.interval))
    finally:
        try:
            lock.unlink()
        except OSError:
            pass
        log.info("Watcher dừng.")


if __name__ == "__main__":
    main()
