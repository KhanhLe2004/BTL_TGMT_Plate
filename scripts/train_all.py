"""Train tuần tự 6 mô hình của báo cáo (tránh OOM bằng cách chạy từng mô hình).

Thứ tự: OCR trước (nhanh), sau đó detector.
Chạy:  python scripts/train_all.py [--skip yolov8n,yolov11s,...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "train_logs" / "retrain_all_20261127"
STATUS = LOG_DIR / "status.json"

STEPS = [
    ("crnn", ["training/train_ocr_crnn.py", "--config", "configs/ocr/crnn_baseline.yaml"]),
    ("vietocr", ["training/train_ocr_vietocr.py"]),
    ("parseq", ["training/train_ocr_parseq.py"]),
    ("yolov8n_scratch", ["training/train_detection.py", "--model", "yolov8n_scratch"]),
    ("yolov8n", ["training/train_detection.py", "--model", "yolov8n"]),
    ("yolov11s", ["training/train_detection.py", "--model", "yolov11s"]),
]


def save(status: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATUS, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", default="", help="tên mô hình cần bỏ qua, phân cách bằng dấu phẩy")
    args = parser.parse_args()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    status = {"started": datetime.now().isoformat(timespec="seconds"), "steps": []}
    save(status)

    for name, cmd in STEPS:
        if name in skip:
            print(f"\nBỏ qua {name}")
            continue
        print(f"\n{'=' * 60}\nTrain {name}\n{'=' * 60}", flush=True)
        t0 = time.time()
        try:
            subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
            returncode = 0
        except subprocess.CalledProcessError as e:
            returncode = e.returncode
            status["steps"].append(
                {"step": name, "returncode": returncode, "seconds": round(time.time() - t0, 1)}
            )
            save(status)
            raise
        status["steps"].append(
            {"step": name, "returncode": returncode, "seconds": round(time.time() - t0, 1)}
        )
        save(status)
        print(f"\nXONG {name}", flush=True)

    status["finished"] = datetime.now().isoformat(timespec="seconds")
    save(status)
    print("\nHoàn tất 6 mô hình.", flush=True)


if __name__ == "__main__":
    main()
