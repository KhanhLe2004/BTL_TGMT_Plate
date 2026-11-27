"""Chạy đánh giá 6 mô hình, benchmark và tạo hình báo cáo.

Thứ tự:
  1. eval_detection  -> results/evaluation/detection/detection_metrics.json
  2. eval_ocr        -> results/evaluation/ocr/ocr_metrics.json + per_sample_*
  3. benchmark       -> results/evaluation/benchmark/benchmark.json
  4. make_figures    -> docs/baocao/hinh/f4x, f5x

Chạy:  python scripts/run_evaluation.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "evaluation" / "_run_20261127"
STATUS = LOG_DIR / "status.json"

STEPS = [
    ("eval_detection", ["-m", "src.evaluate.eval_detection"]),
    ("eval_ocr", ["-m", "src.evaluate.eval_ocr"]),
    ("benchmark", ["-m", "src.evaluate.benchmark"]),
    ("figures", ["docs/baocao/make_figures.py"]),
]


def save(status: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATUS, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def main() -> None:
    status = {"started": datetime.now().isoformat(timespec="seconds"), "steps": []}
    save(status)
    for name, args in STEPS:
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}", flush=True)
        log_path = LOG_DIR / f"{name}.log"
        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.run([sys.executable, *args], cwd=ROOT, stdout=log,
                                  stderr=subprocess.STDOUT)
        status["steps"].append(
            {"step": name, "returncode": proc.returncode,
             "seconds": round(time.time() - t0, 1), "log": str(log_path)}
        )
        save(status)
        if proc.returncode != 0:
            print(f"LỖI ở {name}, xem {log_path}", flush=True)
            raise SystemExit(proc.returncode)
        print(f"XONG {name} sau {status['steps'][-1]['seconds']} giây", flush=True)
    status["finished"] = datetime.now().isoformat(timespec="seconds")
    save(status)
    print("\nHoàn tất đánh giá và tạo hình.", flush=True)


if __name__ == "__main__":
    main()
