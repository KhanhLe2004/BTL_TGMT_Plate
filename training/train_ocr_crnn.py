"""Điểm vào train CRNN (baseline hoặc transfer).

Chạy:
    python training/train_ocr_crnn.py --config configs/ocr/crnn_baseline.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRNN")
    parser.add_argument("--config", default=None, help="đường dẫn config YAML (mặc định configs/ocr/crnn.yaml)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from src.ocr.crnn.train import main as crnn_main

    if args.config:
        crnn_main(resume=args.resume, config_path=Path(args.config))
    else:
        crnn_main(resume=args.resume)


if __name__ == "__main__":
    main()
