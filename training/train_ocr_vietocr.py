"""Điểm vào train VietOCR (fine-tune từ pretrained tiếng Việt).

Chạy:
    python training/train_ocr_vietocr.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from src.ocr.vietocr.train import main as vietocr_main

    vietocr_main()


if __name__ == "__main__":
    main()
