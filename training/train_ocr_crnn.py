"""Điểm vào train 2 mô hình OCR fine-tune.

Chạy:
    python training/train_ocr_crnn.py       # CRNN (tự build)
    python training/train_ocr_vietocr.py    # VietOCR (fine-tune pretrained)
    # PaddleOCR: baseline zero-shot — KHÔNG cần train
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from src.ocr.crnn.train import main as crnn_main

    crnn_main()


if __name__ == "__main__":
    main()
