"""Entry point fine-tune PARSeq.

    python training/train_ocr_parseq.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from src.ocr.parseq.train import main as parseq_main

    parseq_main()


if __name__ == "__main__":
    main()
