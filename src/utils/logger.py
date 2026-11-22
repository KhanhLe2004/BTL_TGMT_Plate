"""Cấu hình logging cho toàn dự án."""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logger(name: str, log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Tạo logger ghi ra console và (tuỳ chọn) file.

    Args:
        name: tên logger (thường là __name__ của module)
        log_file: đường dẫn file log; None = chỉ ghi console
    """
    logger = logging.getLogger(name)
    if logger.handlers:  # tránh tạo trùng handler khi gọi nhiều lần
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Lấy logger đã tồn tại hoặc tạo mới (chỉ console)."""
    return setup_logger(name)
