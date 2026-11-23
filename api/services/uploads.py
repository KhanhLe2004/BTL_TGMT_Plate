"""Đọc/kiểm tra file upload an toàn (giới hạn size, pixel, zip bomb)."""
from __future__ import annotations

import io
import zipfile

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from api.config import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_ZIP_BYTES,
    MAX_ZIP_ENTRIES,
    MAX_ZIP_UNCOMPRESSED,
)

_IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def _read_limited(file: UploadFile, limit: int) -> bytes:
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File quá lớn (giới hạn {limit // (1024 * 1024)} MB)",
        )
    return data


def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không đọc được file ảnh (hỗ trợ jpg/png)")
    h, w = img.shape[:2]
    if h * w > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"Ảnh quá lớn ({w}×{h}); giới hạn {MAX_IMAGE_PIXELS:,} pixel",
        )
    return img


def read_image_upload(file: UploadFile) -> np.ndarray:
    """Đọc 1 ảnh upload, giới hạn dung lượng và số pixel."""
    return decode_image(_read_limited(file, MAX_IMAGE_BYTES))


def read_zip_upload(file: UploadFile) -> tuple[zipfile.ZipFile, list[zipfile.ZipInfo]]:
    """Đọc zip và trả các entry ảnh; chặn zip bomb/quá nhiều file."""
    data = _read_limited(file, MAX_ZIP_BYTES)
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="File không phải zip hợp lệ")

    infos = [
        info
        for info in zf.infolist()
        if not info.is_dir() and info.filename.lower().endswith(_IMAGE_EXTS)
    ]
    if len(infos) > MAX_ZIP_ENTRIES:
        raise HTTPException(
            status_code=413,
            detail=f"Zip có quá nhiều ảnh ({len(infos)}); giới hạn {MAX_ZIP_ENTRIES}",
        )
    total = sum(info.file_size for info in infos)
    if total > MAX_ZIP_UNCOMPRESSED:
        raise HTTPException(
            status_code=413,
            detail=f"Tổng dung lượng ảnh trong zip quá lớn ({total // (1024 * 1024)} MB)",
        )
    return zf, infos


def read_zip_image(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> np.ndarray:
    if info.file_size > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Ảnh trong zip quá lớn: {info.filename}")
    return decode_image(zf.read(info))
