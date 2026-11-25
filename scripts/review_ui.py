"""Giao diện review OCR data (FastAPI + HTML/JS, không cần Node/React).

Chạy:
    python scripts/review_ui.py
    # hoặc: uvicorn scripts.review_ui:app --host 127.0.0.1 --port 8501

Mở: http://127.0.0.1:8501

Chức năng:
  - Duyệt crop theo split/priority/status/flag/search.
  - Xem GT + dự đoán VietOCR/CRNN + confidence + flags + metadata.
  - Lưu status KEEP/CORRECT/REJECT/UNSURE + corrected_text + note vào CSV review.
  - Không sửa label gốc; label chỉ đổi khi chạy scripts/apply_ocr_corrections.py.
"""
from __future__ import annotations

import csv
import os
import sys
import threading
from pathlib import Path
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ocr.postprocess import normalize_raw  # noqa: E402
from src.utils.common import load_yaml  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)
CHARSET = set(
    load_yaml(ROOT / "configs" / "ocr" / "vietocr.yaml").get(
        "vocab", "0123456789ABCDEFGHKLMNPRSTUVXYZĐ"
    )
)
SPLITS = ("test", "val", "train")
STATUSES = ("KEEP", "CORRECT", "REJECT", "UNSURE")
REVIEW_DIR = Path(os.environ.get("OCR_REVIEW_DIR", ROOT / "results" / "review")).resolve()
HTML_PATH = Path(__file__).with_name("review_ui.html")

app = FastAPI(title="OCR Review UI")
LOCK = threading.Lock()


def _csv_path(split: str) -> Path:
    if split not in SPLITS:
        raise HTTPException(status_code=400, detail=f"split không hợp lệ: {split}")
    path = REVIEW_DIR / f"ocr_review_{split}.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Chưa có {path.name}. Chạy scripts/audit_ocr_data.py --split {split} trước.",
        )
    return path


def _load(split: str) -> tuple[list[dict], list[str]]:
    path = _csv_path(split)
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    return rows, fields


def _write(split: str, rows: list[dict], fields: list[str]) -> None:
    path = _csv_path(split)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not HTML_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Thiếu {HTML_PATH}")
    return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/items")
def items(split: str = "test") -> dict:
    rows, _ = _load(split)
    return {"split": split, "count": len(rows), "items": rows}


@app.get("/image")
def image(path: str) -> FileResponse:
    p = Path(unquote(path))
    if not p.is_absolute():
        p = ROOT / p
    try:
        p = p.resolve()
    except Exception:
        raise HTTPException(status_code=400, detail="Đường dẫn không hợp lệ")
    if not p.is_relative_to(ROOT):
        raise HTTPException(status_code=403, detail="Chỉ serve file trong project")
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="Không thấy ảnh")
    return FileResponse(p)


class UpdatePayload(BaseModel):
    split: str
    rel_path: str
    status: str
    corrected_text: str = ""
    note: str = ""


@app.post("/api/update")
def update(payload: UpdatePayload) -> dict:
    split = payload.split.strip()
    status = payload.status.strip().upper()
    if split not in SPLITS:
        raise HTTPException(status_code=400, detail=f"split không hợp lệ: {split}")
    if status not in STATUSES:
        raise HTTPException(status_code=400, detail=f"status không hợp lệ: {status}")
    corrected = payload.corrected_text.strip()
    if status == "CORRECT" and not corrected:
        raise HTTPException(status_code=400, detail="CORRECT cần corrected_text")

    warnings: list[str] = []
    if corrected:
        norm = normalize_raw(corrected)
        bad = sorted(set(norm) - CHARSET)
        if not norm:
            warnings.append("corrected_text rỗng sau normalize")
        if bad:
            warnings.append(f"ký tự ngoài charset: {bad}")
        if len(norm) < 5 or len(norm) > 10:
            warnings.append(f"độ dài bất thường: {len(norm)}")
        if norm != corrected:
            warnings.append(f"sẽ normalize thành: {norm}")

    with LOCK:
        rows, fields = _load(split)
        found = None
        for row in rows:
            if row.get("rel_path") == payload.rel_path:
                row["status"] = status
                row["corrected_text"] = corrected
                row["note"] = payload.note.strip()
                found = row
                break
        if found is None:
            raise HTTPException(status_code=404, detail=f"Không thấy rel_path={payload.rel_path}")
        _write(split, rows, fields)

    log.info(
        "[%s] %s -> %s | corrected=%r | note=%r",
        split, payload.rel_path, status, corrected, payload.note.strip(),
    )
    return {"ok": True, "item": found, "warnings": warnings}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("OCR_REVIEW_PORT", "8501"))
    uvicorn.run(app, host="127.0.0.1", port=port)
