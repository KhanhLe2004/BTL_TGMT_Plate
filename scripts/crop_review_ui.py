"""Web UI review crop trước OCR (GOOD/BAD/UNSURE).

Chạy:
    $env:CROP_REVIEW_DIR="results/review_crop"
    $env:CROP_REVIEW_PORT="8503"
    python scripts/crop_review_ui.py

Mở: http://127.0.0.1:8503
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

from src.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)
SPLITS = ("test", "val", "train")
STATUSES = {"", "GOOD", "BAD", "UNSURE"}
REVIEW_DIR = Path(os.environ.get("CROP_REVIEW_DIR", ROOT / "results" / "review_crop")).resolve()
HTML_PATH = Path(__file__).with_name("crop_review_ui.html")

app = FastAPI(title="Crop Review UI")
LOCK = threading.Lock()

FIELDS = [
    "idx", "split", "priority", "crop_status", "flags", "rel_path", "image",
    "name", "target", "v_conf", "c_conf", "shape",
    "crop_w", "crop_h", "crop_area_frac", "parent_boxes", "note",
]


def _csv_path(split: str) -> Path:
    if split not in SPLITS:
        raise HTTPException(status_code=400, detail=f"split không hợp lệ: {split}")
    path = REVIEW_DIR / f"crop_review_{split}.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Chưa có {path.name}. Chạy scripts/build_crop_review.py")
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
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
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
    crop_status: str
    note: str = ""


@app.post("/api/update")
def update(payload: UpdatePayload) -> dict:
    split = payload.split.strip()
    status = (payload.crop_status or "").strip().upper()
    if status not in STATUSES:
        raise HTTPException(status_code=400, detail=f"crop_status không hợp lệ: {status}")
    with LOCK:
        rows, fields = _load(split)
        for r in rows:
            if r.get("rel_path") == payload.rel_path:
                r["crop_status"] = status
                r["note"] = payload.note.strip()
                _write(split, rows, fields)
                log.info("[%s] %s -> %s", split, payload.rel_path, status or "BLANK")
                return {"ok": True, "item": r}
    raise HTTPException(status_code=404, detail=f"Không thấy rel_path={payload.rel_path}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("CROP_REVIEW_PORT", "8503"))
    uvicorn.run(app, host="127.0.0.1", port=port)
