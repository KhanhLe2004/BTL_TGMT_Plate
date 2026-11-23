"""SQLite — lưu lịch sử dự đoán."""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from datetime import datetime

from .config import DB_PATH, PROJECT_ROOT

_lock = threading.Lock()
_LEGACY_DB_PATH = PROJECT_ROOT / "results" / "history.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Migration một lần: chuyển history.db khỏi results/ để không bị mount tĩnh.
    if not DB_PATH.exists() and _LEGACY_DB_PATH.exists():
        shutil.copy2(_LEGACY_DB_PATH, DB_PATH)
    with _lock:
        conn = get_conn()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        detector TEXT NOT NULL,
                        ocr TEXT NOT NULL,
                        plates_json TEXT NOT NULL,
                        total_time_ms REAL NOT NULL,
                        annotated_image TEXT NOT NULL
                    )
                    """
                )
        finally:
            conn.close()


def insert_prediction(
    filename: str,
    detector: str,
    ocr: str,
    plates: list[dict],
    total_time_ms: float,
    annotated_image: str,
) -> int:
    with _lock:
        conn = get_conn()
        try:
            with conn:
                cur = conn.execute(
                    "INSERT INTO predictions (timestamp, filename, detector, ocr, plates_json, total_time_ms, annotated_image) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        filename,
                        detector,
                        ocr,
                        json.dumps(plates, ensure_ascii=False),
                        total_time_ms,
                        annotated_image,
                    ),
                )
                return int(cur.lastrowid)
        finally:
            conn.close()


def list_predictions(
    limit: int = 100,
    offset: int = 0,
    detector: str | None = None,
    ocr: str | None = None,
) -> list[dict]:
    query = "SELECT * FROM predictions"
    conds, params = [], []
    if detector:
        conds.append("detector = ?")
        params.append(detector)
    if ocr:
        conds.append("ocr = ?")
        params.append(ocr)
    if conds:
        query += " WHERE " + " AND ".join(conds)
    query += " ORDER BY id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    with _lock:
        conn = get_conn()
        try:
            rows = conn.execute(query, params).fetchall()
        finally:
            conn.close()
    return [dict(r) for r in rows]


def delete_prediction(pid: int) -> bool:
    with _lock:
        conn = get_conn()
        try:
            with conn:
                cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pid,))
                return cur.rowcount > 0
        finally:
            conn.close()
