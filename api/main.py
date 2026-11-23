"""Ứng dụng FastAPI chính — nhận diện biển số xe Việt Nam.

Chạy:  uvicorn api.main:app --reload --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.config import RESULTS_DIR, WEB_OUTPUT_DIR
from api.database import init_db
from api.routers import batch, compare, history, models, predict, samples


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    WEB_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Nhận diện biển số xe Việt Nam — API",
    description="Phát hiện + đọc biển số xe (ô tô, xe máy, xe máy điện) với 3 detector × 3 OCR",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS cho frontend Vite (localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(models.router)
app.include_router(predict.router)
app.include_router(compare.router)
app.include_router(batch.router)
app.include_router(history.router)
app.include_router(samples.router)


@app.get("/")
def root() -> dict:
    return {
        "name": "Nhận diện biển số xe Việt Nam",
        "docs": "/docs",
        "endpoints": ["/api/models", "/api/predict", "/api/compare", "/api/batch", "/api/history"],
    }


# Serve ảnh kết quả + biểu đồ đánh giá cho frontend.
# Tạo thư mục trước khi mount để app vẫn start được trên clone mới (results/ gitignored).
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
