"""GET /api/samples — liệt kê ảnh mẫu đánh giá (pipeline, success/error cases)."""
from __future__ import annotations

from fastapi import APIRouter

from api.config import RESULTS_DIR

router = APIRouter(tags=["samples"])


def _list_files(rel: str, exts: tuple = (".png", ".jpg")) -> list[str]:
    folder = RESULTS_DIR / rel
    if not folder.exists():
        return []
    # Bỏ file 0-byte / file tạm (có thể do lock khi ghi)
    return sorted(
        f"/results/{rel}/{f.name}"
        for f in folder.iterdir()
        if f.suffix.lower() in exts and f.is_file() and f.stat().st_size > 1024
    )


@router.get("/api/samples")
def list_samples() -> dict:
    return {
        "pipeline": _list_files("pipeline"),
        "success_cases": _list_files("samples/success_cases"),
        "error_cases": _list_files("samples/error_cases"),
        "evaluation": {
            "detection": _list_files("evaluation/detection"),
            "ocr": _list_files("evaluation/ocr"),
            "benchmark": _list_files("evaluation/benchmark"),
        },
    }
