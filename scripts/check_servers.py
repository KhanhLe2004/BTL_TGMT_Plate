"""Kiểm tra Vite dev server + API đang chạy."""
import json
import urllib.request

for name, url in [
    ("Vite (5173)", "http://localhost:5173"),
    ("API (8000)", "http://127.0.0.1:8000/api/models"),
]:
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            body = r.read().decode("utf-8", errors="replace")
            extra = ""
            if "api/models" in url:
                data = json.loads(body)
                extra = f" | {len(data['detectors'])} detectors, {len(data['ocr'])} OCR"
            print(f"{name}: HTTP {r.status} OK{extra}")
    except Exception as e:
        print(f"{name}: FAIL — {e}")
