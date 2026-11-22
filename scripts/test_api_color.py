"""Test API predict (pure urllib multipart) + kiểm tra trường màu biển."""
import json
import mimetypes
import urllib.request
import uuid
from pathlib import Path

img_path = sorted(Path("D:/TGMT/Code/BTL_Plate/dataset/detection_dataset/images/test").glob("*.jpg"))[0]
url = "http://127.0.0.1:8000/api/predict"

boundary = uuid.uuid4().hex
parts = []


def add_field(name: str, value: str) -> None:
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())


def add_file(name: str, path: Path) -> None:
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{path.name}\"\r\n"
        f"Content-Type: {ctype}\r\n\r\n".encode()
    )
    parts.append(path.read_bytes())
    parts.append(b"\r\n")


add_field("detector", "yolov11s")
add_field("ocr", "vietocr")
add_file("file", img_path)
parts.append(f"--{boundary}--\r\n".encode())
body = b"".join(parts)

req = urllib.request.Request(
    url, data=body, method="POST",
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
)
with urllib.request.urlopen(req, timeout=180) as r:
    d = json.loads(r.read().decode("utf-8"))

print("OK |", d.get("total_time_ms"), "ms")
for p in d.get("plates", []):
    print(
        f"  {p['plate_text']:14} | {p['plate_type']:8} | "
        f"màu: {p.get('plate_color')} ({p.get('plate_color_label')}) | "
        f"note: {p.get('plate_color_note') or '—'}"
    )
