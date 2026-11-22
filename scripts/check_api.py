"""Kiểm tra nhanh API import."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api.main

print("API OK — routes:", len(api.main.app.routes))
