"""Chẩn đoán chỉ số màu trên ảnh đêm (ảnh 4) + biển xanh synthetic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.utils.common import imread_unicode


def diag(img: np.ndarray, label: str):
    h, w = img.shape[:2]
    mx, my = int(w * 0.12), int(h * 0.12)
    img = img[my : h - my, mx : w - mx]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val, hue = hsv[..., 1], hsv[..., 2], hsv[..., 0]
    bg = val > 70

    colored = bg & (sat >= 60)
    frac_col = colored.mean() / max(bg.mean(), 1e-6)
    h_col, s_col = hue[colored], sat[colored]
    n_col = max(int(colored.sum()), 1)
    masks = {
        "yellow": (h_col >= 15) & (h_col <= 38),
        "blue": (h_col >= 90) & (h_col <= 135),
        "red": (h_col <= 10) | (h_col >= 160),
    }
    print(f"\n{label}")
    print(f"  bg_frac={bg.mean():.2f} colored/bg={frac_col:.2f} S_med_colored={np.median(s_col) if n_col else 0:.0f}")
    for k, m in masks.items():
        print(f"  {k}: {m.sum()/n_col*100:.0f}% | S_med={np.median(s_col[m]) if m.any() else 0:.0f}")
    v_bg = val[bg]
    bright = bg & (val >= np.percentile(v_bg, 92))
    print(f"  bright pixels: N={int(bright.sum())} | S_med={np.median(sat[bright]) if bright.any() else -1:.0f}")


img4 = imread_unicode("results/web/b16d3a8d5cf7_plate0.jpg")
diag(img4, "Ảnh 4 (ô tô đêm, biển TRẮNG)")

# biển xanh synthetic: nền xanh đậm + chữ trắng
blue = np.full((80, 200, 3), (160, 90, 40), dtype=np.uint8)
for i in range(9):
    x = 22 + i * 18
    cv2.rectangle(blue, (x, 25), (x + 9, 55), (250, 250, 250), -1)
diag(blue, "Synthetic biển xanh (chữ trắng)")

img3 = imread_unicode("results/web/96e036c38b32_plate0.jpg")
diag(img3, "Ảnh 3 (biển VÀNG)")
