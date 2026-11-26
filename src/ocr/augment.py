"""Augmentation cho crop biển số (BGR ndarray) — dùng chung CRNN / VietOCR.

Mục tiêu: mô phỏng điều kiện thực tế của crop từ detector (nghiêng, lệch,
mờ, nhiễu, nén JPEG, nền thay đổi) mà KHÔNG làm mất khả năng đọc chữ.

Có 3 mức:
  - light  : fine-tune nhẹ model đã hội tụ (khuyến nghị cho VietOCR).
  - normal : train CRNN / model mới.
  - strong : chống overfit khi dữ liệu ít.

Chỉ dùng cv2 + numpy (không thêm dependency).
"""
from __future__ import annotations

import random

import cv2
import numpy as np

# (prob, magnitude...) cho từng mức
_PRESETS = {
    "light": {
        "pad_p": 0.30, "pad": 0.05,
        "scale_p": 0.25, "scale": (0.95, 1.05), "shift": 0.02,
        "rot_p": 0.25, "rot": 3.0,
        "persp_p": 0.15, "persp": 0.02,
        "down_p": 0.08, "down": (0.70, 0.95),
        "bright_p": 0.45, "hsv_p": 0.20, "gamma_p": 0.10, "invert_p": 0.005,
        "blur_p": 0.15, "motion_p": 0.06, "noise_p": 0.10, "jpeg_p": 0.10, "erase_p": 0.03,
    },
    "normal": {
        "pad_p": 0.50, "pad": 0.09,
        "scale_p": 0.40, "scale": (0.92, 1.08), "shift": 0.03,
        "rot_p": 0.40, "rot": 4.5,
        "persp_p": 0.30, "persp": 0.03,
        "down_p": 0.20, "down": (0.55, 0.90),
        "bright_p": 0.60, "hsv_p": 0.35, "gamma_p": 0.20, "invert_p": 0.010,
        "blur_p": 0.25, "motion_p": 0.12, "noise_p": 0.20, "jpeg_p": 0.20, "erase_p": 0.08,
    },
    "strong": {
        "pad_p": 0.60, "pad": 0.12,
        "scale_p": 0.50, "scale": (0.90, 1.10), "shift": 0.03,
        "rot_p": 0.55, "rot": 6.0,
        "persp_p": 0.40, "persp": 0.04,
        "down_p": 0.30, "down": (0.50, 0.90),
        "bright_p": 0.70, "hsv_p": 0.40, "gamma_p": 0.25, "invert_p": 0.015,
        "blur_p": 0.30, "motion_p": 0.18, "noise_p": 0.25, "jpeg_p": 0.25, "erase_p": 0.12,
    },
}


def _border_color(img: np.ndarray) -> tuple[int, int, int] | int:
    if img.ndim == 2:
        return int(np.median(img))
    return tuple(int(x) for x in np.median(img.reshape(-1, img.shape[2]), axis=0))


def random_pad(img: np.ndarray, max_ratio: float, p: float) -> np.ndarray:
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    pad_l = int(random.uniform(0, max_ratio) * w)
    pad_r = int(random.uniform(0, max_ratio) * w)
    pad_t = int(random.uniform(0, max_ratio) * h)
    pad_b = int(random.uniform(0, max_ratio) * h)
    if pad_l + pad_r + pad_t + pad_b == 0:
        return img
    return cv2.copyMakeBorder(
        img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=_border_color(img)
    )


def random_rotate(img: np.ndarray, max_angle: float, p: float) -> np.ndarray:
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    angle = random.uniform(-max_angle, max_angle)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(img),
    )


def random_perspective(img: np.ndarray, max_jitter: float, p: float) -> np.ndarray:
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    j = max_jitter
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32(
        [
            [random.uniform(0, j) * w, random.uniform(0, j) * h],
            [w - 1 - random.uniform(0, j) * w, random.uniform(0, j) * h],
            [w - 1 - random.uniform(0, j) * w, h - 1 - random.uniform(0, j) * h],
            [random.uniform(0, j) * w, h - 1 - random.uniform(0, j) * h],
        ]
    )
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, m, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(img),
    )


def random_scale_shift(img: np.ndarray, scale_range: tuple[float, float], shift: float, p: float) -> np.ndarray:
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    scale = random.uniform(*scale_range)
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
    m[0, 2] += random.uniform(-shift, shift) * w
    m[1, 2] += random.uniform(-shift, shift) * h
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(img),
    )


def random_down_up(img: np.ndarray, scale_range: tuple[float, float], p: float) -> np.ndarray:
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    scale = random.uniform(*scale_range)
    nw, nh = max(8, int(w * scale)), max(8, int(h * scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def random_photometric(
    img: np.ndarray, bright_p: float, hsv_p: float, gamma_p: float, invert_p: float
) -> np.ndarray:
    out = img.copy()
    if random.random() < bright_p:
        alpha = 1.0 + random.uniform(-0.20, 0.20)
        beta = random.uniform(-22, 22)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if out.ndim == 3 and random.random() < hsv_p:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + random.randint(-6, 6)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] + random.randint(-20, 20), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if random.random() < gamma_p:
        gamma = random.uniform(0.80, 1.25)
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)
    if random.random() < invert_p:
        out = 255 - out
    return out


def random_blur_noise(
    img: np.ndarray, blur_p: float, motion_p: float, noise_p: float
) -> np.ndarray:
    out = img
    if random.random() < blur_p:
        k = random.choice([3, 3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if random.random() < motion_p:
        k = random.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        if random.random() < 0.5:
            kernel[k // 2, :] = 1.0
        else:
            np.fill_diagonal(kernel, 1.0)
        kernel /= kernel.sum()
        out = cv2.filter2D(out, -1, kernel)
    if random.random() < noise_p:
        sigma = random.uniform(1.0, 8.0)
        rng = np.random.default_rng(random.getrandbits(32))
        noise = rng.standard_normal(size=out.shape, dtype=np.float32) * sigma
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def random_jpeg(img: np.ndarray, p: float) -> np.ndarray:
    if random.random() > p:
        return img
    quality = random.randint(45, 90)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return img
    return cv2.imdecode(buf, cv2.IMREAD_COLOR if img.ndim == 3 else cv2.IMREAD_GRAYSCALE)


def random_erase(img: np.ndarray, p: float) -> np.ndarray:
    if random.random() > p:
        return img
    h, w = img.shape[:2]
    cw = random.randint(max(2, w // 25), max(3, w // 10))
    ch = random.randint(max(2, h // 12), max(3, h // 4))
    x = random.randint(0, max(0, w - cw))
    y = random.randint(0, max(0, h - ch))
    out = img.copy()
    out[y : y + ch, x : x + cw] = _border_color(img)
    return out


def augment_plate(img: np.ndarray, strength: str = "normal") -> np.ndarray:
    """Áp dụng chuỗi augmentation cho 1 crop biển BGR (hoặc grayscale)."""
    if img is None or img.size == 0:
        return img
    p = _PRESETS.get(strength, _PRESETS["normal"])
    out = img.copy()
    out = random_pad(out, p["pad"], p["pad_p"])
    out = random_scale_shift(out, p["scale"], p["shift"], p["scale_p"])
    out = random_rotate(out, p["rot"], p["rot_p"])
    out = random_perspective(out, p["persp"], p["persp_p"])
    out = random_down_up(out, p["down"], p["down_p"])
    out = random_photometric(out, p["bright_p"], p["hsv_p"], p["gamma_p"], p["invert_p"])
    out = random_blur_noise(out, p["blur_p"], p["motion_p"], p["noise_p"])
    out = random_jpeg(out, p["jpeg_p"])
    out = random_erase(out, p["erase_p"])
    return out
