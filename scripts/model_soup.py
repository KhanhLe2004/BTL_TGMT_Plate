"""Model soup: trung bình weights nhiều checkpoint cùng kiến trúc.

Chạy:
    python scripts/model_soup.py --model vietocr \
        --weights checkpoints/ocr/vietocr_best_v1.pth checkpoints/ocr/vietocr_clean_best.pth \
        --out checkpoints/ocr/vietocr_soup.pth

Sau đó đánh giá bằng scripts/compare_ocr_checkpoints.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.utils.common import PROJECT_ROOT
from src.utils.logger import get_logger

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["vietocr", "crnn"])
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    paths = []
    for w in args.weights:
        p = Path(w)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.exists():
            raise FileNotFoundError(p)
        paths.append(p)

    base = torch.load(paths[0], map_location="cpu", weights_only=True)
    base_state = base["model"]
    avg = {k: v.clone().float() for k, v in base_state.items()}
    ref_keys = set(base_state)

    for p in paths[1:]:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        state = ck["model"]
        if set(state) != ref_keys:
            raise ValueError(f"Kiến trúc không khớp: {p}")
        for k, v in state.items():
            if v.is_floating_point():
                avg[k] += v.float()
            # num_batches_tracked / integer buffers: lấy từ base

    n = len(paths)
    for k, v in avg.items():
        if v.is_floating_point():
            v.div_(n)

    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": avg,
        "config": base.get("config"),
        "epoch": base.get("epoch"),
        "best_metric": base.get("best_metric"),
        "soup": [str(p.relative_to(PROJECT_ROOT)) for p in paths],
    }
    torch.save(ckpt, out)
    log.info("Đã lưu soup %d checkpoint → %s", n, out)


if __name__ == "__main__":
    main()
