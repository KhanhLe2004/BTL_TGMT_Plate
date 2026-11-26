"""Quality gate: phát hiện crop biển bị cắt/không đủ để bỏ OCR.

Train từ:
  - positive: dataset/ocr_dataset/skipped/** (partial_corner + review_rejected)
  - negative: crop bình thường trong labels train/val/test

Model: MobileNetV3-Small ImageNet, input 128x128.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ocr_labels import read_ocr_labels  # noqa: E402
from src.utils.common import ensure_dir, imread_unicode, set_seed  # noqa: E402
from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
OUT = PROJECT_ROOT / "checkpoints" / "ocr" / "crop_quality.pth"
IMG = 128


def _group(path: str, is_bad: bool) -> str:
    stem = Path(path).stem
    if is_bad:
        # train_xe_0037_p1 -> xe_0037
        parts = stem.split("_")
        if len(parts) >= 3 and parts[0] in {"train", "val", "test"}:
            return "_".join(parts[1:3])
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else stem


def build_items() -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    bad = [p for p in (PROJECT_ROOT / "dataset" / "ocr_dataset" / "skipped").rglob("*")
           if p.suffix.lower() in {".jpg", ".png"}]
    normal = []
    for split in ("train", "val", "test"):
        normal += [p for p, _ in read_ocr_labels(
            PROJECT_ROOT / "dataset" / "ocr_dataset" / "labels" / f"{split}.txt")]
    random.seed(42)
    normal = random.sample(normal, min(2200, len(normal)))
    items = [(p, 1) for p in bad] + [(p, 0) for p in normal]
    return items, bad


class CropDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], train: bool) -> None:
        self.items = items
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        img = imread_unicode(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.train:
            # crop ngẫu nhiên nhẹ, không lật ngang vì có thể làm mất đặc trưng cắt góc
            h, w = img.shape[:2]
            scale = random.uniform(0.85, 1.0)
            nh, nw = max(16, int(h * scale)), max(16, int(w * scale))
            y = random.randint(0, max(0, h - nh))
            x = random.randint(0, max(0, w - nw))
            img = img[y:y + nh, x:x + nw]
            if random.random() < 0.5:
                img = cv2.convertScaleAbs(img, alpha=random.uniform(0.85, 1.15),
                                          beta=random.uniform(-20, 20))
        img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / \
            torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return x, torch.tensor(float(label))


def make_model():
    from torchvision.models import mobilenet_v3_small

    model = mobilenet_v3_small(weights="IMAGENET1K_V1")
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 1)
    return model


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        p = torch.sigmoid(model(x.to(device))).squeeze(1).cpu()
        probs.extend(p.tolist())
        ys.extend(y.tolist())
    return np.array(probs), np.array(ys, dtype=int)


def metrics(probs, ys, threshold):
    pred = probs >= threshold
    tp = int(((pred == 1) & (ys == 1)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum())
    fn = int(((pred == 0) & (ys == 1)).sum())
    tn = int(((pred == 0) & (ys == 0)).sum())
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1)
    acc = (tp + tn) / max(len(ys), 1)
    return {"threshold": threshold, "acc": acc, "precision": prec,
            "recall": rec, "fpr": fpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    set_seed(42)
    log_dir = ensure_dir(PROJECT_ROOT / "results" / "train_logs" / "ocr" / "crop_quality")
    global log
    log = setup_logger("crop_quality", log_file=log_dir / "train.log")
    items, bad = build_items()
    log.info("bad=%d normal=%d", sum(1 for _, y in items if y == 1),
             sum(1 for _, y in items if y == 0))

    # group split 70/15/15 theo nguồn ảnh, tránh cùng biển ở 2 split
    groups = {}
    for p, y in items:
        g = _group(str(p), bool(y))
        groups.setdefault(g, []).append((p, y))
    keys = list(groups)
    random.seed(42)
    random.shuffle(keys)
    n = len(keys)
    train_g, val_g, test_g = keys[:int(n * .7)], keys[int(n * .7):int(n * .85)], keys[int(n * .85):]
    def pick(gs):
        return [it for g in gs for it in groups[g]]
    train_items, val_items, test_items = pick(train_g), pick(val_g), pick(test_g)
    log.info("split train=%d val=%d test=%d", len(train_items), len(val_items), len(test_items))

    tr = CropDataset(train_items, True)
    va = CropDataset(val_items, False)
    te = CropDataset(test_items, False)
    labels = torch.tensor([y for _, y in train_items], dtype=torch.float32)
    weights = torch.where(labels == 1, len(labels) / max(int(labels.sum()), 1),
                          len(labels) / max(int((1 - labels).sum()), 1))
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    train_loader = DataLoader(tr, batch_size=args.batch, sampler=sampler,
                              num_workers=args.workers, pin_memory=True,
                              persistent_workers=args.workers > 0,
                              prefetch_factor=4 if args.workers > 0 else None)
    val_loader = DataLoader(va, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0,
                            prefetch_factor=4 if args.workers > 0 else None)
    test_loader = DataLoader(te, batch_size=args.batch, shuffle=False,
                             num_workers=args.workers, pin_memory=True,
                             persistent_workers=args.workers > 0,
                             prefetch_factor=4 if args.workers > 0 else None)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model().to(device)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
            total += float(loss) * len(y)
        vp, vy = infer(model, val_loader, device)
        m = metrics(vp, vy, 0.5)
        f1 = 2 * m["precision"] * m["recall"] / max(m["precision"] + m["recall"], 1e-9)
        log.info("epoch %d loss=%.4f val acc=%.4f P=%.4f R=%.4f FPR=%.4f F1=%.4f",
                 epoch, total / len(tr), m["acc"], m["precision"], m["recall"], m["fpr"], f1)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    vp, vy = infer(model, val_loader, device)
    # threshold: recall cao, FPR <= 2% (tránh bỏ OCR nhầm biển tốt)
    candidates = []
    for t in np.arange(0.30, 0.96, 0.02):
        m = metrics(vp, vy, float(t))
        if m["fpr"] <= 0.02:
            candidates.append((m["recall"], m))
    chosen = max(candidates, key=lambda x: x[0])[1] if candidates else metrics(vp, vy, 0.8)
    tp_, ty_ = infer(model, test_loader, device)
    tm = metrics(tp_, ty_, chosen["threshold"])
    log.info("CHỌN threshold=%.2f val=%s", chosen["threshold"], chosen)
    log.info("TEST=%s", tm)

    out = PROJECT_ROOT / "checkpoints" / "ocr" / "crop_quality.pth"
    ensure_dir(out.parent)
    torch.save({
        "model": model.state_dict(),
        "threshold": float(chosen["threshold"]),
        "img_size": IMG,
        "arch": "mobilenet_v3_small",
        "metrics": {"val": chosen, "test": tm},
    }, out)
    log.info("Đã lưu %s", out)


if __name__ == "__main__":
    main()
