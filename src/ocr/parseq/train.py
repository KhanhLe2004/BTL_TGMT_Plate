"""Fine-tune PARSeq official trên dataset crop + text hiện tại.

Chạy:
    python training/train_ocr_parseq.py

Khác với VietOCR/CRNN:
  - PARSeq input RGB 32x128, charset 32 ký tự VN.
  - Nạp encoder/decoder từ pretrained official, bỏ head/text_embed vì vocab khác.
  - Lưu checkpoints/ocr/parseq_best.pth (state_dict thuần) để PARSeqModel nạp.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ocr_labels import read_ocr_labels  # noqa: E402
from src.ocr.augment import augment_plate  # noqa: E402
from src.ocr.preprocess import limit_image_side, shape_from_crop, to_single_line  # noqa: E402
from src.utils.common import (  # noqa: E402
    PROJECT_ROOT as ROOT,
    ensure_dir,
    imread_unicode,
    load_yaml,
    set_seed,
)
from src.utils.logger import get_logger, setup_logger  # noqa: E402

log = get_logger(__name__)
CONFIG = ROOT / "configs" / "ocr" / "parseq.yaml"
PRETRAINED_URL = "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt"


class PlateDataset(Dataset):
    def __init__(self, labels_path: Path, img_size: tuple[int, int], augment: bool) -> None:
        self.labels = read_ocr_labels(labels_path)
        self.img_h, self.img_w = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        path, text = self.labels[idx]
        image = imread_unicode(path)
        shape = shape_from_crop(image)
        image = to_single_line(image, shape)  # 2 dòng -> hstack
        image = limit_image_side(image, 1280)
        if self.augment:
            image = augment_plate(image, strength="normal")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
        x = (x - 0.5) / 0.5
        return x, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--fast-dev-run", action="store_true", help="smoke test 1 batch")
    ap.add_argument("--limit", type=int, default=0, help="giới hạn số mẫu mỗi split (smoke test)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    t_cfg, d_cfg = cfg["train"], cfg["data"]
    vocab = cfg["vocab"]
    img_size = (int(cfg.get("img_h", 32)), int(cfg.get("img_w", 128)))
    ckpt = ROOT / t_cfg["output"]
    log_dir = ensure_dir(ROOT / t_cfg["log_dir"])
    log = setup_logger("parseq.train", log_file=log_dir / "train.log")
    set_seed(int(t_cfg.get("seed", 42)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Device: %s | vocab=%d | img=%dx%d", device, len(vocab), img_size[1], img_size[0])

    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    model = torch.hub.load(
        "baudm/parseq", "parseq", pretrained=False, trust_repo=True,
        charset_train=vocab, charset_test=vocab,
        max_label_length=int(cfg.get("max_label_length", 25)),
        decode_ar=bool(cfg.get("decode_ar", True)),
        refine_iters=int(cfg.get("refine_iters", 1)),
        batch_size=int(t_cfg["batch"]),
        lr=float(t_cfg.get("lr", 7e-4)),
        warmup_pct=float(t_cfg.get("warmup_pct", 0.075)),
        weight_decay=float(t_cfg.get("weight_decay", 0.0)),
    )
    state = torch.hub.load_state_dict_from_url(
        t_cfg.get("pretrained_url", PRETRAINED_URL), map_location="cpu", check_hash=True
    )
    state = {k: v for k, v in state.items() if not k.startswith(("head.", "text_embed."))}
    r = model.model.load_state_dict(state, strict=False)
    log.info("Pretrained encoder/decoder: missing=%d (head/text_embed expected)", len(r.missing_keys))

    train_ds = PlateDataset(ROOT / d_cfg["train_labels"], img_size, augment=True)
    val_ds = PlateDataset(ROOT / d_cfg["val_labels"], img_size, augment=False)
    if args.limit:
        from torch.utils.data import Subset

        train_ds = Subset(train_ds, list(range(min(args.limit, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(args.limit, len(val_ds)))))
    train_loader = DataLoader(
        train_ds, batch_size=int(t_cfg["batch"]), shuffle=True,
        num_workers=int(t_cfg.get("workers", 0)), pin_memory=device == "cuda",
        persistent_workers=int(t_cfg.get("workers", 0)) > 0,
        prefetch_factor=4 if int(t_cfg.get("workers", 0)) > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(t_cfg["batch"]), shuffle=False,
        num_workers=int(t_cfg.get("workers", 0)), pin_memory=device == "cuda",
        persistent_workers=int(t_cfg.get("workers", 0)) > 0,
        prefetch_factor=4 if int(t_cfg.get("workers", 0)) > 0 else None,
    )
    log.info("Train: %d | Val: %d", len(train_ds), len(val_ds))

    ensure_dir(ckpt.parent)
    cb = ModelCheckpoint(
        dirpath=str(log_dir), filename="parseq-{epoch:02d}-{val_accuracy:.4f}",
        monitor="val_accuracy", mode="max", save_top_k=1, save_last=True,
    )
    early_stop = EarlyStopping(
        monitor="val_accuracy", mode="max",
        patience=int(t_cfg.get("patience", 8)),
    )
    trainer = pl.Trainer(
        max_epochs=int(t_cfg["epochs"]),
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        precision=t_cfg.get("precision", "16-mixed") if device == "cuda" else 32,
        default_root_dir=str(log_dir),
        callbacks=[cb, early_stop],
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        fast_dev_run=args.fast_dev_run,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    if args.fast_dev_run:
        log.info("Fast dev run xong — không lưu checkpoint.")
        return

    best = Path(cb.best_model_path) if cb.best_model_path else None
    if best and best.exists():
        state = torch.load(best, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=False)
        log.info("Nạp best: %s", best)
    torch.save(
        {"model": model.model.state_dict(), "vocab": vocab,
         "img_size": list(img_size), "source": "parseq-finetune"},
        ckpt,
    )
    log.info("Đã lưu %s", ckpt)


if __name__ == "__main__":
    main()
