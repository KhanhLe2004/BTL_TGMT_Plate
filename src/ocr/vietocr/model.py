"""VietOCR: wrapper model + fine-tune từ pretrained tiếng Việt.

Kiến trúc: VGG19-BN (CNN) + Language Transformer (Seq2Seq + attention).
Pretrained: https://vocr.vn/data/vietocr/vgg_transformer.pth (tự tải lần đầu).

Sửa so với bản cũ:
  - KHÔNG deskew (làm hỏng 37% crop).
  - Max-confidence layout: thử cả ảnh nguyên bản và ảnh tách 2 dòng ghép ngang,
    chọn kết quả có confidence cao hơn (thay vì tin ngưỡng w/h).
  - img_size lấy từ config của CHECKPOINT (checkpoint cũ train 32×128,
    checkpoint mới 32×256) để không lệch phân phối khi load.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.preprocess import layout_variants, shape_from_crop, to_single_line
from src.utils.common import PROJECT_ROOT, load_yaml, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "ocr" / "vietocr.yaml"
PRETRAINED_URL = "https://vocr.vn/data/vietocr/vgg_transformer.pth"
PRETRAINED_PATH = PROJECT_ROOT / "checkpoints" / "ocr" / "vietocr_pretrained.pth"
DEFAULT_WEIGHTS = "checkpoints/ocr/vietocr_final_best.pth"
# Fallback cho trạng thái trước khi train lại. KHÔNG fallback về vietocr_best.pth
# (đó là run epoch 79 CER 0.2665 — tệ hơn run groupsplit CER 0.2324).
FALLBACK_WEIGHTS = [
    "checkpoints/ocr/vietocr_clean_best.pth",
    "checkpoints/ocr/vietocr_best_v1.pth",
    "checkpoints/ocr/vietocr_best_groupsplit.pth",
]


def resolve_weights(path: str | Path) -> Path:
    """Tìm checkpoint: ưu tiên path truyền vào, rồi các fallback tốt đã biết."""
    p = Path(path)
    if p.exists():
        return p
    for rel in FALLBACK_WEIGHTS:
        cand = PROJECT_ROOT / rel
        if cand.exists():
            log.warning("[vietocr] Không thấy %s — dùng fallback %s", p, cand)
            return cand
    return p


def build_model(config: dict, device: str = "cuda"):
    """Xây dựng VietOCR + Vocab theo config (lazy import tránh phụ thuộc nặng)."""
    from vietocr.model.transformerocr import VietOCR
    from vietocr.model.vocab import Vocab

    vocab = Vocab(config["vocab"])
    cnn_args = dict(config["cnn"])
    transformer_args = dict(config["transformer"])
    model = VietOCR(
        vocab_size=len(vocab),
        backbone=config["backbone"],
        cnn_args=cnn_args,
        transformer_args=transformer_args,
        seq_modeling=config["seq_modeling"],
    )
    return model.to(device), vocab


def download_pretrained(url: str = PRETRAINED_URL, dest: Path = PRETRAINED_PATH) -> Path:
    """Tải pretrained weights nếu chưa có."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Tải pretrained vietocr từ %s ...", url)
    try:
        import gdown

        gdown.download(url, str(dest), quiet=False)
    except Exception:
        import urllib.request

        urllib.request.urlretrieve(url, dest)
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        raise RuntimeError(f"Tải pretrained thất bại. Tải thủ công từ {url} → {dest}")
    return dest


def load_weights_strict_false(model: torch.nn.Module, weights_path: Path, device: str) -> None:
    """Nạp pretrained bỏ qua lớp không khớp (FC theo vocab, v.v.)."""
    state_dict = torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True)
    skipped, mismatched = [], []
    for name, param in model.named_parameters():
        if name not in state_dict:
            skipped.append(name)
        elif state_dict[name].shape != param.shape:
            mismatched.append((name, param.shape, state_dict[name].shape))
            del state_dict[name]
    model.load_state_dict(state_dict, strict=False)
    if mismatched:
        log.info("Lớp không khớp shape (sẽ train lại): %s", mismatched)


# ============================================================
# Wrapper theo interface chung
# ============================================================
class VietOCRModel(BaseOCR):
    """VietOCR fine-tune — tuân thủ BaseOCR."""

    name = "vietocr"

    def __init__(
        self,
        weights_path: str = DEFAULT_WEIGHTS,
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cuda",
    ) -> None:
        super().__init__(weights_path, config_path, device)
        self.img_size = (32, 256)
        self.max_decode = 16  # label dài nhất 10 + margin
        self.maxconf = True
        self.layout_policy = "shape_margin"
        self.layout_margin = 0.05

    def load(self) -> None:
        cfg = load_yaml(self.config_path)
        self.cfg = cfg
        weights = resolve_weights(self.weights_path)
        if not weights.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint VietOCR: {weights}. "
                "Train trước: python training/train_ocr_vietocr.py"
            )
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        model, vocab = build_model(cfg, self.device)
        model.load_state_dict(ckpt["model"])

        # img_size theo checkpoint gốc để inference đúng phân phối đã train.
        ck_cfg = ckpt.get("config") or {}
        t_cfg = ck_cfg.get("train") or {}
        self.img_size = (
            int(t_cfg.get("img_h", cfg.get("train", {}).get("img_h", 32))),
            int(t_cfg.get("img_w", cfg.get("train", {}).get("img_w", 256))),
        )
        inf_cfg = cfg.get("inference") or {}
        self.maxconf = bool(inf_cfg.get("maxconf", True))
        self.layout_policy = str(inf_cfg.get("layout_policy", "shape_margin"))
        self.layout_margin = float(inf_cfg.get("layout_margin", 0.05))

        log.info(
            "[vietocr] Đã nạp checkpoint: %s | img=%dx%d | maxconf=%s | policy=%s margin=%.2f",
            weights, self.img_size[1], self.img_size[0], self.maxconf,
            self.layout_policy, self.layout_margin,
        )
        model.eval()
        self._model, self.vocab = model, vocab
        self.weights_path = str(weights)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = image[..., ::-1]  # BGR → RGB
        resized = resize_pad(rgb, self.img_size)
        return (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )

    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        if not hasattr(self, "_model"):
            self.load()

        t0 = time.perf_counter()
        shape = plate_shape if plate_shape is not None else shape_from_crop(image)
        if not self.maxconf:
            variants = [to_single_line(image, shape)]
        else:
            variants = layout_variants(image)

        decoded = []
        for variant in variants:
            tensor = self._to_tensor(variant)
            text, conf, char_confs = self._greedy_decode(tensor)
            decoded.append((text, conf, char_confs))

        if not decoded:
            best_text, best_conf, best_chars = "", 0.0, []
        elif len(decoded) == 1:
            best_text, best_conf, best_chars = decoded[0]
        else:
            # decoded[0] = ảnh gốc, decoded[1] = tách 2 dòng ghép ngang.
            wide, split = decoded[0], decoded[1]
            if self.layout_policy == "maxconf":
                best = split if split[1] >= wide[1] else wide
            else:
                # shape prior + margin: tránh trường hợp layout sai nhưng
                # confidence nhỉnh hơn một chút.
                m = self.layout_margin
                if shape == "wide":
                    best = split if split[1] > wide[1] + m else wide
                else:
                    best = wide if wide[1] > split[1] + m else split
            best_text, best_conf, best_chars = best

        time_ms = (time.perf_counter() - t0) * 1000.0
        return OcrResult(
            text=best_text,
            confidence=max(best_conf, 0.0),
            char_confidences=best_chars,
            time_ms=time_ms,
        )

    def _greedy_decode(self, img: torch.Tensor) -> tuple[str, float, list[float]]:
        """Decode greedy từng bước + confidence từng kí tự."""
        model = self._model
        sos, eos = self.vocab.go, self.vocab.eos
        with torch.no_grad():
            src = model.cnn(img)
            memory = model.transformer.forward_encoder(src)

            sent = [sos]
            char_probs: list[float] = []
            for _ in range(self.max_decode):
                tgt = torch.LongTensor([[s] for s in sent]).to(img.device)  # (T, 1)
                out, memory = model.transformer.forward_decoder(tgt, memory)  # (1, T, V)
                prob = F.softmax(out[:, -1, :], dim=-1)  # (1, V)
                val, idx = prob.max(dim=-1)              # (1,) 1-D
                val, idx = float(val[0]), int(idx[0])
                if idx == eos:
                    break
                if idx <= 3:  # bỏ pad/sos/eos/mask
                    continue
                char_probs.append(val)
                sent.append(idx)

        text = self.vocab.decode(sent)
        conf = sum(char_probs) / len(char_probs) if char_probs else 0.0
        return text, conf, char_probs

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
