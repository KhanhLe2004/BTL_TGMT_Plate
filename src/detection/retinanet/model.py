"""RetinaNet: mô hình + loss (Focal Loss + Smooth L1) + wrapper detector."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from src.detection.base import BaseDetector, Box
from src.detection.retinanet.anchor import AnchorGenerator
from src.detection.retinanet.backbone import ResNet50FPN
from src.detection.retinanet.focal_loss import sigmoid_focal_loss
from src.detection.retinanet.head import RetinaHead
from src.utils.common import letterbox, load_yaml
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "detection" / "retinanet.yaml"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RetinaNet(nn.Module):
    """RetinaNet one-stage detector (tự build)."""

    def __init__(
        self,
        num_classes: int = 1,
        backbone_pretrained: bool = True,
        anchor_sizes: list[int] | None = None,
        anchor_ratios: list[float] | None = None,
        anchor_scales: list[float] | None = None,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        topk: int = 1000,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.topk = topk

        self.backbone = ResNet50FPN(pretrained=backbone_pretrained)
        self.anchor_gen = AnchorGenerator(anchor_sizes, anchor_ratios, anchor_scales)
        self.head = RetinaHead(
            in_channels=256,
            num_anchors=self.anchor_gen.num_anchors_per_loc,
            num_classes=num_classes,
        )

    @classmethod
    def from_config(cls, cfg: dict, backbone_pretrained: bool | None = None) -> "RetinaNet":
        m_cfg, a_cfg, i_cfg = cfg["model"], cfg["anchors"], cfg["inference"]
        pretrained = m_cfg["pretrained"] if backbone_pretrained is None else backbone_pretrained
        return cls(
            num_classes=m_cfg["num_classes"],
            backbone_pretrained=pretrained,
            anchor_sizes=a_cfg["sizes"],
            anchor_ratios=a_cfg["aspect_ratios"],
            anchor_scales=a_cfg["scales"],
            score_thresh=i_cfg["score_thresh"],
            nms_thresh=i_cfg["nms_thresh"],
            topk=i_cfg["topk"],
        )

    # ------------------------------------------------------------------
    # FORWARD
    # ------------------------------------------------------------------
    def forward(
        self,
        x: Tensor,
        targets: list[dict[str, Tensor]] | None = None,
    ) -> Tensor | list[tuple[Tensor, Tensor]]:
        features = list(self.backbone(x).values())
        cls_logits, box_preds = self.head(features)
        if targets is not None:
            return self._compute_losses(cls_logits, box_preds, features, targets)
        return self._postprocess(cls_logits, box_preds, features)

    # ------------------------------------------------------------------
    # LOSS
    # ------------------------------------------------------------------
    def _compute_losses(
        self,
        cls_logits: list[Tensor],
        box_preds: list[Tensor],
        features: list[Tensor],
        targets: list[dict[str, Tensor]],
    ) -> Tensor:
        """Focal loss (cls) + Smooth L1 (box), chỉ tính trên anchor hợp lệ."""
        batch_size = cls_logits[0].shape[0]
        device = cls_logits[0].device
        anchors = self.anchor_gen.forward(features).to(device)  # (N_total, 4)

        # Gộp các level → (B, N_total, C) và (B, N_total, 4)
        cls_logits_b, box_preds_b = [], []
        for lv in range(len(cls_logits)):
            cls = cls_logits[lv].permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes)
            box = box_preds[lv].permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
            cls_logits_b.append(cls)
            box_preds_b.append(box)
        cls_logits_all = torch.cat(cls_logits_b, dim=1)  # (B, N, C)
        box_preds_all = torch.cat(box_preds_b, dim=1)    # (B, N, 4)

        cls_loss = torch.tensor(0.0, device=cls_logits[0].device)
        box_loss = torch.tensor(0.0, device=cls_logits[0].device)
        total_pos = 0

        for i in range(batch_size):
            gt_boxes = targets[i]["boxes"]
            gt_labels = targets[i]["labels"]
            valid = gt_boxes[:, 0] >= 0
            gt_boxes, gt_labels = gt_boxes[valid], gt_labels[valid]

            if len(gt_boxes) == 0:
                # Không có object → toàn bộ là negative
                cls_target = torch.zeros(anchors.shape[0], self.num_classes, device=cls_logits[0].device)
                cls_loss = cls_loss + sigmoid_focal_loss(cls_logits_all[i], cls_target)
                continue

            pos_mask, assigned_idx = self._match_anchors(anchors, gt_boxes)
            n_pos = int(pos_mask.sum())

            # --- Classification target (one-hot, 0 = background) ---
            cls_target = torch.zeros(anchors.shape[0], self.num_classes, device=cls_logits[0].device)
            if n_pos > 0:
                pos_labels = gt_labels[assigned_idx[pos_mask]].long()
                cls_target[pos_mask, pos_labels] = 1.0
            cls_loss = cls_loss + sigmoid_focal_loss(cls_logits_all[i], cls_target)

            # --- Box regression (chỉ anchor dương) ---
            if n_pos > 0:
                box_target = self._encode_boxes(anchors[pos_mask], gt_boxes[assigned_idx[pos_mask]])
                box_loss = box_loss + torch.nn.functional.smooth_l1_loss(
                    box_preds_all[i][pos_mask], box_target, reduction="sum"
                )
                total_pos += n_pos

        cls_loss = cls_loss / batch_size
        box_loss = box_loss / max(total_pos, 1)
        return cls_loss, box_loss

    @staticmethod
    def _match_anchors(anchors: Tensor, gt_boxes: Tensor, pos_thresh: float = 0.5, neg_thresh: float = 0.4):
        """Gán GT cho từng anchor theo IoU (quy tắc RetinaNet).

        Returns:
            pos_mask: (N,) bool — anchor dương
            assigned_idx: (N,) long — index GT tương ứng (chỉ hợp lệ tại pos_mask)
        """
        ious = _box_iou(anchors, gt_boxes)          # (N, M)
        max_iou, max_idx = ious.max(dim=1)          # theo anchor
        pos_mask = max_iou >= pos_thresh
        # Anchor có IoU cao nhất với 1 GT nào đó luôn được tính dương (giữ lại anchor tốt)
        for j in range(gt_boxes.shape[0]):
            best = ious[:, j].argmax()
            if ious[best, j] >= neg_thresh:
                pos_mask[best] = True
                max_idx[best] = j
        return pos_mask, max_idx

    @staticmethod
    def _encode_boxes(anchors: Tensor, gt_boxes: Tensor) -> Tensor:
        """Encode delta giữa anchor và GT: (dx, dy, dw, dh)."""
        a_w = anchors[:, 2] - anchors[:, 0]
        a_h = anchors[:, 3] - anchors[:, 1]
        a_cx, a_cy = anchors[:, 0] + a_w / 2, anchors[:, 1] + a_h / 2
        g_w = gt_boxes[:, 2] - gt_boxes[:, 0]
        g_h = gt_boxes[:, 3] - gt_boxes[:, 1]
        g_cx, g_cy = gt_boxes[:, 0] + g_w / 2, gt_boxes[:, 1] + g_h / 2
        return torch.stack(
            [(g_cx - a_cx) / a_w, (g_cy - a_cy) / a_h, torch.log(g_w / a_w), torch.log(g_h / a_h)],
            dim=1,
        )

    @staticmethod
    def _decode_boxes(anchors: Tensor, deltas: Tensor) -> Tensor:
        """Ngược lại _encode_boxes."""
        a_w = anchors[:, 2] - anchors[:, 0]
        a_h = anchors[:, 3] - anchors[:, 1]
        a_cx, a_cy = anchors[:, 0] + a_w / 2, anchors[:, 1] + a_h / 2
        g_cx = deltas[:, 0] * a_w + a_cx
        g_cy = deltas[:, 1] * a_h + a_cy
        g_w = torch.exp(deltas[:, 2]) * a_w
        g_h = torch.exp(deltas[:, 3]) * a_h
        return torch.stack([g_cx - g_w / 2, g_cy - g_h / 2, g_cx + g_w / 2, g_cy + g_h / 2], dim=1)

    # ------------------------------------------------------------------
    # INFERENCE
    # ------------------------------------------------------------------
    def _postprocess(
        self,
        cls_logits: list[Tensor],
        box_preds: list[Tensor],
        features: list[Tensor],
    ) -> list[tuple[Tensor, Tensor]]:
        """Decode + NMS → list[(boxes, scores)] cho từng ảnh trong batch."""
        from torchvision.ops import nms as tv_nms

        shapes = [(f.shape[2], f.shape[3]) for f in features]
        strides = [2 ** (i + 3) for i in range(len(features))]
        anchors_per_level = self.anchor_gen.grid_anchors(shapes, strides)
        device = box_preds[0].device
        anchors_per_level = [a.to(device) for a in anchors_per_level]

        batch = cls_logits[0].shape[0]
        results: list[tuple[Tensor, Tensor]] = []
        for i in range(batch):
            all_boxes, all_scores = [], []
            for lv, (logits, preds) in enumerate(zip(cls_logits, box_preds)):
                h, w = logits.shape[-2:]
                logits_flat = logits[i].permute(1, 2, 0).reshape(-1, self.num_classes)
                preds_flat = preds[i].permute(1, 2, 0).reshape(-1, 4)
                scores = torch.sigmoid(logits_flat)
                if self.num_classes > 1:
                    scores = scores.max(dim=1).values
                else:
                    scores = scores[:, 0]

                k = min(self.topk, scores.numel())
                top = torch.topk(scores, k)
                boxes = self._decode_boxes(anchors_per_level[lv][top.indices], preds_flat[top.indices])
                all_boxes.append(boxes)
                all_scores.append(top.values)

            boxes = torch.cat(all_boxes)
            scores = torch.cat(all_scores)
            keep = scores > self.score_thresh
            boxes, scores = boxes[keep], scores[keep]
            if boxes.numel():
                keep = tv_nms(boxes, scores, self.nms_thresh)
                boxes, scores = boxes[keep], scores[keep]
            results.append((boxes, scores))
        return results


def _box_iou(a: Tensor, b: Tensor) -> Tensor:
    """IoU giữa (N,4) và (M,4)."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


# ============================================================
# Detector wrapper (interface chung với YOLO)
# ============================================================
class RetinaNetDetector(BaseDetector):
    """Detector RetinaNet tự build — tuân thủ BaseDetector."""

    name = "retinanet"

    def __init__(
        self,
        weights_path: str = "checkpoints/detection/retinanet_best.pth",
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cuda",
    ) -> None:
        super().__init__(weights_path, device)
        self.config_path = Path(config_path)
        self.img_size = 640

    def load(self) -> None:
        cfg = load_yaml(self.config_path)
        self.cfg = cfg
        self.img_size = cfg["train"]["imgsz"]
        # Checkpoint đã có đủ trọng số; không cần tải ImageNet lần nữa.
        model = RetinaNet.from_config(cfg, backbone_pretrained=False)
        ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.to(self.device).eval()
        self._model = model
        log.info("[retinanet] Đã nạp weights: %s", self.weights_path)

    def detect(self, image: np.ndarray, conf_thresh: float = 0.25) -> list[Box]:
        if not hasattr(self, "_model"):
            self.load()

        lb_img, scale, (pad_w, pad_h) = letterbox(image, (self.img_size, self.img_size))
        tensor = self._to_tensor(lb_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            results = self._model(tensor)  # list[(boxes, scores)]

        boxes_t, scores_t = results[0]
        boxes_out: list[Box] = []
        for box, score in zip(boxes_t.cpu().numpy(), scores_t.cpu().numpy()):
            if score < conf_thresh:
                continue
            b = Box(box[0], box[1], box[2], box[3], confidence=float(score))
            # letterbox → ảnh gốc
            b = b.translate(-pad_w, -pad_h).scale(1 / scale, 1 / scale)
            b = b.clip(image.shape[1], image.shape[0])
            boxes_out.append(b)
        return boxes_out

    def _to_tensor(self, img_bgr: np.ndarray) -> Tensor:
        """BGR → RGB → float → normalize ImageNet."""
        rgb = img_bgr[..., ::-1].astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(rgb).permute(2, 0, 1)

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
