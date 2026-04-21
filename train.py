"""
RT-DETR Training Script for Digit Detection
============================================
Key design choices:
- ResNet-50 backbone with ImageNet pretrained weights (only allowed pretrained backbone)
- Modified RT-DETR encoder: multi-scale feature fusion with AIFI (Attention-based Intra-scale)
- Lighter decoder: 3 decoder layers (down from 6), 100 queries (down from 300)
- bf16 mixed precision training (required)
- CIoU + focal loss for small object detection
- digit-specific augmentations
"""

import os
import json
import math
import copy
import random
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import generalized_box_iou, box_convert, sigmoid_focal_loss


def ciou_loss(pred_xyxy: torch.Tensor, tgt_xyxy: torch.Tensor) -> torch.Tensor:
    """CIoU loss: penalises center offset + aspect-ratio mismatch, improving mAP@high-IoU."""
    pw, ph = (pred_xyxy[..., 2] - pred_xyxy[..., 0]).clamp(1e-7), \
             (pred_xyxy[..., 3] - pred_xyxy[..., 1]).clamp(1e-7)
    tw, th = (tgt_xyxy[...,  2] - tgt_xyxy[...,  0]).clamp(1e-7), \
             (tgt_xyxy[...,  3] - tgt_xyxy[...,  1]).clamp(1e-7)

    inter_x1 = torch.max(pred_xyxy[..., 0], tgt_xyxy[..., 0])
    inter_y1 = torch.max(pred_xyxy[..., 1], tgt_xyxy[..., 1])
    inter_x2 = torch.min(pred_xyxy[..., 2], tgt_xyxy[..., 2])
    inter_y2 = torch.min(pred_xyxy[..., 3], tgt_xyxy[..., 3])
    inter    = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    union    = pw * ph + tw * th - inter + 1e-7
    iou      = inter / union

    # Smallest enclosing box diagonal²
    enc_x1 = torch.min(pred_xyxy[..., 0], tgt_xyxy[..., 0])
    enc_y1 = torch.min(pred_xyxy[..., 1], tgt_xyxy[..., 1])
    enc_x2 = torch.max(pred_xyxy[..., 2], tgt_xyxy[..., 2])
    enc_y2 = torch.max(pred_xyxy[..., 3], tgt_xyxy[..., 3])
    c2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7

    # Center distance²
    pcx = (pred_xyxy[..., 0] + pred_xyxy[..., 2]) / 2
    pcy = (pred_xyxy[..., 1] + pred_xyxy[..., 3]) / 2
    tcx = (tgt_xyxy[...,  0] + tgt_xyxy[...,  2]) / 2
    tcy = (tgt_xyxy[...,  1] + tgt_xyxy[...,  3]) / 2
    d2  = (pcx - tcx) ** 2 + (pcy - tcy) ** 2

    # Aspect-ratio consistency term
    v = (4 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)

    return (1 - iou + d2 / c2 + alpha * v)

# ─────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────

class DigitDataset(Dataset):
    """
    COCO-format digit detection dataset.
    Expects:
        data_dir/train/  (images)
        data_dir/train.json  (COCO annotations)
    """
    def __init__(self, data_dir, split="train", img_size=640, augment=True):
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        self.augment = augment

        ann_file = self.data_dir / f"{split}.json"
        with open(ann_file) as f:
            coco = json.load(f)

        # Build id -> file_name map
        self.id2img = {img["id"]: img for img in coco["images"]}
        # Group annotations by image_id
        self.img_ids = [img["id"] for img in coco["images"]]
        self.ann_by_img = {img_id: [] for img_id in self.img_ids}
        for ann in coco["annotations"]:
            self.ann_by_img[ann["image_id"]].append(ann)

        # category id -> 0-indexed class
        cats = sorted(coco["categories"], key=lambda c: c["id"])
        self.cat2cls = {c["id"]: i for i, c in enumerate(cats)}
        self.num_classes = len(cats)

        # Normalization (ImageNet stats — consistent with pretrained ResNet-50)
        self.mean = torch.tensor([0.485, 0.456, 0.406])
        self.std  = torch.tensor([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.img_ids)

    def _load_image(self, img_id):
        meta = self.id2img[img_id]
        img_path = self.data_dir / self.split / meta["file_name"]
        img = Image.open(img_path).convert("RGB")
        return img, meta["width"], meta["height"]

    def _resize_and_pad(self, img, boxes):
        """
        Letterbox resize: maintain aspect ratio, pad to square.
        boxes: (N,4) in [x1,y1,x2,y2] pixel coords (original size)
        Returns resized img (PIL) and updated boxes (normalized cxcywh).
        """
        ow, oh = img.size
        scale = self.img_size / max(ow, oh)
        nw, nh = int(ow * scale), int(oh * scale)
        img = img.resize((nw, nh), Image.BILINEAR)

        # Paste on grey canvas
        canvas = Image.new("RGB", (self.img_size, self.img_size), (114, 114, 114))
        pad_x = (self.img_size - nw) // 2
        pad_y = (self.img_size - nh) // 2
        canvas.paste(img, (pad_x, pad_y))

        if len(boxes):
            boxes = boxes * scale
            boxes[:, [0, 2]] += pad_x
            boxes[:, [1, 3]] += pad_y
            # normalize
            boxes = boxes / self.img_size

        return canvas, boxes

    def _augment(self, img, boxes, labels):
        """Digit-specific augmentations — conservative to avoid destroying digits."""
        # 1. Random horizontal flip (digits like 2,5,6,9 look similar mirrored;
        #    acceptable trade-off for generalization)
        if random.random() < 0.5:
            img = TF.hflip(img)
            if len(boxes):
                boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]

        # 2. Color jitter (handles varying lighting conditions)
        img = transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05
        )(img)

        # 3. Random grayscale (forces model to rely on shape, not color)
        if random.random() < 0.15:
            img = TF.to_grayscale(img, num_output_channels=3)

        # 4. Slight random scale crop (± 10%) — helps small object detection
        if random.random() < 0.5 and len(boxes):
            scale = random.uniform(0.9, 1.0)
            w, h = img.size
            new_w, new_h = int(w * scale), int(h * scale)
            left = random.randint(0, w - new_w)
            top  = random.randint(0, h - new_h)
            img = TF.crop(img, top, left, new_h, new_w)
            img = img.resize((w, h), Image.BILINEAR)

            # Adjust boxes (they are normalized [0,1] cxcywh at this point)
            # Convert back to xyxy pixel for crop adjustment
            b = box_convert(torch.as_tensor(boxes, dtype=torch.float32),
                            in_fmt="cxcywh", out_fmt="xyxy") * w
            b[:, [0, 2]] = (b[:, [0, 2]] - left).clamp(0, new_w) / new_w * w
            b[:, [1, 3]] = (b[:, [1, 3]] - top ).clamp(0, new_h) / new_h * h
            # Remove degenerate boxes
            keep = (b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)
            b, labels = b[keep], labels[keep]
            boxes = box_convert(b / w, in_fmt="xyxy", out_fmt="cxcywh").numpy()
            labels = labels.numpy() if isinstance(labels, torch.Tensor) else labels

        return img, boxes, labels

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img, ow, oh = self._load_image(img_id)
        anns = self.ann_by_img[img_id]

        boxes  = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]   # COCO format: x1,y1,w,h
            x2, y2 = x + w, y + h
            boxes.append([x, y, x2, y2])
            labels.append(self.cat2cls[ann["category_id"]])

        boxes  = np.array(boxes,  dtype=np.float32) if boxes  else np.zeros((0, 4), dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)   if labels else np.zeros((0,),   dtype=np.int64)

        # Letterbox resize
        img, boxes = self._resize_and_pad(img, boxes)

        # Convert xyxy-norm -> cxcywh-norm for augmentation
        if len(boxes):
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            boxes_cxcy = box_convert(boxes_t, in_fmt="xyxy", out_fmt="cxcywh")
            boxes = boxes_cxcy.numpy()

        # Augment (train only)
        if self.augment and self.split == "train":
            img, boxes, labels = self._augment(img, boxes, labels)

        # To tensor & normalize
        img_t = TF.to_tensor(img)
        img_t = TF.normalize(img_t, self.mean.tolist(), self.std.tolist())

        target = {
            "boxes":    torch.as_tensor(boxes,  dtype=torch.float32),  # (N,4) cxcywh norm
            "labels":   torch.as_tensor(labels, dtype=torch.long),
            "image_id": torch.tensor(img_id),
        }
        return img_t, target


def collate_fn(batch):
    imgs, targets = zip(*batch)
    imgs = torch.stack(imgs, 0)
    return imgs, list(targets)


# ─────────────────────────────────────────────
# 2. MODEL COMPONENTS
# ─────────────────────────────────────────────

# --- 2a. Backbone (ResNet-50, pretrained allowed) ---

class BackboneResNet50(nn.Module):
    """
    ResNet-50 backbone.
    Extracts C3 (stride 8), C4 (stride 16), C5 (stride 32) feature maps.
    These multi-scale features are important for small digit detection.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        base = resnet50(weights=weights)
        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # stride 4,  ch=256
        self.layer2 = base.layer2   # stride 8,  ch=512  -> C3
        self.layer3 = base.layer3   # stride 16, ch=1024 -> C4
        self.layer4 = base.layer4   # stride 32, ch=2048 -> C5
        self.out_channels = [512, 1024, 2048]

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c3, c4, c5]


# --- 2b. Channel projection (FPN-style lateral connections) ---

class ChannelProjection(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for c in in_channels_list
        ])

    def forward(self, features):
        return [proj(f) for proj, f in zip(self.projs, features)]


# --- 2c. AIFI (Attention-based Intra-scale Feature Interaction) ---
# Applied only to the largest-stride feature (C5) to capture global context
# without the quadratic cost of full cross-scale attention.

class AIFI(nn.Module):
    def __init__(self, d_model, nhead=8, dim_feedforward=1024, dropout=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff   = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src, pos):
        # src: (B, H*W, C)  pos: (B, H*W, C)
        q = k = src + pos
        attn_out, _ = self.attn(q, k, src)
        src = self.norm1(src + attn_out)
        src = self.norm2(src + self.ff(src))
        return src


# --- 2d. Encoder: Hybrid RT-DETR encoder with CCFM (Cross-scale Conv Feature Mixing) ---

class RTDETREncoder(nn.Module):
    """
    Lightweight hybrid encoder:
    1. AIFI on C5 for global context
    2. CCFM: top-down then bottom-up PAN-style conv mixing across C3/C4/C5
    Produces 3 output feature maps (same spatial resolution as inputs).
    """
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.d = hidden_dim
        # AIFI on C5 (stride 32)
        self.aifi = AIFI(hidden_dim, nhead=8, dim_feedforward=hidden_dim * 4)

        # Top-down path (C5 -> C4 -> C3)
        self.td_c5c4 = self._fuse_block(hidden_dim)
        self.td_c4c3 = self._fuse_block(hidden_dim)

        # Bottom-up path (C3 -> C4 -> C5)
        self.bu_c3c4 = self._fuse_block(hidden_dim)
        self.bu_c4c5 = self._fuse_block(hidden_dim)

        # 2D positional encoding (fixed sine)
        self._pos_cache = {}

    def _fuse_block(self, d):
        return nn.Sequential(
            nn.Conv2d(d * 2, d, 1, bias=False),
            nn.BatchNorm2d(d),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
            nn.BatchNorm2d(d),
            nn.GELU(),
        )

    def _pos_encoding_2d(self, h, w, d, device):
        key = (h, w, d)
        if key not in self._pos_cache:
            y = torch.arange(h, device=device).float()
            x = torch.arange(w, device=device).float()
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            # d//2 for each axis
            dh = d // 2
            div = torch.exp(torch.arange(0, dh, 2, device=device).float() *
                            (-math.log(10000.0) / dh))
            pe = torch.zeros(h, w, d, device=device)
            pe[:, :, 0:dh:2]   = (yy.unsqueeze(-1) * div).sin()
            pe[:, :, 1:dh:2]   = (yy.unsqueeze(-1) * div).cos()
            pe[:, :, dh::2]    = (xx.unsqueeze(-1) * div).sin()
            pe[:, :, dh+1::2]  = (xx.unsqueeze(-1) * div).cos()
            self._pos_cache[key] = pe.reshape(1, h * w, d)
        return self._pos_cache[key]

    def forward(self, feats):
        # feats: [c3, c4, c5], each (B, d, H, W)
        c3, c4, c5 = feats
        B, d, h5, w5 = c5.shape
        _, _, h4, w4 = c4.shape
        _, _, h3, w3 = c3.shape

        # AIFI on C5
        c5_flat = c5.flatten(2).transpose(1, 2)  # (B, H5*W5, d)
        pos = self._pos_encoding_2d(h5, w5, d, c5.device).to(c5.dtype)
        c5_flat = self.aifi(c5_flat, pos)
        c5 = c5_flat.transpose(1, 2).reshape(B, d, h5, w5)

        # Top-down
        c5_up = F.interpolate(c5, size=(h4, w4), mode="nearest")
        c4 = self.td_c5c4(torch.cat([c4, c5_up], dim=1))

        c4_up = F.interpolate(c4, size=(h3, w3), mode="nearest")
        c3 = self.td_c4c3(torch.cat([c3, c4_up], dim=1))

        # Bottom-up
        c3_dn = F.max_pool2d(c3, kernel_size=2, stride=2)
        c4 = self.bu_c3c4(torch.cat([c4, c3_dn], dim=1))

        c4_dn = F.max_pool2d(c4, kernel_size=2, stride=2)
        c5 = self.bu_c4c5(torch.cat([c5, c4_dn], dim=1))

        return [c3, c4, c5]


# --- 2e. Decoder components ---

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i+1])
                                     for i in range(num_layers)])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class RTDETRDecoderLayer(nn.Module):
    """
    One RT-DETR decoder layer:
    1. Self-attention on queries
    2. Cross-attention with encoder memory (deformable-style: attend to 3 scales)
    3. FFN
    """
    def __init__(self, d_model=256, nhead=8, dim_ff=1024, dropout=0.0, num_scales=3):
        super().__init__()
        self.self_attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, queries, query_pos, memory, memory_key_padding_mask=None):
        # Self-attention
        q = k = queries + query_pos
        q2, _ = self.self_attn(q, k, queries)
        queries = self.norm1(queries + self.drop(q2))

        # Cross-attention
        q3, _ = self.cross_attn(
            queries + query_pos, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )
        queries = self.norm2(queries + self.drop(q3))

        # FFN
        queries = self.norm3(queries + self.drop(self.ff(queries)))
        return queries


class RTDETRDecoder(nn.Module):
    """
    Lightweight decoder: 3 layers (vs 6 in original), 100 queries.
    Detection head: separate class & box prediction per layer.
    """
    def __init__(self, num_classes, d_model=256, num_queries=100,
                 num_layers=3, nhead=8, dim_ff=1024):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model

        # Learnable query content & positional embeddings
        self.query_embed = nn.Embedding(num_queries, d_model)      # content
        self.query_pos   = nn.Embedding(num_queries, d_model)      # positional

        self.layers = nn.ModuleList([
            RTDETRDecoderLayer(d_model, nhead, dim_ff)
            for _ in range(num_layers)
        ])

        # Per-layer heads for auxiliary losses
        self.class_heads = nn.ModuleList([
            nn.Linear(d_model, num_classes) for _ in range(num_layers)
        ])
        self.bbox_heads = nn.ModuleList([
            MLP(d_model, d_model, 4, 3) for _ in range(num_layers)
        ])

    def forward(self, memory):
        """
        memory: (B, L, d) — flattened & concatenated encoder features
        Returns:
            pred_logits: (B, num_queries, num_classes)  [last layer]
            pred_boxes:  (B, num_queries, 4)            [last layer]
            aux_outputs: list of {pred_logits, pred_boxes} per intermediate layer
        """
        B = memory.shape[0]
        queries   = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        query_pos = self.query_pos.weight.unsqueeze(0).expand(B, -1, -1)

        aux_outputs = []
        for i, layer in enumerate(self.layers):
            queries = layer(queries, query_pos, memory)
            cls_out  = self.class_heads[i](queries)
            box_out  = self.bbox_heads[i](queries).sigmoid()   # cxcywh in [0,1]
            if i < len(self.layers) - 1:
                aux_outputs.append({"pred_logits": cls_out, "pred_boxes": box_out})

        return cls_out, box_out, aux_outputs


# --- 2f. Full RT-DETR model ---

class RTDETR(nn.Module):
    def __init__(self, num_classes, hidden_dim=256, num_queries=100,
                 num_decoder_layers=3):
        super().__init__()
        self.backbone   = BackboneResNet50(pretrained=True)
        self.proj       = ChannelProjection(self.backbone.out_channels, hidden_dim)
        self.encoder    = RTDETREncoder(hidden_dim)
        self.decoder    = RTDETRDecoder(
            num_classes, hidden_dim, num_queries, num_decoder_layers
        )
        self.num_classes = num_classes

        # Scale-level embedding (helps decoder distinguish feature scales)
        self.level_embed = nn.Parameter(torch.zeros(3, hidden_dim))
        nn.init.normal_(self.level_embed)

    def forward(self, x):
        # Backbone
        feats  = self.backbone(x)           # [c3, c4, c5]
        feats  = self.proj(feats)           # all -> hidden_dim
        feats  = self.encoder(feats)        # context-enriched multi-scale

        # Flatten and concat with level embeddings
        memory = []
        for lvl, f in enumerate(feats):
            B, C, H, W = f.shape
            f_flat = f.flatten(2).transpose(1, 2)   # (B, H*W, C)
            f_flat = f_flat + self.level_embed[lvl]
            memory.append(f_flat)
        memory = torch.cat(memory, dim=1)  # (B, sum(H*W), C)

        cls_out, box_out, aux = self.decoder(memory)
        return {"pred_logits": cls_out, "pred_boxes": box_out, "aux_outputs": aux}


# ─────────────────────────────────────────────
# 3. HUNGARIAN MATCHER + LOSS
# ─────────────────────────────────────────────

class HungarianMatcher(nn.Module):
    """
    Cost = λ_cls * focal_cost + λ_bbox * L1_cost + λ_giou * GIoU_cost
    Higher weight on bbox/giou for small objects.
    """
    def __init__(self, cost_cls=2.0, cost_bbox=5.0, cost_giou=2.0):
        super().__init__()
        self.cost_cls  = cost_cls
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(self, outputs, targets):
        from scipy.optimize import linear_sum_assignment

        B, Q, C = outputs["pred_logits"].shape
        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()   # (B*Q, C)
        out_bbox = outputs["pred_boxes"].flatten(0, 1)              # (B*Q, 4)

        tgt_ids  = torch.cat([t["labels"] for t in targets])
        tgt_bbox = torch.cat([t["boxes"]  for t in targets])

        # Focal cost (BCE-based)
        alpha, gamma = 0.25, 2.0
        neg_cost = -(1 - alpha) * (out_prob ** gamma) * torch.log(out_prob + 1e-8)
        pos_cost = -alpha * ((1 - out_prob) ** gamma) * torch.log(out_prob + 1e-8)
        cost_cls = (pos_cost - neg_cost)[:, tgt_ids]

        # L1 cost
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # GIoU cost
        cost_giou = -generalized_box_iou(
            box_convert(out_bbox,  in_fmt="cxcywh", out_fmt="xyxy").clamp(0, 1),
            box_convert(tgt_bbox,  in_fmt="cxcywh", out_fmt="xyxy").clamp(0, 1),
        )

        C_mat = (self.cost_cls  * cost_cls +
                 self.cost_bbox * cost_bbox +
                 self.cost_giou * cost_giou)
        C_mat = C_mat.reshape(B, Q, -1).cpu()

        indices = []
        offset = 0
        for i, t in enumerate(targets):
            n = len(t["labels"])
            if n == 0:
                indices.append((torch.zeros(0, dtype=torch.long),
                                 torch.zeros(0, dtype=torch.long)))
                continue
            row, col = linear_sum_assignment(C_mat[i, :, offset:offset + n].numpy())
            indices.append((torch.as_tensor(row, dtype=torch.long),
                             torch.as_tensor(col, dtype=torch.long)))
            offset += n

        return indices


class RTDETRLoss(nn.Module):
    """
    Loss = focal classification + L1 bbox + GIoU
    Applied to final layer + all intermediate layers (with weight decay).
    Label smoothing ε=0.1 on the focal loss target.
    """
    def __init__(self, num_classes, matcher, aux_weight=0.5,
                 w_cls=1.0, w_bbox=5.0, w_ciou=3.0, label_smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.matcher     = matcher
        self.aux_weight  = aux_weight
        self.w_cls, self.w_bbox, self.w_ciou = w_cls, w_bbox, w_ciou
        self.label_smoothing = label_smoothing

    def _cls_loss(self, logits, targets, indices):
        """Focal loss with label smoothing."""
        B, Q, C = logits.shape
        # Build soft targets
        soft_tgt = torch.zeros(B, Q, C, device=logits.device)
        eps = self.label_smoothing
        soft_tgt.fill_(eps / C)  # base noise

        for i, (pred_idx, tgt_idx) in enumerate(indices):
            if len(pred_idx) == 0:
                continue
            cls_i = targets[i]["labels"][tgt_idx]
            soft_tgt[i, pred_idx, :] = eps / C
            soft_tgt[i, pred_idx, cls_i] = 1.0 - eps + eps / C

        loss = sigmoid_focal_loss(logits, soft_tgt, alpha=0.25, gamma=2.0,
                                   reduction="sum")
        return loss / max(sum(len(t["labels"]) for t in targets), 1)

    def _box_loss(self, pred_boxes, targets, indices):
        l1_total, ciou_total, count = 0.0, 0.0, 0
        for i, (pred_idx, tgt_idx) in enumerate(indices):
            if len(pred_idx) == 0:
                continue
            pb = pred_boxes[i][pred_idx]
            tb = targets[i]["boxes"][tgt_idx]
            count += len(pred_idx)
            l1_total   += F.l1_loss(pb, tb, reduction="sum")
            ciou_total += ciou_loss(
                box_convert(pb.clamp(0, 1), "cxcywh", "xyxy"),
                box_convert(tb.clamp(0, 1), "cxcywh", "xyxy"),
            ).sum()
        count = max(count, 1)
        return l1_total / count, ciou_total / count

    def _single(self, outputs, targets):
        indices   = self.matcher(outputs, targets)
        cls_loss  = self._cls_loss(outputs["pred_logits"], targets, indices)
        l1, ciou  = self._box_loss(outputs["pred_boxes"], targets, indices)
        return self.w_cls * cls_loss + self.w_bbox * l1 + self.w_ciou * ciou

    def forward(self, outputs, targets):
        loss = self._single(outputs, targets)
        for aux in outputs.get("aux_outputs", []):
            loss = loss + self.aux_weight * self._single(aux, targets)
        return loss


# ─────────────────────────────────────────────
# 4. TRAINING UTILITIES
# ─────────────────────────────────────────────

def build_optimizer(model, lr=1e-4, weight_decay=1e-4):
    """
    Separate param groups:
    - Backbone: 10x lower LR (fine-tuning pretrained weights)
    - Rest: full LR
    """
    backbone_ids = set(id(p) for p in model.backbone.parameters())
    backbone_params = [p for p in model.parameters() if id(p) in backbone_ids]
    other_params    = [p for p in model.parameters() if id(p) not in backbone_ids]
    return torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr * 0.1},
         {"params": other_params,    "lr": lr}],
        weight_decay=weight_decay
    )


def build_scheduler(optimizer, num_epochs, warmup_epochs=5, min_lr_ratio=0.01):
    """Cosine decay with linear warmup."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(num_epochs - warmup_epochs, 1)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler, epoch):
    model.train()
    total_loss = 0.0
    for step, (imgs, targets) in enumerate(loader):
        imgs = imgs.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        # bf16 autocast (required by spec)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            outputs = model(imgs)
            loss    = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        if step % 50 == 0:
            print(f"  [Epoch {epoch} | Step {step}/{len(loader)}] loss={loss.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    """Simple IoU-based evaluation during training (fast proxy for mAP)."""
    model.eval()
    total_correct = total_pred = total_gt = 0
    for imgs, targets in loader:
        imgs = imgs.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            outputs = model(imgs)

        pred_logits = outputs["pred_logits"]     # (B, Q, C)
        pred_boxes  = outputs["pred_boxes"]      # (B, Q, 4) cxcywh norm

        for i, tgt in enumerate(targets):
            scores  = pred_logits[i].sigmoid().max(-1)
            conf    = scores.values
            cls_ids = scores.indices
            keep    = conf > 0.3

            pb = pred_boxes[i][keep]
            pc = cls_ids[keep]
            tb = tgt["boxes"].to(device)
            tc = tgt["labels"].to(device)

            total_pred += len(pb)
            total_gt   += len(tb)

            if len(pb) == 0 or len(tb) == 0:
                continue

            iou = generalized_box_iou(
                box_convert(pb.clamp(0,1), "cxcywh", "xyxy"),
                box_convert(tb.clamp(0,1), "cxcywh", "xyxy"),
            )
            matched_iou, matched_j = iou.max(dim=1)
            for k in range(len(pb)):
                if matched_iou[k] > 0.5 and pc[k] == tc[matched_j[k]]:
                    total_correct += 1

    prec = total_correct / max(total_pred, 1)
    rec  = total_correct / max(total_gt,   1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-8)
    print(f"  Val  precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f}  "
          f"(proxy; run inference.py for COCO mAP)")
    return f1


# ─────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",      default="nycu-hw2-data")
    p.add_argument("--output_dir",    default="runs/rtdetr")
    p.add_argument("--img_size",      type=int, default=640)
    p.add_argument("--num_classes",   type=int, default=10)
    p.add_argument("--num_queries",   type=int, default=100)
    p.add_argument("--hidden_dim",    type=int, default=256)
    p.add_argument("--num_dec_layers",type=int, default=3)
    p.add_argument("--epochs",        type=int, default=100)
    p.add_argument("--batch_size",    type=int, default=8)
    p.add_argument("--lr",            type=float, default=1e-4)
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--resume",        default=None, help="checkpoint path")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Datasets & loaders ──
    train_ds = DigitDataset(args.data_dir, "train", args.img_size, augment=True)
    valid_ds = DigitDataset(args.data_dir, "valid", args.img_size, augment=False)
    print(f"Train: {len(train_ds)} images | Val: {len(valid_ds)} images")
    print(f"Num classes: {train_ds.num_classes}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=args.num_workers,
                              collate_fn=collate_fn, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              collate_fn=collate_fn, pin_memory=True)

    # ── Model ──
    model = RTDETR(
        num_classes      = train_ds.num_classes,
        hidden_dim       = args.hidden_dim,
        num_queries      = args.num_queries,
        num_decoder_layers = args.num_dec_layers,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {total_params:.1f}M")

    # ── Loss / optimizer / scheduler ──
    matcher   = HungarianMatcher(cost_cls=2.0, cost_bbox=5.0, cost_giou=2.0)
    criterion = RTDETRLoss(train_ds.num_classes, matcher,
                           w_cls=1.0, w_bbox=5.0, w_ciou=3.0,
                           label_smoothing=0.1)

    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)

    # GradScaler — even with bf16 it helps stability on some GPUs
    scaler = GradScaler(enabled=(device.type == "cuda"))

    start_epoch = 0
    best_f1 = 0.0

    # ── Optional resume ──
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_f1     = ckpt.get("best_f1", 0.0)
        print(f"Resumed from epoch {start_epoch}, best_f1={best_f1:.4f}")

    # ── Training loop ──
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch+1}/{args.epochs}]  LR={scheduler.get_last_lr()}")
        print(f"{'='*60}")

        avg_loss = train_one_epoch(model, train_loader, criterion,
                                   optimizer, device, scaler, epoch + 1)
        print(f"  Train loss: {avg_loss:.4f}")

        scheduler.step()

        # Validate every 2 epochs; always on last epoch
        if (epoch + 1) % 2 == 0 or epoch == args.epochs - 1:
            f1 = evaluate(model, valid_loader, device)

            ckpt = {
                "epoch":     epoch,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_f1":   best_f1,
                "args":      vars(args),
            }
            torch.save(ckpt, output_dir / "last.pth")

            if f1 > best_f1:
                best_f1 = f1
                torch.save(ckpt, output_dir / "best.pth")
                print(f"  ✓ New best F1: {best_f1:.4f} — saved best.pth")

    print(f"\nTraining complete. Best F1 (proxy): {best_f1:.4f}")
    print(f"Checkpoints saved to: {output_dir}")
    print("Run inference.py with --mode eval for COCO mAP@0.5:0.95")


if __name__ == "__main__":
    main()
