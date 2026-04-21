
import os
import json
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.ops import box_convert, nms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

# ── Re-use model definition from train.py ──
import sys
sys.path.insert(0, os.path.dirname(__file__))
from train import RTDETR, DigitDataset, collate_fn


# ─────────────────────────────────────────────
# POST-PROCESSING
# ─────────────────────────────────────────────

def postprocess(pred_logits, pred_boxes,
                conf_thresh=0.3, iou_thresh=0.5,
                img_size=640, orig_size=None):
    """
    Args:
        pred_logits : (Q, num_classes) float32
        pred_boxes  : (Q, 4) float32 — normalized cxcywh
        orig_size   : (orig_w, orig_h) — rescale back from letterbox space
    Returns:
        list of {"score", "label", "box": [x1,y1,x2,y2] pixels in orig image}
    """
    scores_all = pred_logits.sigmoid()
    scores, labels = scores_all.max(-1)

    keep = scores > conf_thresh
    scores = scores[keep]
    labels = labels[keep]
    boxes  = pred_boxes[keep]

    if len(scores) == 0:
        return []

    boxes_xyxy = box_convert(boxes.clamp(0, 1), "cxcywh", "xyxy")
    keep2 = nms(boxes_xyxy, scores, iou_thresh)
    scores     = scores[keep2]
    labels     = labels[keep2]
    boxes_xyxy = boxes_xyxy[keep2]

    # Rescale from letterboxed img_size to original pixels
    bx = boxes_xyxy * img_size
    if orig_size is not None:
        orig_w, orig_h = orig_size
        scale = img_size / max(orig_w, orig_h)
        pad_x = (img_size - orig_w * scale) / 2
        pad_y = (img_size - orig_h * scale) / 2
        bx[:, [0, 2]] = (bx[:, [0, 2]] - pad_x) / scale
        bx[:, [1, 3]] = (bx[:, [1, 3]] - pad_y) / scale
        bx = bx.clamp(min=0)
        bx[:, [0, 2]] = bx[:, [0, 2]].clamp(max=orig_w)
        bx[:, [1, 3]] = bx[:, [1, 3]].clamp(max=orig_h)

    results = []
    for s, l, b in zip(scores.tolist(), labels.tolist(), bx.tolist()):
        results.append({"score": s, "label": l, "box": b})
    return results


# ─────────────────────────────────────────────
# TEST DATASET (no annotations)
# ─────────────────────────────────────────────

class DigitTestDataset(Dataset):
    def __init__(self, data_dir, img_size=640):
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]
        test_dir = self.data_dir / "test"
        self.img_paths = sorted(list(test_dir.glob("*.png")) +
                                list(test_dir.glob("*.jpg")) +
                                list(test_dir.glob("*.jpeg")))

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        path   = self.img_paths[idx]
        img    = Image.open(path).convert("RGB")
        orig_w, orig_h = img.size
        scale  = self.img_size / max(orig_w, orig_h)
        nw, nh = int(orig_w * scale), int(orig_h * scale)
        img_r  = img.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (self.img_size, self.img_size), (114, 114, 114))
        canvas.paste(img_r, ((self.img_size - nw) // 2, (self.img_size - nh) // 2))
        t = TF.normalize(TF.to_tensor(canvas), self.mean, self.std)
        return t, str(path.name), orig_w, orig_h

    @staticmethod
    def collate(batch):
        imgs, names, ws, hs = zip(*batch)
        return torch.stack(imgs), list(names), list(ws), list(hs)


# ─────────────────────────────────────────────
# COCO mAP EVALUATION
# ─────────────────────────────────────────────

def evaluate_coco(model, data_dir, img_size, device, conf_thresh=0.3, iou_thresh=0.5):
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        print("ERROR: pycocotools not found.  pip install pycocotools")
        return 0.0

    ann_file = Path(data_dir) / "valid.json"
    coco_gt  = COCO(str(ann_file))

    with open(ann_file) as f:
        coco_data = json.load(f)
    cats_sorted = sorted(coco_data["categories"], key=lambda c: c["id"])
    cls2catid   = {i: c["id"] for i, c in enumerate(cats_sorted)}

    valid_ds = DigitDataset(data_dir, "valid", img_size, augment=False)
    loader   = DataLoader(valid_ds, batch_size=8, shuffle=False,
                          num_workers=4, collate_fn=collate_fn)

    model.eval()
    results = []

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                outputs = model(imgs)

            for i, tgt in enumerate(targets):
                img_id = tgt["image_id"].item()
                meta   = coco_gt.loadImgs(img_id)[0]
                orig_w, orig_h = meta["width"], meta["height"]

                preds = postprocess(
                    outputs["pred_logits"][i].cpu().float(),
                    outputs["pred_boxes"][i].cpu().float(),
                    conf_thresh=conf_thresh,
                    iou_thresh=iou_thresh,
                    img_size=img_size,
                    orig_size=(orig_w, orig_h),
                )

                for det in preds:
                    x1, y1, x2, y2 = det["box"]
                    results.append({
                        "image_id":    img_id,
                        "category_id": cls2catid[det["label"]],
                        "bbox":        [x1, y1, x2 - x1, y2 - y1],
                        "score":       det["score"],
                    })

    if not results:
        print("No detections — try lowering --conf_thresh")
        return 0.0

    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    print(f"\nmAP@0.5:0.95 = {ev.stats[0]:.4f}")
    return ev.stats[0]


# ─────────────────────────────────────────────
# PREDICT -> pred.json
# ─────────────────────────────────────────────

def predict_test(model, data_dir, img_size, device,
                 conf_thresh=0.3, iou_thresh=0.5,
                 output_file="pred.json"):
    train_ann = Path(data_dir) / "train.json"
    with open(train_ann) as f:
        train_data = json.load(f)
    cats_sorted = sorted(train_data["categories"], key=lambda c: c["id"])
    cls2catid   = {i: c["id"] for i, c in enumerate(cats_sorted)}

    test_ds = DigitTestDataset(data_dir, img_size)
    loader  = DataLoader(test_ds, batch_size=8, shuffle=False,
                         num_workers=4, collate_fn=DigitTestDataset.collate)

    model.eval()
    all_results = []

    with torch.no_grad():
        for imgs, names, orig_ws, orig_hs in loader:
            imgs = imgs.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                outputs = model(imgs)

            for i in range(len(names)):
                fname  = names[i]
                orig_w = orig_ws[i]
                orig_h = orig_hs[i]
                img_id = int(Path(fname).stem)

                preds = postprocess(
                    outputs["pred_logits"][i].cpu().float(),
                    outputs["pred_boxes"][i].cpu().float(),
                    conf_thresh=conf_thresh,
                    iou_thresh=iou_thresh,
                    img_size=img_size,
                    orig_size=(orig_w, orig_h),
                )

                for det in preds:
                    x1, y1, x2, y2 = det["box"]
                    all_results.append({
                        "image_id":    img_id,
                        "category_id": cls2catid[det["label"]],
                        "bbox":        [x1, y1, x2 - x1, y2 - y1],
                        "score":       det["score"],
                    })

    with open(output_file, "w") as f:
        json.dump(all_results, f)
    print(f"Saved {len(all_results)} detections → {output_file}")


# ─────────────────────────────────────────────
# LOAD CHECKPOINT
# ─────────────────────────────────────────────

def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    a    = ckpt.get("args", {})
    model = RTDETR(
        num_classes        = a.get("num_classes",    10),
        hidden_dim         = a.get("hidden_dim",    256),
        num_queries        = a.get("num_queries",   100),
        num_decoder_layers = a.get("num_dec_layers",  3),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded  {checkpoint_path}  "
          f"epoch={ckpt.get('epoch','?')}  best_f1={ckpt.get('best_f1',0):.4f}")
    return model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",        choices=["eval","predict"], default="eval")
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--data_dir",    default="nycu-hw2-data")
    p.add_argument("--img_size",    type=int,   default=640)
    p.add_argument("--conf_thresh", type=float, default=0.3)
    p.add_argument("--iou_thresh",  type=float, default=0.5)
    p.add_argument("--output_file", default="pred.json")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model  = load_model(args.checkpoint, device)

    if args.mode == "eval":
        evaluate_coco(model, args.data_dir, args.img_size, device,
                      args.conf_thresh, args.iou_thresh)

    elif args.mode == "predict":
        predict_test(model, args.data_dir, args.img_size, device,
                     args.conf_thresh, args.iou_thresh, args.output_file)



if __name__ == "__main__":
    main()
