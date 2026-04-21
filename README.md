# Digit Detection with RT-DETR

**Student ID:** 314553001  
**Name:** 曾敬堯

---

## Introduction

This project implements an end-to-end digit detection system for the dataset using a custom **RT-DETR** (Real-Time Detection Transformer) model.

The model uses a **ResNet-50** backbone (ImageNet pretrained) paired with a lightweight hybrid encoder featuring AIFI attention and CCFM cross-scale feature fusion, followed by a 3-layer transformer decoder with 100 learnable queries. Training uses Hungarian matching with a focal + GIoU composite loss and bfloat16 mixed precision.

---

## Environment Setup

**Requirements:** Python 3.9+, CUDA-capable GPU recommended.

Install all dependencies:

```bash
pip install -r requirements.txt
```

<details>
<summary>requirements.txt (click to expand)</summary>

```
torch>=2.1.0
torchvision>=0.16.0
Pillow>=9.0.0
numpy>=1.23.0
scipy>=1.10.0
pycocotools>=2.0.6
```

</details>

---

## Usage

### Training

Train the RT-DETR model on the dataset:

```bash
python train.py \
  --data_dir nycu-hw2-data \
  --output_dir runs/rtdetr \
  --epochs 100 \
  --batch_size 8 \
  --img_size 640 \
  --lr 1e-4
```

**Key arguments:**

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `nycu-hw2-data` | Path to dataset root |
| `--output_dir` | `runs/rtdetr` | Directory to save checkpoints |
| `--epochs` | `100` | Number of training epochs |
| `--batch_size` | `8` | Batch size |
| `--img_size` | `640` | Input image size (square) |
| `--lr` | `1e-4` | Base learning rate |
| `--resume` | `None` | Path to checkpoint to resume from |

Checkpoints are saved to `runs/rtdetr/last.pth` each validation cycle and `runs/rtdetr/best.pth` when a new best validation F1 is achieved.

---

### Inference

The inference script supports two modes: **eval** and **predict**.

#### Evaluate on validation set (COCO mAP)

```bash
python inference.py \
  --mode eval \
  --checkpoint runs/rtdetr/best.pth \
  --data_dir nycu-hw2-data
```

#### Generate predictions on test set

```bash
python inference.py \
  --mode predict \
  --checkpoint runs/rtdetr/best.pth \
  --data_dir nycu-hw2-data \
  --output_file pred.json
```

This saves all detections to `pred.json` in COCO result format:

```json
[
  {
    "image_id": 1,
    "category_id": 3,
    "bbox": [x, y, width, height],
    "score": 0.95
  },
  ...
]
```

**Key inference arguments:**

| Argument | Default | Description |
|---|---|---|
| `--mode` | `eval` | One of `eval`, `predict` |
| `--checkpoint` | *(required)* | Path to model checkpoint (`.pth`) |
| `--data_dir` | `nycu-hw2-data` | Path to dataset root |
| `--img_size` | `640` | Input image size (square) |
| `--conf_thresh` | `0.3` | Confidence threshold for detections |
| `--iou_thresh` | `0.5` | NMS IoU threshold |
| `--output_file` | `predictions.json` | Output path for predict mode |

---

## Dataset Structure

The dataset should follow the COCO annotation format:

```
nycu-hw2-data/
├── train/          # training images
├── valid/          # validation images
├── test/           # test images
├── train.json      # COCO annotations (train)
├── valid.json      # COCO annotations (valid)

```

## Result

![Leaderboard](image.png)