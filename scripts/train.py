#!/usr/bin/env python
"""Fine-tune YOLOv5s on the Oil Spills Dataset.

Examples
--------
    python scripts/train.py                          # 100 epochs, 640 px, batch 16
    python scripts/train.py --epochs 1 --imgsz 320 --batch-size 8 --device cpu   # smoke test
    python scripts/train.py --epochs 150 -- --cos-lr --patience 30               # extra YOLOv5 flags

Anything after ``--`` (or any flag this wrapper does not know) is passed to
``yolov5/train.py`` unchanged. Results land in ``runs/train/<name>/``; the best
checkpoint is ``runs/train/<name>/weights/best.pt``.
"""

from __future__ import annotations

import argparse
import sys

from _common import DATASET_YAML, MODEL_YAML, PRETRAINED_WEIGHTS, RUNS_DIR, YOLOV5_DIR, prepare_data_yaml, run_yolov5


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DATASET_YAML), help="dataset yaml (default: dataset.yaml)")
    p.add_argument("--cfg", default=str(MODEL_YAML), help="model yaml (default: yolov5.yaml, YOLOv5s with nc=1)")
    p.add_argument("--weights", default=str(PRETRAINED_WEIGHTS),
                   help="initial weights; '' trains from scratch (default: yolov5s.pt, COCO-pretrained)")
    p.add_argument("--hyp", default=str(YOLOV5_DIR / "data" / "hyps" / "hyp.scratch-low.yaml"),
                   help="hyperparameter yaml (default: YOLOv5's hyp.scratch-low.yaml, meant for fine-tuning)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16, help="-1 for YOLOv5 AutoBatch (GPU only)")
    p.add_argument("--imgsz", type=int, default=640, help="train/val image size in pixels")
    p.add_argument("--device", default="", help="'' = auto (first GPU if available), 'cpu', or '0', '0,1', ...")
    p.add_argument("--workers", type=int, default=2, help="dataloader workers (low default keeps Windows happy)")
    p.add_argument("--name", default="exp", help="run name under runs/train/")
    p.add_argument("--cache", nargs="?", const="ram", default=None, help="cache images in 'ram' or 'disk'")
    args, passthrough = p.parse_known_args()
    passthrough = [a for a in passthrough if a != "--"]

    cmd = [
        "--data", prepare_data_yaml(args.data),
        "--cfg", args.cfg,
        "--weights", args.weights,
        "--hyp", args.hyp,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--imgsz", str(args.imgsz),
        "--workers", str(args.workers),
        "--project", str(RUNS_DIR / "train"),
        "--name", args.name,
    ]
    if args.device:
        cmd += ["--device", args.device]
    if args.cache:
        cmd += ["--cache", args.cache]
    return run_yolov5("train.py", cmd + passthrough)


if __name__ == "__main__":
    sys.exit(main())
