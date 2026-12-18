#!/usr/bin/env python
"""Evaluate trained weights on the val or test split (precision, recall, mAP).

Examples
--------
    python scripts/evaluate.py                                   # best.pt of the newest finished run, test split
    python scripts/evaluate.py --weights runs/train/exp/weights/best.pt --task val
    python scripts/evaluate.py -- --save-txt --save-conf         # extra YOLOv5 val.py flags

With no ``--weights``, best.pt of the most recently *finished* run in runs/train/ is used
(see scripts/_common.py: finished_runs); the chosen run and file are printed.
Unknown flags are passed to ``yolov5/val.py``. Plots and metrics land in
``runs/val/<name>/``.
"""

from __future__ import annotations

import argparse
import sys

from _common import DATASET_YAML, RUNS_DIR, prepare_data_yaml, resolve_weights, run_yolov5


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=None, help="checkpoint to evaluate (default: best.pt of the most recently finished run under runs/train/)")
    p.add_argument("--data", default=str(DATASET_YAML))
    p.add_argument("--task", default="test", choices=["val", "test"], help="which split to score (default: test)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--conf-thres", type=float, default=0.001, help="low threshold is standard for mAP")
    p.add_argument("--iou-thres", type=float, default=0.6)
    p.add_argument("--device", default="")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--name", default="exp", help="run name under runs/val/")
    args, passthrough = p.parse_known_args()
    passthrough = [a for a in passthrough if a != "--"]

    cmd = [
        "--weights", resolve_weights(args.weights),
        "--data", prepare_data_yaml(args.data),
        "--task", args.task,
        "--imgsz", str(args.imgsz),
        "--batch-size", str(args.batch_size),
        "--conf-thres", str(args.conf_thres),
        "--iou-thres", str(args.iou_thres),
        "--workers", str(args.workers),
        "--project", str(RUNS_DIR / "val"),
        "--name", args.name,
        "--verbose",
    ]
    if args.device:
        cmd += ["--device", args.device]
    return run_yolov5("val.py", cmd + passthrough)


if __name__ == "__main__":
    sys.exit(main())
