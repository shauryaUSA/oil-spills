#!/usr/bin/env python
"""Run oil-spill detection on images, a folder, a video, a webcam or a stream.

Examples
--------
    python scripts/detect.py                                         # best.pt of the newest finished run, on the test images
    python scripts/detect.py --source path/to/photo.png --conf-thres 0.4
    python scripts/detect.py --source 0                              # webcam
    python scripts/detect.py --source tcp://127.0.0.1:8888           # e.g. a Raspberry Pi camera stream
    python scripts/detect.py -- --save-txt --save-conf               # extra YOLOv5 detect.py flags

With no ``--weights``, best.pt of the most recently *finished* run in runs/train/ is used
(see scripts/_common.py: finished_runs); the chosen run and file are printed.
Annotated outputs land in ``runs/detect/<name>/``.
"""

from __future__ import annotations

import argparse
import sys

from _common import DATASET_DIR, DATASET_YAML, RUNS_DIR, prepare_data_yaml, resolve_weights, run_yolov5


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=None, help="checkpoint (default: best.pt of the most recently finished run under runs/train/)")
    p.add_argument("--source", default=str(DATASET_DIR / "images" / "test"),
                   help="file, folder, glob, URL, stream or webcam index (default: test images)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf-thres", type=float, default=0.25)
    p.add_argument("--iou-thres", type=float, default=0.45)
    p.add_argument("--device", default="")
    p.add_argument("--name", default="exp", help="run name under runs/detect/")
    p.add_argument("--view-img", action="store_true", help="show results in a window as they are produced")
    args, passthrough = p.parse_known_args()
    passthrough = [a for a in passthrough if a != "--"]

    cmd = [
        "--weights", resolve_weights(args.weights),
        "--source", args.source,
        "--data", prepare_data_yaml(str(DATASET_YAML)),  # provides class names
        "--imgsz", str(args.imgsz),
        "--conf-thres", str(args.conf_thres),
        "--iou-thres", str(args.iou_thres),
        "--project", str(RUNS_DIR / "detect"),
        "--name", args.name,
    ]
    if args.device:
        cmd += ["--device", args.device]
    if args.view_img:
        cmd.append("--view-img")
    return run_yolov5("detect.py", cmd + passthrough)


if __name__ == "__main__":
    sys.exit(main())
