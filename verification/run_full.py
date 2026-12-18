#!/usr/bin/env python
"""Longer CPU training run + evaluation (test and val) + detection on the test images.

Uses the same logging/cleaning as run_smoke.py and writes verification/logs/full_*.txt.
Settings are fixed up front (not tuned on the test split); YOLOv5 keeps best.pt by
validation fitness (0.1*mAP@0.5 + 0.9*mAP@0.5:0.95 on the val split).

Usage:  python verification/run_full.py [--epochs 30] [--imgsz 320] [--patience 10] [--name cpu_full --log-prefix full]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import shutil
import sys

import run_smoke as r  # same folder; provides run(), sanitize(), REPO, LOGS



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="cpu_full", help="run name; logs are verification/logs/<log-prefix>_*.txt")
    ap.add_argument("--log-prefix", default="full")
    a = ap.parse_args()
    NAME, P = a.name, a.log_prefix

    r.LOGS.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "val", "detect"):
        shutil.rmtree(r.REPO / "runs" / sub / NAME, ignore_errors=True)
        shutil.rmtree(r.REPO / "runs" / sub / f"{NAME}_test", ignore_errors=True)
        shutil.rmtree(r.REPO / "runs" / sub / f"{NAME}_val", ignore_errors=True)

    for cache in (r.REPO / "datasets").rglob("*.cache"):  # label caches must match the current data
        cache.unlink()

    started = dt.datetime.now().timestamp()
    rc = r.run(f"{P}_train", ["scripts/train.py", "--epochs", str(a.epochs), "--imgsz", str(a.imgsz),
                              "--batch-size", str(a.batch_size), "--device", a.device, "--name", NAME,
                              "--", "--patience", str(a.patience)])
    if rc:
        return rc
    best = r.REPO / "runs" / "train" / NAME / "weights" / "best.pt"
    st = best.stat()
    fresh = st.st_mtime >= started
    info = (f"weights: {best}\nsize: {st.st_size} bytes\n"
            f"mtime: {dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds')}\n"
            f"train step started: {dt.datetime.fromtimestamp(started).isoformat(timespec='seconds')}\n"
            f"written by this training run: {fresh}\n"
            f"sha256: {hashlib.sha256(best.read_bytes()).hexdigest()}\n")
    (r.LOGS / f"{P}_weights_info.txt").write_text(r.sanitize(info)[0], encoding="utf-8")
    if not fresh:
        print("ERROR: best.pt is older than this training run", file=sys.stderr)
        return 1

    common = ["--weights", str(best), "--imgsz", str(a.imgsz), "--device", a.device]
    rc = r.run(f"{P}_evaluate_test", ["scripts/evaluate.py", "--task", "test", *common, "--name", f"{NAME}_test"])
    rc |= r.run(f"{P}_evaluate_val", ["scripts/evaluate.py", "--task", "val", *common, "--name", f"{NAME}_val"])
    rc |= r.run(f"{P}_detect_test", ["scripts/detect.py", *common, "--name", NAME,
                                     "--source", str(r.REPO / "datasets" / "Oil Spills Dataset" / "images" / "test"),
                                     "--", "--save-txt", "--save-conf"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
