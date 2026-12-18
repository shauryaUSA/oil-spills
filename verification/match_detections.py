#!/usr/bin/env python
"""Match saved detections (detect.py --save-txt --save-conf) to ground truth on the test split.

Each detection counts as a TP if its IoU with an unmatched ground-truth box is >= --iou,
otherwise as an FP. Ground-truth boxes left unmatched are misses. Prints one line per
image that has a ground-truth box or a detection, then the totals.

Usage:  python verification/match_detections.py runs/detect/cpu_long [--iou 0.5]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(os.path.abspath(__file__)).parents[1]
GT_DIR = REPO / "datasets" / "Oil Spills Dataset" / "labels" / "test"


def xyxy(row: str) -> tuple[float, float, float, float]:
    _, x, y, w, h = map(float, row.split()[:5])
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("detect_dir", help="a runs/detect/<name> folder containing labels/")
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    pred_dir = Path(a.detect_dir) / "labels"
    tp = fp = miss = n_gt = 0
    for g in sorted(GT_DIR.glob("*.txt")):
        gts = [xyxy(r) for r in g.read_text(encoding="utf-8").splitlines() if r.strip()]
        p = pred_dir / g.name
        preds = []
        if p.exists():
            for r in p.read_text(encoding="utf-8").splitlines():
                if r.strip():
                    preds.append((xyxy(r), float(r.split()[5])))
        preds.sort(key=lambda t: -t[1])
        n_gt += len(gts)
        used: set[int] = set()
        notes = []
        for box, conf in preds:
            best_i, best = -1, 0.0
            for i, gbox in enumerate(gts):
                v = iou(box, gbox)
                if i not in used and v > best:
                    best_i, best = i, v
            if best >= a.iou:
                used.add(best_i)
                tp += 1
                notes.append(f"TP (conf {conf:.2f}, IoU {best:.2f})")
            else:
                fp += 1
                notes.append(f"FP (conf {conf:.2f}, best IoU {best:.2f})")
        m = len(gts) - len(used)
        miss += m
        if m:
            notes.append(f"{m} missed")
        if gts or preds:
            print(f"{g.stem}: ground-truth boxes={len(gts)}; " + ("; ".join(notes) if notes else "no detections"))
    print()
    print(f"IoU threshold {a.iou}: TP={tp}, FP={fp}, missed={miss} of {n_gt} ground-truth boxes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
