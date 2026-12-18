#!/usr/bin/env python
"""Integrity checks for the Oil Spills Dataset. Reports problems; never edits data.

ERRORs (any one makes the exit code 1):
  * label file without a matching image (an orphan, usually filed under the wrong split)
  * image without a label file, unless listed in ALLOW_UNLABELLED
  * label row not valid YOLO: 5 fields, integer class id in range(nc), numeric
    cx/cy/w/h, w > 0 and h > 0, and the whole box (cx +/- w/2, cy +/- h/2) inside [0, 1]
  * the same image content (SHA-256) or file name in two different splits
  * a cross-split near-duplicate: dHash Hamming distance <= DHASH_MAX (see below)
  * a pair from KNOWN_NEAR_DUPLICATES (manually confirmed; the hashes cannot catch them)
    with its members in different splits
  * obj.names / dataset.yaml names / nc / yolov5.yaml nc disagree

WARNs (reported, exit code unaffected):
  * exact or near-duplicates *within* one split (they inflate that split but do not leak)

Near-duplicate threshold: a 64-bit difference hash (dHash, 9x8 grayscale) is computed
for each whole image. In December 2026 every cross-split pair at distance <= 3 was
confirmed by eye to be the same photo. The closest pairs that are *not* the same photo
were at distances 7 and 9. DHASH_MAX = 6 sits between those. aHash distance is
printed alongside dHash for context. Whole-image hashes miss duplicates that are
cropped differently, hence KNOWN_NEAR_DUPLICATES.

Usage:
    python verification/check_dataset.py                      # the dataset in this checkout
    python verification/check_dataset.py --data-root DIR      # another copy of the same layout
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image

REPO = Path(os.path.abspath(__file__)).parents[1]
DATA_YAML = REPO / "dataset.yaml"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
EPS = 1e-6           # float tolerance for the [0, 1] box-bounds check
DHASH_MAX = 6        # cross-split near-duplicate threshold (Hamming distance, 64 bits)

# Images deliberately kept without a label file (YOLOv5 would treat them as background).
# Keep empty unless there is a documented reason; use an empty .txt for real background images.
ALLOW_UNLABELLED: set[str] = set()

# Same photo, different crop/scale: confirmed by eye, not detectable with whole-image hashes.
KNOWN_NEAR_DUPLICATES: list[tuple[str, str]] = [
    ("Screenshot 2023-11-06 210025", "Screenshot 2023-11-06 205306"),
]

errors: list[str] = []
warns: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)
    print("ERROR:", msg)


def warn(msg: str) -> None:
    warns.append(msg)
    print("WARN: ", msg)


def _gray(p: Path, size: tuple[int, int]) -> list[int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return list(Image.open(p).convert("L").resize(size, Image.LANCZOS).getdata())


def dhash(p: Path) -> int:
    px = _gray(p, (9, 8))
    bits = (px[r * 9 + c + 1] > px[r * 9 + c] for r in range(8) for c in range(8))
    return sum(1 << i for i, b in enumerate(bits) if b)


def ahash(p: Path) -> int:
    px = _gray(p, (8, 8))
    m = sum(px) / 64
    return sum(1 << i for i, v in enumerate(px) if v > m)


def ham(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="dataset folder to check (default: the `path` in dataset.yaml)")
    args = ap.parse_args()

    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    # dataset.yaml's `path` is relative to yolov5/ (YOLOv5's convention)
    root = Path(args.data_root) if args.data_root else Path(os.path.normpath(REPO / "yolov5" / cfg["path"]))
    try:
        shown = root.relative_to(REPO)
    except ValueError:
        shown = f"<external copy>/{root.name}"
    print(f"dataset root: {shown}")
    if not root.is_dir():
        err(f"dataset root does not exist: {root}")
        return 1

    # ---- class-name agreement ---------------------------------------------------------
    names = cfg.get("names")
    names_list = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    nc = cfg.get("nc", len(names_list))
    print(f"dataset.yaml nc={nc} names={names_list}")
    if nc != len(names_list):
        err(f"dataset.yaml nc={nc} but {len(names_list)} names")
    obj_names = root / "obj.names"
    if obj_names.exists():
        on = [l.strip() for l in obj_names.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"obj.names: {on}")
        if on != names_list:
            err(f"obj.names {on} != dataset.yaml names {names_list}")
    model_yaml = REPO / "yolov5.yaml"
    if model_yaml.exists():
        mnc = yaml.safe_load(model_yaml.read_text(encoding="utf-8")).get("nc")
        print(f"yolov5.yaml nc={mnc}")
        if mnc != nc:
            err(f"yolov5.yaml nc={mnc} != dataset nc={nc}")

    # ---- per split: pairing and label format ---------------------------------------------
    images: dict[tuple[str, str], Path] = {}   # (split, stem) -> path
    class_counts: dict[int, int] = defaultdict(int)
    rows_out = []
    print()
    for split in SPLITS:
        img_dir = root / cfg[split]
        # YOLOv5 rule: labels live where the image path has /images/ swapped for /labels/
        lbl_dir = root / Path(cfg[split]).as_posix().replace("images", "labels", 1)
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT) if img_dir.is_dir() else []
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}
        n_pos = n_bg = n_box = n_missing = 0
        for im in imgs:
            images[(split, im.stem)] = im
            lb = lbls.get(im.stem)
            if lb is None:
                n_missing += 1
                if im.name in ALLOW_UNLABELLED:
                    warn(f"[{split}] no label file for '{im.name}' (allow-listed)")
                else:
                    err(f"[{split}] no label file for '{im.name}'")
                continue
            rows = [r for r in lb.read_text(encoding="utf-8").splitlines() if r.strip()]
            if not rows:
                n_bg += 1
                continue
            n_pos += 1
            for i, r in enumerate(rows, 1):
                f = r.split()
                where = f"[{split}] {lb.name}:{i}"
                if len(f) != 5:
                    err(f"{where}: expected 5 fields, got {len(f)}: {r!r}")
                    continue
                try:
                    c = int(f[0])
                    if str(c) != f[0]:
                        raise ValueError
                except ValueError:
                    err(f"{where}: class id is not an integer: {f[0]!r}")
                    continue
                if not 0 <= c < nc:
                    err(f"{where}: class id {c} outside 0..{nc - 1}")
                class_counts[c] += 1
                try:
                    cx, cy, w, h = map(float, f[1:])
                except ValueError:
                    err(f"{where}: non-numeric coordinates: {r!r}")
                    continue
                if w <= 0 or h <= 0:
                    err(f"{where}: non-positive box size w={w} h={h}")
                x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
                if min(x0, y0) < -EPS or max(x1, y1) > 1 + EPS:
                    err(f"{where}: box [{x0:.4f},{y0:.4f},{x1:.4f},{y1:.4f}] extends outside [0, 1]")
                n_box += 1
        orphans = sorted(set(lbls) - {p.stem for p in imgs})
        for o in orphans:
            err(f"[{split}] label file without an image: '{o}.txt'")
        rows_out.append((split, len(imgs), n_pos, n_bg, n_box, n_missing, len(orphans)))

    print()
    print(f"{'split':<6} {'images':>6} {'w/ boxes':>8} {'backgr.':>7} {'boxes':>5} {'no-label':>8} {'orphan-lbl':>10}")
    for row in rows_out:
        print(f"{row[0]:<6} {row[1]:>6} {row[2]:>8} {row[3]:>7} {row[4]:>5} {row[5]:>8} {row[6]:>10}")
    tot = [sum(r[i] for r in rows_out) for i in range(1, 7)]
    print(f"{'total':<6} {tot[0]:>6} {tot[1]:>8} {tot[2]:>7} {tot[3]:>5} {tot[4]:>8} {tot[5]:>10}")

    # ---- duplicates: exact (SHA-256), names, near (dHash) ------------------------------------
    print()
    sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in images.items()}
    dh = {k: dhash(p) for k, p in images.items()}
    ah = {k: ahash(p) for k, p in images.items()}
    keys = sorted(images)
    n_exact = n_near = n_name = 0
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            cross = a[0] != b[0]
            if cross and a[1] == b[1]:
                n_name += 1
                err(f"same file name in {a[0]} and {b[0]}: '{a[1]}'")
            if sha[a] == sha[b]:
                if cross:
                    n_exact += 1
                    err(f"identical image bytes: {a[0]}/'{a[1]}' == {b[0]}/'{b[1]}'")
                else:
                    warn(f"identical image bytes within {a[0]}: '{a[1]}' == '{b[1]}'")
                continue
            d = ham(dh[a], dh[b])
            if d <= DHASH_MAX:
                msg = (f"near-duplicate (dHash {d}, aHash {ham(ah[a], ah[b])}): "
                       f"{a[0]}/'{a[1]}' ~ {b[0]}/'{b[1]}'")
                if cross:
                    n_near += 1
                    err(msg)
                else:
                    warn(msg + " (same split)")
    stem_split = {stem: split for split, stem in keys}
    n_known = 0
    for x, y in KNOWN_NEAR_DUPLICATES:
        sx, sy = stem_split.get(x), stem_split.get(y)
        if sx and sy and sx != sy:
            n_known += 1
            err(f"known near-duplicate pair split across sets: {sx}/'{x}' ~ {sy}/'{y}'")
    print(f"cross-split: same file name={n_name}, identical bytes={n_exact}, "
          f"near-duplicates (dHash<={DHASH_MAX})={n_near}, known pairs split={n_known}")

    # ---- capture date (from "Screenshot YYYY-MM-DD ..." file names) vs. label --------------
    print()
    print("capture date (from file name) x content, all splits:")
    by_date: dict[tuple[str, str, str], int] = defaultdict(int)
    for (split, stem), p in images.items():
        m = re.search(r"(\d{4}-\d{2}-\d{2})", stem)
        lb = root / Path(cfg[split]).as_posix().replace("images", "labels", 1) / f"{stem}.txt"
        kind = ("spill" if lb.read_text(encoding="utf-8").strip() else "background") if lb.exists() else "no label"
        by_date[(m.group(1) if m else "unknown", split, kind)] += 1
    for date in sorted({k[0] for k in by_date}):
        parts = ", ".join(f"{s}/{k}={by_date[(date, s, k)]}" for s in SPLITS
                          for k in ("spill", "background", "no label") if by_date.get((date, s, k)))
        print(f"  {date}: {sum(v for k, v in by_date.items() if k[0] == date)} images ({parts})")

    print()
    print(f"class ids used in labels: {dict(sorted(class_counts.items()))} (names: {names_list})")
    print()
    print(f"RESULT: {len(errors)} error(s), {len(warns)} warning(s) -> {'FAIL' if errors else 'PASS'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
