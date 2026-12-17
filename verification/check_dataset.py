#!/usr/bin/env python
"""Integrity checks for the Oil Spills Dataset.

Checks, and reports every problem it finds (it never edits the data):
  1. train/val/test image sets do not overlap, by file name and by SHA-256 content hash
     (also flags duplicate images *within* a split).
  2. every image has a label file; every label file has an image (orphans are reported).
  3. every label row is valid YOLO format: 5 fields, integer class id in range(nc),
     cx/cy/w/h are numbers in [0, 1], w and h > 0.
  4. obj.names, dataset.yaml (nc / names) and the class ids used in labels all agree.

Exit code is 0 only if there are no ERRORs. WARNs (e.g. images without a label file,
which YOLOv5 treats as background images) do not fail the check.

Usage:  python verification/check_dataset.py
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(os.path.abspath(__file__)).parents[1]
DATA_YAML = REPO / "dataset.yaml"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

errors: list[str] = []
warns: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)
    print("ERROR:", msg)


def warn(msg: str) -> None:
    warns.append(msg)
    print("WARN: ", msg)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    # dataset.yaml's path is relative to yolov5/ (YOLOv5's convention); compute it without needing the submodule
    root = Path(os.path.normpath(REPO / "yolov5" / cfg["path"]))
    print(f"dataset.yaml: {DATA_YAML.relative_to(REPO)}")
    print(f"dataset root: {root.relative_to(REPO)}")
    if not root.is_dir():
        err(f"dataset root does not exist: {root}")
        return 1

    # ---- 4. class-name agreement -------------------------------------------------
    nc = cfg.get("nc")
    names = cfg.get("names")
    names_list = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    print(f"dataset.yaml nc={nc} names={names_list}")
    if nc is not None and nc != len(names_list):
        err(f"dataset.yaml nc={nc} but {len(names_list)} names")
    nc = len(names_list)
    obj_names = root / "obj.names"
    if obj_names.exists():
        on = [l.strip() for l in obj_names.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"obj.names: {on}")
        if on != names_list:
            err(f"obj.names {on} != dataset.yaml names {names_list}")
    else:
        warn("obj.names not found")
    model_yaml = REPO / "yolov5.yaml"
    if model_yaml.exists():
        mnc = yaml.safe_load(model_yaml.read_text(encoding="utf-8")).get("nc")
        print(f"yolov5.yaml nc={mnc}")
        if mnc != nc:
            err(f"yolov5.yaml nc={mnc} != dataset nc={nc}")

    # ---- per split ----------------------------------------------------------------
    split_names: dict[str, set[str]] = {}
    split_hashes: dict[str, dict[str, str]] = {}
    class_counts: dict[int, int] = defaultdict(int)
    print()
    print(f"{'split':<6} {'images':>6} {'labelled':>8} {'w/ boxes':>8} {'backgr.':>7} {'boxes':>5} {'no-label':>8} {'orphan-lbl':>10}")
    for split in ("train", "val", "test"):
        img_dir = root / cfg[split]
        # YOLOv5 rule: labels live where the image path has /images/ swapped for /labels/
        lbl_dir = root / Path(cfg[split]).as_posix().replace("images", "labels", 1)
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")}
        split_names[split] = {p.name for p in imgs}
        hashes: dict[str, str] = {}
        n_lab = n_pos = n_bg = n_box = n_missing = 0
        for im in imgs:
            h = sha256(im)
            if h in hashes.values():
                dup = [k for k, v in hashes.items() if v == h][0]
                warn(f"[{split}] duplicate image content within split: '{im.name}' == '{dup}'")
            hashes[im.name] = h
            lb = lbls.get(im.stem)
            if lb is None:
                n_missing += 1
                n_bg += 1
                warn(f"[{split}] no label file for '{im.name}' (YOLOv5 treats it as a background image)")
                continue
            n_lab += 1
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
                for name, v in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
                    if not 0.0 <= v <= 1.0:
                        err(f"{where}: {name}={v} outside [0, 1]")
                if w <= 0 or h <= 0:
                    err(f"{where}: non-positive box size w={w} h={h}")
                n_box += 1
        orphans = sorted(set(lbls) - {p.stem for p in imgs})
        for o in orphans:
            warn(f"[{split}] label file without an image: '{o}.txt'")
        split_hashes[split] = hashes
        print(f"{split:<6} {len(imgs):>6} {n_lab:>8} {n_pos:>8} {n_bg:>7} {n_box:>5} {n_missing:>8} {len(orphans):>10}")

    # ---- 1. overlap between splits ------------------------------------------------
    print()
    splits = list(split_names)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            by_name = split_names[a] & split_names[b]
            ha = {v: k for k, v in split_hashes[a].items()}
            by_hash = [(ha[h], k) for k, h in split_hashes[b].items() if h in ha]
            print(f"overlap {a}/{b}: by filename={len(by_name)}, by SHA-256={len(by_hash)}")
            for n in sorted(by_name):
                err(f"same filename in {a} and {b}: '{n}'")
            for x, y in by_hash:
                err(f"identical image content in {a} ('{x}') and {b} ('{y}')")

    print()
    print(f"class ids used in labels: {dict(sorted(class_counts.items()))} (names: {names_list})")
    unused = [i for i in range(nc) if i not in class_counts]
    if unused:
        warn(f"classes never used in labels: {unused}")
    print()
    print(f"RESULT: {len(errors)} error(s), {len(warns)} warning(s) -> {'FAIL' if errors else 'PASS'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
