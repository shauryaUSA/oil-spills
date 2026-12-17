"""Shared helpers for the train / evaluate / detect wrappers.

The scripts in this folder are thin, cross-platform front-ends to the scripts in
the pinned ``yolov5/`` git submodule. They fill in this project's defaults
(dataset config, model config, starting weights, output folder) with absolute
paths, so they can be run from any working directory, and then hand every
remaining argument straight through to YOLOv5.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(os.path.abspath(__file__)).parents[1]
YOLOV5_DIR = REPO_ROOT / "yolov5"
DATASET_YAML = REPO_ROOT / "dataset.yaml"
MODEL_YAML = REPO_ROOT / "yolov5.yaml"
PRETRAINED_WEIGHTS = REPO_ROOT / "yolov5s.pt"
RUNS_DIR = REPO_ROOT / "runs"
DATASET_DIR = REPO_ROOT / "datasets" / "Oil Spills Dataset"


def ensure_yolov5() -> None:
    """Exit with a helpful message if the yolov5 submodule is not checked out."""
    if not (YOLOV5_DIR / "train.py").is_file():
        sys.exit(
            "error: the yolov5/ submodule is missing or empty.\n"
            "Run:  git submodule update --init --depth 1\n"
            "(on Windows with a long checkout path, add  -c core.longpaths=true  after git)"
        )


def prepare_data_yaml(data: str) -> str:
    """Return a dataset yaml whose ``path`` is absolute.

    ``dataset.yaml`` uses ``path: ../datasets/...``, which YOLOv5 resolves
    relative to the ``yolov5/`` folder. That works when YOLOv5 is called directly,
    but it depends on YOLOv5's own idea of where it lives. To be independent of
    the working directory (and of symlinks/junctions), the wrappers resolve the
    path here and hand YOLOv5 a copy under ``runs/.data/``. Yaml files without a
    relative ``path`` key are passed through unchanged.
    """
    import yaml  # PyYAML, installed with requirements.txt

    src = Path(data)
    if not src.is_file():
        return data  # let YOLOv5 report it (or download a named dataset)
    cfg = yaml.safe_load(src.read_text(encoding="utf-8")) or {}
    rel = cfg.get("path")
    if not rel or Path(rel).is_absolute():
        return data
    cfg["path"] = os.path.normpath(YOLOV5_DIR / rel)
    if not Path(cfg["path"]).is_dir():
        sys.exit(f"error: dataset folder not found: {cfg['path']}")
    out = RUNS_DIR / ".data" / src.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return str(out)


FINISHED_MARKERS = ("results.csv", "results.png", "weights/last.pt", "weights/best.pt")


def finished_runs() -> list[Path]:
    """Training runs under runs/train/ that ran to completion.

    A run counts as finished only if it has every file in FINISHED_MARKERS.
    YOLOv5 writes results.png in its on_train_end hook, so interrupted or
    still-running runs (which can already have a best.pt) are skipped. Runs
    trained with --noplots never get results.png; pass --weights for those.
    """
    runs = [d for d in (RUNS_DIR / "train").glob("*") if d.is_dir()
            and all((d / m).is_file() for m in FINISHED_MARKERS)]
    return sorted(runs, key=lambda d: (d / "results.png").stat().st_mtime)


def resolve_weights(weights: str | None) -> str:
    """Pick the weights to evaluate / run.

    An explicit ``--weights`` wins. Otherwise use best.pt from the most recently
    *finished* training run (see finished_runs), and print which run and file
    were chosen. There is never a silent fallback to the generic COCO yolov5s.pt,
    which has no oil-spill class.
    """
    if weights:
        p = Path(weights)
        if p.is_file():
            print(f"[info] weights: {p} (mtime {_mtime(p)})")
        return weights
    runs = finished_runs()
    if not runs:
        sys.exit(
            "error: no finished training run found under runs/train/ (a finished run has "
            + ", ".join(FINISHED_MARKERS) + ").\n"
            "Train first (python scripts/train.py) or pass --weights PATH."
        )
    best = runs[-1] / "weights" / "best.pt"
    print(f"[info] no --weights given; using the most recently finished run: {runs[-1]}")
    print(f"[info] weights: {best} (mtime {_mtime(best)})")
    return str(best)


def _mtime(p: Path) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")


def run_yolov5(script: str, args: list[str]) -> int:
    """Run ``yolov5/<script>`` with the current interpreter and return its exit code."""
    ensure_yolov5()
    cmd = [sys.executable, str(YOLOV5_DIR / script), *args]
    print("[run]", subprocess.list2cmdline(cmd), flush=True)
    env = os.environ.copy()
    # Keep YOLOv5 from trying to pip-install packages at runtime; everything it
    # needs is listed in requirements.txt.
    env.setdefault("YOLOv5_AUTOINSTALL", "False")
    return subprocess.call(cmd, cwd=REPO_ROOT, env=env)
