#!/usr/bin/env python
"""End-to-end smoke test: dataset check -> short train -> evaluate (test split) -> detect.

Every step's combined stdout/stderr is saved to ``verification/logs/<step>.txt``.
The logs are the raw output with these documented clean-ups only (see ``sanitize``):
absolute path prefixes are replaced (repo folder -> ``<repo>``, home folder ->
``<home>``) so committed logs do not leak local user names; ANSI colour codes and
intermediate progress-bar redraws are removed; and a fixed list of repeated,
result-irrelevant environment warnings (``NOISE``) is dropped, with the number of
dropped lines written in each log header. No result line is ever filtered.

The weights produced by the training step are passed *explicitly* to evaluate and
detect, and their path, size, mtime and SHA-256 are recorded in
``logs/weights_info.txt``, so it is unambiguous which model was scored.

Usage (from the repo root, inside the project venv):
    python verification/run_smoke.py                 # defaults: 2 epochs, 320 px, CPU
    python verification/run_smoke.py --epochs 3 --imgsz 416 --device 0

This is a pipeline check, not a benchmark: a couple of CPU epochs cannot learn the task.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(os.path.abspath(__file__)).parents[1]
LOGS = REPO / "verification" / "logs"
NAME = "smoke"


# Environment warnings that repeat once per worker process and carry no information
# about the result. Each matching line is dropped; the number dropped is recorded
# in the log header.
NOISE = (
    re.compile(r"UserWarning: Failed to load image Python extension"),   # torchvision on long Windows paths
    re.compile(r"UserWarning: pkg_resources is deprecated"),              # setuptools<81 pin
    re.compile(r"^\s*(warn\(|import pkg_resources as pkg)\s*$"),          # second line of those warnings
    re.compile(r"FutureWarning: `torch\.cuda\.amp\.autocast"),            # torch 2.5 deprecation in YOLOv5
    re.compile(r"^\s*with torch\.cuda\.amp\.autocast\(amp\):\s*$"),
)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def sanitize(text: str) -> tuple[str, int]:
    """Replace absolute path prefixes, strip ANSI colours, collapse progress bars, drop NOISE.

    Returns (clean_text, number_of_noise_lines_dropped).
    """
    prefixes = {str(REPO): "<repo>", os.path.realpath(REPO): "<repo>", str(Path.home()): "<home>"}
    for p, rep in sorted(prefixes.items(), key=lambda kv: -len(kv[0])):
        for variant in {p, p.replace("\\", "/"), p.replace("\\", "\\\\")}:
            text = text.replace(variant, rep)
    # YOLOv5 occasionally builds mangled paths (e.g. joining two absolute paths);
    # collapse anything under <home> that ends in this repo's folder name.
    repo_names = "|".join(re.escape(n) for n in {REPO.name, Path(os.path.realpath(REPO)).name})
    text = re.sub(r"<home>[\\/][^\s'\"]*?[\\/](?:" + repo_names + r")(?=[\\/\s'\"]|$)", "<repo>", text)
    text = ANSI.sub("", text)
    kept, dropped = [], 0
    for line in text.replace("\r\n", "\n").split("\n"):
        # tqdm redraws a bar with carriage returns; keep only the final state
        segs = [s for s in line.split("\r") if s.strip()]
        line = segs[-1] if segs else ""
        if any(rx.search(line) for rx in NOISE):
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept), dropped


def run(step: str, args: list[str]) -> int:
    cmd = [sys.executable, *args]
    print(f"== {step}: {' '.join(args)}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode("utf-8", errors="replace")
    body, dropped = sanitize(out)
    header = (f"# command: python {' '.join(args)}\n# exit code: {p.returncode}\n"
              f"# finished: {dt.datetime.now().isoformat(timespec='seconds')}\n"
              f"# log cleaning: paths -> <repo>/<home>, ANSI colours and progress-bar redraws removed, "
              f"{dropped} repeated environment-warning lines dropped (see NOISE in run_smoke.py)\n\n")
    (LOGS / f"{step}.txt").write_text(sanitize(header)[0] + body, encoding="utf-8")
    print(f"   exit code {p.returncode} -> verification/logs/{step}.txt", flush=True)
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    LOGS.mkdir(parents=True, exist_ok=True)
    # Start from a clean slate so no stale run or label cache can be picked up.
    for sub in ("train", "val", "detect"):
        shutil.rmtree(REPO / "runs" / sub / NAME, ignore_errors=True)
    for cache in (REPO / "datasets").rglob("*.cache"):
        cache.unlink()

    import torch  # noqa: E402  (record versions of what actually ran)
    env_info = (f"python {platform.python_version()} on {platform.platform()}\n"
                f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}\n"
                f"yolov5 submodule commit: "
                + subprocess.run(["git", "-C", str(REPO / "yolov5"), "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip() + "\n")
    (LOGS / "environment.txt").write_text(sanitize(env_info)[0], encoding="utf-8")

    rc = run("check_dataset", ["verification/check_dataset.py"])
    if rc:
        return rc

    started = dt.datetime.now().timestamp()
    rc = run("train", ["scripts/train.py", "--epochs", str(a.epochs), "--imgsz", str(a.imgsz),
                       "--batch-size", str(a.batch_size), "--device", a.device, "--name", NAME])
    if rc:
        return rc

    best = REPO / "runs" / "train" / NAME / "weights" / "best.pt"
    if not best.is_file():
        print("ERROR: training finished but best.pt is missing", file=sys.stderr)
        return 1
    st = best.stat()
    fresh = st.st_mtime >= started
    info = (f"weights: {best}\nsize: {st.st_size} bytes\n"
            f"mtime: {dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds')}\n"
            f"train step started: {dt.datetime.fromtimestamp(started).isoformat(timespec='seconds')}\n"
            f"written by this training run: {fresh}\n"
            f"sha256: {hashlib.sha256(best.read_bytes()).hexdigest()}\n")
    (LOGS / "weights_info.txt").write_text(sanitize(info)[0], encoding="utf-8")
    if not fresh:
        print("ERROR: best.pt is older than this training run", file=sys.stderr)
        return 1

    common = ["--weights", str(best), "--imgsz", str(a.imgsz), "--device", a.device, "--name", NAME]
    rc = run("evaluate_test", ["scripts/evaluate.py", "--task", "test", *common])
    rc |= run("detect_test", ["scripts/detect.py", *common,
                              "--source", str(REPO / "datasets" / "Oil Spills Dataset" / "images" / "test"),
                              "--", "--save-txt", "--save-conf"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
