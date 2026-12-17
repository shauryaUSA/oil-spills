#!/usr/bin/env python
"""Summarise the 2023 offline Comet logs (.cometml-runs/*.zip).

The zips are no longer tracked, so they are read from git history (default:
the ``master`` commit) with ``git show``. For each run this prints the outcome
(Comet's recorded error, if any), the YOLOv5 command line, and every non-system
metric logged. It deliberately prints no host names, IPs or paths.

Usage:  python verification/summarize_comet.py [git-ref]
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(os.path.abspath(__file__)).parents[1]


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else "master"
    names = [n for n in git("ls-tree", "--name-only", f"{ref}:.cometml-runs").decode().split() if n.endswith(".zip")]
    print(f"{len(names)} Comet archives at {ref}:.cometml-runs/\n")
    outcomes: Counter[str] = Counter()
    metric_runs = 0
    for n in sorted(names):
        data = git("show", f"{ref}:.cometml-runs/{n}")
        zf = zipfile.ZipFile(io.BytesIO(data))
        files = zf.namelist()
        if not files:
            outcomes["empty archive"] += 1
            print(f"{n}: empty archive")
            continue
        exp = json.loads(zf.read("experiment.json"))
        err = exp.get("customer_error_message") or "no error recorded"
        cmd, metrics = None, {}
        for line in zf.read("messages.json").decode("utf-8").splitlines():
            pl = json.loads(line)["payload"]
            if "env_details" in pl:
                cmd = " ".join(pl["env_details"]["command"])
            m = pl.get("metric")
            if m and not m["metricName"].startswith("sys."):
                metrics.setdefault(m["metricName"], []).append(m["metricValue"])
        outcomes[err] += 1
        metric_runs += bool(metrics)
        print(f"{n}: {err}\n    command: {cmd}")
        for k, v in sorted(metrics.items()):
            print(f"    metric {k}: last={v[-1]} (n={len(v)})")
    print("\nOutcome counts:")
    for k, v in outcomes.most_common():
        print(f"  {v:>2}  {k}")
    print(f"\nRuns that logged any non-system metric: {metric_runs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
