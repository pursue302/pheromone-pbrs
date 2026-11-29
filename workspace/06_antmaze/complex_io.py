"""Paths for frozen AntMaze inputs and fresh experiment outputs."""

import json
import os
from pathlib import Path
from tempfile import mkdtemp

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RUNS_DIR = HERE.parents[1] / "runs" / "antmaze"
DEADLINE = float(os.environ.get("ANTMAZE_DEADLINE_EPOCH", "inf"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def new_output(path, label):
    if path is None:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix=f"{label}-", dir=RUNS_DIR))
    target = path.resolve()
    for protected in (DATA_DIR, HERE / "legacy_u_maze"):
        if target == protected or protected in target.parents:
            raise ValueError(f"Choose an output directory outside {protected}")
    target.mkdir(parents=True)
    return target
