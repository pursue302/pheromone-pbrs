"""Replay the unusually fast GeneratedB goal arrival and record its physical path."""

import argparse
from pathlib import Path

import numpy as np

from complex_io import new_output, write_json
from complex_transfer import SegmentTrails, TransferTask, field_for, source_memory


def replay():
    task = TransferTask("GeneratedB")
    anchor, posture = source_memory()
    online = SegmentTrails()
    try:
        # Match the training and first far reset of transfer confirmation seed 154.
        for tier in (0, 1):
            used = episode = 0
            while used < 1000:
                field = field_for(task, anchor, online, posture)
                seed = 25_200_000 + 154 * 10_000 + tier * 100 + episode
                path, success = task.roll(tier, seed, 12, field, "gate", 4, 1000 - used)
                online.extract(task, path, success, task.obs["desired_goal"])
                used += len(path)
                episode += 1

        field = field_for(task, anchor, online, posture)
        path, success = task.roll(1, 29_100_000 + 154 * 10_000 + 100, 12, field, "gate", 4)
        xy = np.vstack((path[:, :2], task.obs["achieved_goal"]))
        jumps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        largest_jump = int(jumps.argmax())
        cells = [tuple(map(int, task.map.cell_xy_to_rowcol(point))) for point in xy]
        return {
            "steps": len(path),
            "success": success,
            "max_distance_per_step": float(jumps[largest_jump]),
            "largest_jump_at": largest_jump,
            "largest_jump": xy[largest_jump:largest_jump + 2].tolist(),
            "start": xy[0].tolist(),
            "goal": task.obs["desired_goal"].tolist(),
            "cells": [cell for i, cell in enumerate(cells) if i == 0 or cell != cells[i - 1]],
            "max_height": float(path[:, 4].max()),
        }
    finally:
        task.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    output_dir = new_output(args.out, "generated-b-audit")
    report = replay()
    path = output_dir / "GeneratedB_fast_success_audit.json"
    write_json(path, report)
    print(f"Goal reached: {report['success']}; steps: {report['steps']}")
    print(path)


if __name__ == "__main__":
    main()
