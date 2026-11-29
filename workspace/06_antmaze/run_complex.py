"""Reproduce one seed of a locked AntMaze experiment."""

import argparse
from math import isfinite
from pathlib import Path

from complex_io import DATA_DIR, new_output, read_json, write_json

MAZES = ("Medium", "Large", "GeneratedA", "GeneratedB")
SPATIAL = ("none", "gate", "static", "dynamic", "distance", "posture", "distance_pose")
ARMS = {
    "planning": (*SPATIAL, "fixed50"),
    "sarsa": SPATIAL,
    "training": SPATIAL,
    "training-replication": ("none", "gate"),
    "exact": SPATIAL,
    "transfer": ("none", "gate", "static", "dynamic", "posture", "distance_pose",
                 "terminal_local", "segment_nopose"),
    "options": ("none", "gate", "static", "dynamic", "distance", "geodesic", "diffuse", "full"),
    "novel": ("none", "gate", "static", "distance_pose"),
    "coverage": ("none", "gate", "posture", "coverage", "coverage_pose"),
}

# Stage, first registered seed, evaluation seed bank, and resets per start.
DEFAULTS = {
    "planning": ("confirmation", 31, 5_100_000, 8),
    "sarsa": ("sarsa_confirm", 61, 11_000_000, 6),
    "training": ("learner_confirm", 81, 17_000_000, 6),
    "training-replication": ("learner_replicate", 231, 43_100_000, 6),
    "exact": ("exact_confirm", 121, 23_000_000, 6),
    "transfer": ("transfer_confirm", 151, 29_100_000, 5),
    "options": ("option_confirm", 181, 35_100_000, 5),
    "novel": ("novel_start_confirm", 101, 19_100_000, 2),
    "coverage": ("novel_coverage", 211, 38_100_000, 1),
}


def locked_weight(protocol, maze):
    if protocol in ("planning", "novel"):
        return read_json(DATA_DIR / "locked.json")[maze]
    if protocol == "exact":
        return read_json(DATA_DIR / "exact_lock.json")[maze]
    if protocol == "transfer":
        return read_json(DATA_DIR / "transfer_lock.json")["weight"]
    if protocol in ("training", "training-replication"):
        return read_json(DATA_DIR / f"{maze}_learner_lock.json")["scale"]
    if protocol == "coverage":
        return read_json(DATA_DIR / "coverage_protocol.json")["weight"]
    lock = "option" if protocol == "options" else "sarsa"
    return read_json(DATA_DIR / f"{maze}_{lock}_lock.json")["weight"]


def run(protocol, config, output_dir, candidates, trace):
    if protocol == "planning":
        from complex_study import job

        return job(config, output_dir, candidates_n=candidates, record_paths=trace)
    if protocol == "coverage":
        from complex_coverage import run as run_coverage

        return run_coverage(config, output_dir)
    if protocol in ("sarsa", "novel"):
        from complex_sarsa import run as run_sarsa

        return run_sarsa(config, output_dir, novel_starts=protocol == "novel")
    if protocol == "exact":
        from complex_exact import job

        return job(config, output_dir)
    if protocol in ("training", "training-replication"):
        from complex_learner import worker

        return worker(config, output_dir)
    if protocol == "transfer":
        from complex_transfer import job

        return job(config, output_dir)

    from complex_option_planner import run as run_options

    return run_options(config, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maze", choices=MAZES, required=True)
    parser.add_argument("--protocol", choices=ARMS, default="planning")
    parser.add_argument("--arm", choices=sorted(set().union(*ARMS.values())), default="gate")
    parser.add_argument("--placement", choices=("both", "td", "planning"),
                        help="SARSA and exact only; defaults to both")
    parser.add_argument("--seed", type=int, help="Training seed (default: first registered seed)")
    parser.add_argument("--bank", type=int, help="Evaluation seed bank (default: locked bank)")
    parser.add_argument("--episodes", type=int, help="Evaluation resets per start (default: locked count)")
    parser.add_argument("--strength", type=float, help="Override the locked shaping weight")
    parser.add_argument("--candidates", type=int, default=12, help="Candidates per decision in planning")
    parser.add_argument("--trace", action="store_true", help="Save the far-start paths in planning")
    parser.add_argument("--verify-reference", action="store_true",
                        help="Check replayed episode lengths and outcomes against the frozen record")
    parser.add_argument("--out", type=Path, help="New output directory (default: a new folder in runs/antmaze)")
    parser.add_argument("--collect-teacher", action="store_true",
                        help="Collect a fresh teacher dataset for Medium or Large in the output directory")
    args = parser.parse_args()

    if args.collect_teacher:
        if args.maze not in MAZES[:2]:
            parser.error("teacher collection requires Medium or Large")
        if args.verify_reference:
            parser.error("--verify-reference is for the experiment replay")
        from complex_study import teacher_demonstrations

        try:
            out = new_output(args.out, f"teacher-{args.maze.lower()}")
        except (ValueError, FileExistsError) as error:
            parser.error(str(error))
        destination = out / f"{args.maze}_teacher.json"
        write_json(destination, teacher_demonstrations(args.maze))
        print(destination)
        return

    protocol = args.protocol
    if args.maze not in MAZES[:2] and protocol != "transfer":
        parser.error("generated layouts require --protocol transfer")
    if args.arm not in ARMS[protocol]:
        parser.error(f"supported arms for {protocol}: {', '.join(ARMS[protocol])}")
    if protocol != "planning" and (args.trace or args.candidates != 12):
        parser.error("--trace and --candidates require --protocol planning")
    if args.placement and protocol not in ("sarsa", "exact"):
        parser.error("--placement requires --protocol sarsa or exact")

    stage, seed, bank, episodes = DEFAULTS[protocol]
    seed = seed if args.seed is None else args.seed
    bank = bank if args.bank is None else args.bank
    episodes = episodes if args.episodes is None else args.episodes
    if min(seed, bank) < 0 or episodes < 1 or args.candidates < 1:
        parser.error("seeds must be nonnegative, and episodes and candidates must be positive")
    if protocol == "planning" and args.candidates in (6, 24):
        stage = f"compute_{args.candidates}"
    if args.trace:
        stage = "paths"

    weight = args.strength if args.strength is not None else locked_weight(protocol, args.maze)
    if not isfinite(weight):
        parser.error("--strength must be finite")
    if args.arm in ("none", "full"):
        weight = 0
    mode = args.placement or ("planning" if protocol in ("novel", "coverage") else "both")
    if args.arm == "none":
        mode = "none"
    config = (args.maze, args.arm, weight, seed, bank, episodes, stage)
    if protocol in ("sarsa", "exact", "novel", "coverage"):
        config = (args.maze, mode, *config[1:])
    if protocol in ("training", "training-replication"):
        config = (*config, 2000)

    reference = None
    if args.verify_reference:
        reference = next(
            (record for record in read_json(DATA_DIR / f"{stage}.json").values()
             if record["config"] == list(config) and record.get("candidates", args.candidates) == args.candidates),
            None,
        )
        if reference is None:
            parser.error(f"no uploaded seed record matches this configuration in {stage}")

    try:
        output_dir = new_output(args.out, f"{protocol}-{args.maze.lower()}")
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    successes, total_return = run(protocol, config, output_dir, args.candidates, args.trace)
    record_path, = output_dir.glob("*.json")
    record = read_json(record_path)
    far_episodes = sum(not is_training and tier == 1 for is_training, tier, _, _ in record["rows"])
    print(f"Far successes: {successes}/{far_episodes}; "
          f"mean original discounted return: {total_return / far_episodes:.5f}")
    print(record_path)
    if reference is not None:
        if record["rows"] != reference["rows"]:
            expected_successes, expected_return = reference["stats"]
            raise SystemExit(
                f"Episode rows differ from {stage}. "
                f"The reference has {expected_successes}/{far_episodes} far successes "
                f"and mean original discounted return {expected_return / far_episodes:.5f}."
            )
        print("All training and evaluation episode rows match the frozen reference.")


if __name__ == "__main__":
    main()
