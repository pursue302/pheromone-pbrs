"""AntMaze candidate planning with spatial pheromone from successful paths."""

import time
from collections import deque

import gymnasium as gym
import gymnasium_robotics  # Registers the AntMaze environments.
import mujoco
import numpy as np

from complex_io import DATA_DIR, DEADLINE, read_json, write_json

G = 0.99


class Task:
    """Use a fixed goal and route waypoints on Medium or Large."""

    def __init__(self, maze):
        self.limit = 500 if maze == "Medium" else 700
        self.env = gym.make(
            f"AntMaze_{maze}-v5",
            continuing_task=False,
            max_episode_steps=self.limit,
            include_cfrc_ext_in_observation=False,
        )
        self.env.unwrapped.position_noise_range = 0.1
        self.map = self.env.unwrapped.maze
        self.ant = self.env.unwrapped.ant_env
        self.sim = mujoco.MjData(self.ant.model)
        self.goal = (1, 6) if maze == "Medium" else (1, 9)

        # Search from the goal so each open cell knows its next route waypoint.
        self.next = {}
        self.depth = {self.goal: 0}
        frontier = deque([self.goal])
        while frontier:
            node = frontier.popleft()
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                cell = (node[0] + dr, node[1] + dc)
                if self.map.maze_map[cell[0]][cell[1]] != 1 and cell not in self.depth:
                    self.depth[cell] = 1 + self.depth[node]
                    self.next[cell] = node
                    frontier.append(cell)

        self.centers = {cell: self.map.cell_rowcol_to_xy(cell) for cell in self.depth}
        if maze == "Medium":
            self.starts = [(3, 4), (6, 1)]
        else:
            self.starts = [
                min(self.depth, key=lambda cell: abs(self.depth[cell] - 6)),
                max(self.depth, key=self.depth.get),
            ]

    def reset(self, tier, seed):
        options = dict(goal_cell=np.array(self.goal), reset_cell=np.array(self.starts[tier]))
        self.obs, _ = self.env.reset(seed=seed, options=options)
        self.rng = np.random.default_rng(seed + 137)

    def target(self):
        xy = self.obs["achieved_goal"]
        cell = tuple(self.map.cell_xy_to_rowcol(xy))
        if cell not in self.depth:
            cell = min(self.depth, key=lambda key: np.linalg.norm(self.centers[key] - xy))
        next_cell = self.next.get(cell, self.goal)
        return self.obs["desired_goal"] if next_cell == self.goal else self.centers[next_cell]

    def choose(self, target, n, field, arm, weight, rank=0):
        """Score two-block torque candidates in a separate MuJoCo state."""
        candidates = self.rng.choice([-1.0, 1.0], (n, 2, 8))
        scores = np.zeros(n)
        end_states = np.zeros((n, 6))
        data = self.ant.data
        sim = self.sim
        for index, blocks in enumerate(candidates):
            sim.qpos[:] = data.qpos
            sim.qvel[:] = data.qvel
            sim.qacc_warmstart[:] = data.qacc_warmstart
            mujoco.mj_forward(self.ant.model, sim)
            for block in blocks:
                sim.ctrl[:] = block
                mujoco.mj_step(self.ant.model, sim, nstep=5 * self.ant.frame_skip)
                scores[index] -= np.linalg.norm(sim.qpos[:2] - target)
            end_states[index] = features(sim)

        # The initial potential is the same for every candidate. Ranking needs only its tail.
        if arm != "none":
            scores += weight * G**10 * field(end_states, arm, self.obs["desired_goal"])
        order = np.argsort(-scores, kind="stable")
        return candidates[order[rank], 0]

    def roll(self, tier, seed, n, field, arm, weight, cap=None):
        self.reset(tier, seed)
        path = []
        while True:
            if time.time() > DEADLINE:
                raise TimeoutError("AntMaze run reached its deadline")
            action = self.choose(self.target(), n, field, arm, weight)
            # Execute the first block in the real simulator before replanning.
            for _ in range(5):
                path.append(features(self.ant.data))
                self.obs, reward, terminated, truncated, _ = self.env.step(action)
                if terminated or truncated or (cap is not None and len(path) >= cap):
                    return np.array(path), bool(reward)


def features(data):
    """Return planar position and velocity, body height, and uprightness."""
    return np.array([
        *data.qpos[:2],
        *data.qvel[:2],
        data.qpos[2],
        1 - 2 * (data.qpos[4] ** 2 + data.qpos[5] ** 2),
    ])


class Memory:
    """Store weighted progress, fading mass, and count per spatial bin."""

    def __init__(self):
        self.data = {}

    def add(self, path):
        for row in self.data.values():
            row[:2] *= 0.99

        # Repeated visits overwrite earlier ones, so each bin gets one deposit.
        bins = np.floor(path[:, :2]).astype(int)
        last_visit = {tuple(cell): step for step, cell in enumerate(bins)}
        for cell, step in last_visit.items():
            entry = self.data.setdefault(cell, np.zeros(3))
            remaining = len(path) - 1 - step
            entry += [np.exp(-remaining / 160) / len(path), 1 / len(path), 1]


def surface(memory, grid):
    total = np.zeros(grid.shape[:2])
    mass = total.copy()
    count = total.copy()
    for cell, (value, weight, visits) in memory.data.items():
        kernel = np.exp(-np.sum((grid - np.asarray(cell) - 0.5) ** 2, axis=-1) / 4.5)
        total += kernel * value
        mass += kernel * weight
        count += kernel * visits
    return total / np.maximum(mass, 1e-14), count


def make_field(anchor, recent, quantile, grid):
    """Freeze a snapshot of the smoothed fields used to score one rollout."""
    static, _ = surface(anchor, grid)
    dynamic, count = surface(recent, grid)
    beta = 0.5 * count / (5 + count)
    tables = {
        "static": static,
        "dynamic": dynamic,
        "gate": (1 - beta) * static + beta * dynamic,
        "fixed50": 0.5 * (static + dynamic),
    }

    def score(states, arm, goal):
        xy = states[:, :2] + 0.3 * np.clip(states[:, 2:4], -3, 3)
        deficit = np.maximum(quantile - states[:, 4:], 0)
        viable = np.exp(-np.sum(deficit**2 / [0.02, 0.16], axis=1))
        if arm == "posture":
            return viable
        if arm in ("distance", "distance_pose"):
            distance = np.exp(-np.linalg.norm(xy - goal, axis=1) / 8)
            return distance * (viable if arm == "distance_pose" else 1.0)

        # Bilinear interpolation on the half-unit grid.
        x, y = np.clip((xy.T + 32) * 2, 0, 127.9999)
        i, j = x.astype(int), y.astype(int)
        u, v = x - i, y - j
        table = tables[arm]
        value = (
            (1 - u) * (1 - v) * table[j, i]
            + u * (1 - v) * table[j, i + 1]
            + (1 - u) * v * table[j + 1, i]
            + u * v * table[j + 1, i + 1]
        )
        return value * viable

    return score


def teacher_demonstrations(maze):
    """Collect up to three successes per tier using the 36-candidate teacher."""
    task = Task(maze)
    episodes = []
    try:
        for tier in (0, 1):
            hits = 0
            for index in range(16):
                seed = 710_000 + tier * 100 + index
                path, success = task.roll(tier, seed, 36, None, "none", 0)
                episodes.append(dict(
                    tier=tier, ok=success, steps=len(path), states=path.tolist() if success else [],
                ))
                hits += success
                if hits >= 3:
                    break
    finally:
        task.env.close()
    return episodes


def job(config, output_dir, candidates_n=12, record_paths=False):
    maze, arm, weight, seed, bank, evaluation_resets, _ = config
    destination = output_dir / f"{maze}_{arm}_{weight}_{seed}.json"
    task = Task(maze)
    try:
        anchor = Memory()
        recent = Memory()
        demos = read_json(DATA_DIR / f"{maze}_teacher.json")
        good = [np.array(episode["states"]) for episode in demos if episode["ok"]]
        for path in good:
            anchor.add(path)
        quantile = np.quantile(np.concatenate(good)[:, 4:], 0.15, axis=0)
        axis = np.linspace(-32, 32, 129)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1)

        rows = []
        traces = []
        for tier in (0, 1):
            used = episode = 0
            while used < 1000:
                field = make_field(anchor, recent, quantile, grid) if arm != "none" else None
                reset_seed = 2_000_000 + 10_000 * seed + tier * 100 + episode
                path, success = task.roll(tier, reset_seed, candidates_n, field, arm, weight, 1000 - used)
                if success:
                    recent.add(path)
                rows.append([True, tier, len(path), success])
                used += len(path)
                episode += 1

        # Freeze online deposits and evaluate on a separate reset bank.
        field = make_field(anchor, recent, quantile, grid) if arm != "none" else None
        for tier in (0, 1):
            for index in range(evaluation_resets):
                reset_seed = bank + 10_000 * seed + tier * 100 + index
                path, success = task.roll(tier, reset_seed, candidates_n, field, arm, weight)
                rows.append([False, tier, len(path), success])
                if record_paths and tier == 1:
                    traces.append(dict(
                        reset_seed=reset_seed, ok=success, goal=task.obs["desired_goal"].tolist(),
                        trajectory=np.round(path, 4).tolist(),
                    ))

        far = [row for row in rows if not row[0] and row[1] == 1]
        stats = [sum(row[3] for row in far), sum(G ** (row[2] - 1) * row[3] for row in far)]
        payload = dict(
            config=config, candidates=candidates_n, starts=task.starts,
            depths=[task.depth[cell] for cell in task.starts], rows=rows, stats=stats,
        )
        if traces:
            payload.update(
                traces=traces, grid=task.map.maze_map, cell_size=task.map.maze_size_scaling,
                x_center=task.map.x_map_center, y_center=task.map.y_map_center,
            )
        write_json(destination, payload)
        return stats
    finally:
        task.env.close()
