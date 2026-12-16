"""B closeout: paired, reproducible planner comparison on push-v3.

Protocol (frozen):
  ref      = clip(expert(obs) + N(0, sigma), -1, 1)          sigma = 0.6
  pool     = [ref] + [clip(ref + N(0, 0.35), -1, 1) for K-1]  K = 5
  simulate = H = 2 steps on the *real* env, restored between candidates
  dist     = argmin ||puck - goal||(end)
  phi      = argmax( -dist + w * gamma^H * Phi(end) ), w = 20, gamma = 0.99

All three arms share ref, pool, initial state, decision cadence and RNG streams.
Candidate simulation never advances the main trajectory: the full MjData, the
frame-stack history (_prev_obs) and the step counters are restored.

Modes:
  --mode episodes   --seeds 0..19 --arms actor dist phi
  --mode zero       checks that w = 0 reproduces the distance ordering exactly
  --mode verify     replay / candidate-order / goal checks

Outputs JSON under data/push/closeout/.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import gymnasium as gym
import metaworld  # noqa
from metaworld.policies.sawyer_push_v3_policy import SawyerPushV3Policy

OUT = str(Path(__file__).resolve().parent / "rerun")
os.makedirs(OUT, exist_ok=True)
FIELDS = ["qpos", "qvel", "act", "ctrl", "qacc_warmstart", "qfrc_applied",
          "xfrc_applied", "mocap_pos", "mocap_quat", "userdata", "sensordata",
          "time", "qacc"]
G = 0.99


class Sim:
    """Real env + exact snapshot/restore (physics, frame stack, counters)."""

    def __init__(self, seed=0):
        self.env = gym.make("Meta-World/MT1", env_name="push-v3", seed=seed,
                            max_episode_steps=500, disable_env_checker=True)
        self.u = self.env.unwrapped
        # candidate simulation must never trip the truncation guard
        self.u.max_path_length = 10 ** 9

    def reset(self, seed):
        obs, info = self.env.reset(seed=seed)
        return obs

    def _chain_counters(self):
        """Every wrapper that counts steps (this env has two TimeLimit layers)."""
        out, e = [], self.env
        while True:
            if hasattr(e, "_elapsed_steps"):
                out.append((e, e._elapsed_steps))
            if not hasattr(e, "env"):
                break
            e = e.env
        return out

    def snap(self):
        st = {f: np.array(getattr(self.u.data, f), copy=True)
              for f in FIELDS if hasattr(self.u.data, f)}
        prev = np.array(self.u._prev_obs, copy=True)
        sc = int(getattr(self.u, "_step_count", 0))
        cpl = int(getattr(self.u, "curr_path_length", 0))
        return st, prev, sc, cpl, self._chain_counters()

    def restore(self, s):
        st, prev, sc, cpl, counters = s
        for f, v in st.items():
            cur = getattr(self.u.data, f)
            if np.ndim(cur) == 0:
                setattr(self.u.data, f, v)
            else:
                cur[...] = v
        self.u._prev_obs = np.array(prev, copy=True)
        if hasattr(self.u, "_step_count"):
            self.u._step_count = sc
        if hasattr(self.u, "curr_path_length"):
            self.u.curr_path_length = cpl
        for e, v in counters:
            e._elapsed_steps = v

    def simulate(self, snap, actions):
        """Return the observation after `actions`, leaving the env restored."""
        self.restore(snap)
        o = None
        for a in actions:
            o, *_ = self.env.step(a)
        self.restore(snap)
        return np.asarray(o, dtype=float)


def load_potential(path):
    pot = json.load(open(path))
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return pot, sha


def phi_fn(pot):
    table, res, clip = pot["table"], pot["res"], pot["clip"]
    def f(o):
        feat = np.concatenate([o[:3] - o[4:7], o[4:7] - o[-3:]])
        idx = np.clip(((feat + clip) / res).astype(int), 0, int(2 * clip / res))
        return table.get(str(tuple(int(i) for i in idx)), 0.0)
    return f


def pd(o):
    return float(np.linalg.norm(o[4:6] - o[-3:-1]))


def policy_pool(ref, k, rng):
    return [ref] + [np.clip(ref + rng.normal(0, 0.35, 4), -1, 1) for _ in range(k - 1)]


def run_episode(sim, pol, phi, seed, k, h, w, arms, zero_check=False):
    obs = sim.reset(seed)
    done = False
    steps = decisions = 0
    total = 0.0
    ever = False
    first = None
    picks = []
    t0 = time.time()
    while not done:
        rng = np.random.default_rng((seed * 1_000_003 + decisions * 7919 + 13) % (2 ** 32))
        ref = np.clip(pol.get_action(obs) + rng.normal(0, 0.6, 4), -1, 1)
        snap = sim.snap()
        pool = policy_pool(ref, k, rng)
        ends = [sim.simulate(snap, [c] * h) for c in pool]
        ds = [pd(e) for e in ends]
        i_dist = int(np.argmin(ds))
        i_phi = int(np.argmax([-d + w * (G ** h) * phi(e) for d, e in zip(ds, ends)]))
        if zero_check:
            picks.append(dict(d=decisions, i_dist=i_dist, i_phi=i_phi))
            pick = i_dist
        else:
            pick = i_dist if arms == "dist" else i_phi if arms == "phi" else None
        action = ref if arms == "actor" else pool[pick]
        for _ in range(h):
            obs, r, term, trunc, info = sim.env.step(action)
            total += r
            steps += 1
            if info.get("success", 0):
                ever = True
                if first is None:
                    first = steps
            if term or trunc:
                done = True
                break
        if steps >= 500:
            done = True
        decisions += 1
    final = bool(info.get("success", 0))
    return dict(seed=seed, arm=("zero" if zero_check else arms), k=k, h=h,
                decisions=decisions, steps=steps, timeout=bool(not final and steps >= 500),
                ever_success=bool(ever), final_success=final, first_success=first,
                ret=float(total), wall_s=round(time.time() - t0, 2),
                picks=picks if zero_check else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["episodes", "zero", "verify"], default="episodes")
    ap.add_argument("--potential", default=str(Path(__file__).resolve().parent / "data/push_potential60.json"))
    ap.add_argument("--weight", type=float, default=20.0)
    ap.add_argument("--cands", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=2)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--arms", nargs="+", default=["actor", "dist", "phi"])
    a = ap.parse_args()

    pot, sha = load_potential(a.potential)
    phi = phi_fn(pot)
    sim = Sim()
    pol = SawyerPushV3Policy()
    cfg = dict(potential=os.path.basename(a.potential), sha256=sha,
               n_demos=pot.get("n_demos"), bins=len(pot["table"]),
               res=pot["res"], clip=pot["clip"], weight=a.weight, gamma=G,
               sigma_ref=0.6, cand_sigma=0.35, k=a.cands, h=a.horizon,
               episodes=a.seeds, arms=a.arms, mode=a.mode)
    json.dump(cfg, open(os.path.join(OUT, f"config_{a.mode}.json"), "w"), indent=1)

    if a.mode == "verify":
        seed = a.seeds[0]
        obs = sim.reset(seed)
        rng = np.random.default_rng(7)
        ref = np.clip(pol.get_action(obs) + rng.normal(0, .6, 4), -1, 1)
        pool = policy_pool(ref, a.cands, rng)
        snap = sim.snap()
        first = [sim.simulate(snap, [c] * a.horizon) for c in pool]
        again = [sim.simulate(snap, [c] * a.horizon) for c in pool]
        rev = [sim.simulate(snap, [c] * a.horizon) for c in pool[::-1]][::-1]
        rep = max(float(np.abs(x - y).max()) for x, y in zip(first, again))
        order = max(float(np.abs(x - y).max()) for x, y in zip(first, rev))
        goal = np.asarray(sim.u.goal, dtype=float).tolist()
        mc = np.asarray(sim.u.data.mocap_pos, dtype=float).tolist()
        res = dict(replay_max_abs=rep, order_max_abs=order, goal=goal, mocap=mc,
                   n_candidates=len(pool), seed=seed)
        json.dump(res, open(os.path.join(OUT, "verify.json"), "w"), indent=1)
        print(json.dumps(res, indent=1))
        return

    if a.mode == "zero":
        rows = [run_episode(sim, pol, phi, s, a.cands, a.horizon, 0.0, None, True)
                for s in a.seeds]
        bad = sum(1 for r in rows for p in r["picks"] if p["i_dist"] != p["i_phi"])
        tot = sum(len(r["picks"]) for r in rows)
        json.dump(rows, open(os.path.join(OUT, "zero_weight_rows.json"), "w"), indent=1)
        print(f"decisions {tot}  pick mismatches {bad}")
        return

    rows = []
    for arm in a.arms:
        for s in a.seeds:
            r = run_episode(sim, pol, phi, s, a.cands, a.horizon, a.weight, arm)
            rows.append(r)
            print(f"{arm:6s} seed {s:2d} final {r['final_success']} "
                  f"ever {r['ever_success']} first {r['first_success']} "
                  f"steps {r['steps']}", flush=True)
    json.dump(rows, open(os.path.join(OUT, "episode_rows.json"), "w"), indent=1)
    for arm in a.arms:
        sub = [r for r in rows if r["arm"] == arm]
        print(f"{arm:6s} final {sum(r['final_success'] for r in sub)}/{len(sub)}  "
              f"ever {sum(r['ever_success'] for r in sub)}/{len(sub)}")


if __name__ == "__main__":
    main()
