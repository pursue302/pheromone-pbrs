"""B2 closeout: contact-geometry test on the validated snapshot simulator.

The original B2 ran candidates in a shadow env that (a) did not share the task
goal and (b) was polluted by the frame-stack history. This version simulates on
the real env with exact restore, and audits the potential table: hit rate, ties,
constant pools, and average-rank correlations.

For each state: K candidates x H steps -> end observation.
  alignment = cos(hand - puck, goal - puck)   (negative = pushing side)
  distance  = ||puck - goal||
Reported per class (aligned / reposition):
  - alignment of the Phi-argmax and the distance-argmax (ties averaged)
  - Spearman(score, -alignment) with average ranks
  - table hit rate, tie count, constant-pool count
"""
import json, os, sys
from pathlib import Path
import numpy as np
import gymnasium as gym
import metaworld  # noqa
from metaworld.policies.sawyer_push_v3_policy import SawyerPushV3Policy


from b1_closeout import Sim, load_potential, phi_fn, G  # noqa: E402

POT = str(Path(__file__).resolve().parent / "data/push_potential60.json")
OUT = str(Path(__file__).resolve().parent / "rerun")


def geom(o):
    hand, puck, goal = o[:3], o[4:7], o[-3:]
    a, b = hand[:2] - puck[:2], goal[:2] - puck[:2]
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return cos, float(np.linalg.norm(goal[:2] - puck[:2]))


def avg_rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x)
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    for v in np.unique(x):
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


def spear(x, y):
    rx, ry = avg_rank(x), avg_rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def main(states=40, k=12, h=10, w=20.0):
    pot, sha = load_potential(POT)
    phi = phi_fn(pot)
    table = pot["table"]
    sim = Sim()
    pol = SawyerPushV3Policy()
    rng = np.random.default_rng(0)

    rows, made = [], 0
    ep = 0
    while made < states and ep < 60:
        obs = sim.reset(ep)
        ep += 1
        for t in range(500):
            if made < states and t % 10 == 0:
                snap = sim.snap()
                base_a = pol.get_action(obs)
                pool = [np.clip(base_a + rng.normal(0, 0.15, 4), -1, 1)
                        for _ in range(k)]
                ends = [sim.simulate(snap, [c] * h) for c in pool]
                cos0, _ = geom(obs)
                cls = "aligned" if cos0 < 0 else "reposition"
                d = [geom(e)[1] for e in ends]
                ph = [phi(e) for e in ends]
                hits = sum(1 for e in ends
                           if table.get(str(tuple(int(i) for i in
                                       np.clip(((np.concatenate([e[:3] - e[4:7],
                                                                 e[4:7] - e[-3:]]) + pot["clip"]) / pot["res"]).astype(int),
                                                0, int(2 * pot["clip"] / pot["res"])))) ) is not None)
                sd = [-x for x in d]
                sp = [-x + w * (G ** h) * q for x, q in zip(d, ph)]
                n_tie_d = int(np.sum(np.isclose(sd, max(sd))))
                n_tie_p = int(np.sum(np.isclose(sp, max(sp))))
                i_d = int(np.argmax(sd))
                i_p = int(np.argmax(sp))
                align = [-geom(e)[0] for e in ends]      # higher = better
                rows.append(dict(cls=cls, cos0=cos0, k=k, h=h,
                                 hit_rate=hits / k, tie_d=n_tie_d, tie_p=n_tie_p,
                                 const_d=bool(np.allclose(sd, sd[0])),
                                 const_p=bool(np.allclose(sp, sp[0])),
                                 dist_align=float(align[i_d]), phi_align=float(align[i_p]),
                                 dist_pd=float(d[i_d]), phi_pd=float(d[i_p]),
                                 rho_d=spear(sd, align), rho_p=spear(sp, align)))
                made += 1
            a = pol.get_action(obs)
            obs, r, term, trunc, info = sim.env.step(a)
            if term or trunc:
                break
    for cls in ("aligned", "reposition"):
        sub = [r for r in rows if r["cls"] == cls]
        if not sub:
            continue
        tie = sum(1 for r in sub if r["tie_p"] > 1)
        const = sum(1 for r in sub if r["const_p"])
        rp = [r["rho_p"] for r in sub if r["rho_p"] is not None]
        rd = [r["rho_d"] for r in sub if r["rho_d"] is not None]
        print(f"{cls:10s} n={len(sub):2d} align dist {np.mean([r['dist_align'] for r in sub]):+.3f} "
              f"phi {np.mean([r['phi_align'] for r in sub]):+.3f} "
              f"phi_better {sum(1 for r in sub if r['phi_align'] > r['dist_align'])}/{len(sub)} "
              f"| rho dist {np.mean(rd):+.3f} phi {np.mean(rp):+.3f} "
              f"| hits {np.mean([r['hit_rate'] for r in sub]):.2f} "
              f"ties {tie} const {const}")
    json.dump(dict(rows=rows, sha256=sha, k=k, h=h, w=w,
                   n_demos=pot.get("n_demos"), bins=len(table)),
              open(os.path.join(OUT, "b2_geometry_rows.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
