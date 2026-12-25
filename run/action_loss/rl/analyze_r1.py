"""RL round 1 gate (plan_final_mask.md §0.10): do the 6 candidate masks contain goals that beat ground truth?

Rollouts (run_r1.sh): 400 al_train contexts x (t50, t35, t65, n1, n2, s2, gt) x start states 0-4.
Reward of a candidate = its success rate over the 5 starts. The best-of-6 pick is cross-validated as in
bon/analyze_bon.py: for each held-out start h, pick on the other 4 (ties -> earlier candidate, t50 = ours first),
score at h, mean over h. Paired bootstrap over contexts (4000 draws). Only contexts with every rollout are used, so
it can run on a partial set.
Also the training pairs: per context winner = highest reward, loser = lowest, kept if the gap >= --gap (3/5).
Writes run/action_loss/rl/r1/gate.{json,txt} and rewards.jsonl (per-context rewards for training).
"""
import argparse
import glob
import itertools
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R1 = f"{HERE}/r1"
CANDS = ["t50", "t35", "t65", "n1", "n2", "s2"]
SUBSETS = {"ours (t50)": ["t50"], "thresholds (t50, t35, t65)": ["t50", "t35", "t65"],
           "predictor (t50, t35, t65, n1, n2)": CANDS[:5], "all 6": CANDS}
STARTS = (0, 1, 2, 3, 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gap", type=float, default=0.6)
    p.add_argument("--tag", default="gate")
    a = p.parse_args()
    S = defaultdict(dict)
    for f in glob.glob(f"{R1}/rollouts/per_sample_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            S[(r["episode"], r["variant"])][r["perturb"]] = int(r["success"])
    eps_all = json.load(open(f"{R1}/contexts.json"))
    eps = [e for e in eps_all if all(all(k in S[(e, v)] for k in STARTS) for v in CANDS + ["gt"])]
    rng = np.random.default_rng(0)

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        return {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}

    fmt = lambda b: f"{b['mean']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] ({b['better']} / {b['worse']})"
    rate = lambda e, v: float(np.mean([S[(e, v)][k] for k in STARTS]))

    def pick_cv(e, c, n_ev):
        vals = []
        for h in STARTS:
            for ev in itertools.combinations([k for k in STARTS if k != h], n_ev):
                best = max(c, key=lambda v: (sum(S[(e, v)][k] for k in ev), -c.index(v)))
                vals.append(S[(e, best)][h])
        return float(np.mean(vals))

    gt = np.array([rate(e, "gt") for e in eps])
    ours = np.array([rate(e, "t50") for e in eps])
    out = {"n": len(eps), "n_planned": len(eps_all), "rates": {v: float(np.mean([rate(e, v) for e in eps]))
                                                             for v in CANDS + ["gt"]},
           "ours_minus_gt": boot(ours - gt), "subsets": {}}
    L = [f"RL round 1 gate: {len(eps)} / {len(eps_all)} contexts complete, 5 start states, pick cross-validated", "",
         "single candidates: " + "  ".join(f"{v} {x:.3f}" for v, x in out["rates"].items()),
         f"ours (t50) - gt {fmt(out['ours_minus_gt'])}", ""]
    for name, c in SUBSETS.items():
        b4 = np.array([pick_cv(e, c, 4) for e in eps])
        b2 = np.array([pick_cv(e, c, 2) for e in eps])
        opt = float(np.mean([max(rate(e, v) for v in c) for e in eps]))
        T = {"cands": c, "pick4": float(b4.mean()), "pick2": float(b2.mean()), "optimistic": opt,
             "pick4_minus_gt": boot(b4 - gt), "pick4_minus_ours": boot(b4 - ours)}
        out["subsets"][name] = T
        L += [f"{name}: picked on 4 starts {b4.mean():.3f}, on 2 starts {b2.mean():.3f}, optimistic {opt:.3f}",
              f"  pick4 - gt   {fmt(T['pick4_minus_gt'])}", f"  pick4 - ours {fmt(T['pick4_minus_ours'])}", ""]

    # training pairs and per-context rewards
    rows, n_pairs, n_mixed = [], 0, 0
    for e in eps:
        r = {v: rate(e, v) for v in CANDS}
        hi, lo = max(r.values()), min(r.values())
        n_mixed += hi > lo
        w = max(CANDS, key=lambda v: (r[v], -CANDS.index(v)))
        l = min(CANDS, key=lambda v: (r[v], CANDS.index(v)))
        pair = hi - lo >= a.gap - 1e-9
        n_pairs += pair
        rows.append({"episode": e, "rewards": r, "gt": rate(e, "gt"), "winner": w if pair else None,
                     "loser": l if pair else None})
    wins = defaultdict(int)
    for x in rows:
        if x["winner"]:
            wins[x["winner"]] += 1
    out["pairs"] = {"gap": a.gap, "n_pairs": n_pairs, "n_mixed": n_mixed, "winners": dict(wins),
                    "t50_is_loser": sum(x["loser"] == "t50" for x in rows if x["winner"])}
    L += [f"training pairs (gap >= {a.gap}): {n_pairs} of {len(eps)} contexts ({n_mixed} with any difference); "
          f"winners {dict(wins)}; ours is the loser in {out['pairs']['t50_is_loser']}"]
    d = out["subsets"]["all 6"]["pick4_minus_gt"]
    out["decision"] = {"best6_minus_gt_ge_0.03_ci_pos": bool(d["mean"] >= 0.03 and d["ci95"][0] > 0)}
    L += ["", "gate (plan §0.10): " + "  ".join(f"{k}: {v}" for k, v in out["decision"].items())]
    json.dump(out, open(f"{R1}/{a.tag}.json", "w"), indent=1)
    with open(f"{R1}/rewards.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    open(f"{R1}/{a.tag}.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
