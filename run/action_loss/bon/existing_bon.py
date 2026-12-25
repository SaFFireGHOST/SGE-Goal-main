"""Best-of-N from rollouts that already exist on va_val (plan_final_mask.md §0.9), no new runs.

Candidates = goal pipelines that need no demo at test time, each rolled out on all 300 va_val contexts from start
states 0 and 1. Ground truth exists only for start state 0. Honest estimate: pick each context's candidate on start
state 1 (ties -> the earlier candidate in the list, ours first), score the pick on start state 0, compare with ground
truth on start state 0 (paired bootstrap over contexts). Also the optimistic number (pick and score on start 0).
Writes run/action_loss/bon/existing_bon.{json,txt}.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(os.path.dirname(HERE))
SRC = {"mfpred": "final_mask/mfpred_val/rollouts", "ioudpo": "final_mask/ioudpo_val/rollouts",
       "onestep": "final_mask/onestep_val/rollouts", "ref": "variant_a/val/rollouts", "asparse": "variant_a/val/rollouts",
       "adense": "variant_a/val/rollouts", "cue_txt": "action_loss/stage_b/rollouts_txt",
       "cue_txt_rand": "action_loss/stage_b/rollouts_txt", "gt": "variant_a/val/rollouts"}
SETS = {
    "masks (ours, ioudpo, onestep, ref)": ["mfpred", "ioudpo", "onestep", "ref"],
    "Step 3 variants on ref masks (ref, asparse, adense)": ["ref", "asparse", "adense"],
    "ours + its cue variants (mfpred, cue_txt, cue_txt_rand)": ["mfpred", "cue_txt", "cue_txt_rand"],
    "all 8": ["mfpred", "ioudpo", "onestep", "ref", "asparse", "adense", "cue_txt", "cue_txt_rand"],
}


def main():
    S = defaultdict(dict)
    for v, d in SRC.items():
        for f in glob.glob(f"{RUN}/{d}/per_sample_*.jsonl"):
            for line in open(f):
                r = json.loads(line)
                if r["variant"] == v:
                    S[(r["episode"], v)][r["perturb"]] = int(r["success"])
    eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    cands = SETS["all 8"]
    eps = [e for e in eps if all(len(S[(e, v)]) >= 2 for v in cands) and 0 in S[(e, "gt")]]
    rng = np.random.default_rng(0)

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        return {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}

    fmt = lambda b: f"{b['mean']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] ({b['better']} / {b['worse']})"
    gt = np.array([S[(e, "gt")][0] for e in eps])
    ours = np.array([S[(e, "mfpred")][0] for e in eps])
    out = {"n": len(eps), "start0": {v: float(np.mean([S[(e, v)][0] for e in eps])) for v in cands + ["gt"]}, "sets": {}}
    L = [f"Best-of-N on va_val from existing rollouts (n={len(eps)}); pick on start 1, score on start 0", "",
         "single pipelines, start 0: " + "  ".join(f"{v} {x:.3f}" for v, x in out["start0"].items()),
         f"ours - gt {fmt(boot(ours - gt))}", ""]
    for name, c in SETS.items():
        pick = [max(c, key=lambda v: (S[(e, v)][1], -c.index(v))) for e in eps]
        b = np.array([S[(e, p)][0] for e, p in zip(eps, pick)])
        opt = np.mean([max(S[(e, v)][0] for v in c) for e in eps])
        T = {"cands": c, "picked_rate": float(b.mean()), "optimistic": float(opt), "minus_gt": boot(b - gt),
             "minus_ours": boot(b - ours), "picks": {v: pick.count(v) for v in c}}
        out["sets"][name] = T
        L += [f"{name}: picked {b.mean():.3f} (optimistic {opt:.3f})",
              f"  - gt   {fmt(T['minus_gt'])}", f"  - ours {fmt(T['minus_ours'])}", f"  picks {T['picks']}", ""]
    f = [e for e in eps if S[(e, "gt")][0] == 0]
    out["gt_fail_some_cand_succeeds"] = float(np.mean([any(S[(e, v)][0] for v in cands) for e in f])) if f else None
    L.append(f"gt fails at start 0 on {len(f)} contexts; some candidate succeeds there (same start): "
             f"{out['gt_fail_some_cand_succeeds']:.3f}")
    json.dump(out, open(f"{HERE}/existing_bon.json", "w"), indent=1)
    open(f"{HERE}/existing_bon.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
