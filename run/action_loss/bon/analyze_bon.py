"""Best-of-N on va_val with 4 start states per context (plan_final_mask.md §0.9).

Every candidate pipeline (no demo at test time) and ground truth is rolled out from start states 0-3. The pick is
cross-validated: for each held-out start h, pick the candidate with the most successes on the other 3 starts (ties ->
the earlier candidate, ours first) and score it at h; a context's best-of-N rate is the mean over h. Ground truth and
ours are scored on the same 4 starts. Paired bootstrap over contexts (4000 draws).
Also: picking from 1 other start (evidence effect), the optimistic max (pick and score on the same starts), and
subsets of candidates. Writes run/action_loss/bon/bon_summary.{json,txt} and bon_contexts.jsonl.
"""
import glob
import itertools
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(os.path.dirname(HERE))
CANDS = ["mfpred", "ioudpo", "onestep", "ref", "cue_txt"]
SRC = {"mfpred": ["final_mask/mfpred_val/rollouts"], "ioudpo": ["final_mask/ioudpo_val/rollouts"],
       "onestep": ["final_mask/onestep_val/rollouts"], "ref": ["variant_a/val/rollouts"],
       "cue_txt": ["action_loss/stage_b/rollouts_txt"], "gt": ["variant_a/val/rollouts"]}
SUBSETS = {"ours": ["mfpred"], "ours + cue_txt": ["mfpred", "cue_txt"], "ours + ioudpo": ["mfpred", "ioudpo"],
           "masks (ours, ioudpo, onestep, ref)": ["mfpred", "ioudpo", "onestep", "ref"], "all 5": CANDS}
STARTS = (0, 1, 2, 3)


def load():
    S = defaultdict(dict)
    for v, dirs in SRC.items():
        for d in dirs + ["action_loss/bon/rollouts"]:
            for f in glob.glob(f"{RUN}/{d}/per_sample_*.jsonl"):
                for line in open(f):
                    r = json.loads(line)
                    if r["variant"] == v:
                        S[(r["episode"], v)][r["perturb"]] = int(r["success"])
    return S


def main():
    S = load()
    eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    full = [e for e in eps if all(all(k in S[(e, v)] for k in STARTS) for v in CANDS + ["gt"])]
    print(f"{len(full)} / {len(eps)} contexts with all 4 start states for every candidate and gt")
    eps = full
    rng = np.random.default_rng(0)

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
        return {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "better": int((d > 0).sum()), "worse": int((d < 0).sum())}

    fmt = lambda b: f"{b['mean']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] ({b['better']} / {b['worse']})"
    rate = lambda e, v: np.mean([S[(e, v)][k] for k in STARTS])

    def pick_cv(e, c, n_evidence=3):
        """Mean over held-out h of the success at h of the candidate picked on n_evidence other starts."""
        vals = []
        for h in STARTS:
            others = [k for k in STARTS if k != h]
            for ev in itertools.combinations(others, n_evidence):
                best = max(c, key=lambda v: (sum(S[(e, v)][k] for k in ev), -c.index(v)))
                vals.append(S[(e, best)][h])
        return float(np.mean(vals))

    gt = np.array([rate(e, "gt") for e in eps])
    ours = np.array([rate(e, "mfpred") for e in eps])
    out = {"n": len(eps), "rates": {v: float(np.mean([rate(e, v) for e in eps])) for v in CANDS + ["gt"]},
           "ours_minus_gt": boot(ours - gt), "subsets": {}}
    L = [f"Best-of-N on va_val, 4 start states per context (n={len(eps)}), pick cross-validated over held-out starts", "",
         "single pipelines (4 starts): " + "  ".join(f"{v} {x:.3f}" for v, x in out["rates"].items()),
         f"ours - gt {fmt(out['ours_minus_gt'])}", ""]
    per_ctx = {e: {"gt": float(gt[i]), **{v: float(rate(e, v)) for v in CANDS}} for i, e in enumerate(eps)}
    for name, c in SUBSETS.items():
        b3 = np.array([pick_cv(e, c, 3) for e in eps])
        b1 = np.array([pick_cv(e, c, 1) for e in eps])
        opt = float(np.mean([max(rate(e, v) for v in c) for e in eps]))
        T = {"cands": c, "pick3": float(b3.mean()), "pick1": float(b1.mean()), "optimistic": opt,
             "pick3_minus_gt": boot(b3 - gt), "pick3_minus_ours": boot(b3 - ours), "pick1_minus_gt": boot(b1 - gt)}
        out["subsets"][name] = T
        for i, e in enumerate(eps):
            per_ctx[e][f"bo_{name}"] = float(b3[i])
        L += [f"{name}: picked on 3 starts {b3.mean():.3f}, on 1 start {b1.mean():.3f}, optimistic {opt:.3f}",
              f"  pick3 - gt   {fmt(T['pick3_minus_gt'])}", f"  pick3 - ours {fmt(T['pick3_minus_ours'])}",
              f"  pick1 - gt   {fmt(T['pick1_minus_gt'])}", ""]
    # where does the gain come from (reference only: these groups are defined on the same outcomes)
    a = out["subsets"]["all 5"]
    b3 = np.array([per_ctx[e]["bo_all 5"] for e in eps])
    for name, m in (("gt succeeds 4/4", gt == 1), ("gt fails >= 1", gt < 1), ("ours fails >= 1", ours < 1)):
        if m.sum() >= 5:
            T = {"n": int(m.sum()), "best5_minus_gt": boot((b3 - gt)[m]), "rates": {"gt": float(gt[m].mean()),
                 "ours": float(ours[m].mean()), "best5": float(b3[m].mean())}}
            out.setdefault("groups", {})[name] = T
            L.append(f"[ref] {name} (n={T['n']}): gt {T['rates']['gt']:.3f} ours {T['rates']['ours']:.3f} "
                     f"best-of-5 {T['rates']['best5']:.3f}; best5 - gt {fmt(T['best5_minus_gt'])}")
    d = a["pick3_minus_gt"]
    out["decision"] = {"best5_minus_gt_ge_0.03_ci_pos": bool(d["mean"] >= 0.03 and d["ci95"][0] > 0),
                       "best5_above_ours_ci_pos": bool(a["pick3_minus_ours"]["ci95"][0] > 0)}
    L += ["", "decision (plan §0.9): " + "  ".join(f"{k}: {v}" for k, v in out["decision"].items())]
    json.dump(out, open(f"{HERE}/bon_summary.json", "w"), indent=1)
    with open(f"{HERE}/bon_contexts.jsonl", "w") as f:
        for e, r in per_ctx.items():
            f.write(json.dumps({"episode": e, **r}) + "\n")
    open(f"{HERE}/bon_summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
