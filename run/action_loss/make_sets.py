"""Context sets for the action-loss upper bound (plan_final_mask.md §0.6).

From the existing va_val rollouts:
  ours = run/final_mask/mfpred_val/rollouts (variant mfpred, 2 start states),
  gt   = run/variant_a/val/rollouts (variant gt, start state 0 only).
  F: ours fails 1 or 2 of 2, gt succeeds;  G: gt fails;  S: ours 2/2 and gt succeeds, random 20 (seed 0).
Writes run/action_loss/sets.json: {"contexts": [{episode, task, set, ours_succ, gt_succ}], "counts": {...}}.
"""
import glob
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)


def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            out[(r["episode"], r["variant"], r["perturb"])] = r
    return out


def main(n_s=20, seed=0):
    ours = load(f"{RUN}/final_mask/mfpred_val/rollouts/per_sample_*.jsonl")
    va = load(f"{RUN}/variant_a/val/rollouts/per_sample_*.jsonl")
    eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    rows, s_pool = [], []
    for e in eps:
        k = sum(int(ours[(e, "mfpred", p)]["success"]) for p in (0, 1))
        g = bool(va[(e, "gt", 0)]["success"])
        rec = {"episode": e, "task": va[(e, "gt", 0)]["task"], "ours_succ": k, "gt_succ": g}
        if not g:
            rows.append({**rec, "set": "G"})
        elif k < 2:
            rows.append({**rec, "set": "F"})
        else:
            s_pool.append({**rec, "set": "S"})
    rows += random.Random(seed).sample(s_pool, n_s)
    rows.sort(key=lambda r: r["episode"])
    counts = {s: sum(r["set"] == s for r in rows) for s in "FGS"}
    json.dump({"contexts": rows, "counts": counts, "s_pool": len(s_pool)}, open(f"{HERE}/sets.json", "w"), indent=1)
    print(counts, "S drawn from", len(s_pool))


if __name__ == "__main__":
    main()
