"""Stage B of plan_final_mask.md §0.7: va_val success of the cue head vs ours and vs a matched random change.

Inputs: run/action_loss/stage_b/rollouts/per_sample_*.jsonl (cue_head, cue_head_rand; 300 va_val contexts x 2 start
states), ours = run/final_mask/mfpred_val/rollouts (same contexts, same 2 start states, not selected on outcome
over the full va_val), the offline eval stage_b/head_img/eval_best.jsonl, and §0.6's sets for reference subsets.
Per context, success = mean over its 2 start states; paired differences with a bootstrap over contexts (2000 draws).
Writes stage_b/summary.{json,txt}.
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
SB = f"{HERE}/stage_b"
VARS = {"mfpred": "ours", "cue_head": "head", "cue_head_rand": "rand"}  # set from --head in main()


def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            if r["variant"] in VARS:
                out.setdefault((r["episode"], VARS[r["variant"]]), {})[r["perturb"]] = int(r["success"])
    return out


def boot(d, rng, B=2000):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head", default="cue_head", help="variant name; its matched random change is <head>_rand")
    p.add_argument("--head-dir", default="head_img", help="stage_b/<dir>/eval_best.jsonl for the offline losses")
    p.add_argument("--rollouts", default="rollouts", help="stage_b/<dir>/per_sample_*.jsonl")
    p.add_argument("--sets", default="", help="e.g. F,G: only contexts in these §0.6 sets")
    p.add_argument("--tag", default="summary", help="writes stage_b/<tag>.{json,txt}")
    args = p.parse_args()
    VARS.clear()
    VARS.update({"mfpred": "ours", args.head: "head", f"{args.head}_rand": "rand"})
    rng = np.random.default_rng(0)
    eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    sets = {c["episode"]: c["set"] for c in json.load(open(f"{HERE}/sets.json"))["contexts"]}
    if args.sets:
        eps = [e for e in eps if sets.get(e) in args.sets.split(",")]
    succ = {**load(f"{SB}/{args.rollouts}/per_sample_*.jsonl"), **load(f"{RUN}/final_mask/mfpred_val/rollouts/per_sample_*.jsonl")}
    off = {}
    if os.path.exists(f"{SB}/{args.head_dir}/eval_best.jsonl"):
        off = {json.loads(l)["episode"]: json.loads(l) for l in open(f"{SB}/{args.head_dir}/eval_best.jsonl")}

    def rate(e, v):
        r = succ.get((e, v))
        return float(np.mean(list(r.values()))) if r and len(r) == 2 else np.nan

    R = {v: np.array([rate(e, v) for e in eps]) for v in ("ours", "head", "rand")}
    S = {"n_rollouts": {v: int(np.isfinite(R[v]).sum() * 2) for v in R}, "groups": {}}
    lines = [f"Stage B: {args.head} on va_val{' sets ' + args.sets if args.sets else ''} (frozen GR-MG, 2 start states per context)", ""]
    groups = [("all va_val" if not args.sets else f"sets {args.sets}", lambda e: True), ("ours solved 2/2", None), ("ours failed >= 1", None),
              ("set F (biased, ref.)", lambda e: sets.get(e) == "F"), ("set G (ref.)", lambda e: sets.get(e) == "G")]
    for name, sel in groups:
        if name == "ours solved 2/2":
            m = R["ours"] == 1
        elif name == "ours failed >= 1":
            m = R["ours"] < 1
        else:
            m = np.array([sel(e) for e in eps])
        T = {"n": int(m.sum()), "success": {v: float(np.nanmean(R[v][m])) if np.isfinite(R[v][m]).any() else None for v in R},
             "paired": {}}
        for a, b in (("head", "ours"), ("head", "rand"), ("rand", "ours")):
            k = m & np.isfinite(R[a]) & np.isfinite(R[b])
            if k.sum() >= 5:
                d = R[a][k] - R[b][k]
                mean, ci = boot(d, rng)
                T["paired"][f"{a}-{b}"] = {"n": int(k.sum()), "mean": mean, "ci95": ci, "better": int((d > 0).sum()),
                                           "worse": int((d < 0).sum())}
        S["groups"][name] = T
        lines.append(f"{name} (n={T['n']})")
        lines.append("  success: " + "  ".join(f"{v} {x:.3f}" for v, x in T["success"].items() if x is not None))
        for k, v in T["paired"].items():
            lines.append(f"  {k:10s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
                         f"better {v['better']} / worse {v['worse']}  (n {v['n']})")
        lines.append("")
    if off:
        L = [off[e] for e in eps if e in off]
        S["offline"] = {k: float(np.mean([r[k] for r in L])) for k in ("loss_x0", "loss_head", "loss_rand", "l2")}
        lines.append("offline demo-action loss (all windows): " + "  ".join(f"{k} {v:.4f}" for k, v in S["offline"].items()))
        # does the per-context loss cut predict the per-context success change?
        cut = np.array([off[e]["loss_x0"] - off[e]["loss_head"] if e in off else np.nan for e in eps])
        d = R["head"] - R["ours"]
        k = np.isfinite(cut) & np.isfinite(d)
        if k.sum() > 10:
            S["corr_cut_vs_gain"] = float(np.corrcoef(cut[k], d[k])[0, 1])
            lines.append(f"corr(per-context loss cut, success change vs ours): {S['corr_cut_vs_gain']:+.3f}")
    A, s2 = S["groups"][groups[0][0]]["paired"], S["groups"]["ours solved 2/2"]["paired"]
    g = lambda P, k, f: P.get(k, {}).get(f, np.nan)
    S["decision"] = {
        "head_minus_ours_ge_0.03_ci_pos": bool(g(A, "head-ours", "mean") >= 0.03 and g(A, "head-ours", "ci95")[0] > 0
                                                if "head-ours" in A else False),
        "head_minus_rand_ci_pos": bool(g(A, "head-rand", "ci95")[0] > 0 if "head-rand" in A else False),
        "no_loss_where_ours_solved (>= -0.03)": bool(g(s2, "head-ours", "mean") >= -0.03 if "head-ours" in s2 else False),
    }
    lines += ["", "decision checks (plan §0.7):"] + [f"  {k}: {v}" for k, v in S["decision"].items()]
    json.dump(S, open(f"{SB}/{args.tag}.json", "w"), indent=1)
    open(f"{SB}/{args.tag}.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
