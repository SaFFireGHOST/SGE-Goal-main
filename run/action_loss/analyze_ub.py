"""Stage 4 of plan_final_mask.md §0.6: success of action-optimised goals vs controls, and the decision.

Inputs: run/action_loss/ub/rollouts/per_sample_*.jsonl (new: po_demo_mask, po_demo_mask_lr, rand_mask, gt, and
po_demo_mask_jpg on set F; 2 start states each), the earlier ours rollouts (run/final_mask/mfpred_val, same 2 start
states) and run/action_loss/ub/po_log_s*.jsonl (losses). Per context, success = mean over its 2 start states;
differences are paired by context with a bootstrap over contexts (2000 draws).
Writes run/action_loss/ub/summary.{json,txt}, plus a contact sheet ub/sheet_<set>.png for 8 contexts per set.
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
UB = f"{HERE}/ub"
NAMES = {"ours": "ours (earlier run)", "po": "po_demo_mask", "lr": "po_demo_mask_lr", "rand": "rand_mask",
         "jpg": "po_demo_mask_jpg", "gt": "gt"}


def load(pattern, variant_map):
    out = {}
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            if r["variant"] in variant_map:
                out.setdefault((r["episode"], variant_map[r["variant"]]), {})[r["perturb"]] = int(r["success"])
    return out


def boot(d, rng, B=2000):
    n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def sheet(ctxs, path, k=8):
    from PIL import Image
    V = f"{RUN}/CALVIN-EVALS/va_val"
    S = "calvin_abcd_test_data"
    rows = []
    for c in ctxs[:k]:
        d = c["episode"] + 1
        ims = [Image.open(glob.glob(f"{V}/mfpred/{S}/{d}/original_image.*")[0]),
               Image.open(glob.glob(f"{V}/mfpred/{S}/{d}/edited_image.*")[0]),
               Image.open(f"{V}/po_demo_mask/{S}/{d}/edited_image.png"),
               Image.open(f"{V}/po_demo_mask_lr/{S}/{d}/edited_image.png"),
               Image.open(f"{V}/rand_mask/{S}/{d}/edited_image.png"),
               Image.open(glob.glob(f"{V}/gt/{S}/{d}/edited_image.*")[0])]
        rows.append(np.concatenate([np.asarray(i.convert("RGB").resize((200, 200), Image.BICUBIC)) for i in ims], 1))
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(path)


def main():
    rng = np.random.default_rng(0)
    ctxs = json.load(open(f"{HERE}/sets.json"))["contexts"]
    new = load(f"{UB}/rollouts/per_sample_*.jsonl", {"po_demo_mask": "po", "po_demo_mask_lr": "lr", "rand_mask": "rand",
                                                      "po_demo_mask_jpg": "jpg", "gt": "gt"})
    old = load(f"{RUN}/final_mask/mfpred_val/rollouts/per_sample_*.jsonl", {"mfpred": "ours"})
    old_gt = load(f"{RUN}/variant_a/val/rollouts/per_sample_*.jsonl", {"gt": "gt"})
    logs = {}
    for f in glob.glob(f"{UB}/po_log_s*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            logs[r["episode"]] = r
    succ = {**new, **old}

    def rate(e, v):
        r = succ.get((e, v))
        return np.mean(list(r.values())) if r and len(r) == 2 else np.nan

    S = {"n_rollouts_new": sum(len(v) for v in new.values()), "sets": {}}
    lines = ["Action-loss upper bound: success of optimised goals (frozen GR-MG, 2 start states per context)", ""]
    for name in ("F", "G", "S", "all"):
        cs = [c for c in ctxs if name == "all" or c["set"] == name]
        eps = [c["episode"] for c in cs]
        R = {v: np.array([rate(e, v) for e in eps]) for v in NAMES}
        T = {"n": len(eps), "success": {v: (float(np.nanmean(R[v])) if np.isfinite(R[v]).any() else None) for v in NAMES}}
        comps = [("po", "rand"), ("po", "ours"), ("lr", "rand"), ("lr", "ours"), ("lr", "po"), ("gt", "ours"), ("po", "gt"),
                 ("rand", "ours"), ("jpg", "po")]
        T["paired"] = {}
        for a, b in comps:
            m = np.isfinite(R[a]) & np.isfinite(R[b])
            if m.sum() >= 5:
                d = R[a][m] - R[b][m]
                mean, ci = boot(d, rng)
                T["paired"][f"{a}-{b}"] = {"n": int(m.sum()), "mean": mean, "ci95": ci,
                                           "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
        gap = T["success"]["gt"] - T["success"]["ours"] if None not in (T["success"]["gt"], T["success"]["ours"]) else None
        for v in ("po", "lr"):
            if gap and T["success"][v] is not None:
                T[f"gap_recovered_{v}"] = (T["success"][v] - T["success"]["ours"]) / gap
        L = [logs[e] for e in eps if e in logs]
        T["loss"] = {k: float(np.mean([r[f"loss_{k}"] for r in L])) for k in ("x0", "po", "lr", "rand", "jpg")} if L else {}
        T["l2"] = {k: float(np.mean([r[kk] for r in L])) for k, kk in (("po", "l2"), ("lr", "l2_lr"), ("rand", "l2_rand"))} if L else {}
        S["sets"][name] = T
        lines.append(f"Set {name} (n={len(eps)})")
        lines.append("  success: " + "  ".join(f"{v} {T['success'][v]:.3f}" for v in NAMES if T["success"][v] is not None))
        if T["loss"]:
            lines.append("  demo-action loss: " + "  ".join(f"{k} {x:.4f}" for k, x in T["loss"].items())
                         + "   L2 change: " + "  ".join(f"{k} {x:.2f}" for k, x in T["l2"].items()))
        for k, v in T["paired"].items():
            lines.append(f"  {k:10s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  better {v['better']} / worse {v['worse']}  (n {v['n']})")
        for v in ("po", "lr"):
            if f"gap_recovered_{v}" in T:
                lines.append(f"  gap ours -> gt recovered by {v}: {T[f'gap_recovered_{v}']:.2f}")
        lines.append("")
    # reproducibility of the gt start-0 rollout between the two runs
    agree = [new[(e, "gt")][0] == old_gt[(e, "gt")][0] for e in [c["episode"] for c in ctxs]
             if (e, "gt") in new and 0 in new[(e, "gt")] and (e, "gt") in old_gt]
    S["gt_start0_agreement"] = float(np.mean(agree)) if agree else None
    lines.append(f"gt start-0 outcome agreement with the earlier run: {S['gt_start0_agreement']} (n {len(agree)})")
    # decision (plan §0.6)
    F, G, Ss = S["sets"]["F"], S["sets"]["G"], S["sets"]["S"]

    def p(T, k):
        return T["paired"].get(k, {"mean": np.nan, "ci95": [np.nan, np.nan]})
    dec = {
        "F_po_minus_rand_ge_0.15_ci_pos": bool(p(F, "po-rand")["mean"] >= 0.15 and p(F, "po-rand")["ci95"][0] > 0),
        "F_po_recovers_half_gap": bool(F.get("gap_recovered_po", 0) >= 0.5),
        "F_jpg_keeps_most": bool(p(F, "jpg-po")["mean"] > -0.5 * max(p(F, "po-rand")["mean"], 1e-9)),
        "S_po_loses_le_0.03": bool(p(Ss, "po-ours")["mean"] >= -0.03),
        "F_lowres_minus_rand_ci_pos": bool(p(F, "lr-rand")["ci95"][0] > 0),
        "G_po_minus_rand_ci_pos": bool(p(G, "po-rand")["ci95"][0] > 0),
    }
    S["decision"] = dec
    lines += ["", "decision checks (plan §0.6):"] + [f"  {k}: {v}" for k, v in dec.items()]
    json.dump(S, open(f"{UB}/summary.json", "w"), indent=1)
    open(f"{UB}/summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    for name in ("F", "G", "S"):
        sheet([c for c in ctxs if c["set"] == name], f"{UB}/sheet_{name}.png")


if __name__ == "__main__":
    main()
