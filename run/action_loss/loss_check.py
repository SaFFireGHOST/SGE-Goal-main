"""Stage 1 of plan_final_mask.md §0.6: does GR-MG's demo-action loss rank goal images sensibly? No rollouts.

For each of the 300 va_val contexts, the mean demo-action loss (demo_windows.demo_action_loss) over all windows of
the demo, for these goals (all 200 x 200 as the rollout loader feeds them):
  gt     the real end frame used in the va_val rollouts (CALVIN-EVALS/va_val/gt),
  ours   our pipeline's goal (CALVIN-EVALS/va_val/mfpred),
  start  the start image (a goal that asks for no change),
  black  all zeros (text only),
  other  the real end frame of another context with a different task (fixed derangement, seed 0).
Then: mean losses, paired differences, and whether the loss predicts the existing rollout outcomes.

Writes run/action_loss/loss_check/{per_context.jsonl, summary.json, summary.txt}.
Run with the gate0 env:  python run/action_loss/loss_check.py   (--analyse-only to redo the statistics).
"""
import argparse
import glob
import json
import os
import random
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from demo_windows import RUN, DemoWindows, demo_action_loss, load_robot_obs  # noqa: E402
from behavior_loss import load_grmg  # noqa: E402

VA = f"{RUN}/CALVIN-EVALS/va_val"
SUB = "calvin_abcd_test_data"
OUT = os.environ.get("AL_OUT", f"{HERE}/loss_check")
GOALS = ["gt", "ours", "start", "black", "other"]


def img200(path):
    """As eval_method._load_image_to_200."""
    img = Image.open(path).convert("RGB")
    if img.size != (200, 200):
        img = img.resize((200, 200), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)


def find(d, stem):
    for ext in ("jpg", "jpeg", "png"):  # eval_method's order
        if os.path.exists(f"{d}/{stem}.{ext}"):
            return f"{d}/{stem}.{ext}"
    raise FileNotFoundError(f"{d}/{stem}")


def outcomes():
    sets = {r["episode"]: r for r in json.load(open(f"{HERE}/sets.json"))["contexts"]}
    ours, gt = {}, {}
    for f in os.listdir(f"{RUN}/final_mask/mfpred_val/rollouts"):
        if f.startswith("per_sample"):
            for line in open(f"{RUN}/final_mask/mfpred_val/rollouts/{f}"):
                r = json.loads(line)
                ours.setdefault(r["episode"], []).append(int(r["success"]))
    for f in os.listdir(f"{RUN}/variant_a/val/rollouts"):
        if f.startswith("per_sample"):
            for line in open(f"{RUN}/variant_a/val/rollouts/{f}"):
                r = json.loads(line)
                if r["variant"] == "gt":
                    gt[r["episode"]] = int(r["success"])
    return sets, ours, gt


def compute(args):
    eps = json.load(open(f"{RUN}/variant_a/val/contexts.json"))
    ro = load_robot_obs(eps)
    sets, ours, gt = outcomes()
    instr = {e: open(f"{VA}/gt/{SUB}/{e + 1}/edit_instruction.txt").read().strip() for e in eps}
    task = {r["episode_index"]: r["task"] for r in pq.read_table(
        sorted(glob.glob(f"{RUN}/calvin/d_train/contexts_part*.parquet")), columns=["episode_index", "task"]).to_pylist()}
    # "other": a context with a different CALVIN task, fixed derangement
    rng = random.Random(0)
    other = {}
    for e in eps:
        cands = [o for o in eps if o != e and task[o] != task[e]]
        other[e] = rng.choice(cands)

    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/per_context.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["episode"] for l in open(path)}
    dev = "cuda"
    policy = load_grmg(f"{RUN}/eval_inputs/ckpts/gr_mg/epoch=47-step=83712.ckpt",
                       f"{os.path.dirname(RUN)}/downstream/calvin/gr_mg/policy/config/train.json", dev)
    for n, e in enumerate(eps[:args.limit] if args.limit else eps):
        if e in done:
            continue
        d_gt, d_ours = f"{VA}/gt/{SUB}/{e + 1}", f"{VA}/mfpred/{SUB}/{e + 1}"
        goals = {"gt": img200(find(d_gt, "edited_image")), "ours": img200(find(d_ours, "edited_image")),
                 "start": img200(find(d_gt, "original_image")), "black": torch.zeros(3, 200, 200),
                 "other": img200(find(f"{VA}/gt/{SUB}/{other[e] + 1}", "edited_image"))}
        win = DemoWindows(e, ro[e], instr[e], step=args.step)
        rec = {"episode": e, "task": task[e], "n_windows": len(win), "other_episode": other[e],
               "set": sets.get(e, {}).get("set"), "ours_succ": ours[e], "gt_succ": gt[e]}
        with torch.no_grad():
            for g in GOALS:
                tot, arm, grip = [], [], []
                for s in range(0, len(win), args.bs):
                    idx = list(range(s, min(s + args.bs, len(win))))
                    b = win.select(idx)
                    l, a, gr = demo_action_loss(policy, goals[g].unsqueeze(0).expand(len(idx), -1, -1, -1).to(dev), b, dev)
                    tot += l.tolist(); arm += a.tolist(); grip += gr.tolist()
                rec[g] = float(np.mean(tot)); rec[g + "_arm"] = float(np.mean(arm)); rec[g + "_grip"] = float(np.mean(grip))
                rec[g + "_win"] = [round(x, 5) for x in tot]
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if n % 20 == 0:
            print(f"[{n + 1}/{len(eps)}] ep {e} " + " ".join(f"{g}={rec[g]:.4f}" for g in GOALS), flush=True)


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties 0.5."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def logistic(x, y, iters=50):
    """1-D logistic regression y ~ a + b x by Newton; returns b."""
    X = np.stack([np.ones_like(x), x], 1)
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w += np.linalg.solve(H, X.T @ (y - p))
    return float(w[1])


def analyse():
    R = [json.loads(l) for l in open(f"{OUT}/per_context.jsonl")]
    rng = np.random.default_rng(0)
    B = 2000
    n = len(R)
    L = {g: np.array([r[g] for r in R]) for g in GOALS}
    S = {"n_contexts": n, "mean_loss": {g: float(L[g].mean()) for g in GOALS},
         "median_loss": {g: float(np.median(L[g])) for g in GOALS},
         "mean_arm": {g: float(np.mean([r[g + "_arm"] for r in R])) for g in GOALS},
         "mean_grip": {g: float(np.mean([r[g + "_grip"] for r in R])) for g in GOALS}}
    pairs = [("ours", "gt"), ("start", "gt"), ("black", "gt"), ("other", "gt"), ("black", "ours"), ("start", "ours")]
    S["paired"] = {}
    for a, b in pairs:
        d = L[a] - L[b]
        bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
        S["paired"][f"{a}-{b}"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                   "frac_a_higher": float((d > 0).mean())}
    # Does the loss predict outcomes?
    ours_k = np.array([sum(r["ours_succ"]) for r in R])
    gt_s = np.array([r["gt_succ"] for r in R])
    delta = L["ours"] - L["gt"]
    S["predict"] = {
        "auc_delta_ours_fail": auc(delta[ours_k < 2], delta[ours_k == 2]),
        "auc_loss_ours_fail": auc(L["ours"][ours_k < 2], L["ours"][ours_k == 2]),
        "auc_loss_gt_fail": auc(L["gt"][gt_s == 0], L["gt"][gt_s == 1]),
        "n_ours_fail_any": int((ours_k < 2).sum()), "n_gt_fail": int((gt_s == 0).sum()),
    }
    # Per-rollout logistic: ours success ~ standardised delta, bootstrap over contexts
    x = np.repeat((delta - delta.mean()) / delta.std(), 2)
    y = np.concatenate([r["ours_succ"] for r in R]).astype(float)
    coef = logistic(x, y)
    bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        ii = np.stack([2 * i, 2 * i + 1], 1).ravel()
        bs.append(logistic(x[ii], y[ii]))
    S["predict"]["logit_success_on_delta"] = {"coef_per_sd": coef, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                              "note": "negative = higher (ours - gt) loss -> fewer successes"}
    # Per set
    S["by_set"] = {}
    for s in "FGS":
        m = np.array([r["set"] == s for r in R])
        if m.any():
            S["by_set"][s] = {"n": int(m.sum()), **{g: float(L[g][m].mean()) for g in GOALS},
                              "frac_ours_gt_lower": float((L["gt"][m] < L["ours"][m]).mean())}
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    lines = [f"Demo-action loss (GR-MG training loss on the demo's own actions), {n} va_val contexts", "",
             "goal    mean     median   arm      gripper(BCE)"]
    for g in GOALS:
        lines.append(f"{g:7s} {S['mean_loss'][g]:.5f}  {S['median_loss'][g]:.5f}  {S['mean_arm'][g]:.5f}  {S['mean_grip'][g]:.4f}")
    lines += ["", "paired difference a - b: mean [95% CI], fraction of contexts with a > b"]
    for k, v in S["paired"].items():
        lines.append(f"  {k:12s} {v['mean']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]  {v['frac_a_higher']:.2f}")
    p = S["predict"]
    lines += ["", "does the loss predict the existing rollouts?",
              f"  AUC (ours - gt) higher when ours fails >=1 of 2 (n fail {p['n_ours_fail_any']}): {p['auc_delta_ours_fail']:.3f}",
              f"  AUC ours loss higher when ours fails: {p['auc_loss_ours_fail']:.3f}",
              f"  AUC gt loss higher when gt fails (n {p['n_gt_fail']}): {p['auc_loss_gt_fail']:.3f}",
              f"  logistic, ours success per SD of (ours - gt): {p['logit_success_on_delta']['coef_per_sd']:+.3f} "
              f"[{p['logit_success_on_delta']['ci95'][0]:+.3f}, {p['logit_success_on_delta']['ci95'][1]:+.3f}]", "",
              "by set (mean loss; fraction where gt < ours)"]
    for s, v in S["by_set"].items():
        lines.append(f"  {s} n={v['n']:3d} " + " ".join(f"{g}={v[g]:.4f}" for g in GOALS) + f"  gt<ours {v['frac_ours_gt_lower']:.2f}")
    open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--analyse-only", action="store_true")
    p.add_argument("--step", type=int, default=4, help="frames between window ends")
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="first N contexts only (smoke test)")
    a = p.parse_args()
    if not a.analyse_only:
        compute(a)
    analyse()
