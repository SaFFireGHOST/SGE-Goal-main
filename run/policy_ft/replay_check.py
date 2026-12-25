"""Replay va_val demos through the evaluator's own code path (CustomModel.step, as the rollouts call it) and compare
each policy's action with the demo's next step. Open loop: the policy sees the demo frames, not its own.

If a fine-tuned arm is better than the frozen policy here (as on the training-pipeline val loss) the training inputs
match the evaluator's, and the rollout drop comes from closed-loop behaviour. If it is worse here, the training
pipeline and the evaluator disagree. Steps 0-8 (the buffer is not yet full) are reported apart.

Run from run/gr_mg_ws with run/eval_env.sh sourced:
    python ../policy_ft/replay_check.py --n 60 --out ../policy_ft/replay_check.json
"""
import argparse
import glob
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

import eval_method as em

RUN = Path(__file__).resolve().parents[1]
MODELS = {"frozen": (RUN / "eval_inputs/ckpts/gr_mg", 47), "orig": (RUN / "policy_ft/arms/orig", 108),
          "real": (RUN / "policy_ft/arms/real", 108), "mix": (RUN / "policy_ft/arms/mix", 108),
          "real@4k": (RUN / "policy_ft/arms/real", 104)}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--models", default="frozen,real,mix,orig,real@4k")
    p.add_argument("--goals", default="mfpred,gt")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    eps = json.load(open(RUN / "variant_a/val/contexts.json"))[: a.n]
    t = pq.read_table(sorted(glob.glob(str(RUN / "calvin/d_train/contexts_part*.parquet"))),
                      columns=["episode_index", "length", "robot_obs"]).to_pylist()
    ro = {r["episode_index"]: np.asarray(r["robot_obs"]).reshape(r["length"], 15) for r in t if r["episode_index"] in set(eps)}
    roots = {g: em._find_method_subdir(RUN / "CALVIN-EVALS/va_val" / g) for g in a.goals.split(",")}
    res = {}
    for name in a.models.split(","):
        d, ep_n = MODELS[name]
        model = em._load_policy(str(d), ep_n, "policy/config/train.json", 0)
        for g, root in roots.items():
            err = {"xyz": [[], []], "rot": [[], []], "grip": [[], []]}
            for e in eps:
                fr = np.load(RUN / f"action_loss/frames/ep_{e}.npz")
                goal = em._load_method_row(root, e)
                r = ro[e]
                model.reset()
                for i in range(len(r) - 1):
                    obs = {"rgb_obs": {"rgb_static": fr["static"][i], "rgb_gripper": fr["wrist"][i]}, "robot_obs": r[i]}
                    act, _ = model.step(obs, [deepcopy(goal["edited"])], [goal["instruction"]])
                    act = act.numpy()
                    k = int(i >= 9)
                    err["xyz"][k].append(np.abs(act[:3] - (r[i + 1, :3] - r[i, :3]) * 50).mean())
                    err["rot"][k].append(np.abs(wrap(act[3:6] / 20 - wrap(r[i + 1, 3:6] - r[i, 3:6]))).mean() * 20)
                    err["grip"][k].append(float(np.sign(act[6]) == np.sign(r[i + 1, -1])))
            res[f"{name}|{g}"] = {m: [float(np.mean(v[0])), float(np.mean(v[1]))] for m, v in err.items()}
            print(name, g, {m: [round(x, 4) for x in v] for m, v in res[f"{name}|{g}"].items()}, flush=True)
        del model
        torch.cuda.empty_cache()
    json.dump({"episodes": len(eps), "cols": ["steps 0-8", "steps 9+"], "res": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
