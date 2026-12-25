"""RL round 1 on the M_f predictor (plan_final_mask.md §0.10): candidate final masks for 400 training contexts.

Contexts: 400 of the 1,500 al_train contexts (run/CALVIN-EVALS/al_train/mfpred, learned M_i already there), drawn
with random.Random(0); written to run/action_loss/rl/r1/contexts.json (sorted episode indices).

Folders run/CALVIN-EVALS/rl_r1/<cand>/calvin_abcd_test_data/<ep + 1>/ (original_image.png, edit_instruction.txt,
initial_edit_region_mask.jpg, final_edit_region_mask.png) for
  t50   mfpred, threshold 0.5 (= ours)
  t35   threshold 0.35 (larger region)
  t65   threshold 0.65 (smaller region)
  n1,n2 logit(p) + sigma_k * z > 0, z = white noise blurred (Gaussian, --blur px) and rescaled to unit std,
        seeded by 1000 * episode + k, so the shape changes locally instead of pixel by pixel; sigma_1 = 1.5,
        sigma_2 = 3.0 (IoU with t50 about 0.8 and 0.58: two exploration scales; sigma 1.0 gave 0.87)
  s2    no final mask here: the released Step 2 draws it (run_r1.sh)
  gt    the demonstration's end frame as edited_image.png (no mask, no Step 3)
Every <cand> folder holds the same 400 cases, so Step 3's per-case seed (seed + index in the sorted case list) is the
same for all candidates of a context. Probability maps go to r1/probs.npz (fp16) for training.

    PYTHONPATH=run/pydeps:run/third_party/EVF-SAM python run/action_loss/rl/make_candidates.py
"""

import argparse
import glob
import io
import json
import os
import random
import shutil
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from transformers import AutoTokenizer

RUN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RUN, "final_mask"))
sys.path.insert(0, os.path.join(os.path.dirname(RUN), "sge_goal", "final_mask"))
from predict_mf import binmask, find, rgb  # noqa: E402
from train_mf_predictor import FinalMaskModel, iou, predict  # noqa: E402

SRC = f"{RUN}/CALVIN-EVALS/al_train/mfpred/calvin_abcd_test_data"
SUB = "calvin_abcd_test_data"


def noise_mask(logit, ep, k, sigma, blur):
    rng = np.random.default_rng(1000 * ep + k)
    z = gaussian_filter(rng.standard_normal(logit.shape), blur)
    z /= z.std()
    return logit + sigma * z > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=f"{RUN}/final_mask/training/mfpred_pilot/best.pt")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--dst", default=f"{RUN}/CALVIN-EVALS/rl_r1")
    p.add_argument("--out", default=f"{RUN}/action_loss/rl/r1")
    p.add_argument("--sigma", type=float, default=1.5, help="n1 noise; n2 uses twice this.")
    p.add_argument("--blur", type=float, default=8.0, help="Gaussian sigma in px (~16 px features).")
    p.add_argument("--stats-only", action="store_true", help="Print candidate statistics, write nothing.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    eps = sorted(random.Random(0).sample(sorted(int(c) - 1 for c in os.listdir(SRC)), args.n))
    cache = f"{args.out}/probs.npz"
    if os.path.exists(cache) and list(np.load(cache)["eps"]) == eps:
        probs = [pr.astype(np.float32) for pr in np.load(cache)["probs"]]
        print(f"probabilities from {cache}", flush=True)
    else:
        probs = predict_probs(args, eps)
        os.makedirs(args.out, exist_ok=True)
        np.savez_compressed(cache, eps=np.array(eps), probs=np.stack(probs).astype(np.float16))
    make(args, eps, probs)


def predict_probs(args, eps):
    ck = torch.load(args.checkpoint, map_location="cpu")
    a = ck["args"]
    tok = AutoTokenizer.from_pretrained(a["evf_version"], padding_side="right", use_fast=False)
    model = FinalMaskModel.from_pretrained(a["evf_version"], a["evf_root"], use_mi=not a["no_mi"], mi_scale=a["mi_scale"])
    model.load_trainable_state_dict(ck["trainable"])
    model.configure_trainable()
    model.to(args.device).eval()

    cases = []
    for e in eps:
        d = f"{SRC}/{e + 1}"
        img = Image.open(find(d, "original_image"))
        cases.append((rgb(img), binmask(Image.open(find(d, "initial_edit_region_mask")), img.size),
                      open(f"{d}/edit_instruction.txt").read().strip()))
    return [pr.float().numpy() for pr in predict(model, tok, cases, args.device, 8)]


def make(args, eps, probs):
    masks = {c: [] for c in ("t50", "t35", "t65", "n1", "n2")}
    for e, pr in zip(eps, probs):
        lg = np.log(np.clip(pr, 1e-4, 1 - 1e-4) / (1 - np.clip(pr, 1e-4, 1 - 1e-4)))
        masks["t50"].append(pr > 0.5)
        masks["t35"].append(pr > 0.35)
        masks["t65"].append(pr > 0.65)
        masks["n1"].append(noise_mask(lg, e, 1, args.sigma, args.blur))
        masks["n2"].append(noise_mask(lg, e, 2, 2 * args.sigma, args.blur))
    for c, ms in masks.items():
        agree = [iou(torch.from_numpy(m), torch.from_numpy(b)) for m, b in zip(ms, masks["t50"])]
        same = np.mean([(m == b).all() for m, b in zip(ms, masks["t50"])])
        print(f"{c}: area {np.mean([m.mean() for m in ms]):.3f}  IoU with t50 {np.mean(agree):.3f} "
              f"(10-90% {np.percentile(agree, 10):.2f}-{np.percentile(agree, 90):.2f})  identical {same:.2f}", flush=True)
    if args.stats_only:
        return

    # same mask as the existing al_train goals (sanity: the predictor is deterministic)
    old = [binmask(Image.open(f"{SRC}/{e + 1}/final_edit_region_mask.png"), m.shape[::-1]).numpy() > 0.5
           for e, m in zip(eps[:50], masks["t50"][:50])]
    print(f"t50 vs al_train masks, first 50: identical {np.mean([(o == m).all() for o, m in zip(old, masks['t50'])]):.2f}")

    with open(f"{args.out}/contexts.json", "w") as f:
        json.dump(eps, f)

    t = pq.read_table(sorted(glob.glob(f"{RUN}/calvin/d_train/contexts_part*.parquet")),
                      columns=["episode_index", "end_image"])
    end = {r["episode_index"]: r["end_image"] for r in t.to_pylist() if r["episode_index"] in set(eps)}
    for j, e in enumerate(eps):
        s = f"{SRC}/{e + 1}"
        for c in ("t50", "t35", "t65", "n1", "n2", "s2", "gt"):
            d = f"{args.dst}/{c}/{SUB}/{e + 1}"
            os.makedirs(d, exist_ok=True)
            shutil.copy(find(s, "original_image"), d)
            shutil.copy(f"{s}/edit_instruction.txt", d)
            if c == "gt":
                Image.open(io.BytesIO(end[e])).convert("RGB").save(f"{d}/edited_image.png")
                continue
            shutil.copy(find(s, "initial_edit_region_mask"), d)
            if c in masks:
                Image.fromarray(masks[c][j].astype(np.uint8) * 255).convert("RGB").save(f"{d}/final_edit_region_mask.png")
    print(f"wrote {len(eps)} contexts x 7 candidates to {args.dst}", flush=True)


if __name__ == "__main__":
    main()
