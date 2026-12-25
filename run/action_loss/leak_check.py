"""Stage B (plan_final_mask.md §0.7), step 0: did our goal models train on the d_train episodes?

`mfpred` and the released Step 3 LoRA were trained on the HF CALVIN tuples (run/calvin/hf_dataset, train split).
If d_train start images also appear there, our goals on those contexts would be better than at test time.
Nearest neighbour of each d_train start image among the HF train original images, 32 x 32 RGB, mean abs diff
in 0-255 units (the §3.9 counterfactual rule used < 6 for "same scene"). Also checks the HF validation split
and the 300 va_val contexts separately.
Writes run/action_loss/stage_b/leak_check.{json,txt}. Run with the gate0 env.
"""
import glob
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)
OUT = f"{HERE}/stage_b"
R = 32


def small(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((R, R), Image.BILINEAR), np.float32).ravel()


def hf(split):
    X = []
    for f in sorted(glob.glob(f"{RUN}/calvin/hf_dataset/data/{split}-*.parquet")):
        for r in pq.read_table(f, columns=["original_image", "edited_image"]).to_pylist():
            X.append(small(r["original_image"]["bytes"]))
    return np.stack(X)


def nn_dist(Q, X, dev):
    Q, X = torch.from_numpy(Q).to(dev), torch.from_numpy(X).to(dev)
    out = []
    for s in range(0, len(Q), 256):
        out.append(torch.cdist(Q[s:s + 256], X, p=1).min(1).values.cpu() / Q.shape[1])
    return torch.cat(out).numpy()


def main():
    os.makedirs(OUT, exist_ok=True)
    t = pq.read_table(sorted(glob.glob(f"{RUN}/calvin/d_train/contexts_part*.parquet")),
                      columns=["episode_index", "start_image"]).to_pydict()
    eps = np.array(t["episode_index"])
    Q = np.stack([small(b if isinstance(b, bytes) else b["bytes"]) for b in t["start_image"]])
    splits = json.load(open(f"{RUN}/calvin/d_train/splits.json"))
    va = set(json.load(open(f"{RUN}/variant_a/val/contexts.json")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"n_d_train": len(eps)}
    lines = ["Nearest HF image (32x32 RGB mean |diff|, 0-255) for each d_train start image", ""]
    per = {}
    for split in ("train", "validation"):
        d = nn_dist(Q, hf(split), dev)
        per[split] = d
        for name, m in (("d_train train split", np.isin(eps, splits["train"])), ("va_val", np.isin(eps, list(va)))):
            x = d[m]
            r = {"n": int(m.sum()), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
                 "frac_lt_2": float((x < 2).mean()), "frac_lt_6": float((x < 6).mean())}
            res[f"{split}|{name}"] = r
            lines.append(f"HF {split:10s} vs {name:20s} n={r['n']:4d} median {r['median']:.2f}  p10 {r['p10']:.2f}  "
                         f"<2: {r['frac_lt_2']:.2f}  <6: {r['frac_lt_6']:.2f}")
    # reference: distance between two different d_train contexts (same environment, different episode)
    rng = np.random.default_rng(0)
    i = rng.choice(len(Q), 1000, replace=False)
    dd = torch.cdist(torch.from_numpy(Q[i]), torch.from_numpy(Q), p=1) / Q.shape[1]
    dd[torch.arange(1000), torch.from_numpy(i)] = 1e9
    ref = dd.min(1).values.numpy()
    res["d_train_to_other_d_train"] = {"median": float(np.median(ref)), "frac_lt_2": float((ref < 2).mean()),
                                       "frac_lt_6": float((ref < 6).mean())}
    lines.append(f"reference: d_train vs its nearest other d_train context: median {np.median(ref):.2f}  "
                 f"<2: {(ref < 2).mean():.2f}  <6: {(ref < 6).mean():.2f}")
    np.savez(f"{OUT}/leak_nn.npz", episode=eps, hf_train=per["train"], hf_val=per["validation"])
    json.dump(res, open(f"{OUT}/leak_check.json", "w"), indent=1)
    open(f"{OUT}/leak_check.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
