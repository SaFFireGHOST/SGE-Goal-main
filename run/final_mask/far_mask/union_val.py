"""Validation (966 rows): does adding parts of the learned M_i to our M_f help? Variants: ours | M_i, ours | thin(M_i)
(M_i minus its morphological opening = structures narrower than ~2r px), dual threshold. IoU overall and by task
(instruction template -> CALVIN task via new_playtable.yaml). Writes union_val.json."""
import json, collections, numpy as np, yaml
from scipy.ndimage import binary_opening
z = np.load("run/final_mask/far_mask/probs_val.npz"); P, G, MI, INS = z["prob"].astype(np.float32), z["gt"], z["mi"], z["instr"]
y = yaml.safe_load(open("/home/sgeextn/calvin/calvin_models/conf/annotations/new_playtable.yaml"))
ph = {s.strip().lower(): t for t, L in y.items() if isinstance(L, list) for s in L}
task = [ph.get(str(s).strip().lower(), "?") for s in INS]
O = P > 0.5
def thin(m, r):
    st = np.ones((2 * r + 1, 2 * r + 1), bool); return m & ~binary_opening(m, st)
V = {"ours (t 0.5)": O, "ours | M_i": O | MI, "M_i only": MI,
     "ours | thin(M_i, r3)": O | np.stack([thin(m, 3) for m in MI]),
     "ours | thin(M_i, r5)": O | np.stack([thin(m, 5) for m in MI])}
def iou(M):
    i = (M & G).sum((1, 2)); u = (M | G).sum((1, 2)); return np.where(u > 0, i / np.maximum(u, 1), 1.0)
res = {k: iou(M) for k, M in V.items()}
rec = {k: ((M & G).sum((1, 2)) / np.maximum(G.sum((1, 2)), 1)).mean() for k, M in V.items()}
print(f"{'variant':24s} {'IoU':>6} {'recall':>6} {'area':>6}")
for k, M in V.items(): print(f"{k:24s} {res[k].mean():6.3f} {rec[k]:6.3f} {M.mean():6.4f}")
bt = collections.defaultdict(list)
for i, t in enumerate(task): bt[t].append(i)
ks = list(V)
print(f"\n{'task':26s} {'n':>3} " + " ".join(f"{k[:14]:>14s}" for k in ks))
out = {}
for t, ix in sorted(bt.items()):
    out[t] = {k: float(res[k][ix].mean()) for k in ks}
    print(f"{t:26s} {len(ix):3d} " + " ".join(f"{res[k][ix].mean():14.3f}" for k in ks))
json.dump({"overall": {k: float(res[k].mean()) for k in ks}, "by_task": out}, open("run/final_mask/far_mask/union_val.json", "w"), indent=1)
