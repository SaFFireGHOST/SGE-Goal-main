"""Threshold sweep on the 966 validation rows: does a lower threshold, globally or only away from M_i, recover the far
part of M_f without hurting IoU? Far = GT M_f pixels more than 8 px from M_i. Prints a table; writes sweep_val.json."""
import json, numpy as np
from scipy.ndimage import binary_dilation
z = np.load("run/final_mask/far_mask/probs_val.npz"); P, G, MI = z["prob"].astype(np.float32), z["gt"], z["mi"]
st = np.ones((17, 17), bool); NEAR = np.stack([binary_dilation(m, st) for m in MI]); FAR = G & ~NEAR
def score(M):
    inter = (M & G).sum((1, 2)); uni = (M | G).sum((1, 2)); iou = np.where(uni > 0, inter / np.maximum(uni, 1), 1.0)
    big = FAR.sum((1, 2)) > 0.01 * G[0].size
    frec = ((M & FAR).sum((1, 2))[big] / FAR.sum((1, 2))[big]).mean()
    fprec = ((M & ~NEAR & G).sum((1, 2)) / np.maximum((M & ~NEAR).sum((1, 2)), 1))[(M & ~NEAR).sum((1, 2)) > 0].mean()
    return dict(iou=float(iou.mean()), far_rec=float(frec), far_prec=float(fprec), area=float(M.mean()),
                far_area=float((M & ~NEAR).mean()), per_row_iou=iou)
out = {}
print(f"GT area {G.mean():.4f}, GT far area {FAR.mean():.4f}")
print(f"{'variant':22s} {'IoU':>6} {'farRec':>6} {'farPrec':>7} {'area':>6} {'farArea':>7}")
base = None
for name, M in [(f"global t={t}", P > t) for t in [0.5, 0.4, 0.3, 0.2, 0.1]] + \
               [(f"near .5, far t={t}", np.where(NEAR, P > 0.5, P > t)) for t in [0.4, 0.3, 0.2, 0.1]]:
    s = score(M); base = base if base is not None else s["per_row_iou"]
    d = s["per_row_iou"] - base; rng = np.random.default_rng(0); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    s["d_iou_ci"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    out[name] = {k: v for k, v in s.items() if k != "per_row_iou"}
    print(f"{name:22s} {s['iou']:6.3f} {s['far_rec']:6.3f} {s['far_prec']:7.3f} {s['area']:6.4f} {s['far_area']:7.4f}  dIoU CI [{s['d_iou_ci'][0]:+.3f},{s['d_iou_ci'][1]:+.3f}]")
json.dump(out, open("run/final_mask/far_mask/sweep_val.json", "w"), indent=1)
# how much far probability mass exists: distribution of max prob inside GT far region for rows with far misses
big = FAR.sum((1, 2)) > 0.01 * G[0].size
mx = np.array([P[i][FAR[i]].max() if FAR[i].any() else np.nan for i in range(len(P))])[big]
mean_in = np.array([P[i][FAR[i]].mean() for i in range(len(P)) if big[i]])
print(f"rows with far region >1%: {big.sum()}; max prob inside far GT: median {np.median(mx):.2f}, <0.3 in {np.mean(mx<0.3)*100:.0f}% ; mean prob inside far GT median {np.median(mean_in):.2f}")
