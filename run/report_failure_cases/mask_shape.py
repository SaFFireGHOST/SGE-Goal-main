"""Mask shape check for the report's conclusion: is our M_f one blob that merges the arm with the moved block, where
ground truth and FLUX have separate pieces? At 200x200, per row and mask (ours + colour rule, GT, FLUX):
  pieces   = connected components with >= 20 px
  detached = a piece lying entirely more than 8 px from the learned M_i (a separate destination region)
  far_rec  = share of the GT pixels lying > 8 px from M_i that the mask covers (the block's destination)
Groups: all rows; rows where ours fails and the GT-M_f goal succeeds (A); the rest. Writes mask_shape.{json,txt}."""
import json, sys
import numpy as np
from scipy.ndimage import binary_dilation, label
sys.path.insert(0, "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/report_failure_cases")
from data import results, folders, find, mask, OUT
from PIL import Image
rows, succ, meta = results()
st = np.ones((17, 17), bool)
per = {}
for i in rows:
    fo = folders(i); size = (200, 200)
    mi = mask(find(fo["gtmf"], "initial_edit_region_mask"), size); near = binary_dilation(mi, st)
    gt = mask(find(fo["gtmf"], "final_edit_region_mask"), size); far_gt = gt & ~near
    d = {}
    for k in ("ours", "gtmf", "flux"):
        m = mask(find(fo[k], "final_edit_region_mask"), size)
        lab, n = label(m)
        sizes = np.bincount(lab.ravel())[1:]
        big = [j + 1 for j, s_ in enumerate(sizes) if s_ >= 20]
        det = sum(1 for j in big if not (near & (lab == j)).any())
        d[k] = dict(pieces=len(big), detached=det, area=float(m.mean()),
                    far_rec=float((m & far_gt).sum() / far_gt.sum()) if far_gt.sum() >= 30 else None)
    per[i] = d
A = [i for i in rows if succ["gtmf"][i] and not succ["ours"][i]]
rest = [i for i in rows if i not in set(A)]
def summ(ii):
    out = {}
    for k in ("ours", "gtmf", "flux"):
        fr = [per[i][k]["far_rec"] for i in ii if per[i][k]["far_rec"] is not None]
        out[k] = dict(one_piece=np.mean([per[i][k]["pieces"] == 1 for i in ii]),
                      detached=np.mean([per[i][k]["detached"] > 0 for i in ii]),
                      pieces=np.mean([per[i][k]["pieces"] for i in ii]),
                      far_rec=np.mean(fr) if fr else None, n_far=len(fr), area=np.mean([per[i][k]["area"] for i in ii]))
    return out
res = {"all": summ(rows), "A_gtmf_ok_ours_fail": summ(A), "rest": summ(rest)}
lines = []
for g, v in res.items():
    lines.append(f"== {g}")
    for k, x in v.items():
        lines.append(f"  {k:5s} one piece {x['one_piece']:.2f}  has detached piece {x['detached']:.2f}  pieces {x['pieces']:.2f}  "
                     f"far recall {x['far_rec']:.2f} (n {x['n_far']})  area {x['area']:.3f}")
open(f"{OUT}/mask_shape.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
json.dump({"summary": res, "per_row": per}, open(f"{OUT}/mask_shape.json", "w"), default=float)
