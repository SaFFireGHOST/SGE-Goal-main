"""How often our M_f misses the part of the ground-truth M_f that lies away from M_i ("far" region: GT M_f pixels
more than D px from the learned M_i, at 200x200). Test set, v2 rollouts. Per row: far area, far recall of ours / Ref,
overall recall/precision; then by task and against success (ours fail while GT M_f succeeds).
Writes run/final_mask/far_mask/far_recall_test.json and prints a summary."""
import json, glob, collections
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
R = "run"; E = f"{R}/CALVIN-EVALS"; D = 8
def m(path_stem):
    for ext in (".png", ".jpg"):
        try: return np.asarray(Image.open(path_stem + ext).convert("L").resize((200, 200), Image.NEAREST)) > 127
        except FileNotFoundError: pass
def load(meth):
    d = {}
    for f in glob.glob(f"{R}/eval_v2/{meth}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if not r.get("skipped"): d[r["hf_row"]] = int(r["success"])
    return d
S = {k: load(v) for k, v in dict(gt="ground_truth", gtmf="sge_goal_union_gtmf", ours="sge_goal_union_mfpred", ref="sge_goal_union_ier").items()}
mp = {x["hf_row"]: x for x in json.load(open(f"{R}/eval_inputs/hf_calvin_mapping_v2.json"))["matches"]}
st = np.ones((2 * D + 1, 2 * D + 1), bool)
rows = []
for i in range(1087):
    c = lambda meth: f"{E}/{meth}/calvin_abcd_test_data/{i + 1}"
    mi = m(f"{c('sge_goal_union_mfpred')}/initial_edit_region_mask"); gt = m(f"{c('sge_goal_union_gtmf')}/final_edit_region_mask")
    ours = m(f"{c('sge_goal_union_mfpred')}/final_edit_region_mask"); ref = m(f"{c('sge_goal_union_ier')}/final_edit_region_mask")
    far = gt & ~binary_dilation(mi, st)
    rec = lambda p, g: float((p & g).sum() / g.sum()) if g.sum() else None
    rows.append(dict(row=i, task=mp[i]["task"], far_area=float(far.mean()), gt_area=float(gt.mean()),
                     far_rec_ours=rec(ours, far), far_rec_ref=rec(ref, far), rec_ours=rec(ours, gt), rec_ref=rec(ref, gt),
                     prec_ours=rec(gt, ours), ours_out_mi=float((ours & ~binary_dilation(mi, st)).mean()),
                     **{f"s_{k}": v[i] for k, v in S.items()}))
json.dump(rows, open(f"{R}/final_mask/far_mask/far_recall_test.json", "w"))
big = [r for r in rows if r["far_area"] > 0.01]   # rows where >1% of the image must change away from M_i
print(f"rows with far area > 1%: {len(big)}/1087; mean far recall ours {np.mean([r['far_rec_ours'] for r in big]):.3f}, "
      f"Ref {np.mean([r['far_rec_ref'] for r in big]):.3f}; ours area outside M_i {np.mean([r['ours_out_mi'] for r in rows]):.4f} "
      f"vs GT far area {np.mean([r['far_area'] for r in rows]):.4f}")
lost = [r for r in rows if r["s_gtmf"] and not r["s_ours"]]; won = [r for r in rows if r["s_ours"] and not r["s_gtmf"]]
f = lambda rs, k: np.mean([r[k] for r in rs if r[k] is not None])
print(f"ours-fail/GT-M_f-ok rows {len(lost)}: far area {f(lost,'far_area'):.3f}, far recall {f(lost,'far_rec_ours'):.3f}; "
      f"other rows: far area {f([r for r in rows if r not in lost],'far_area'):.3f}, far recall {f([r for r in big if r not in lost],'far_rec_ours'):.3f}")
for thr in [0.25, 0.5]:
    a = [r for r in big if r["far_rec_ours"] < thr]
    print(f"far rows with ours far recall < {thr}: {len(a)}; ours success {np.mean([r['s_ours'] for r in a]):.2f} vs GT M_f "
          f"{np.mean([r['s_gtmf'] for r in a]):.2f}; rest of far rows ours {np.mean([r['s_ours'] for r in big if r['far_rec_ours'] >= thr]):.2f} "
          f"vs GT M_f {np.mean([r['s_gtmf'] for r in big if r['far_rec_ours'] >= thr]):.2f}")
bt = collections.defaultdict(list)
for r in rows: bt[r["task"]].append(r)
print(f"\n{'task':28s} {'n':>3} {'farA':>5} {'farRec':>6} {'refFar':>6} {'rec':>5} {'ours':>5} {'gtmf':>5} {'ref':>5} {'gt':>5}")
for t, rs in sorted(bt.items(), key=lambda kv: -np.mean([r["far_area"] for r in kv[1]])):
    fr = [r["far_rec_ours"] for r in rs if r["far_area"] > 0.01]; rr = [r["far_rec_ref"] for r in rs if r["far_area"] > 0.01]
    print(f"{t:28s} {len(rs):3d} {np.mean([r['far_area'] for r in rs]):5.3f} {np.mean(fr) if fr else float('nan'):6.2f} "
          f"{np.mean(rr) if rr else float('nan'):6.2f} {f(rs,'rec_ours'):5.2f} "
          + " ".join(f"{np.mean([r['s_'+k] for r in rs]):5.2f}" for k in ["ours", "gtmf", "ref", "gt"]))
