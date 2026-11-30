"""Does our M_f stay where the arm starts (copy of M_i) instead of moving to the end pose? Test set, 200 px.
Per row IoU(ours, M_i), IoU(GT M_f, M_i), IoU(ours, GT). "Copy" rows: ours is closer to M_i than to GT M_f by > 0.1
while GT M_f itself is far from M_i (IoU < 0.4, i.e. the arm really moves). Success of ours vs GT M_f on those.
Writes copy_mi_test.json."""
import json, glob, collections, numpy as np
from PIL import Image
R = "run"; E = f"{R}/CALVIN-EVALS"
def m(p):
    for e in (".png", ".jpg"):
        try: return np.asarray(Image.open(p + e).convert("L").resize((200, 200), Image.NEAREST)) > 127
        except FileNotFoundError: pass
def load(meth):
    d = {}
    for f in glob.glob(f"{R}/eval_v2/{meth}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if not r.get("skipped"): d[r["hf_row"]] = int(r["success"])
    return d
S = {k: load(v) for k, v in dict(gtmf="sge_goal_union_gtmf", ours="sge_goal_union_mfpred", ref="sge_goal_union_ier").items()}
mp = {x["hf_row"]: x for x in json.load(open(f"{R}/eval_inputs/hf_calvin_mapping_v2.json"))["matches"]}
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
rows = []
for i in range(1087):
    c = lambda meth: f"{E}/{meth}/calvin_abcd_test_data/{i + 1}"
    mi = m(f"{c('sge_goal_union_mfpred')}/initial_edit_region_mask"); gt = m(f"{c('sge_goal_union_gtmf')}/final_edit_region_mask")
    o = m(f"{c('sge_goal_union_mfpred')}/final_edit_region_mask"); rf = m(f"{c('sge_goal_union_ier')}/final_edit_region_mask")
    rows.append(dict(row=i, task=mp[i]["task"], o_mi=iou(o, mi), gt_mi=iou(gt, mi), o_gt=iou(o, gt), ref_mi=iou(rf, mi), ref_gt=iou(rf, gt),
                     **{f"s_{k}": v[i] for k, v in S.items()}))
json.dump(rows, open(f"{R}/final_mask/far_mask/copy_mi_test.json", "w"))
A = lambda rs, k: np.mean([r[k] for r in rs])
print(f"all rows: IoU(ours,M_i) {A(rows,'o_mi'):.3f}  IoU(GT,M_i) {A(rows,'gt_mi'):.3f}  IoU(ours,GT) {A(rows,'o_gt'):.3f}  "
      f"IoU(Ref,M_i) {A(rows,'ref_mi'):.3f}  IoU(Ref,GT) {A(rows,'ref_gt'):.3f}")
mv = [r for r in rows if r["gt_mi"] < 0.4]
cp = [r for r in mv if r["o_mi"] > r["o_gt"] + 0.1]
nc = [r for r in mv if r not in cp]
print(f"rows where the arm really moves (IoU(GT,M_i) < 0.4): {len(mv)}")
print(f"  ours copies M_i (IoU to M_i > IoU to GT + 0.1): {len(cp)}; success ours {A(cp,'s_ours'):.2f}, GT M_f {A(cp,'s_gtmf'):.2f}, Ref {A(cp,'s_ref'):.2f}")
print(f"  others: {len(nc)}; success ours {A(nc,'s_ours'):.2f}, GT M_f {A(nc,'s_gtmf'):.2f}, Ref {A(nc,'s_ref'):.2f}")
lost = [r for r in rows if r["s_gtmf"] and not r["s_ours"]]
print(f"rows ours fails / GT M_f succeeds: {len(lost)}; of them copy rows: {sum(r in cp for r in lost)}; "
      f"IoU(ours,M_i) {A(lost,'o_mi'):.2f} vs IoU(ours,GT) {A(lost,'o_gt'):.2f}")
bt = collections.defaultdict(list)
for r in rows: bt[r["task"]].append(r)
print(f"\n{'task':26s} {'n':>3} {'GT~Mi':>6} {'o~Mi':>6} {'o~GT':>6} {'copy':>4} {'ours':>5} {'gtmf':>5}")
for t, rs in sorted(bt.items(), key=lambda kv: A(kv[1], "gt_mi")):
    print(f"{t:26s} {len(rs):3d} {A(rs,'gt_mi'):6.2f} {A(rs,'o_mi'):6.2f} {A(rs,'o_gt'):6.2f} {sum(r in cp for r in rs):4d} {A(rs,'s_ours'):5.2f} {A(rs,'s_gtmf'):5.2f}")
