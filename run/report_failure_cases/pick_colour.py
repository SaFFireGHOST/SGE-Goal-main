"""Colour section of the report: the push_into_drawer rows (43). (a) ours + colour rule still fails; (b) ours + colour
rule succeeds where ours (predictor only) failed. Five random rows each (seed 0, distinct actions where possible).
Strip: start | M_i | pred-only M_f | its goal | + colour M_f | its goal | GT M_f | its goal | real frame.
Also per-row mask shape (pieces, detached piece, destination recall) for both variants. Writes colour.json, strips/c_*.png."""
import io, json, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, label
sys.path.insert(0, "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/report_failure_cases")
from data import *
rows, succ, meta = results()
P = sorted(PUSH)
fail = [i for i in P if not succ["ours"][i]]
fixed = [i for i in P if succ["ours"][i] and not succ["ours_nocolour"][i]]
broke = [i for i in P if not succ["ours"][i] and succ["ours_nocolour"][i]]
clus = {}
for c in json.load(open(f"{R}/eval_v2/cl5_diag/cl5_clusters.json")):
    for i in c["rows"]: clus[i] = c["cluster"]
orc = {int(k): v for k, v in json.load(open(f"{R}/final_mask/pid_v2_oracle_colour.json")).items()}
print("push rows", len(P), "fail with colour", len(fail), "fixed by colour", len(fixed), "broken by colour", len(broke))
def pick(pool, n=5):
    rng = random.Random(0); pool = pool[:]; rng.shuffle(pool)
    out, seen = [], set()
    for i in pool:  # spread over the true colour and avoid neighbouring windows of one action
        key = (orc[i], clus.get(i, i // 8))
        if key in seen: continue
        seen.add(key); out.append(i)
        if len(out) == n: break
    for i in pool:
        if len(out) == n: break
        if i not in out: out.append(i)
    return sorted(out)
st = np.ones((17, 17), bool)
def shape(m, near, far_gt):
    lab, _ = label(m); sizes = np.bincount(lab.ravel())[1:]
    big = [j + 1 for j, s_ in enumerate(sizes) if s_ >= 20]
    return dict(pieces=len(big), detached=sum(1 for j in big if not (near & (lab == j)).any()),
                far_rec=float((m & far_gt).sum() / far_gt.sum()) if far_gt.sum() >= 30 else None)
def cstrip(i, path):
    f = i + 1
    d0, d1, dg = (f"{EV}/sge_goal_union_mfpred/calvin_abcd_test_data/{f}", f"{EV}/pid_v2_rule/calvin_abcd_test_data/{f}",
                  f"{EV}/sge_goal_union_gtmf/calvin_abcd_test_data/{f}")
    init = Image.open(f"{dg}/original_image.png").convert("RGB"); size = init.size
    mi = mask(find(dg, "initial_edit_region_mask"), size)
    m0, m1, mg = (mask(find(d, "final_edit_region_mask"), size) for d in (d0, d1, dg))
    g = lambda d: Image.open(f"{d}/edited_image.jpg").convert("RGB")
    real = Image.open(io.BytesIO(test_rows()[i]["edited_image"]["bytes"])).convert("RGB")
    cells = [(init, None), (overlay(init, mi), None), (overlay(init, m0), None), (g(d0), succ["ours_nocolour"][i]),
             (overlay(init, m1), None), (g(d1), succ["ours"][i]), (overlay(init, mg), None), (g(dg), succ["gtmf"][i]),
             (real, succ["real"][i])]
    S = CELL + 2 * BORDER + PADX; W = len(cells) * S - PADX
    canvas = Image.new("RGB", (W, CELL + 2 * BORDER), "white"); dr = ImageDraw.Draw(canvas)
    for j, (im, ok) in enumerate(cells):
        x = j * S
        if ok is not None:
            dr.rectangle([x, 0, x + CELL + 2 * BORDER - 1, CELL + 2 * BORDER - 1], fill=(0, 150, 0) if ok else (210, 0, 0))
        canvas.paste(im.resize((CELL, CELL)), (x + BORDER, BORDER))
    canvas.save(path)
    s200 = (200, 200)
    mi2 = mask(find(dg, "initial_edit_region_mask"), s200); near = binary_dilation(mi2, st)
    gt2 = mask(find(dg, "final_edit_region_mask"), s200); far = gt2 & ~near
    iou_ = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
    return dict(task=meta[i]["task"], instr=PUSH[i][1], named=PUSH[i][2], rule=PUSH[i][0], true=orc[i],
                iou0=iou_(m0, mg), iou1=iou_(m1, mg),
                shape0=shape(mask(find(d0, "final_edit_region_mask"), s200), near, far),
                shape1=shape(mask(find(d1, "final_edit_region_mask"), s200), near, far),
                shapeg=shape(gt2, near, far))
COLS2 = ["Start image", "M_i (shared)", "Ours, no colour: M_f", "its goal", "Ours + colour: M_f", "its goal",
         "GT M_f", "Goal from GT M_f", "Real goal frame"]
f = ImageFont.truetype(FONT_B, 16); S = CELL + 2 * BORDER + PADX
hdr = Image.new("RGB", (9 * S - PADX, 30), "white"); dr = ImageDraw.Draw(hdr)
for j, c in enumerate(COLS2):
    dr.text((j * S + BORDER + (CELL - dr.textlength(c, font=f)) / 2, 5), c, font=f, fill="black")
os.makedirs(f"{OUT}/strips", exist_ok=True); hdr.save(f"{OUT}/strips/c_header.png")
sets = {"fail": pick(fail), "fixed": pick(fixed)}
info = {}
for k, ii in sets.items():
    for i in ii:
        info[i] = cstrip(i, f"{OUT}/strips/c_row{i}.png"); print(k, i, info[i])
# shape over all 43 rows, by outcome with colour
allshape = {i: cstrip(i, f"/tmp/claude-1056/-home-sgeextn-SGE-Goal-Cleaned-SGE-Goal-main/3086dc24-8b7c-4ecc-bb85-642b6fa9cdbb/scratchpad/c_{i}.png") for i in P}
def agg(ii, key):
    v = [allshape[i][key] for i in ii]
    fr = [x["far_rec"] for x in v if x["far_rec"] is not None]
    return dict(n=len(ii), one_piece=float(np.mean([x["pieces"] == 1 for x in v])), detached=float(np.mean([x["detached"] > 0 for x in v])),
                far_rec=float(np.mean(fr)) if fr else None, n_far=len(fr))
ok = [i for i in P if succ["ours"][i]]
summary = {"counts": dict(push=len(P), fail=len(fail), fixed=len(fixed), broke=len(broke), ok=len(ok)),
           "shape": {"ours+colour, fails": agg(fail, "shape1"), "ours+colour, succeeds": agg(ok, "shape1"),
                     "ours no colour, all 43": agg(P, "shape0"), "ours+colour, all 43": agg(P, "shape1"), "GT, all 43": agg(P, "shapeg")},
           "rule_wrong_in_fail": [i for i in fail if PUSH[i][0] != orc[i]]}
print(json.dumps(summary, indent=1))
json.dump({"sets": sets, "examples": info, "summary": summary}, open(f"{OUT}/colour.json", "w"), indent=1)
