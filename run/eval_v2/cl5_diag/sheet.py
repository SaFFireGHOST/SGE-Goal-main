"""Image sheet for the clusters that decide CL5: start, GT goal, GT M_f, then per method (gtmf, ours, Ref) the goal
image with its success mark; ours also shows its M_f. Writes run/eval_v2/cl5_diag/cl5_clusters_<id>.png."""
import json, glob, io, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image, ImageDraw
R = "run"; E = f"{R}/CALVIN-EVALS"
def load(m):
    d = {}
    for f in glob.glob(f"{R}/eval_v2/{m}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if not r.get("skipped"): d[r["hf_row"]] = int(r["success"])
    return d
M = {"gtmf": "sge_goal_union_gtmf", "ours": "sge_goal_union_mfpred", "ref": "sge_goal_union_ier"}
res = {k: load(v) for k, v in M.items()} | {"gt": load("ground_truth")}
cl = {o["cluster"]: o for o in json.load(open(f"{R}/eval_v2/cl5_diag/cl5_clusters.json"))}
te = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/test-*.parquet")), columns=["edited_image"]).to_pylist()
def img(p, s=160):
    for ext in ["jpg", "png"]:
        try: return Image.open(f"{p}.{ext}").convert("RGB").resize((s, s))
        except FileNotFoundError: pass
    return Image.new("RGB", (s, s), "gray")
def tag(im, t, ok=None):
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 159, 14], fill="black"); d.text((3, 2), t, fill="white")
    if ok is not None: d.rectangle([0, 0, 159, 159], outline="lime" if ok else "red", width=4)
    return im
for ci in map(int, sys.argv[1:]):
    o = cl[ci]; rows = o["rows"]
    pick = [r for r in rows if res["gtmf"][r] != res["gt"][r] or res["ours"][r] != res["gt"][r]][:4]
    pick += [r for r in rows if r not in pick][: max(0, 5 - len(pick))]
    cols = 8; W = Image.new("RGB", (cols * 160, len(pick) * 160 + 20), "white")
    ImageDraw.Draw(W).text((4, 4), f"cluster {ci} {o['task']}  rates GT {o['rate']['gt']:.2f} gtmf {o['rate']['gtmf']:.2f} "
                           f"ours {o['rate']['ours']:.2f} ref {o['rate']['ref']:.2f}  | {o['instr'][0]}", fill="black")
    for y, r in enumerate(pick):
        d = lambda m: f"{E}/{M[m]}/calvin_abcd_test_data/{r + 1}"
        tiles = [tag(img(f"{d('ours')}/original_image"), f"row {r} start"),
                 tag(Image.open(io.BytesIO(te[r]["edited_image"]["bytes"])).convert("RGB").resize((160, 160)), "GT goal", res["gt"][r]),
                 tag(img(f"{d('gtmf')}/final_edit_region_mask"), "GT M_f"),
                 tag(img(f"{d('gtmf')}/edited_image"), "gtmf goal", res["gtmf"][r]),
                 tag(img(f"{d('ours')}/final_edit_region_mask"), "ours M_f"),
                 tag(img(f"{d('ours')}/edited_image"), "ours goal", res["ours"][r]),
                 tag(img(f"{d('ref')}/final_edit_region_mask"), "Ref M_f"),
                 tag(img(f"{d('ref')}/edited_image"), "Ref goal", res["ref"][r])]
        for x, t in enumerate(tiles): W.paste(t, (x * 160, 20 + y * 160))
    W.save(f"{R}/eval_v2/cl5_diag/cl5_cluster_{ci}.png"); print("wrote", ci, pick)
